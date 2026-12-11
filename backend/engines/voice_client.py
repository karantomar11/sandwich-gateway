"""100% local Voice engine: OpenAI Whisper STT + Local Audio TTS."""

from __future__ import annotations

import asyncio
import logging
import os
import platform
import re
import shutil
import tempfile
import time
from pathlib import Path

import httpx

from config import settings

logger = logging.getLogger(__name__)

_FASTER_WHISPER_MODEL = None
_OPENAI_WHISPER_MODEL = None


class VoiceEngineUnavailableError(RuntimeError):
    """Raised when no local STT or TTS backend is available on this host."""


def _clean_markdown_for_speech(text: str) -> str:
    """Strip markdown formatting so spoken TTS sounds natural."""
    cleaned = re.sub(r"```[\s\S]*?```", " code block omitted. ", text)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", cleaned)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"^#{1,6}\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"[*_~]+", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:2400]


# ---------------------------------------------------------------------------
# Local Speech-to-Text (OpenAI Whisper)
# ---------------------------------------------------------------------------


def _transcribe_with_faster_whisper(audio_path: str) -> str:
    global _FASTER_WHISPER_MODEL
    from faster_whisper import WhisperModel  # type: ignore[import-not-found]

    if _FASTER_WHISPER_MODEL is None:
        device = settings.WHISPER_DEVICE
        compute_type = settings.WHISPER_COMPUTE_TYPE
        if device == "auto":
            device = "cpu"
        logger.info(
            "Loading local faster-whisper model '%s' (device=%s, compute=%s)...",
            settings.WHISPER_MODEL,
            device,
            compute_type,
        )
        _FASTER_WHISPER_MODEL = WhisperModel(
            settings.WHISPER_MODEL,
            device=device,
            compute_type=compute_type,
        )

    segments, _info = _FASTER_WHISPER_MODEL.transcribe(
        audio_path,
        vad_filter=True,
        beam_size=3,
    )
    return " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()


def _transcribe_with_openai_whisper(audio_path: str) -> str:
    global _OPENAI_WHISPER_MODEL
    import whisper  # type: ignore[import-not-found]

    if _OPENAI_WHISPER_MODEL is None:
        logger.info("Loading local openai-whisper model '%s'...", settings.WHISPER_MODEL)
        _OPENAI_WHISPER_MODEL = whisper.load_model(settings.WHISPER_MODEL)

    result = _OPENAI_WHISPER_MODEL.transcribe(audio_path, fp16=False)
    return str(result.get("text", "")).strip()


async def transcribe_audio_locally(
    audio_bytes: bytes,
    filename: str = "recording.webm",
    content_type: str = "audio/webm",
) -> tuple[str, str, int]:
    """Transcribe audio strictly on-device using local Whisper.

    Priority:
      1. Local WHISPER_URL (OpenAI-compatible whisper.cpp / faster-whisper-server)
      2. Python `faster-whisper` (CTranslate2 INT8 CPU/GPU)
      3. Python `openai-whisper`
    Returns:
      (transcript_text, engine_used, latency_ms)
    """
    t0 = time.perf_counter()

    # 1. Dedicated local Whisper HTTP server if configured
    if settings.WHISPER_URL:
        base = settings.WHISPER_URL.rstrip("/")
        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                resp = await client.post(
                    f"{base}/audio/transcriptions",
                    files={"file": (filename, audio_bytes, content_type)},
                    data={"model": settings.WHISPER_MODEL},
                )
                resp.raise_for_status()
                data = resp.json()
                text = str(data.get("text", "")).strip()
                ms = int(round((time.perf_counter() - t0) * 1000))
                return text, f"whisper_server:{settings.WHISPER_MODEL}", ms
        except Exception as exc:
            logger.warning("Local WHISPER_URL (%s) failed (%s); trying in-process Whisper.", base, exc)

    # Write temp audio file for in-process Whisper libraries
    suffix = Path(filename).suffix or ".webm"
    tmp_fd, tmp_path = tempfile.mkstemp(suffix=suffix, prefix="sandwich_stt_")
    try:
        with os.fdopen(tmp_fd, "wb") as f:
            f.write(audio_bytes)

        # 2. faster-whisper (best local CPU/GPU speed + accuracy)
        try:
            text = await asyncio.to_thread(_transcribe_with_faster_whisper, tmp_path)
            ms = int(round((time.perf_counter() - t0) * 1000))
            return text, f"faster-whisper:{settings.WHISPER_MODEL}", ms
        except ImportError:
            pass
        except Exception as exc:
            logger.warning("faster-whisper failed (%s); trying openai-whisper.", exc)

        # 3. openai-whisper
        try:
            text = await asyncio.to_thread(_transcribe_with_openai_whisper, tmp_path)
            ms = int(round((time.perf_counter() - t0) * 1000))
            return text, f"openai-whisper:{settings.WHISPER_MODEL}", ms
        except ImportError:
            pass
        except Exception as exc:
            logger.warning("openai-whisper failed (%s).", exc)
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

    raise VoiceEngineUnavailableError(
        "No local Whisper backend installed. Run `pip install faster-whisper` on the backend "
        "or set WHISPER_URL in backend/.env."
    )


# ---------------------------------------------------------------------------
# Local Text-to-Speech (Audio Generation On-Device)
# ---------------------------------------------------------------------------


async def synthesize_speech_locally(
    text: str,
    voice: str | None = None,
    speed: float = 1.0,
) -> tuple[bytes, str, str]:
    """Generate spoken audio strictly on-device.

    Priority:
      1. Local TTS_URL (OpenAI-compatible Kokoro-FastAPI / Piper / OpenedAI-Speech)
      2. Local `piper` neural TTS CLI (if PIPER_MODEL_PATH configured)
      3. Native offline OS TTS (`say` + `afconvert` on macOS, `espeak-ng`/`espeak` on Linux)
    Returns:
      (audio_bytes, media_type, engine_used)
    """
    spoken_text = _clean_markdown_for_speech(text)
    if not spoken_text:
        raise ValueError("No speakable text provided.")

    # 1. Dedicated local OpenAI-compatible TTS server (e.g., Kokoro-FastAPI)
    if settings.TTS_URL:
        base = settings.TTS_URL.rstrip("/")
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    f"{base}/audio/speech",
                    json={
                        "model": settings.TTS_MODEL,
                        "input": spoken_text,
                        "voice": voice or settings.TTS_VOICE,
                        "speed": speed,
                        "response_format": "mp3",
                    },
                )
                resp.raise_for_status()
                media = resp.headers.get("content-type", "audio/mpeg")
                return resp.content, media, f"tts_server:{settings.TTS_MODEL}"
        except Exception as exc:
            logger.warning("Local TTS_URL (%s) failed (%s); falling back to local CLI TTS.", base, exc)

    # 2. Local Piper neural TTS CLI (Linux / macOS)
    piper_bin = shutil.which(settings.PIPER_BIN)
    if piper_bin and settings.PIPER_MODEL_PATH and Path(settings.PIPER_MODEL_PATH).exists():
        tmp_fd, wav_path = tempfile.mkstemp(suffix=".wav", prefix="sandwich_tts_")
        os.close(tmp_fd)
        try:
            proc = await asyncio.create_subprocess_exec(
                piper_bin,
                "--model",
                settings.PIPER_MODEL_PATH,
                "--output_file",
                wav_path,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            await asyncio.wait_for(proc.communicate(input=spoken_text.encode("utf-8")), timeout=20.0)
            if proc.returncode == 0 and Path(wav_path).stat().st_size > 44:
                return Path(wav_path).read_bytes(), "audio/wav", "local:piper"
        except Exception as exc:
            logger.warning("Local piper TTS failed (%s); falling back to OS TTS.", exc)
        finally:
            try:
                os.unlink(wav_path)
            except OSError:
                pass

    # 3. Native macOS `say` -> WAV via `afconvert`
    if platform.system() == "Darwin" and shutil.which("say") and shutil.which("afconvert"):
        aiff_fd, aiff_path = tempfile.mkstemp(suffix=".aiff", prefix="sandwich_tts_")
        wav_fd, wav_path = tempfile.mkstemp(suffix=".wav", prefix="sandwich_tts_")
        os.close(aiff_fd)
        os.close(wav_fd)
        try:
            rate = max(120, min(280, int(round(185 * speed))))
            say_cmd = ["say", "-r", str(rate), "-o", aiff_path, spoken_text]
            p1 = await asyncio.create_subprocess_exec(*say_cmd)
            await asyncio.wait_for(p1.communicate(), timeout=20.0)
            if p1.returncode == 0:
                p2 = await asyncio.create_subprocess_exec(
                    "afconvert", "-f", "WAVE", "-d", "LEI16@22050", aiff_path, wav_path
                )
                await asyncio.wait_for(p2.communicate(), timeout=15.0)
                if p2.returncode == 0 and Path(wav_path).stat().st_size > 44:
                    return Path(wav_path).read_bytes(), "audio/wav", "local:macos-say"
        except Exception as exc:
            logger.warning("macOS local TTS failed: %s", exc)
        finally:
            for p in (aiff_path, wav_path):
                try:
                    os.unlink(p)
                except OSError:
                    pass

    # 4. Native Linux `espeak-ng` / `espeak` -> WAV
    espeak_bin = shutil.which("espeak-ng") or shutil.which("espeak")
    if espeak_bin:
        wav_fd, wav_path = tempfile.mkstemp(suffix=".wav", prefix="sandwich_tts_")
        os.close(wav_fd)
        try:
            wpm = max(110, min(260, int(round(170 * speed))))
            proc = await asyncio.create_subprocess_exec(
                espeak_bin, "-s", str(wpm), "-w", wav_path, spoken_text
            )
            await asyncio.wait_for(proc.communicate(), timeout=20.0)
            if proc.returncode == 0 and Path(wav_path).stat().st_size > 44:
                return Path(wav_path).read_bytes(), "audio/wav", f"local:{Path(espeak_bin).name}"
        except Exception as exc:
            logger.warning("Linux espeak TTS failed: %s", exc)
        finally:
            try:
                os.unlink(wav_path)
            except OSError:
                pass

    raise VoiceEngineUnavailableError(
        "No local TTS engine found. Configure TTS_URL (e.g. Kokoro), install piper, "
        "or install espeak-ng on Linux."
    )
