"""100% local Voice engine: OpenAI Whisper STT + Local Audio TTS."""

from __future__ import annotations

import asyncio
import gc
import logging
import os
import platform
import re
import shutil
import tempfile
import threading
import time
from pathlib import Path

import httpx

from config import settings
from engines.resource_guard import local_inference_slot

logger = logging.getLogger(__name__)

_FASTER_WHISPER_MODEL = None
_OPENAI_WHISPER_MODEL = None
_KOKORO_INSTANCE = None
_MODEL_LOAD_LOCK = threading.Lock()

_KOKORO_MODEL_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"
)
_KOKORO_VOICES_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"
)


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


def _transcribe_with_mlx_whisper(audio_path: str) -> str:
    """Run OpenAI Whisper natively on Apple Silicon Metal GPU via mlx-whisper."""
    import mlx_whisper  # type: ignore[import-not-found]

    model_map = {
        "tiny": "mlx-community/whisper-tiny-mlx",
        "base": "mlx-community/whisper-base-mlx",
        "small": "mlx-community/whisper-small-mlx",
    }
    repo = model_map.get(settings.WHISPER_MODEL, settings.WHISPER_MODEL)
    result = mlx_whisper.transcribe(audio_path, path_or_hf_repo=repo)
    text = str(result.get("text", "")).strip()
    # Immediately release Metal GPU buffer cache so LLM / TTS get clean unified RAM
    try:
        import mlx.core as mx  # type: ignore[import-not-found]

        mx.metal.clear_cache()
    except Exception:
        pass
    gc.collect()
    return text


def _transcribe_with_faster_whisper(audio_path: str) -> str:
    global _FASTER_WHISPER_MODEL
    from faster_whisper import WhisperModel  # type: ignore[import-not-found]

    with _MODEL_LOAD_LOCK:
        if _FASTER_WHISPER_MODEL is None:
            device = settings.WHISPER_DEVICE
            compute_type = settings.WHISPER_COMPUTE_TYPE
            if device == "auto":
                device = "cpu"
            threads = max(1, settings.MAX_CPU_THREADS)
            logger.info(
                "Loading local faster-whisper model '%s' (device=%s, compute=%s, threads=%d)...",
                settings.WHISPER_MODEL,
                device,
                compute_type,
                threads,
            )
            _FASTER_WHISPER_MODEL = WhisperModel(
                settings.WHISPER_MODEL,
                device=device,
                compute_type=compute_type,
                cpu_threads=threads,
            )

    segments, _info = _FASTER_WHISPER_MODEL.transcribe(
        audio_path,
        language="en",
        vad_filter=True,
        beam_size=1,
        best_of=1,
        condition_on_previous_text=False,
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

        # 2. Apple Silicon Metal GPU via mlx-whisper (zero CPU spike, frees Metal cache after turn)
        if platform.system() == "Darwin" and platform.machine() == "arm64":
            try:
                async with local_inference_slot("mlx_whisper_gpu_stt"):
                    text = await asyncio.to_thread(_transcribe_with_mlx_whisper, tmp_path)
                ms = int(round((time.perf_counter() - t0) * 1000))
                return text, f"mlx-whisper-gpu:{settings.WHISPER_MODEL}", ms
            except ImportError:
                pass
            except Exception as exc:
                logger.warning("mlx-whisper GPU failed (%s); falling back to CPU Whisper.", exc)

        # 3. faster-whisper (best Linux/Windows CPU/CUDA speed + accuracy, serialized by resource guard)
        try:
            async with local_inference_slot("whisper_stt"):
                text = await asyncio.to_thread(_transcribe_with_faster_whisper, tmp_path)
            ms = int(round((time.perf_counter() - t0) * 1000))
            return text, f"faster-whisper:{settings.WHISPER_MODEL}", ms
        except ImportError:
            pass
        except Exception as exc:
            logger.warning("faster-whisper failed (%s); trying openai-whisper.", exc)

        # 3. openai-whisper
        try:
            async with local_inference_slot("openai_whisper_stt"):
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


def _synthesize_with_kokoro_onnx(spoken_text: str, voice: str, speed: float) -> bytes:
    """In-process neural TTS via Kokoro-82M (kokoro-onnx) — human-like, 100% local on CPU."""
    global _KOKORO_INSTANCE
    import io
    import wave
    import numpy as np
    from kokoro_onnx import Kokoro  # type: ignore[import-not-found]

    cache_dir = Path.home() / ".cache" / "sandwich-gateway" / "kokoro"
    model_path = cache_dir / "kokoro-v1.0.onnx"
    voices_path = cache_dir / "voices-v1.0.bin"

    if not model_path.exists() or not voices_path.exists():
        import urllib.request

        cache_dir.mkdir(parents=True, exist_ok=True)
        if not model_path.exists():
            logger.info("Downloading Kokoro-82M ONNX model (one-time local cache)...")
            urllib.request.urlretrieve(_KOKORO_MODEL_URL, model_path)
        if not voices_path.exists():
            logger.info("Downloading Kokoro-82M voice pack (one-time local cache)...")
            urllib.request.urlretrieve(_KOKORO_VOICES_URL, voices_path)

    with _MODEL_LOAD_LOCK:
        if _KOKORO_INSTANCE is None:
            # On Apple Silicon (M1/M2/M3/M4), prefer CoreML (Metal GPU + Neural Engine)
            # with tight CPU fallback thread caps so 8GB unified memory stays snappy.
            if platform.system() == "Darwin" and platform.machine() == "arm64":
                os.environ.setdefault("ONNX_PROVIDER", "CoreMLExecutionProvider")
            logger.info(
                "Loading local Kokoro-82M neural TTS engine (provider=%s)...",
                os.environ.get("ONNX_PROVIDER", "CPUExecutionProvider"),
            )
            try:
                _KOKORO_INSTANCE = Kokoro(str(model_path), str(voices_path))
            except Exception as exc:
                if os.environ.get("ONNX_PROVIDER") == "CoreMLExecutionProvider":
                    logger.warning(
                        "CoreMLExecutionProvider failed (%s); falling back to CPUExecutionProvider.",
                        exc,
                    )
                    os.environ["ONNX_PROVIDER"] = "CPUExecutionProvider"
                    _KOKORO_INSTANCE = Kokoro(str(model_path), str(voices_path))
                else:
                    raise

    samples, sample_rate = _KOKORO_INSTANCE.create(
        spoken_text,
        voice=voice or settings.TTS_VOICE or "af_heart",
        speed=speed,
        lang="en-us",
    )
    pcm16 = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


async def synthesize_speech_locally(
    text: str,
    voice: str | None = None,
    speed: float = 1.0,
) -> tuple[bytes, str, str]:
    """Generate human-like spoken audio strictly on-device.

    Priority:
      1. Local TTS_URL (OpenAI-compatible Kokoro-FastAPI / Piper / OpenedAI-Speech)
      2. In-process Kokoro-82M neural TTS (`kokoro-onnx` — natural human voice on CPU)
      3. Local `piper` neural TTS CLI (if PIPER_MODEL_PATH configured)
      4. Native offline OS TTS (`say -v Samantha` on macOS, `espeak-ng`/`espeak` on Linux)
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
            logger.warning("Local TTS_URL (%s) failed (%s); trying in-process Kokoro-82M.", base, exc)

    # 2. In-process Kokoro-82M neural TTS (human-like, fast on CPU, serialized by resource guard)
    try:
        async with local_inference_slot("kokoro_tts"):
            wav_bytes = await asyncio.wait_for(
                asyncio.to_thread(
                    _synthesize_with_kokoro_onnx,
                    spoken_text,
                    voice or settings.TTS_VOICE,
                    speed,
                ),
                timeout=25.0,
            )
        if len(wav_bytes) > 100:
            return wav_bytes, "audio/wav", f"local:kokoro-82m ({voice or settings.TTS_VOICE})"
    except ImportError:
        pass
    except Exception as exc:
        logger.warning("In-process Kokoro-82M TTS failed (%s); falling back to CLI/OS TTS.", exc)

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
            say_cmd = ["say", "-v", "Samantha", "-r", str(rate), "-o", aiff_path, spoken_text]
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
