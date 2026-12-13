"""FastAPI entrypoint for the VPN of Intelligence local-first AI privacy gateway."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse

from config import settings
from engines.chrome_bridge import chrome_bridge
from engines.fast_scrubber import get_custom_redact_terms, set_runtime_custom_terms
from engines.local_client import local_client
from engines.resource_guard import apply_thread_and_memory_caps
from engines.voice_client import (
    VoiceEngineUnavailableError,
    synthesize_speech_locally,
    transcribe_audio_locally,
)
from mcp.doc_store import SUPPORTED_EXTENSIONS, doc_store
from router.sandwich import execute_sandwich_pipeline, stream_sandwich_pipeline
from schemas import (
    BridgeChunkRequest,
    BridgeJobPayload,
    BridgeResultRequest,
    BridgeResultResponse,
    ChatCompletionRequest,
    ChatCompletionResponse,
    HealthResponse,
    SpeechRequest,
    TelemetryResponse,
    TranscriptionResponse,
    UploadResponse,
)
from telemetry import get_telemetry_snapshot, prime_telemetry

logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("vpn_of_intelligence")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Apply resource caps, prime telemetry on startup, and close HTTP pools on shutdown."""
    apply_thread_and_memory_caps()
    prime_telemetry()
    logger.info(
        "VPN of Intelligence gateway started (LOCAL_LLM=%s, EMBED=%s, KEV=%s, TRANSPORT=%s)",
        settings.LOCAL_LLM_URL,
        settings.EMBED_URL,
        settings.KEV_URL,
        settings.CLOUD_TRANSPORT,
    )
    try:
        yield
    finally:
        await local_client.close()
        logger.info("VPN of Intelligence gateway shut down cleanly.")


app = FastAPI(
    title="VPN of Intelligence — Local-First AI Privacy Gateway",
    version="0.2.0",
    description=(
        "OpenAI-compatible local privacy proxy implementing Selective MCP Tool Routing, "
        "the 5-Step Local-First Sandwich Air-Gap, and optional Zero-API Chrome Bridge transport."
    ),
    lifespan=lifespan,
)

# Permissive CORS so the Vite frontend and Chrome Extension connect immediately
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health() -> HealthResponse:
    """Service liveness, local index counts, and active cloud transport."""
    return HealthResponse(
        status="ok",
        service="vpn-of-intelligence",
        indexed_documents=doc_store.document_count,
        indexed_chunks=doc_store.chunk_count,
        cloud_transport=settings.CLOUD_TRANSPORT,
        bridge_target=settings.BRIDGE_TARGET,
        bridge_pending_jobs=chrome_bridge.pending_count,
    )


@app.get("/telemetry", response_model=TelemetryResponse, tags=["system"])
async def telemetry() -> TelemetryResponse:
    """Return live per-core CPU, RAM, GPU, and process telemetry without blocking the event loop."""
    return await asyncio.to_thread(get_telemetry_snapshot)


@app.get("/redact-terms", tags=["privacy"])
async def list_redact_terms() -> dict[str, dict[str, str]]:
    """Return active custom project/client codename redaction terms."""
    return {"terms": get_custom_redact_terms()}


@app.post("/redact-terms", tags=["privacy"])
async def update_redact_terms(payload: dict[str, str] | list[str]) -> dict[str, dict[str, str]]:
    """Update runtime custom codename redaction blocklist (e.g. {'VaultMesh-Core': 'PROJECT'})."""
    set_runtime_custom_terms(payload)
    return {"terms": get_custom_redact_terms()}


@app.post("/upload", response_model=UploadResponse, tags=["mcp"])
async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
    """Ingest a .pdf, .txt, or .md document strictly into local RAM."""
    filename = file.filename or "untitled.txt"
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file type '{ext}'. "
                f"Supported extensions: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            ),
        )

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        chunks_indexed, total_local_tokens = await doc_store.index_document(
            filename=filename,
            data=data,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed to index uploaded document '%s'", filename)
        raise HTTPException(status_code=500, detail=f"Failed to process document: {exc}") from exc

    return UploadResponse(
        filename=filename,
        chunks_indexed=chunks_indexed,
        total_local_tokens=total_local_tokens,
        status="indexed_locally",
    )


@app.post(
    "/v1/chat/completions",
    response_model=ChatCompletionResponse,
    tags=["openai-proxy"],
)
async def chat_completions(request: ChatCompletionRequest) -> ChatCompletionResponse:
    """OpenAI-compatible chat completion endpoint backed by the 5-Step Sandwich Air-Gap."""
    return await execute_sandwich_pipeline(request)


@app.post("/chat", response_model=ChatCompletionResponse, tags=["openai-proxy"])
async def chat_alias(request: ChatCompletionRequest) -> ChatCompletionResponse:
    """Non-streaming chat endpoint alias."""
    return await execute_sandwich_pipeline(request)


@app.post("/chat/stream", tags=["openai-proxy"])
async def chat_stream(payload: ChatCompletionRequest, request: Request) -> StreamingResponse:
    """Token-by-token SSE streaming endpoint (`event: stage | token | error | done`)."""
    return StreamingResponse(
        stream_sandwich_pipeline(payload, is_disconnected=request.is_disconnected),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


# ---------------------------------------------------------------------------
# Zero-API Chrome Extension Bridge Queue Endpoints
# ---------------------------------------------------------------------------


@app.get("/bridge/next", response_model=BridgeJobPayload, tags=["chrome-bridge"])
async def bridge_next_job() -> BridgeJobPayload:
    """Called by the Chrome Extension background worker to fetch the next scrubbed prompt."""
    job = await chrome_bridge.pop_next()
    if job is None:
        return BridgeJobPayload(status="idle")
    return BridgeJobPayload(
        job_id=job.job_id,
        target=job.target,
        lane=job.lane,
        sanitized_payload=job.sanitized_payload,
        status="job_available",
    )


@app.post("/bridge/chunk", response_model=BridgeResultResponse, tags=["chrome-bridge"])
async def bridge_submit_chunk(payload: BridgeChunkRequest) -> BridgeResultResponse:
    """Called by the Chrome Extension worker to stream incremental text deltas live."""
    accepted = chrome_bridge.push_chunk(
        job_id=payload.job_id,
        delta=payload.delta,
        provider=payload.provider,
    )
    if not accepted:
        return BridgeResultResponse(status="ignored", job_id=payload.job_id)
    return BridgeResultResponse(status="accepted", job_id=payload.job_id)


@app.post("/bridge/result", response_model=BridgeResultResponse, tags=["chrome-bridge"])
async def bridge_submit_result(payload: BridgeResultRequest) -> BridgeResultResponse:
    """Called by the Chrome Extension worker to return the cloud tab's reply."""
    resolved = chrome_bridge.complete_job(
        job_id=payload.job_id,
        content=payload.content,
        error=payload.error,
        provider=payload.provider,
    )
    if not resolved:
        raise HTTPException(
            status_code=404,
            detail=f"Bridge job '{payload.job_id}' not found or already completed/expired.",
        )
    return BridgeResultResponse(status="accepted", job_id=payload.job_id)


# ---------------------------------------------------------------------------
# 100% Local Voice Endpoints (OpenAI-Compatible Whisper STT + Local TTS)
# ---------------------------------------------------------------------------


@app.post(
    "/v1/audio/transcriptions",
    response_model=TranscriptionResponse,
    tags=["local-voice"],
)
async def audio_transcriptions(file: UploadFile = File(...)) -> TranscriptionResponse:
    """Transcribe recorded audio strictly on-device via local OpenAI Whisper."""
    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    try:
        text, engine, latency_ms = await transcribe_audio_locally(
            audio_bytes=audio_bytes,
            filename=file.filename or "recording.webm",
            content_type=file.content_type or "audio/webm",
        )
    except VoiceEngineUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Local Whisper transcription failed")
        raise HTTPException(status_code=500, detail=f"Transcription failed: {exc}") from exc

    return TranscriptionResponse(
        text=text,
        engine=engine,
        latency_ms=latency_ms,
    )


@app.post("/v1/audio/speech", tags=["local-voice"])
async def audio_speech(payload: SpeechRequest) -> Response:
    """Synthesize spoken audio strictly on-device (Kokoro / Piper / macOS say / espeak-ng)."""
    try:
        audio_bytes, media_type, engine = await synthesize_speech_locally(
            text=payload.input,
            voice=payload.voice,
            speed=payload.speed,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except VoiceEngineUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Local TTS synthesis failed")
        raise HTTPException(status_code=500, detail=f"TTS failed: {exc}") from exc

    return Response(
        content=audio_bytes,
        media_type=media_type,
        headers={"X-Voice-Engine": engine},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=False,
    )
