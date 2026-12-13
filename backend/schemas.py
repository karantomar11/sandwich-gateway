"""Pydantic schemas for OpenAI-compatible API, Selective MCP, Chrome Bridge, and Privacy Inspector."""

from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# OpenAI-Compatible Chat Completion Request
# ---------------------------------------------------------------------------


class ChatMessage(BaseModel):
    """Single message in an OpenAI chat conversation."""

    model_config = ConfigDict(extra="allow")

    role: str
    content: str | list[dict[str, Any]] = ""

    def text_content(self) -> str:
        """Extract plain text whether content is a string or multimodal list."""
        if isinstance(self.content, str):
            return self.content
        parts: list[str] = []
        for item in self.content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(parts)


class ChatCompletionRequest(BaseModel):
    """Standard OpenAI ChatCompletion payload with optional local MCP toggle."""

    model_config = ConfigDict(extra="allow")

    model: str = "vpn-of-intelligence"
    messages: list[ChatMessage] = Field(..., min_length=1)
    temperature: float | None = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=1024, ge=1)
    stream: bool = False
    use_local_docs: bool = True
    force_local_fallback: bool = False


# ---------------------------------------------------------------------------
# Privacy Inspector Metadata
# ---------------------------------------------------------------------------

RouteLane = Literal["LOCAL_ONLY", "CLOUD_FAST", "CLOUD_HEAVY"]


class KevDecision(BaseModel):
    """Routing and PII detection decision from `kev`."""

    route: RouteLane = "LOCAL_ONLY"
    has_pii: bool = False
    pii_entities: list[str] = Field(default_factory=list)
    reason: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class LatencyBreakdownMs(BaseModel):
    """Per-stage wall-clock latency in milliseconds."""

    mcp: int = 0
    kev_route: int = 0
    scrub: int = 0
    cloud: int = 0
    rehydrate: int = 0
    total: int = 0


class PrivacyInspectorMetadata(BaseModel):
    """Full audit trace attached to every /v1/chat/completions response."""

    mcp_tools_used: list[str] = Field(default_factory=list)
    available_mcp_tools_count: int = 4
    selected_mcp_tools: list[str] = Field(default_factory=list)
    skipped_mcp_tools: list[str] = Field(default_factory=list)
    mcp_context_tokens_saved: int = 0
    local_context_chunks_count: int = 0
    local_context_preview: str = ""
    kev_decision: KevDecision
    raw_user_prompt: str
    sanitized_payload: str
    local_tokens_processed: int = 0
    cloud_tokens_sent: int = 0
    token_reduction_pct: float = 0.0
    engine_used: str = ""
    cloud_transport_used: str = "local_only"
    fallback_triggered: bool = False
    cloud_timeout_error: str | None = None
    bridge_diagnostic: str | None = None
    peak_rss_mb: float | None = None
    memory_pressure: int | None = None
    subtask_split: str | None = None
    latency_breakdown_ms: LatencyBreakdownMs


# ---------------------------------------------------------------------------
# OpenAI-Compatible Chat Completion Response
# ---------------------------------------------------------------------------


class ChatResponseMessage(BaseModel):
    role: str = "assistant"
    content: str


class ChatCompletionChoice(BaseModel):
    index: int = 0
    message: ChatResponseMessage
    finish_reason: str = "stop"


class UsageInfo(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatCompletionResponse(BaseModel):
    """OpenAI ChatCompletion response extended with `privacy_inspector`."""

    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: UsageInfo
    privacy_inspector: PrivacyInspectorMetadata


# ---------------------------------------------------------------------------
# Document Upload, Telemetry, Health & Zero-API Chrome Bridge Schemas
# ---------------------------------------------------------------------------


class UploadResponse(BaseModel):
    filename: str
    chunks_indexed: int
    total_local_tokens: int
    status: str = "indexed_locally"


class ActiveEndpoints(BaseModel):
    local_llm: str
    embed: str
    kev: str


class GpuSnapshot(BaseModel):
    name: str
    vendor: Literal["amd", "nvidia", "apple", "other"] = "other"
    util_pct: float | None = None
    mem_used_gb: float | None = None
    mem_total_gb: float | None = None
    source: str = ""


class TelemetryResponse(BaseModel):
    cpu_per_core_pct: list[float]
    cpu_total_pct: float
    ram_used_gb: float
    ram_total_gb: float
    ram_pct: float
    isolation_mode: str
    active_endpoints: ActiveEndpoints
    process_rss_mb: float | None = None
    process_cpu_pct: float | None = None
    gpu: GpuSnapshot | None = None


class HealthResponse(BaseModel):
    status: str = "ok"
    service: str = "vpn-of-intelligence"
    indexed_documents: int = 0
    indexed_chunks: int = 0
    cloud_transport: str = "api"
    bridge_target: str = "gemini"
    bridge_pending_jobs: int = 0


class BridgeJobPayload(BaseModel):
    """Job leased by the Chrome Extension background worker via GET /bridge/next."""

    job_id: str | None = None
    target: str | None = None
    lane: str | None = None
    sanitized_payload: str | None = None
    status: Literal["job_available", "idle"] = "idle"


class BridgeChunkRequest(BaseModel):
    """Incremental streaming text delta posted via POST /bridge/chunk."""

    job_id: str
    delta: str
    provider: str | None = None


class BridgeResultRequest(BaseModel):
    """Result posted back by the Chrome Extension worker via POST /bridge/result."""

    job_id: str
    content: str | None = None
    error: str | None = None
    provider: str | None = None


class BridgeResultResponse(BaseModel):
    status: str
    job_id: str


class TranscriptionResponse(BaseModel):
    text: str
    engine: str
    latency_ms: int = 0


class SpeechRequest(BaseModel):
    input: str = Field(..., min_length=1)
    voice: str | None = None
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
