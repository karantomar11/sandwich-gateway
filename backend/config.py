"""Configuration management for VPN of Intelligence gateway."""

from functools import lru_cache
from typing import Literal
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Server
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    LOG_LEVEL: str = "INFO"

    # Local LLM (Apple MLX `mlx_lm.server`, llama.cpp, or Ollama OpenAI-compatible server)
    LOCAL_LLM_URL: str = "http://127.0.0.1:8080/v1"
    LOCAL_LLM_MODEL: str = "mlx-community/Qwen3-1.7B-4bit"
    LOCAL_LLM_API_KEY: str = "local"
    LOCAL_TIMEOUT_SECONDS: float = 60.0
    LOCAL_REASONING_EFFORT: str = "none"  # empty = do not send the field
    LOCAL_LLM_DISABLE_THINKING: bool = True

    # Dual-Model Local Hybrid (Design B: fast model always hot + heavy reasoner woken by Kev)
    # Leave LOCAL_REASON_URL empty to let a single `mlx_lm.server` dynamically swap models on Metal.
    LOCAL_FAST_MODEL: str = ""
    LOCAL_REASON_MODEL: str = ""
    LOCAL_REASON_URL: str = ""

    # Optional zero-bloat alesha-pro/llm.asm binary hook (~14KB pure x86-64 NASM ELF, Linux only)
    USE_LLM_ASM: bool = False
    LLM_ASM_BIN: str = "../engines/llm.asm/build/asm-llm"
    LLM_ASM_MODEL_PATH: str = "../engines/llm.asm/models/qwen3-0.6b-q8_0.asmbin"
    LLM_ASM_THREADS: int = 4
    LLM_ASM_TIMEOUT_SECONDS: float = 30.0

    # Resource Guard (prevents CPU spikes, race conditions & RAM bandwidth thrashing)
    MAX_CPU_THREADS: int = 4
    MAX_CONCURRENT_LOCAL_INFERENCE: int = 1
    CPU_PRESSURE_THRESHOLD_PCT: float = 75.0
    # Scrubbing mode: "hybrid" (sub-ms fast scrub + LLM compress/rewrite),
    # "fast" (pure <1ms deterministic scrub + vault re-hydration, zero GPU/CPU spike), or "llm"
    SCRUB_MODE: Literal["hybrid", "fast", "llm"] = "hybrid"
    # Custom project/client codename blocklist (comma-separated, e.g. "VaultMesh-Core:PROJECT,Acme:CLIENT")
    CUSTOM_REDACT_TERMS: str = ""
    REDACT_TERMS_FILE: str = "./redact_terms.json"
    # Depth-1 JSON Subtask Decomposer + Semaphore(1) DAG runner for CLOUD_HEAVY context isolation
    USE_SUBTASK_DECOMPOSER: bool = False

    # Local Embeddings (Gemma Embeddings OpenAI-compatible endpoint)
    EMBED_URL: str = "http://127.0.0.1:8081/v1"
    EMBED_MODEL: str = "embedding-gemma"
    EMBED_API_KEY: str = "local"
    EMBED_TIMEOUT_SECONDS: float = 10.0

    # Local Instant Decision Router (jaredpalmer/kev via /v1/systemone)
    KEV_URL: str = "http://127.0.0.1:8009/v1/systemone"
    KEV_MODEL: str = "kev-latest"  # a label; the server's --run flag picks the weights
    KEV_STRATEGY: Literal["choice", "rubric"] = "rubric"
    KEV_TIMEOUT_SECONDS: float = 5.0

    # Cloud Transport: "api" (OpenAI/Gemini/DeepSeek API) or "bridge" (Zero-API Chrome Extension queue)
    CLOUD_TRANSPORT: Literal["api", "bridge"] = "api"
    BRIDGE_TARGET: Literal["gemini", "chatgpt", "claude", "deepseek"] = "gemini"
    BRIDGE_TIMEOUT_SECONDS: float = 90.0

    # Multi-Provider Privacy Sharding & Parallel Fan-Out
    # Splits complex scrubbed prompts across multiple providers in parallel so NO single
    # provider sees the full picture, then merges/synthesizes locally on-device.
    MULTI_PROVIDER_FANOUT: bool = False
    BRIDGE_TARGETS: str = "gemini,chatgpt,deepseek"

    # Optional secondary cloud API endpoint for API-mode parallel fan-out (e.g. DeepSeek / OpenAI)
    CLOUD_SECONDARY_URL: str = ""
    CLOUD_SECONDARY_MODEL: str = ""
    CLOUD_SECONDARY_API_KEY: str = ""

    # Cloud Reasoning Lanes (OpenAI / Gemini OpenAI-compatible endpoints)
    CLOUD_FAST_URL: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    CLOUD_FAST_MODEL: str = "gemini-2.5-flash"
    CLOUD_FAST_API_KEY: str = ""

    CLOUD_HEAVY_URL: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    CLOUD_HEAVY_MODEL: str = "gemini-2.5-pro"
    CLOUD_HEAVY_API_KEY: str = ""

    # Watchdog timeout for any cloud API request
    CLOUD_TIMEOUT_SECONDS: float = 45.0

    # Local Document Chunking, Retrieval & Selective MCP
    CHUNK_TARGET_TOKENS: int = 400
    CHUNK_OVERLAP_TOKENS: int = 60
    TOP_K_CHUNKS: int = 3
    LOCAL_VAULT_DIR: str = "./local_vault"
    MCP_MAX_TOOLS: int = 2
    MCP_SIMILARITY_THRESHOLD: float = 0.08

    # Local Voice: Whisper STT + Local TTS (100% on-device)
    WHISPER_URL: str = ""  # Optional OpenAI-compatible local Whisper server (e.g. http://127.0.0.1:8083/v1)
    WHISPER_MODEL: str = "base"  # faster-whisper / openai-whisper model size (tiny, base, small)
    WHISPER_DEVICE: str = "auto"  # auto, cpu, cuda
    WHISPER_COMPUTE_TYPE: str = "int8"
    TTS_URL: str = ""  # Optional local OpenAI-compatible TTS server (e.g. Kokoro-FastAPI)
    TTS_MODEL: str = "kokoro"
    TTS_VOICE: str = "af_heart"
    PIPER_BIN: str = "piper"
    PIPER_MODEL_PATH: str = ""

    # Telemetry
    ISOLATION_MODE: str = "cgroups_v2_pinned"


def estimate_tokens(text: str) -> int:
    """Lightweight token estimator (~1.3 tokens per whitespace word)."""
    if not text or not text.strip():
        return 0
    return int(round(len(text.split()) * 1.3))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    return Settings()


settings = get_settings()
