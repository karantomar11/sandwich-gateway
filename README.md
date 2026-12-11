# Sandwich Gateway — VPN of Intelligence

A local-first AI privacy gateway built for AMD x86-64 Linux laptops. Exposes a drop-in OpenAI-compatible proxy (`http://localhost:8000/v1/chat/completions`) backed by a **5-Step Local-First Sandwich Air-Gap**.

## Architecture: 5-Step Local-First Sandwich Air-Gap

1. **Local MCP & Tool Layer (`backend/mcp/`)** — Extracts `.pdf`/`.txt`/`.md` via PyMuPDF (`fitz`), chunks into ~400-token windows, and searches in-memory using `numpy` cosine similarity + local Gemma Embeddings (with deterministic TF-IDF hashing fallback).
2. **Instant Routing (`backend/router/kev_router.py`)** — Calls local `kev` (falling back automatically to `LOCAL_LLM_URL` JSON mode) to detect PII and route to `LOCAL_ONLY`, `CLOUD_FAST`, or `CLOUD_HEAVY`.
3. **Top Bread — Local Scrub & Compress (`backend/engines/local_client.py`)** — Strips PII and personal stylometry, compressing local context into a minimal generic reasoning query via `llm.asm/qwen3-inference` (optional, `USE_LLM_ASM=true`) or local Gemma 4B (`LOCAL_LLM_URL`).
4. **Blind Cloud Reasoning (`backend/engines/cloud_client.py`)** — Sends **only** the scrubbed query to `CLOUD_FAST` or `CLOUD_HEAVY` under a strict 15-second `httpx` timeout watchdog, falling back cleanly to local generation if the cloud times out.
5. **Bottom Bread — Local Re-Hydration (`backend/router/sandwich.py`)** — Merges the cloud's generic reasoning with private local MCP context on-device and attaches a full `privacy_inspector` audit trace.

## Quick Start

### 1. Backend (`:8000`)
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn main:app --host 0.0.0.0 --port 8000
```

### 2. Standalone Frontend (`:5173`)
```bash
cd frontend
npm install
npm run dev
```

## API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/upload` | Index `.pdf`, `.txt`, or `.md` strictly in local RAM |
| `POST` | `/v1/chat/completions` | OpenAI-compatible chat proxy + `privacy_inspector` metadata |
| `GET` | `/bridge/next` | Poll next scrubbed job for Zero-API Chrome Extension worker |
| `POST` | `/bridge/result` | Submit cloud tab response back to awaiting request |
| `GET` | `/telemetry` | Per-core CPU, RAM, and process stats via `psutil` |
| `GET` | `/health` | Service liveness, index counts, and active cloud transport |
