# Sandwich Gateway — VPN of Intelligence

A local-first AI privacy gateway built for AMD x86-64 Linux laptops. Exposes a drop-in OpenAI-compatible proxy (`http://localhost:8000/v1/chat/completions`) backed by a **5-Step Local-First Sandwich Air-Gap**.

## Architecture: 5-Step Local-First Sandwich Air-Gap

1. **Local MCP & Tool Layer (`backend/mcp/`)** — Extracts `.pdf`/`.txt`/`.md` via PyMuPDF (`fitz`), chunks into ~400-token windows, and searches in-memory using `numpy` cosine similarity + local Gemma Embeddings (with deterministic TF-IDF hashing fallback).
2. **Instant Routing (`backend/router/kev_router.py`)** — Asks a local [Kev](https://github.com/jaredpalmer/kev) server (falling back to `LOCAL_LLM_URL` JSON mode, then keyword rules) to route to `LOCAL_ONLY`, `CLOUD_FAST`, or `CLOUD_HEAVY`.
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

### Decision model (`:8009`)
Run [Kev-0.8B](https://github.com/jaredpalmer/kev) outside this repo. Needs [uv](https://docs.astral.sh/uv/) and downloads about 2 GB. These steps install CPU-only PyTorch (Linux); on a GPU or Mac, follow Kev's README instead.
```bash
git clone --depth 1 https://github.com/jaredpalmer/kev.git
cd kev
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python "torch>=2.6,<2.9" --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -e ".[serve]"
.venv/bin/python -m kev.serve --run jaredpalmer/kev-0.8b --port 8009
```
If you already have a `backend/.env`, update its `KEV_*` lines from `.env.example`.

Measured on 59 labelled tasks (`router_eval/`), 16-core CPU, no GPU:

| Router | Right lane | Cloud task kept local | Median latency |
| --- | --- | --- | --- |
| Keyword rules | 44% | 27 of 38 | instant |
| Kev-0.8B, `choice` | 46% | 7 of 38 | 0.9 s |
| Kev-0.8B, `rubric` (default) | 66% | 15 of 38 | 2.5 s |

## API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/upload` | Index `.pdf`, `.txt`, or `.md` strictly in local RAM |
| `POST` | `/v1/chat/completions` | OpenAI-compatible chat proxy + `privacy_inspector` metadata |
| `GET` | `/bridge/next` | Poll next scrubbed job for Zero-API Chrome Extension worker |
| `POST` | `/bridge/result` | Submit cloud tab response back to awaiting request |
| `GET` | `/telemetry` | Per-core CPU, RAM, and process stats via `psutil` |
| `GET` | `/health` | Service liveness, index counts, and active cloud transport |
