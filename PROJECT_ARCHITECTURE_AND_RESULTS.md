# Sandwich Gateway — End-to-End Architecture, Live Results & Roadmap

> **Repository:** https://github.com/karantomar11/sandwich-gateway  
> **Tagline:** *Easy tasks stay on your laptop. The cloud only gets what matters.*  
> **Drop-in Interface:** OpenAI-compatible local privacy proxy (`http://localhost:8000/v1/chat/completions`)

---

## 1. Executive Summary — Where We Started vs. Where We Are Now

We started from a blank directory with one core problem: **using cloud AI directly leaks private documents, PII, and personal stylometry while burning massive token budgets on routine tasks.**

In one sprint, our team built and validated a **complete, zero-database, local-first AI privacy gateway** spanning **4 tightly integrated layers**:
1. **FastAPI Local Privacy Proxy (`/backend`)** — 5-Step Local-First Sandwich Air-Gap, Selective MCP Tool Routing, Kev single-pass decision routing, `<1ms` PII + RTK context compression + reversible vault, resource guard, local voice (Whisper + Kokoro-82M), and parallel multi-provider sharding.
2. **Standalone Dark/Light Split-Screen Web App (`/frontend`)** — Chat workspace, drag-and-drop RAM-only PDF vault, live Privacy Inspector diff, live **Usage · Tokens & GPU** tracker, instant live dictation, and chunked local audio playback.
3. **Zero-API Manifest V3 Chrome Bridge (`/extension`)** — Turns already-logged-in **Gemini, ChatGPT, Claude, and DeepSeek** browser tabs into a **\$0 API-cost** blind cloud reasoning engine (including parallel multi-tab fan-out).
4. **Reproducible Router Evaluation Harness (`/router_eval`)** — 59 labelled tasks benchmarking routing accuracy and local-to-cloud leakage.

---

## 2. Live Measured Numbers (Real Production Runs — Demo Mode OFF)

> *Note on storage:* By design, Sandwich Gateway has **no server-side database** — uploaded PDFs live strictly in volatile RAM and session usage analytics are persisted locally in the browser (`localStorage`), ensuring zero sensitive server logs.

### A. 51-Request Live Session Telemetry (Measured in `Usage · tokens & GPU`)

| Metric | Without Sandwich Gateway (Cloud-Only) | With Sandwich Gateway | Impact |
| --- | ---: | ---: | --- |
| **Total Cloud Tokens (51 requests)** | **27,900** (`27.9K`) | **6,410** | **77% fewer cloud tokens (`21.5K` saved)** |
| **Sent to Cloud (prompts + docs)** | **11,300** (`11.3K`) | **1,194** | **89.4% input token reduction** |
| **Written by Cloud (answers)** | **16,600** (`16.6K`) | **5,216** | **68.6% output token reduction** |
| **Local-Only Turn Latency** | — | **12.34 s** *(down from 38.62 s)* | **~3.1× faster** after fixing 4B repetition loops |
| **Sub-ms PII Pre-Scrubber** | ~300–2,000 ms (LLM) | **0.53 ms (536 µs)** | **9 entity classes + stylometry** in `<1 ms` |
| **RTK Context Compression** | 1,951 tokens | **169 tokens** | **91.3% reduction in 5.72 ms** |

### B. Decision Router Benchmark (`router_eval/` — 59 Labelled Tasks on `Kev-0.8B` CPU)

| Routing Strategy | Correct Lane Accuracy | Cloud Tasks Kept Local | Local Tasks Leaked to Cloud |
| --- | ---: | ---: | ---: |
| Keyword Heuristic Rules | 44% | 27 / 38 | 4 / 21 |
| Single Choice Question (`/v1/systemone`) | 49% | 3 / 38 | 14 / 21 |
| **6-Question Rubric (`Kev-0.8B`, live on `main`)** | **66%** | **15 / 38** | **1 / 21 (95.2% local containment)** |

---

## 3. End-to-End Architecture (The 5-Step Local-First Sandwich Air-Gap)

```mermaid
flowchart TD
    U["User (Web App / Voice / Any OpenAI-SDK App)"] --> S1["Step 1: Selective Local MCP\n(PyMuPDF + Local Embeddings + numpy)\nLoads only 1-2 of 4 tools in RAM"]
    S1 --> S2["Step 2: Instant Local Router (Kev /v1/systemone)\n6-Question Complexity Rubric + PII Check\nSingle forward pass (0 output tokens)"]
    S2 -->|LOCAL_ONLY| L["Local LLM (Gemma 4B / Qwen)\n0 cloud tokens • 100% on-device"]
    S2 -->|CLOUD_FAST / CLOUD_HEAVY| S3["Step 3: Top Bread (Local Scrub & Compress)\n1. <1ms PII Vault + RTK Context Compressor\n2. Local LLM Neutral Query Rewriter (120 tok cap)"]
    S3 --> S4["Step 4: Blind Cloud Reasoning\nAPI (Gemini/OpenAI/DeepSeek) OR\nZero-API Chrome Bridge (Single or Parallel Fan-Out)"]
    S4 --> S5["Step 5: Bottom Bread (Local Re-Hydration)\n1. <1ms Reversible Vault Restoration\n2. Local LLM Merge (for PDFs / Multi-Provider Fan-Out)"]
    L --> OUT["Response + Live Privacy Inspector + Local Voice TTS"]
    S5 --> OUT
```

### What Each Layer Does in Code

| Layer | Key Files | What It Actually Does |
| --- | --- | --- |
| **Selective Local MCP** | `backend/mcp/doc_store.py`, `backend/mcp/tools.py` | Extracts `.pdf`/`.txt`/`.md` via PyMuPDF (`fitz`) into ~400-token overlapping chunks in RAM; embeds via local `EMBED_URL` (with pure-`numpy` TF-IDF hashing fallback); scores 4 local tools (`search_local_docs`, `list_local_vault`, `get_laptop_hardware`, `local_notes_lookup`) and loads only the 1–2 relevant ones. |
| **Kev Decision Router** | `backend/router/kev_router.py`, `backend/router/systemone.py`, `backend/router/questions.json` | Calls local `jaredpalmer/kev` (`POST /v1/systemone`) with 6 complexity `noul` questions (`hard`, `supplied_text`, `easy`, `needs_knowledge`, `moderate_work`, `costly_if_wrong`) + `has_pii` in a single forward pass (`output_tokens = 0`), with heavy multi-domain escalation guardrail and automatic fallback to `LOCAL_LLM_URL` → heuristic. |
| **Top Bread (Scrub & Compress)** | `backend/engines/fast_scrubber.py`, `backend/engines/local_client.py` | 1) Sub-millisecond regex + stylometry scrubber builds an exact per-request reversible vault (`[EMAIL_1]`, `[IBAN_1]`, `[CIDR_1]`, `[PERSON_1]`, `[ORG_1]`, `[AMOUNT_1]`, `[DATE_1]`) + RTK-style extractive context compressor (60–91% reduction). 2) Local LLM rewrites into a 2–4 sentence neutral technical query (`max_tokens=120`). Optional Linux x86-64 `alesha-pro/llm.asm` hook (`USE_LLM_ASM=true`). |
| **Blind Cloud & Sharded Fan-Out** | `backend/engines/cloud_client.py`, `backend/engines/chrome_bridge.py`, `extension/` | Supports standard OpenAI/Gemini/DeepSeek APIs (`45s` watchdog) OR Zero-API Chrome Extension Bridge (`90s` timeout, 500ms periodic polling, MV3 keep-alive, `gemini`/`chatgpt`/`claude`/`deepseek`). Optional `MULTI_PROVIDER_FANOUT=true` splits multi-part prompts across multiple providers in parallel so **no single cloud sees the full problem**. |
| **Bottom Bread (Re-Hydration)** | `backend/router/sandwich.py` | Restores vaulted secrets in `<1ms`; runs local LLM merge only when private local PDF context or multi-provider fan-out synthesis is required. |
| **Resource Guard & Telemetry** | `backend/engines/resource_guard.py`, `backend/telemetry.py`, `backend/gpu_telemetry.py` | Serializes heavy local inference (`asyncio.Semaphore(1)`) to eliminate race conditions and RAM thrashing; caps `OMP`/`OPENBLAS`/`ORT`/Whisper threads (`MAX_CPU_THREADS`); runs non-blocking CPU/RAM/GPU telemetry (`amdgpu`, `nvidia-smi`, Apple `ioreg`) via `asyncio.to_thread`. |
| **Local Voice (STT + TTS)** | `backend/engines/voice_client.py`, `frontend/src/components/ChatPane.tsx` | Instant live streaming dictation (`Live Mic`, zero duplication) + local Whisper endpoint (`/v1/audio/transcriptions` supporting `mlx-whisper` Metal GPU, `faster-whisper` greedy INT8, `openai-whisper`) + sentence-chunked local TTS (`/v1/audio/speech` supporting Kokoro-82M CoreML/CPU, Piper, macOS `say`, `espeak-ng`, with natural browser voice fallback). |

---

## 4. Real Prompt vs. What Left the Laptop (Observed Proof)

**Raw Casual Human Prompt (with heavy PII + stylometry):**
> *"hey so the thing is I'm completely swamped before our board review on **2026-06-30** — me (**Karan Tomar**, **karan.tomar@helvetia-quant.ch**, **+41 44 580 2910**, staff ID **HQ-4419**) and **Dr. Hannah Lindner** (**h.lindner@helvetia-quant.ch**) at **Helvetia Quant AG** have to sign a **€6.4M** contract with **Meridian Cloud GmbH** (IBAN **DE89370400440532013000**, FINMA ref **FIN-2026-8821**). Our cluster spans Zurich (**VPC 10.64.0.0/16**) and Frankfurt (**VPC 10.92.0.0/16**) with a **€75,000/hr** SLA penalty..."*

**What Actually Crossed the Wire (after `<1ms` Pre-Scrub + Local Rewrite):**
- **14+ private entities stripped & vaulted locally:** `[DATE_1]`, `[PERSON_1]`, `[PERSON_2]`, `[EMAIL_1]`, `[EMAIL_2]`, `[PHONE_1]`, `[REF_ID_1]`, `[REF_ID_2]`, `[ORG_1]`, `[ORG_2]`, `[AMOUNT_1]`, `[AMOUNT_2]`, `[IBAN_1]`, `[CIDR_1]`, `[CIDR_2]`.
- **Conversational stylometry flattened:** `"hey so the thing is..."` removed; local rewriter distills only the abstract Kubernetes + PostgreSQL 16 + Redis Streams failover & contractual liability cap questions.
- **Result:** Even when given messy, informal spoken/typed input, the cloud delivered deep architectural reasoning at **88% fewer cloud tokens**, and the local gateway returned a clean, tailored response on-device.

---

## 5. Honest Assessment — Current Bugs, Quirks & Limitations

1. **In-memory PDF vault resets on backend restart:** Uploaded PDFs live purely in RAM (by design for privacy), so restarting `uvicorn` clears indexed chunks while an already-open browser tab still displays old file chips until refreshed/re-uploaded.
2. **8 GB unified memory pressure (Apple M1):** Running a 4B local LLM + Whisper + Kokoro-82M simultaneously on an 8 GB laptop triggers macOS swap unless kept strictly serialized (`MAX_CONCURRENT_LOCAL_INFERENCE=1`, `MAX_CPU_THREADS=2`, `WHISPER_MODEL=tiny`).
3. **Chrome Bridge DOM fragility:** `gemini.google.com`, `chatgpt.com`, `claude.ai`, and `chat.deepseek.com` periodically change CSS classes and sometimes concatenate headings/punctuation when scraped (`patterns.1.`). Selectors are isolated in `extension/content.js` for 5-second hot-patching, with a **Force Grab Latest Reply** fallback button.
4. **No SSE token streaming yet:** Chat replies wait until the full answer completes before rendering in the UI (so a 12s local reply or 40s cloud-bridge reply feels slower than it is).
5. **Kev-0.8B knowledge-recency gap:** As measured in `router_eval`, some queries requiring very recent world facts still occasionally route `LOCAL_ONLY` (15/38 cloud tasks kept local).

---

## 6. How to Make It Smarter, Better & Faster Next (Prioritized Roadmap)

### Phase 1 — Perceived Speed (Biggest UX Win, 1–2 Hours)
1. **Server-Sent Events (SSE) Token Streaming:** Stream `LOCAL_ONLY` and Bottom-Bread tokens directly into the UI (`stream: true`) so first tokens appear in **< 500 ms** instead of waiting 12s.
2. **Sync Vault State on Page Load (`GET /vault`):** Have the frontend fetch currently indexed RAM documents from `/vault` on mount so browser chips never go stale after a backend restart.
3. **Local Semantic Response Cache:** Cache frequent/similar local queries (cosine similarity > `0.94`) for instant `< 50 ms` repeat answers.

### Phase 2 — Intelligence & Privacy Accuracy (Half Day)
4. **Upgrade Local NER for Top Bread:** Pair `fast_scrubber.py` with a tiny local ONNX NER model (e.g. `GLiNER-small` or `Piiranha` quantized to INT8, ~100 MB) to catch arbitrary untitled person names, street addresses, and domain codenames with >95% recall in `< 20 ms`.
5. **Tune Kev Rubric for Recency + Multi-Turn Context:** Add a 7th `needs_realtime_info` `noul` question to `questions.json` and pass the last 2 conversation turns into Kev's `state` so follow-up questions route accurately.
6. **Smart Consensus Voting in Multi-Provider Fan-Out:** When `MULTI_PROVIDER_FANOUT=true` runs on atomic hard queries, have Bottom Bread explicitly cross-check disagreements across Gemini, ChatGPT, and DeepSeek before producing the final answer.

### Phase 3 — Production Packaging & Hardware Acceleration
7. **Dedicated Metal / ROCm / CUDA Local Engine Profiles:** Auto-detect host hardware at startup (Apple MLX on macOS, `llama.cpp` ROCm/CUDA or `llm.asm` `01-qwen3-inference` on Linux x86-64) and auto-select optimal thread/memory caps.
8. **Encrypted Ephemeral Local Vault:** Optional AES-256-GCM encrypted SQLite/disk persistence (keyed per session) for teams who want local documents to survive restarts without losing zero-trust guarantees.
9. **Universal Client Drop-In Presets:** One-line setup guides for Cursor, Claude Code, OpenCode, and n8n pointing `OPENAI_BASE_URL=http://localhost:8000/v1` straight through Sandwich Gateway.
