"""Async local inference client: Gemma 4B, Gemma Embeddings, and optional llm.asm hook."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import re
from pathlib import Path
from typing import Any, AsyncIterator, Literal

import httpx
import numpy as np

from config import settings

logger = logging.getLogger(__name__)

_FALLBACK_EMBED_DIM = 512

SCRUB_SYSTEM_PROMPT = """You are the Top-Bread Air-Gap Rewriter for a local privacy gateway.
Rewrite the user's request into a clean, anonymized, neutral technical prompt for an untrusted cloud model.

STRICT RULES:
1. DO NOT copy conversational filler, greetings, or personal urgency ("hey so the thing is", "I'm swamped").
2. REMOVE ALL PII, personal names, emails, phones, IBANs, secrets, and company/project names (keep generic placeholders like [PROJECT_1] only if structurally needed).
3. PRESERVE ALL TECHNICAL SPECIFICATIONS: keep every library/crate/framework name, API endpoint path, OS API name, hardware constraint, protocol comparison, metric, and EVERY numbered sub-question (1., 2., 3.). Never delete technical details.
4. Output ONLY the rewritten query text. No preamble, no quotes, no markdown fences."""

SCRUB_HEAVY_SYSTEM_PROMPT = """You are the Top-Bread Air-Gap Rewriter for a CLOUD_HEAVY technical reasoning request.
Your job is to strip conversational filler and any remaining PII while STRICTLY PRESERVING 100% of the technical depth.

MANDATORY PRESERVATION RULES:
1. KEEP every library, crate, framework, and runtime name (e.g. axum, tokio, Tauri v2, MLX, PyTorch, PostgreSQL).
2. KEEP every OS API, entitlement, and endpoint path verbatim (e.g. AXUIElement, App Sandbox, /v1/messages, Unix domain sockets vs. HTTP/2).
3. KEEP every hardware & performance spec (e.g. 8 GB M1, RPO, RTO, cosine similarity, latency budgets).
4. KEEP every numbered sub-question (1., 2., 3., ...) intact so the cloud model answers all parts completely.
5. REMOVE only conversational fluff, personal stories, and any unredacted personal/company names or secrets.
6. Output ONLY the clean technical prompt. No preamble or markdown fences."""

REHYDRATE_SYSTEM_PROMPT = """You are the Bottom-Bread Local Re-Hydration engine running strictly on-device.
You are given:
1. The user's original private request.
2. Relevant private local document excerpts (which NEVER left this device).
3. A generic, anonymized reasoning answer produced by an untrusted cloud model.

Your job is to merge the cloud's reasoning with the real private entities, numbers, dates, and details from the local context to produce a clear, accurate, tailored final answer for the user.
Never mention placeholders like [Party A] if the real entity is present in the local context. Respond directly and helpfully."""

LOCAL_ANSWER_SYSTEM_PROMPT = """You are a private, on-device AI assistant running inside the VPN of Intelligence gateway.
Answer the user's request concisely, accurately, and cleanly using the provided local document context (when relevant).
Do NOT repeat sections, conclusions, or bullet points. Stop as soon as the answer is complete.
All data remains 100% on-device."""


def parse_llm_json(raw_text: str) -> dict[str, Any] | None:
    """Defensively parse JSON from local LLM output.

    Strips markdown code fences, falls back to regex brace extraction,
    and cleans common trailing commas. Never raises on malformed JSON.
    """
    if not raw_text or not raw_text.strip():
        return None

    cleaned = raw_text.strip()

    # Strip ```json ... ``` or ``` ... ``` fences
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    candidates = [cleaned]

    # Also try extracting the outermost {...} object
    brace_match = re.search(r"\{[\s\S]*\}", cleaned)
    if brace_match:
        candidates.append(brace_match.group(0))

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            # Remove trailing commas before } or ] and retry once
            repaired = re.sub(r",\s*([}\]])", r"\1", candidate)
            try:
                parsed = json.loads(repaired)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue

    return None


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize rows of a 2D float32 numpy array safely."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (matrix / norms).astype(np.float32)


def _deterministic_tfidf_hash_embed(texts: list[str], dim: int = _FALLBACK_EMBED_DIM) -> np.ndarray:
    """Deterministic TF-IDF-weighted feature-hashing fallback using pure numpy.

    Produces L2-normalized float32 embeddings with zero external dependencies so
    semantic/lexical document search still works if EMBED_URL is offline.
    """
    if not texts:
        return np.zeros((0, dim), dtype=np.float32)

    tokenized_docs: list[list[str]] = []
    doc_freq: dict[str, int] = {}

    for text in texts:
        words = re.findall(r"[a-z0-9]{2,}", text.lower())
        # Add word tokens + bigrams for better phrase matching
        bigrams = [f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1)]
        features = words + bigrams
        tokenized_docs.append(features)
        for feat in set(features):
            doc_freq[feat] = doc_freq.get(feat, 0) + 1

    n_docs = len(texts)
    matrix = np.zeros((n_docs, dim), dtype=np.float32)

    for row_idx, features in enumerate(tokenized_docs):
        if not features:
            continue
        tf: dict[str, int] = {}
        for feat in features:
            tf[feat] = tf.get(feat, 0) + 1

        for feat, count in tf.items():
            # Smooth IDF weight; when n_docs == 1 (query), idf == 1.0
            idf = 1.0 + math.log((1.0 + n_docs) / (1.0 + doc_freq.get(feat, 1)))
            weight = (1.0 + math.log(count)) * idf
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            matrix[row_idx, bucket] += sign * weight

    return _l2_normalize(matrix)


def _regex_fallback_scrub(raw_prompt: str, local_context: str) -> str:
    """Deterministic PII scrubber fallback when local LLM endpoints are unreachable."""
    text = raw_prompt.strip()
    replacements = [
        (r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", "[EMAIL]"),
        (r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b", "[IBAN]"),
        (r"\b\d{3}-\d{2}-\d{4}\b", "[SSN]"),
        (r"\b(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?)?\d{3,4}[\s.-]?\d{3,4}\b", "[PHONE]"),
        (r"[$€£]\s?\d[\d,]*(?:\.\d+)?", "[AMOUNT]"),
        (r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b", "[DATE]"),
    ]
    for pattern, token in replacements:
        text = re.sub(pattern, token, text)

    if local_context:
        return (
            f"Analyze the following anonymized request in the context of a redacted private document: "
            f"{text}"
        )
    return text


class LocalInferenceClient:
    """Async client for local Gemma 4B, Gemma Embeddings, and optional llm.asm."""

    def __init__(self) -> None:
        self._llm_client: httpx.AsyncClient | None = None
        self._reason_client: httpx.AsyncClient | None = None
        self._embed_client: httpx.AsyncClient | None = None

    def _get_llm_client(self) -> httpx.AsyncClient:
        if self._llm_client is None or self._llm_client.is_closed:
            self._llm_client = httpx.AsyncClient(
                base_url=settings.LOCAL_LLM_URL.rstrip("/"),
                timeout=settings.LOCAL_TIMEOUT_SECONDS,
                headers={"Authorization": f"Bearer {settings.LOCAL_LLM_API_KEY}"},
            )
        return self._llm_client

    def _get_reason_client(self) -> httpx.AsyncClient:
        reason_url = (settings.LOCAL_REASON_URL or "").strip()
        if not reason_url or reason_url.rstrip("/") == settings.LOCAL_LLM_URL.rstrip("/"):
            return self._get_llm_client()
        if self._reason_client is None or self._reason_client.is_closed:
            self._reason_client = httpx.AsyncClient(
                base_url=reason_url.rstrip("/"),
                timeout=settings.LOCAL_TIMEOUT_SECONDS,
                headers={"Authorization": f"Bearer {settings.LOCAL_LLM_API_KEY}"},
            )
        return self._reason_client

    def resolve_local_model(self, local_tier: Literal["fast", "reason"] = "fast") -> tuple[httpx.AsyncClient, str, str]:
        """Resolve `(http_client, model_name, tier_tag)` for Design B dual-model MLX hybrid.

        - `fast`: always-hot lightweight model (e.g. `mlx-community/Qwen3-1.7B-4bit`).
        - `reason`: heavier local reasoning model woken on demand by Kev
          (e.g. `mlx-community/Qwen3-4B-4bit`). Falls back cleanly to `fast` if unset.
        """
        fast_model = (settings.LOCAL_FAST_MODEL or settings.LOCAL_LLM_MODEL).strip()
        reason_model = (settings.LOCAL_REASON_MODEL or "").strip()
        if local_tier == "reason" and reason_model:
            return self._get_reason_client(), reason_model, "local-reason"
        return self._get_llm_client(), fast_model, "local-fast"

    def _get_embed_client(self) -> httpx.AsyncClient:
        if self._embed_client is None or self._embed_client.is_closed:
            self._embed_client = httpx.AsyncClient(
                base_url=settings.EMBED_URL.rstrip("/"),
                timeout=settings.EMBED_TIMEOUT_SECONDS,
                headers={"Authorization": f"Bearer {settings.EMBED_API_KEY}"},
            )
        return self._embed_client

    async def close(self) -> None:
        """Close underlying async HTTP connection pools cleanly."""
        if self._llm_client and not self._llm_client.is_closed:
            await self._llm_client.aclose()
        if self._reason_client and not self._reason_client.is_closed:
            await self._reason_client.aclose()
        if self._embed_client and not self._embed_client.is_closed:
            await self._embed_client.aclose()

    # ------------------------------------------------------------------
    # Embeddings (Gemma Embeddings with deterministic numpy fallback)
    # ------------------------------------------------------------------

    def embed_texts_fallback(self, texts: list[str]) -> np.ndarray:
        """Deterministic pure-numpy embedding fallback."""
        return _deterministic_tfidf_hash_embed(texts)

    async def embed_texts(self, texts: list[str]) -> tuple[np.ndarray, bool]:
        """Embed texts via local EMBED_URL, falling back to numpy TF-IDF hashing."""
        if not texts:
            return np.zeros((0, _FALLBACK_EMBED_DIM), dtype=np.float32), False

        try:
            client = self._get_embed_client()
            resp = await client.post(
                "/embeddings",
                json={"model": settings.EMBED_MODEL, "input": texts},
            )
            resp.raise_for_status()
            payload = resp.json()
            data = payload.get("data", [])
            if len(data) == len(texts):
                ordered = sorted(data, key=lambda item: item.get("index", 0))
                matrix = np.array([item["embedding"] for item in ordered], dtype=np.float32)
                return _l2_normalize(matrix), True
        except Exception as exc:
            logger.warning(
                "Local EMBED_URL (%s) unavailable (%s); using deterministic numpy fallback.",
                settings.EMBED_URL,
                exc,
            )

        return _deterministic_tfidf_hash_embed(texts), False

    # ------------------------------------------------------------------
    # Optional alesha-pro/llm.asm subprocess hook (pure x86-64 NASM ELF)
    # ------------------------------------------------------------------

    async def run_llm_asm(self, prompt: str, max_tokens: int = 256) -> str | None:
        """Invoke `alesha-pro/llm.asm` (`build/asm-llm`) when USE_LLM_ASM=true.

        CLI: ./build/asm-llm -m <model.asmbin> -p <prompt> -n <max_tokens> -t <threads> --temp 0.0
        Returns generated text on success, or None to seamlessly fall back to LOCAL_LLM_URL.
        """
        if not settings.USE_LLM_ASM:
            return None

        backend_dir = Path(__file__).resolve().parent.parent
        bin_path = Path(settings.LLM_ASM_BIN)
        if not bin_path.is_absolute():
            bin_path = (backend_dir / bin_path).resolve()

        if not bin_path.exists() or not os.access(bin_path, os.X_OK):
            logger.warning(
                "USE_LLM_ASM=true but binary not found or not executable at %s; falling back to LOCAL_LLM_URL.",
                bin_path,
            )
            return None

        model_path = Path(settings.LLM_ASM_MODEL_PATH) if settings.LLM_ASM_MODEL_PATH else None
        if model_path and not model_path.is_absolute():
            model_path = (backend_dir / model_path).resolve()
        if not model_path or not model_path.exists():
            logger.warning(
                "USE_LLM_ASM=true but .asmbin weights not found at %s; falling back to LOCAL_LLM_URL.",
                model_path,
            )
            return None

        cmd = [
            str(bin_path),
            "-m",
            str(model_path),
            "-p",
            prompt,
            "-n",
            str(max_tokens),
            "-t",
            str(settings.LLM_ASM_THREADS),
            "--temp",
            "0.0",
        ]

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(),
                timeout=settings.LLM_ASM_TIMEOUT_SECONDS,
            )
            if proc.returncode != 0:
                logger.warning(
                    "llm.asm exited with code %d: %s",
                    proc.returncode,
                    stderr.decode("utf-8", errors="replace").strip(),
                )
                return None

            output = stdout.decode("utf-8", errors="replace").strip()
            # Strip Qwen3 <think>...</think> blocks if present
            output = re.sub(r"<think>[\s\S]*?</think>", "", output, flags=re.IGNORECASE).strip()
            return output or None
        except asyncio.TimeoutError:
            logger.warning(
                "llm.asm timed out after %.1fs; falling back to LOCAL_LLM_URL.",
                settings.LLM_ASM_TIMEOUT_SECONDS,
            )
            try:
                proc.kill()
            except Exception:
                pass
            return None
        except Exception as exc:
            logger.warning("llm.asm execution failed (%s); falling back to LOCAL_LLM_URL.", exc)
            return None

    # ------------------------------------------------------------------
    # Local OpenAI-Compatible Chat Completions (Gemma 4B)
    # ------------------------------------------------------------------

    async def chat_completion(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 1024,
        json_mode: bool = False,
        local_tier: Literal["fast", "reason"] = "fast",
    ) -> str:
        """Send an async chat completion request to the fast or reason local MLX model."""
        client, model_name, _ = self.resolve_local_model(local_tier)
        body: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "frequency_penalty": 0.35,
            "presence_penalty": 0.2,
            "stream": False,
        }
        # Thinking models can spend all of max_tokens reasoning on fast/JSON tasks.
        if local_tier == "fast" and settings.LOCAL_REASONING_EFFORT:
            body["reasoning_effort"] = settings.LOCAL_REASONING_EFFORT
        if json_mode:
            body["response_format"] = {"type": "json_object"}

        resp = await client.post("/chat/completions", json=body)
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices", [])
        if not choices:
            raise RuntimeError("Local LLM returned empty choices list.")
        content = choices[0].get("message", {}).get("content", "")
        # Strip <think>...</think> blocks if a reasoning model emits them inline
        cleaned = re.sub(r"<think>[\s\S]*?</think>", "", str(content), flags=re.IGNORECASE).strip()
        return cleaned or str(content).strip()

    async def stream_generate(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 1024,
        local_tier: Literal["fast", "reason"] = "fast",
    ) -> AsyncIterator[str]:
        """Stream incremental token deltas from LOCAL_LLM_URL (`stream: true`).

        Handles OpenAI/mlx_lm.server/llama.cpp/Ollama SSE framing (including `: ` keepalive
        comment lines and `data: [DONE]`). Immediately closes the upstream HTTP stream on cancel.
        """
        client, model_name, _ = self.resolve_local_model(local_tier)
        body: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "frequency_penalty": 0.35,
            "presence_penalty": 0.2,
            "stream": True,
        }
        if local_tier == "fast" and getattr(settings, "LOCAL_LLM_DISABLE_THINKING", True):
            body["think"] = False

        async with client.stream("POST", "/chat/completions", json=body) as resp:
            resp.raise_for_status()
            async for raw_line in resp.aiter_lines():
                line = raw_line.strip()
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta", {}).get("content")
                if delta:
                    yield str(delta)

    # ------------------------------------------------------------------
    # Step 3: Top Bread — Local Scrub & Compress
    # ------------------------------------------------------------------

    async def scrub_and_compress(
        self,
        raw_prompt: str,
        local_context: str = "",
        lane: str = "CLOUD_FAST",
    ) -> tuple[str, str]:
        """Strip PII + stylometry while preserving technical specs for cloud reasoning.

        Returns:
            (sanitized_payload, scrub_engine_label)
        """
        is_heavy = lane == "CLOUD_HEAVY"
        system_prompt = SCRUB_HEAVY_SYSTEM_PROMPT if is_heavy else SCRUB_SYSTEM_PROMPT
        token_cap = 280 if is_heavy else 160

        user_blob = f"USER REQUEST:\n{raw_prompt}"
        if local_context:
            user_blob += f"\n\nPRIVATE LOCAL CONTEXT:\n{local_context}"

        # 1. Try optional zero-bloat llm.asm binary if enabled
        if settings.USE_LLM_ASM:
            asm_prompt = f"{system_prompt}\n\n{user_blob}\n\nSANITIZED QUERY:\n"
            asm_result = await self.run_llm_asm(asm_prompt, max_tokens=token_cap)
            if asm_result:
                return asm_result, "llm.asm/asm-llm"

        # 2. Default: local LLM via LOCAL_LLM_URL
        try:
            sanitized = await self.chat_completion(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_blob},
                ],
                temperature=0.0,
                max_tokens=token_cap,
            )
            if sanitized:
                return sanitized, f"local:{settings.LOCAL_LLM_MODEL}"
        except Exception as exc:
            logger.warning(
                "Local scrubber via LOCAL_LLM_URL failed (%s); applying deterministic regex scrubber.",
                exc,
            )

        # 3. Last-resort deterministic PII scrub so the pipeline never crashes or leaks raw PII
        return _regex_fallback_scrub(raw_prompt, local_context), "local:regex-scrubber-fallback"

    # ------------------------------------------------------------------
    # Step 4 (LOCAL_ONLY / Fallback): Direct On-Device Generation
    # ------------------------------------------------------------------

    async def answer_locally(
        self,
        conversation_messages: list[dict[str, str]],
        local_context: str = "",
        temperature: float = 0.2,
        max_tokens: int = 1024,
        local_tier: Literal["fast", "reason"] = "fast",
    ) -> str:
        """Answer directly on LOCAL_LLM_URL (fast or woken reason model) using local MCP context."""
        system_content = LOCAL_ANSWER_SYSTEM_PROMPT
        if local_context:
            system_content += f"\n\nPRIVATE LOCAL CONTEXT (ON-DEVICE ONLY):\n{local_context}"

        messages = [{"role": "system", "content": system_content}]
        for msg in conversation_messages:
            if msg.get("role") != "system":
                messages.append(msg)

        try:
            return await self.chat_completion(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                local_tier=local_tier,
            )
        except Exception as exc:
            logger.error("LOCAL_LLM_URL (%s) unreachable during local answer: %s", settings.LOCAL_LLM_URL, exc)
            return (
                "[Local Gateway Offline Fallback] Your request was kept 100% on-device and never "
                "sent to the cloud, but LOCAL_LLM_URL is currently unreachable. "
                f"Start your local MLX server (`./start_mlx.sh`) at {settings.LOCAL_LLM_URL} and retry."
            )

    # ------------------------------------------------------------------
    # Step 5: Bottom Bread — Local Re-Hydration
    # ------------------------------------------------------------------

    async def rehydrate_response(
        self,
        generic_cloud_answer: str,
        raw_prompt: str,
        local_context: str = "",
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> str:
        """Merge the blind cloud's generic answer back with real private local context."""
        user_blob = (
            f"ORIGINAL USER REQUEST:\n{raw_prompt}\n\n"
            f"PRIVATE LOCAL CONTEXT:\n{local_context or '(none)'}\n\n"
            f"GENERIC CLOUD REASONING:\n{generic_cloud_answer}\n\n"
            "Produce the final tailored response for the user:"
        )
        try:
            return await self.chat_completion(
                messages=[
                    {"role": "system", "content": REHYDRATE_SYSTEM_PROMPT},
                    {"role": "user", "content": user_blob},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except Exception as exc:
            logger.warning(
                "Local re-hydration via LOCAL_LLM_URL failed (%s); returning generic cloud answer.",
                exc,
            )
            return generic_cloud_answer


local_client = LocalInferenceClient()
