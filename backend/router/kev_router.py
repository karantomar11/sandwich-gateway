"""Instant complexity & privacy routing (`kev`) with automatic fallback to LOCAL_LLM_URL."""

from __future__ import annotations

import logging
import re
from typing import Any

import httpx

from config import settings
from engines.local_client import local_client, parse_llm_json
from router.systemone import build_request, load_questions, read_answers
from schemas import KevDecision, RouteLane

logger = logging.getLogger(__name__)

VALID_ROUTES: set[str] = {"LOCAL_ONLY", "CLOUD_FAST", "CLOUD_HEAVY"}

KEV_FALLBACK_SYSTEM_PROMPT = """You are `kev`, an ultra-fast task complexity and privacy router for a local-first AI gateway running on an AMD Linux laptop.
Inspect the user's prompt and any retrieved local MCP context.
Detect PII AND classify task complexity into one of 3 lanes:
- "LOCAL_ONLY": Routine tasks that local Gemma 4B handles with $0 cost and zero network egress — e.g., drafting emails, summarizing uploaded local docs/PDFs, rewriting/formatting text, listing local files, checking laptop hardware, or simple factual lookups.
- "CLOUD_FAST": Moderate general Q&A, comparative explanations, or structured synthesis that benefits from a fast cloud model after local PII scrubbing.
- "CLOUD_HEAVY": Complex coding, PyTorch/ML/system architecture design, deep debugging, algorithmic reasoning, or multi-step legal/financial risk analysis requiring a frontier reasoning model after local PII scrubbing.

Respond ONLY with a valid JSON object matching this exact schema:
{
  "has_pii": true or false,
  "pii_entities": ["EMAIL", "PERSON_NAME", "IBAN", "MONETARY_AMOUNT", "DATE"],
  "route": "LOCAL_ONLY" | "CLOUD_FAST" | "CLOUD_HEAVY",
  "reason": "crisp human-readable 1-sentence reason (e.g. 'Routine email drafting — routed 100% locally' or 'Heavy ML/coding reasoning — scrubbed and routed to Cloud Heavy')",
  "confidence": 0.0 to 1.0
}"""


def _normalize_decision(data: dict[str, Any]) -> KevDecision:
    """Coerce loosely formatted JSON into a strict KevDecision."""
    raw_route = str(data.get("route", "LOCAL_ONLY")).strip().upper()
    route: RouteLane = raw_route if raw_route in VALID_ROUTES else "LOCAL_ONLY"  # type: ignore[assignment]

    has_pii = bool(data.get("has_pii", False))

    raw_entities = data.get("pii_entities", [])
    if isinstance(raw_entities, list):
        pii_entities = [str(item).strip() for item in raw_entities if str(item).strip()]
    elif isinstance(raw_entities, str) and raw_entities.strip():
        pii_entities = [raw_entities.strip()]
    else:
        pii_entities = []

    if pii_entities and not has_pii:
        has_pii = True

    reason = str(data.get("reason", "Routed by kev classifier.")).strip() or "Routed by kev classifier."

    try:
        confidence = float(data.get("confidence", 0.78))
    except (TypeError, ValueError):
        confidence = 0.78
    confidence = max(0.0, min(1.0, round(confidence, 3)))

    return KevDecision(
        route=route,
        has_pii=has_pii,
        pii_entities=pii_entities,
        reason=reason,
        confidence=confidence,
    )


def _heuristic_route(raw_prompt: str, local_context: str) -> KevDecision:
    """Deterministic complexity + PII router fallback if kev and LOCAL_LLM_URL are offline."""
    combined = f"{raw_prompt}\n{local_context}"
    entities: list[str] = []

    patterns = [
        ("EMAIL", r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        ("IBAN", r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b"),
        ("SSN", r"\b\d{3}-\d{2}-\d{4}\b"),
        ("PHONE", r"\b(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?)?\d{3,4}[\s.-]?\d{3,4}\b"),
        ("MONETARY_AMOUNT", r"[$€£]\s?\d[\d,]*(?:\.\d+)?"),
        ("DATE", r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b"),
    ]
    for label, pattern in patterns:
        if re.search(pattern, combined):
            entities.append(label)

    lower_prompt = raw_prompt.lower()

    # 1. Heavy ML / Coding / System Architecture / Deep Legal-Financial Reasoning -> CLOUD_HEAVY
    heavy_keywords = (
        "pytorch", "distributed training", "architecture", "design a", "pipeline",
        "kubernetes", "algorithm", "refactor", "debug", "optimize", "liability",
        "clause", "legal", "financial", "audit", "proof", "multi-step", "system design",
        "implement", "benchmark", "cuda", "rocm", "neural", "transformer",
    )
    if any(kw in lower_prompt for kw in heavy_keywords) or len(raw_prompt.split()) > 65:
        return KevDecision(
            route="CLOUD_HEAVY",
            has_pii=bool(entities),
            pii_entities=entities,
            reason="Heavy ML/coding or multi-step reasoning — scrubbed and routed to Cloud Heavy.",
            confidence=0.84,
        )

    # 2. Routine Local Tasks (emails, doc summaries, rewriting, local lookups) -> LOCAL_ONLY
    routine_email_keywords = ("email", "follow-up", "follow up", "reply", "message", "memo")
    routine_summary_keywords = ("summarize", "summary", "key risks", "tldr", "bullet points", "rewrite", "rephrase", "format")
    routine_local_keywords = ("list files", "what files", "hardware", "cpu", "ram", "telemetry", "notes")

    if any(kw in lower_prompt for kw in routine_email_keywords):
        return KevDecision(
            route="LOCAL_ONLY",
            has_pii=bool(entities),
            pii_entities=entities,
            reason="Routine email drafting — routed 100% locally on AMD silicon ($0, zero egress).",
            confidence=0.88,
        )
    if any(kw in lower_prompt for kw in routine_summary_keywords):
        return KevDecision(
            route="LOCAL_ONLY",
            has_pii=bool(entities),
            pii_entities=entities,
            reason="Local document summarization/rewriting — handled 100% on-device with zero egress.",
            confidence=0.86,
        )
    if any(kw in lower_prompt for kw in routine_local_keywords):
        return KevDecision(
            route="LOCAL_ONLY",
            has_pii=bool(entities),
            pii_entities=entities,
            reason="Local system/vault lookup — processed 100% on-device.",
            confidence=0.9,
        )

    # 3. Moderate Q&A / synthesis -> CLOUD_FAST
    fast_keywords = ("explain", "compare", "plan", "outline", "strategy", "analyze", "pros and cons")
    if any(kw in lower_prompt for kw in fast_keywords):
        return KevDecision(
            route="CLOUD_FAST",
            has_pii=bool(entities),
            pii_entities=entities,
            reason="Moderate synthesis/Q&A — scrubbed locally and routed to Cloud Fast.",
            confidence=0.76,
        )

    return KevDecision(
        route="LOCAL_ONLY",
        has_pii=bool(entities),
        pii_entities=entities,
        reason="Simple routine request — routed 100% locally with zero cloud egress.",
        confidence=0.75,
    )


def _detect_pii_labels(text: str) -> list[str]:
    """Fast regex PII entity tagger used to enrich kev's binary noul decision."""
    entities: list[str] = []
    patterns = [
        ("EMAIL", r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        ("IBAN", r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b"),
        ("SSN", r"\b\d{3}-\d{2}-\d{4}\b"),
        ("PHONE", r"\b(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?)?\d{3,4}[\s.-]?\d{3,4}\b"),
        ("MONETARY_AMOUNT", r"[$€£]\s?\d[\d,]*(?:\.\d+)?"),
        ("DATE", r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b"),
    ]
    for label, pattern in patterns:
        if re.search(pattern, text):
            entities.append(label)
    return entities


async def _ask_kev(raw_prompt: str, local_context: str) -> KevDecision:
    """Ask a Kev server which lane to use. Raises on any request or reply problem."""
    strategy = settings.KEV_STRATEGY
    body = build_request(raw_prompt, local_context, load_questions(strategy), settings.KEV_MODEL)
    async with httpx.AsyncClient(timeout=settings.KEV_TIMEOUT_SECONDS) as client:
        resp = await client.post(settings.KEV_URL, json=body)
        resp.raise_for_status()
        answer = read_answers(resp.json(), strategy)

    # PII: Kev's yes/no answer, with entity labels from the regexes.
    entities = _detect_pii_labels(f"{raw_prompt}\n{local_context[:2000]}")
    has_pii = answer.pop("pii_probability") >= 0.5 or bool(entities)
    return KevDecision(
        has_pii=has_pii,
        pii_entities=entities or (["SENSITIVE_PII"] if has_pii else []),
        **answer,
    )


_HEAVY_ESCALATION_SIGNALS = (
    "kubernetes", "failover", "split-brain", "raft", "quorum", "wal",
    "synchronous_commit", "active-active", "distributed training", "pytorch",
    "fsdp", "indemnity", "gdpr", "liability", "msa", "architect",
    "architecture", "tail-latency", "fencing", "zero-downtime", "redis streams",
    "tokio", "axum", "tauri", "notarytool", "entitlements", "axuielement",
    "arcswap", "ahocorasick", "mlx", "finma", "fadp", "systemd",
    "codesign", "hardened runtime", "lock-free", "ebpf", "app sandbox",
)


def _apply_heavy_guardrail(decision: KevDecision, raw_prompt: str) -> KevDecision:
    """Prevent tiny local routers from misrouting structured/technical prompts to LOCAL_ONLY."""
    if decision.route != "LOCAL_ONLY":
        return decision
    lower = raw_prompt.lower()
    hits = [sig for sig in _HEAVY_ESCALATION_SIGNALS if sig in lower]
    inline_code_spans = re.findall(r"`[^`\n]+`", raw_prompt)
    has_numbered = bool(re.search(r"(?:^|\s)1\.\s+", raw_prompt) and re.search(r"(?:^|\s)2\.\s+", raw_prompt))
    has_code_tokens = "```" in raw_prompt or "::" in raw_prompt or "/v1/" in raw_prompt

    should_escalate = (
        (len(hits) >= 2 and len(raw_prompt.split()) >= 30)
        or (has_numbered and (len(hits) >= 1 or len(inline_code_spans) >= 2 or has_code_tokens))
        or (len(inline_code_spans) >= 2 and len(hits) >= 1)
    )
    if should_escalate:
        tag_list = ", ".join(hits[:3]) if hits else f"{len(inline_code_spans)} code spans"
        return KevDecision(
            route="CLOUD_HEAVY",
            has_pii=decision.has_pii,
            pii_entities=decision.pii_entities,
            reason=f"{decision.reason} [Escalated to CLOUD_HEAVY: structured technical prompt ({tag_list})]",
            confidence=max(decision.confidence, 0.88),
        )
    return decision


async def evaluate_route(raw_prompt: str, local_context: str = "") -> KevDecision:
    """Ask the local Kev server, falling back to LOCAL_LLM_URL JSON mode, then to keyword rules."""
    # 1. Primary: local Kev decision server
    try:
        decision = await _ask_kev(raw_prompt, local_context)
        return _apply_heavy_guardrail(decision, raw_prompt)
    except Exception as exc:
        logger.warning(
            "Kev (%s) failed (%s: %s); falling back to LOCAL_LLM_URL JSON mode.",
            settings.KEV_URL,
            type(exc).__name__,
            exc,
        )

    # 2. Automatic fallback: LOCAL_LLM_URL in JSON mode with defensive parsing
    user_blob = f"USER PROMPT:\n{raw_prompt}"
    if local_context:
        user_blob += f"\n\nRETRIEVED LOCAL CONTEXT (truncated):\n{local_context[:2000]}"

    try:
        raw_output = await local_client.chat_completion(
            messages=[
                {"role": "system", "content": KEV_FALLBACK_SYSTEM_PROMPT},
                {"role": "user", "content": user_blob},
            ],
            temperature=0.0,
            max_tokens=256,
            json_mode=True,
        )
        parsed = parse_llm_json(raw_output)
        if parsed:
            return _apply_heavy_guardrail(_normalize_decision(parsed), raw_prompt)
        logger.warning("LOCAL_LLM_URL returned unparseable routing JSON: %r", raw_output[:200])
    except Exception as exc:
        logger.warning(
            "LOCAL_LLM_URL routing fallback failed (%s); using deterministic complexity/PII router.",
            exc,
        )

    # 3. Last-resort deterministic heuristic so demo never crashes
    return _heuristic_route(raw_prompt, local_context)


_LOCAL_FAST_ONLY_MARKERS = (
    "summarize", "summary", "tldr", "tl;dr", "bullet points",
    "draft an email", "write an email", "follow-up email", "reply to",
    "slack message", "slack update", "rewrite", "rephrase", "shorten",
    "make this shorter", "proofread", "fix grammar", "checklist",
    "translate", "format as", "list the",
)

_LOCAL_REASON_MARKERS = (
    "debug", "fix this bug", "stack trace", "traceback", "refactor",
    "implement", "write a function", "write code", "algorithm", "optimize",
    "time complexity", "big-o", "sql query", "regex", "race condition",
    "deadlock", "memory leak", "concurrency", "async", "type error",
    "prove", "proof", "derive", "calculate", "step by step", "trade-off",
    "tradeoff", "compare", "analyze", "audit", "security review",
    "vulnerability", "legal risk", "clause", "contract", "explain why",
    "root cause", "architecture", "design a",
)


def select_local_tier(
    raw_prompt: str,
    *,
    force_reason: bool = False,
    memory_pressure: int = 1,
) -> tuple[str, str]:
    """Design B Dual-Model MLX Wake-Up Gate: choose `'fast'` vs `'reason'` local model.

    - Returns `(tier, reason_label)` where `tier` is `"fast"` or `"reason"`.
    - Keeps routine local tasks (summaries, emails, Slack, rewrites, checklists) on the
      always-hot fast model (`LOCAL_FAST_MODEL`, e.g. `Qwen3-1.7B-4bit`, ~50 tok/s).
    - Wakes up `LOCAL_REASON_MODEL` (e.g. `Qwen3-4B-4bit`, ~22 tok/s) ONLY for heavy
      local coding/debugging/analysis/math or when `force_reason=True`, unless macOS
      memory pressure is CRITICAL (4).
    """
    reason_model = (settings.LOCAL_REASON_MODEL or "").strip()
    if not reason_model:
        return "fast", "single local model configured"

    if memory_pressure >= 4:
        return "fast", "macOS memory pressure CRITICAL — staying on fast model"

    if force_reason:
        return "reason", "heavy local reasoning requested (woke reasoner)"

    lower = raw_prompt.lower()
    has_code_block = "```" in raw_prompt or bool(re.search(r"`[^`\n]+`", raw_prompt))
    reason_hits = [m for m in _LOCAL_REASON_MARKERS if m in lower]
    fast_hits = [m for m in _LOCAL_FAST_ONLY_MARKERS if m in lower]

    # Pure routine summary/email/rewrite with no code or heavy reasoning -> fast
    if fast_hits and not reason_hits and not has_code_block:
        return "fast", f"routine local task ({fast_hits[0]})"

    # Coding, debugging, math, or deep local analysis -> wake up LOCAL_REASON_MODEL
    if has_code_block or len(reason_hits) >= 1:
        tag = reason_hits[0] if reason_hits else "code snippet"
        return "reason", f"local reasoning/coding ({tag}) — woke reasoner"

    # Long dense local prompt (>60 words) -> wake up reasoner
    if len(raw_prompt.split()) >= 60:
        return "reason", "long multi-part local prompt — woke reasoner"

    return "fast", "quick on-device task"
