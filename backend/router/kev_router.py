"""Instant complexity & privacy routing (`kev`) with automatic fallback to LOCAL_LLM_URL."""

from __future__ import annotations

import logging
import re
from typing import Any

import httpx

from config import settings
from engines.local_client import local_client, parse_llm_json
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


def parse_systemone_response(
    payload: dict[str, Any],
    combined_text: str = "",
) -> KevDecision | None:
    """Parse a `jaredpalmer/kev` `/v1/systemone` response into a KevDecision."""
    answers = payload.get("answers")
    if not isinstance(answers, dict):
        return None

    route_ans = answers.get("route", {})
    pii_ans = answers.get("has_pii", {})

    raw_choice = str(route_ans.get("choice", "LOCAL_ONLY")).strip().upper()
    route: RouteLane = raw_choice if raw_choice in VALID_ROUTES else "LOCAL_ONLY"  # type: ignore[assignment]

    pii_prob = float(pii_ans.get("noul", 0.0) or 0.0)
    regex_entities = _detect_pii_labels(combined_text)
    has_pii = pii_prob >= 0.5 or bool(regex_entities)
    pii_entities = regex_entities or (["SENSITIVE_PII"] if has_pii else [])

    try:
        confidence = float(route_ans.get("confidence", 0.85))
    except (TypeError, ValueError):
        confidence = 0.85
    confidence = max(0.0, min(1.0, round(confidence, 3)))

    reason_map = {
        "LOCAL_ONLY": f"kev ({settings.KEV_MODEL}) single-pass decision: routine/local task — 100% on-device ($0, zero egress).",
        "CLOUD_FAST": f"kev ({settings.KEV_MODEL}) single-pass decision: moderate synthesis — scrubbed locally and routed to Cloud Fast.",
        "CLOUD_HEAVY": f"kev ({settings.KEV_MODEL}) single-pass decision: complex reasoning — scrubbed locally and routed to Cloud Heavy.",
    }
    return KevDecision(
        route=route,
        has_pii=has_pii,
        pii_entities=pii_entities,
        reason=reason_map[route],
        confidence=confidence,
    )


async def evaluate_route(raw_prompt: str, local_context: str = "") -> KevDecision:
    """Call local `jaredpalmer/kev` (/v1/systemone), falling back to LOCAL_LLM_URL JSON mode."""
    combined_state = f"USER PROMPT:\n{raw_prompt}"
    if local_context:
        combined_state += f"\n\nLOCAL CONTEXT:\n{local_context[:2000]}"

    # 1. Primary: `jaredpalmer/kev` System One single-forward-pass decision API
    systemone_payload = {
        "model": settings.KEV_MODEL,
        "state": combined_state,
        "questions": {
            "has_pii": {
                "type": "noul",
                "instructions": (
                    "Does this prompt or context contain personal, confidential, or identifying "
                    "information (names, emails, phone numbers, financial amounts, contracts, or internal specs)?"
                ),
            },
            "route": {
                "type": "choice",
                "instructions": "Select the optimal compute lane for this request.",
                "criteria": {
                    "LOCAL_ONLY": "Routine drafting (emails, replies, formatting), summarizing uploaded local docs, or simple local lookups.",
                    "CLOUD_FAST": "Moderate general Q&A, comparisons, or structured synthesis.",
                    "CLOUD_HEAVY": "Complex coding, PyTorch/ML/system architecture design, deep debugging, or multi-step legal/financial analysis.",
                },
            },
        },
    }

    try:
        async with httpx.AsyncClient(timeout=settings.KEV_TIMEOUT_SECONDS) as client:
            resp = await client.post(settings.KEV_URL, json=systemone_payload)
            resp.raise_for_status()
            payload = resp.json()
            if isinstance(payload, dict):
                if "answers" in payload:
                    parsed_so = parse_systemone_response(payload, combined_state)
                    if parsed_so:
                        return parsed_so
                elif "route" in payload:
                    return _normalize_decision(payload)
    except Exception as exc:
        logger.debug(
            "Local kev endpoint (%s) unavailable (%s); falling back to LOCAL_LLM_URL JSON mode.",
            settings.KEV_URL,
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
            return _normalize_decision(parsed)
        logger.warning("LOCAL_LLM_URL returned unparseable routing JSON: %r", raw_output[:200])
    except Exception as exc:
        logger.warning(
            "LOCAL_LLM_URL routing fallback failed (%s); using deterministic complexity/PII router.",
            exc,
        )

    # 3. Last-resort deterministic heuristic so demo never crashes
    return _heuristic_route(raw_prompt, local_context)
