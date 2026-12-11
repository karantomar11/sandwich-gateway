"""Instant routing (`kev`) with automatic fallback to LOCAL_LLM_URL JSON mode."""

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

KEV_FALLBACK_SYSTEM_PROMPT = """You are `kev`, an ultra-fast privacy & routing classifier for a local-first AI gateway.
Inspect the user's prompt and any retrieved local document context.
Classify PII and choose one of three routing lanes:
- "LOCAL_ONLY": Simple questions, greetings, direct lookups/summaries of local documents, or highly sensitive tasks that local 4B can answer directly with zero cloud egress.
- "CLOUD_FAST": Moderate reasoning, synthesis, drafting, or analysis that benefits from a fast cloud model after local PII scrubbing.
- "CLOUD_HEAVY": Deep multi-step reasoning, complex legal/financial/architectural analysis, or hard coding/math problems requiring a frontier reasoning model after local PII scrubbing.

Respond ONLY with a valid JSON object matching this exact schema:
{
  "has_pii": true or false,
  "pii_entities": ["list of detected PII types or short masked labels, e.g. EMAIL, PERSON_NAME, IBAN, CONTRACT_VALUE"],
  "route": "LOCAL_ONLY" | "CLOUD_FAST" | "CLOUD_HEAVY",
  "reason": "brief 1-sentence justification",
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
        confidence = float(data.get("confidence", 0.75))
    except (TypeError, ValueError):
        confidence = 0.75
    confidence = max(0.0, min(1.0, round(confidence, 3)))

    return KevDecision(
        route=route,
        has_pii=has_pii,
        pii_entities=pii_entities,
        reason=reason,
        confidence=confidence,
    )


def _heuristic_route(raw_prompt: str, local_context: str) -> KevDecision:
    """Deterministic zero-dependency fallback if both kev and LOCAL_LLM_URL are offline."""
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
    heavy_keywords = (
        "architect", "compare", "clause", "liability", "legal", "contract",
        "strategy", "audit", "optimize", "proof", "debug", "refactor", "risk",
    )
    fast_keywords = ("explain", "draft", "rewrite", "analyze", "plan", "summarize")

    if any(kw in lower_prompt for kw in heavy_keywords) or len(raw_prompt.split()) > 60:
        route: RouteLane = "CLOUD_HEAVY"
        reason = "Complex reasoning task detected; routing to CLOUD_HEAVY after local scrubbing."
    elif any(kw in lower_prompt for kw in fast_keywords):
        route = "CLOUD_FAST"
        reason = "Moderate synthesis task detected; routing to CLOUD_FAST after local scrubbing."
    else:
        route = "LOCAL_ONLY"
        reason = "Simple request handled 100% locally with zero cloud egress."

    return KevDecision(
        route=route,
        has_pii=bool(entities),
        pii_entities=entities,
        reason=reason,
        confidence=0.65,
    )


async def evaluate_route(raw_prompt: str, local_context: str = "") -> KevDecision:
    """Call local `kev` decision endpoint, falling back to LOCAL_LLM_URL JSON mode."""
    # 1. Primary: dedicated local `kev` routing endpoint
    try:
        async with httpx.AsyncClient(timeout=settings.KEV_TIMEOUT_SECONDS) as client:
            resp = await client.post(
                settings.KEV_URL,
                json={
                    "prompt": raw_prompt,
                    "context": local_context[:2000],
                },
            )
            resp.raise_for_status()
            payload = resp.json()
            if isinstance(payload, dict) and "route" in payload:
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
            "LOCAL_LLM_URL routing fallback failed (%s); using deterministic heuristic router.",
            exc,
        )

    # 3. Last-resort deterministic heuristic so demo never crashes
    return _heuristic_route(raw_prompt, local_context)
