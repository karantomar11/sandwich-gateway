"""5-Step Local-First Sandwich Air-Gap pipeline orchestrator."""

from __future__ import annotations

import logging
import time
import uuid

from config import estimate_tokens, settings
from engines.cloud_client import CloudWatchdogError, cloud_client
from engines.fast_scrubber import fast_rehydrate_text, fast_scrub_text
from engines.local_client import local_client
from engines.resource_guard import is_cpu_under_pressure, local_inference_slot
from mcp.tools import select_and_run_mcp_tools
from router.kev_router import evaluate_route
from schemas import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatResponseMessage,
    LatencyBreakdownMs,
    PrivacyInspectorMetadata,
    UsageInfo,
)

logger = logging.getLogger(__name__)


def _ms_since(start: float) -> int:
    return int(round((time.perf_counter() - start) * 1000))


def _extract_latest_user_prompt(request: ChatCompletionRequest) -> str:
    """Return the most recent user message text (or last message if no user role)."""
    for msg in reversed(request.messages):
        if msg.role == "user":
            return msg.text_content().strip()
    return request.messages[-1].text_content().strip()


async def execute_sandwich_pipeline(
    request: ChatCompletionRequest,
) -> ChatCompletionResponse:
    """Run the 5-Step Local-First Sandwich Air-Gap for a chat completion request."""
    t_total = time.perf_counter()

    raw_user_prompt = _extract_latest_user_prompt(request)
    conversation_dicts = [
        {"role": msg.role, "content": msg.text_content()}
        for msg in request.messages
    ]
    temperature = request.temperature if request.temperature is not None else 0.2
    max_tokens = request.max_tokens if request.max_tokens is not None else 1024

    # ------------------------------------------------------------------
    # Step 1: Selective Local MCP & Tool Layer (strictly on-device)
    # ------------------------------------------------------------------
    t_mcp = time.perf_counter()
    mcp_result = await select_and_run_mcp_tools(
        user_prompt=raw_user_prompt,
        max_tools=settings.MCP_MAX_TOOLS,
        use_local_docs=request.use_local_docs,
    )
    mcp_ms = _ms_since(t_mcp)

    local_tokens_processed = estimate_tokens(raw_user_prompt) + estimate_tokens(
        mcp_result.context_text
    )

    # ------------------------------------------------------------------
    # Step 2: Instant Complexity & Privacy Routing (`kev`)
    # ------------------------------------------------------------------
    t_kev = time.perf_counter()
    kev_decision = await evaluate_route(
        raw_prompt=raw_user_prompt,
        local_context=mcp_result.context_text,
    )
    kev_ms = _ms_since(t_kev)

    scrub_ms = 0
    cloud_ms = 0
    rehydrate_ms = 0
    fallback_triggered = False
    cloud_tokens_sent = 0
    sanitized_payload = ""
    engine_used = f"local:{settings.LOCAL_LLM_MODEL}"
    cloud_transport_used = "local_only"

    # ------------------------------------------------------------------
    # Step 3, 4, 5: Air-Gap Execution
    # ------------------------------------------------------------------
    if kev_decision.route == "LOCAL_ONLY":
        sanitized_payload = "ZERO EGRESS — PROCESSED 100% ON AMD SILICON"
        t_local = time.perf_counter()
        # Keep local answers crisp (prevents small 4B models from rambling/looping to 1024 tokens)
        local_max_tokens = min(max_tokens, 384 if is_cpu_under_pressure() else 512)
        async with local_inference_slot("local_answer"):
            final_answer = await local_client.answer_locally(
                conversation_messages=conversation_dicts,
                local_context=mcp_result.context_text,
                temperature=temperature,
                max_tokens=local_max_tokens,
            )
        rehydrate_ms = _ms_since(t_local)
        cloud_tokens_sent = 0
        engine_used = f"local:{settings.LOCAL_LLM_MODEL}"
        cloud_transport_used = "local_only"
    else:
        # Step 3: Top Bread — 1) <1ms deterministic PII + RTK context pre-scrub,
        #                     2) Local LLM rewrites & compresses into a tiny neutral query
        #                        (only skipped if SCRUB_MODE=fast is explicitly set).
        t_scrub = time.perf_counter()
        fast_result = fast_scrub_text(
            raw_prompt=raw_user_prompt,
            local_context=mcp_result.context_text,
        )
        scrub_vault = fast_result.vault

        if settings.SCRUB_MODE == "fast":
            sanitized_payload = fast_result.sanitized_text
            scrub_engine = "local:fast-scrubber (<1ms)"
        else:
            async with local_inference_slot("local_scrub"):
                sanitized_payload, scrub_engine = await local_client.scrub_and_compress(
                    raw_prompt=fast_result.sanitized_text,
                    local_context="",
                )
            # Safety belt: ensure zero raw PII survived local LLM rewrite
            sanitized_payload = fast_scrub_text(sanitized_payload).sanitized_text
        scrub_ms = _ms_since(t_scrub)
        cloud_tokens_sent = estimate_tokens(sanitized_payload)

        # Step 4: Blind Cloud Reasoning (Single Provider or Multi-Provider Sharded Fan-Out)
        t_cloud = time.perf_counter()
        cloud_answer: str | None = None
        cloud_engine_label = ""
        try:
            if settings.MULTI_PROVIDER_FANOUT:
                cloud_answer, cloud_engine_label, cloud_transport_used = (
                    await cloud_client.complete_fanout(
                        lane=kev_decision.route,
                        sanitized_payload=sanitized_payload,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                )
            else:
                cloud_answer, cloud_engine_label, cloud_transport_used = (
                    await cloud_client.complete_sanitized(
                        lane=kev_decision.route,
                        sanitized_payload=sanitized_payload,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                )
        except CloudWatchdogError as exc:
            logger.warning("Cloud lane failed (%s); falling back to local generation.", exc)
            fallback_triggered = True
            cloud_transport_used = "local_fallback"
        cloud_ms = _ms_since(t_cloud)

        if fallback_triggered or cloud_answer is None:
            t_fallback = time.perf_counter()
            async with local_inference_slot("local_fallback"):
                final_answer = await local_client.answer_locally(
                    conversation_messages=conversation_dicts,
                    local_context=mcp_result.context_text,
                    temperature=temperature,
                    max_tokens=min(max_tokens, 512) if is_cpu_under_pressure() else max_tokens,
                )
            rehydrate_ms = _ms_since(t_fallback)
            engine_used = f"local:{settings.LOCAL_LLM_MODEL} (fallback from {kev_decision.route})"
        else:
            # Step 5: Bottom Bread — Instant <1ms vault restore; run local LLM synthesis
            # when merging multi-provider fan-out replies OR weaving private local PDF context.
            t_rehydrate = time.perf_counter()
            vault_restored = fast_rehydrate_text(cloud_answer, scrub_vault)
            needs_local_merge = bool(mcp_result.context_text) or cloud_engine_label.startswith("fanout[")
            if settings.SCRUB_MODE == "fast" or not needs_local_merge:
                final_answer = vault_restored
                engine_used = f"{scrub_engine} -> {cloud_engine_label} -> local:fast-vault (<1ms)"
            else:
                async with local_inference_slot("local_rehydrate"):
                    final_answer = await local_client.rehydrate_response(
                        generic_cloud_answer=vault_restored,
                        raw_prompt=raw_user_prompt,
                        local_context=mcp_result.context_text,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                engine_used = f"{scrub_engine} -> {cloud_engine_label} -> local:{settings.LOCAL_LLM_MODEL}"
            rehydrate_ms = _ms_since(t_rehydrate)

    total_ms = _ms_since(t_total)

    if local_tokens_processed > 0:
        token_reduction_pct = round(
            max(0.0, (1.0 - (cloud_tokens_sent / local_tokens_processed)) * 100.0),
            2,
        )
    else:
        token_reduction_pct = 100.0 if cloud_tokens_sent == 0 else 0.0

    completion_tokens = estimate_tokens(final_answer)

    privacy_inspector = PrivacyInspectorMetadata(
        mcp_tools_used=mcp_result.tools_used,
        available_mcp_tools_count=mcp_result.available_tools_count,
        selected_mcp_tools=mcp_result.selected_tools,
        skipped_mcp_tools=mcp_result.skipped_tools,
        mcp_context_tokens_saved=mcp_result.context_tokens_saved,
        local_context_chunks_count=mcp_result.chunks_count,
        local_context_preview=mcp_result.context_preview,
        kev_decision=kev_decision,
        raw_user_prompt=raw_user_prompt,
        sanitized_payload=sanitized_payload,
        local_tokens_processed=local_tokens_processed,
        cloud_tokens_sent=cloud_tokens_sent,
        token_reduction_pct=token_reduction_pct,
        engine_used=engine_used,
        cloud_transport_used=cloud_transport_used,
        fallback_triggered=fallback_triggered,
        latency_breakdown_ms=LatencyBreakdownMs(
            mcp=mcp_ms,
            kev_route=kev_ms,
            scrub=scrub_ms,
            cloud=cloud_ms,
            rehydrate=rehydrate_ms,
            total=total_ms,
        ),
    )

    return ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex[:24]}",
        object="chat.completion",
        created=int(time.time()),
        model=request.model,
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatResponseMessage(role="assistant", content=final_answer),
                finish_reason="stop",
            )
        ],
        usage=UsageInfo(
            prompt_tokens=local_tokens_processed,
            completion_tokens=completion_tokens,
            total_tokens=local_tokens_processed + completion_tokens,
        ),
        privacy_inspector=privacy_inspector,
    )
