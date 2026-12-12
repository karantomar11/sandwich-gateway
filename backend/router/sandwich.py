"""5-Step Local-First Sandwich Air-Gap pipeline orchestrator."""

from __future__ import annotations

import logging
import re
import time
import uuid

from config import estimate_tokens, settings
from engines.cloud_client import CloudWatchdogError, cloud_client
from engines.fast_scrubber import fast_rehydrate_text, fast_scrub_text
from engines.local_client import local_client
from engines.resource_guard import is_cpu_under_pressure, local_inference_slot
from mcp.tools import select_and_run_mcp_tools
from router.decomposer import execute_subtask_dag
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


def _has_structured_technical_prompt(text: str) -> bool:
    """Detect numbered multi-part questions, code blocks, or technical API paths."""
    has_numbered = bool(re.search(r"(?:^|\s)1\.\s+", text) and re.search(r"(?:^|\s)2\.\s+", text))
    has_code_or_api = "```" in text or "/v1/" in text or "::" in text
    return has_numbered or has_code_or_api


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
    cloud_timeout_error: str | None = None
    bridge_diagnostic: str | None = None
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
    elif settings.USE_SUBTASK_DECOMPOSER and kev_decision.route == "CLOUD_HEAVY":
        dag_res = await execute_subtask_dag(
            raw_prompt=raw_user_prompt,
            local_context=mcp_result.context_text,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        scrub_ms = dag_res.decompose_ms
        cloud_ms = dag_res.execute_ms
        rehydrate_ms = dag_res.merge_ms
        cloud_tokens_sent = dag_res.cloud_tokens_sent
        cloud_queries = [
            f"[{st.id}] {st.abstract_query}"
            for st in dag_res.plan.subtasks
            if st.lane == "cloud"
        ]
        sanitized_payload = "\n\n".join(cloud_queries) or "ZERO EGRESS — ALL SUBTASKS KEPT LOCAL"
        final_answer = dag_res.final_answer
        cloud_transport_used = f"dag:{dag_res.cloud_subtasks_run}cloud+{dag_res.local_subtasks_run}local"
        engine_used = (
            f"{dag_res.plan.decomposer_engine} -> {cloud_transport_used} "
            f"(peak_rss={dag_res.peak_rss_mb:.0f}MB, pressure={dag_res.max_memory_pressure})"
        )
    else:
        # Step 3: Top Bread — 1) <1ms deterministic PII/codename vault + RTK context compression.
        #                     2) Bypass local LLM rewriter for CLOUD_HEAVY or structured/technical prompts
        #                        (prevents small local models from answering/truncating Q2 & Q3 and saves ~16s).
        #                        Keep local LLM rewriter strictly for CLOUD_FAST unstructured prose.
        t_scrub = time.perf_counter()
        fast_result = fast_scrub_text(
            raw_prompt=raw_user_prompt,
            local_context=mcp_result.context_text,
        )
        scrub_vault = fast_result.vault

        bypass_llm_rewriter = (
            settings.SCRUB_MODE == "fast"
            or kev_decision.route == "CLOUD_HEAVY"
            or _has_structured_technical_prompt(raw_user_prompt)
        )

        if bypass_llm_rewriter:
            sanitized_payload = fast_result.sanitized_text
            scrub_engine = "local:fast-scrubber (<1ms)"
        else:
            async with local_inference_slot("local_scrub"):
                sanitized_payload, scrub_engine = await local_client.scrub_and_compress(
                    raw_prompt=fast_result.sanitized_text,
                    local_context="",
                    lane=kev_decision.route,
                )
            # Safety belt: ensure zero raw PII or custom codenames survived local LLM rewrite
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
            logger.warning(
                "Cloud lane %s failed (%s) [diagnostic=%s].",
                kev_decision.route,
                exc,
                exc.diagnostic,
            )
            fallback_triggered = True
            cloud_timeout_error = str(exc)
            bridge_diagnostic = exc.diagnostic
            cloud_transport_used = "cloud_timeout"
        cloud_ms = _ms_since(t_cloud)

        if fallback_triggered or cloud_answer is None:
            # Never silently downgrade CLOUD_HEAVY to a tiny local model (prevents hallucinations & wasted time)
            if kev_decision.route == "CLOUD_HEAVY" and not request.force_local_fallback:
                rehydrate_ms = 0
                engine_used = f"timeout:{kev_decision.route}"
                final_answer = (
                    f"**Cloud Heavy timed out** ({cloud_timeout_error or 'No response from cloud provider'}).\n\n"
                    f"- **Diagnostic:** `{bridge_diagnostic or 'cloud_timeout'}`\n"
                    "- **Why we stopped:** Refused to silently fall back to a tiny local model for a `CLOUD_HEAVY` task.\n"
                    "- **Next step:** Use **Retry Cloud**, check/switch your open cloud tab (or click **Force Grab Latest Reply** in the extension), or click **Force Local Anyway**."
                )
            else:
                cloud_transport_used = "local_fallback"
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
            # Step 5: Bottom Bread — ONLY invoke local LLM when merging local PDF chunks
            # or multi-provider fan-out answers; otherwise run <1ms deterministic vault swap.
            t_rehydrate = time.perf_counter()
            vault_restored = fast_rehydrate_text(cloud_answer, scrub_vault)
            has_pdf_context = bool(mcp_result.chunks)
            used_fanout = cloud_engine_label.startswith("fanout[")
            if settings.SCRUB_MODE == "fast" or (not has_pdf_context and not used_fanout):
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
        cloud_timeout_error=cloud_timeout_error,
        bridge_diagnostic=bridge_diagnostic,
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
