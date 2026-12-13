"""5-Step Local-First Sandwich Air-Gap pipeline orchestrator."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from typing import AsyncIterator, Awaitable, Callable

from config import estimate_tokens, settings
from engines.cloud_client import CloudWatchdogError, cloud_client
from engines.fast_scrubber import (
    StreamingVaultRestorer,
    fast_rehydrate_text,
    fast_scrub_text,
)
from engines.local_client import LOCAL_ANSWER_SYSTEM_PROMPT, local_client
from engines.resource_guard import (
    get_memory_pressure_level,
    get_peak_rss_mb,
    is_cpu_under_pressure,
    local_inference_slot,
)
from mcp.tools import select_and_run_mcp_tools
from router.decomposer import (
    build_batched_cloud_prompt,
    decompose_prompt,
    execute_subtask_dag,
    format_subtask_heading,
)
from router.kev_router import evaluate_route, select_local_tier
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
    """Detect numbered multi-part questions, >=2 inline code/API identifiers, code blocks, or API paths."""
    has_numbered = bool(re.search(r"(?:^|\s)1\.\s+", text) and re.search(r"(?:^|\s)2\.\s+", text))
    inline_code_spans = re.findall(r"`[^`\n]+`", text)
    has_code_or_api = "```" in text or "/v1/" in text or "::" in text or len(inline_code_spans) >= 2
    return has_numbered or has_code_or_api


def _should_force_dag_from_local(decision, raw_prompt: str) -> bool:
    """Never let a LOCAL verdict bypass the Subtask Decomposer on structured technical mixed prompts."""
    if not settings.USE_SUBTASK_DECOMPOSER or decision.route != "LOCAL_ONLY":
        return False
    return _has_structured_technical_prompt(raw_prompt)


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
    if _should_force_dag_from_local(kev_decision, raw_user_prompt):
        kev_decision = kev_decision.model_copy(
            update={
                "route": "CLOUD_HEAVY",
                "reason": f"{kev_decision.reason} [DAG gate: structured technical prompt escalated for decomposition]",
            }
        )
    kev_ms = _ms_since(t_kev)

    scrub_ms = 0
    cloud_ms = 0
    rehydrate_ms = 0
    fallback_triggered = False
    cloud_timeout_error: str | None = None
    bridge_diagnostic: str | None = None
    subtask_split: str | None = None
    cloud_tokens_sent = 0
    sanitized_payload = ""
    engine_used = f"local:{settings.LOCAL_LLM_MODEL}"
    cloud_transport_used = "local_only"

    # ------------------------------------------------------------------
    # Step 3, 4, 5: Air-Gap Execution
    # ------------------------------------------------------------------
    if kev_decision.route == "LOCAL_ONLY":
        sanitized_payload = "ZERO EGRESS — PROCESSED 100% ON DEVICE"
        t_local = time.perf_counter()
        local_tier, _ = select_local_tier(
            raw_user_prompt,
            memory_pressure=get_memory_pressure_level(),
        )
        _, active_local_model, tier_tag = local_client.resolve_local_model(local_tier)
        # Keep local answers crisp (prevents small models from rambling/looping)
        local_max_tokens = min(
            max_tokens,
            384 if is_cpu_under_pressure() else (768 if local_tier == "reason" else 512),
        )
        async with local_inference_slot(f"local_answer_{local_tier}"):
            final_answer = await local_client.answer_locally(
                conversation_messages=conversation_dicts,
                local_context=mcp_result.context_text,
                temperature=temperature,
                max_tokens=local_max_tokens,
                local_tier=local_tier,
            )
        rehydrate_ms = _ms_since(t_local)
        cloud_tokens_sent = 0
        engine_used = f"{tier_tag}:{active_local_model}"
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
        subtask_split = f"{dag_res.cloud_subtasks_run}C / {dag_res.local_subtasks_run}L"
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
        peak_rss_mb=get_peak_rss_mb(),
        memory_pressure=get_memory_pressure_level(),
        subtask_split=subtask_split,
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


def _format_sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _iter_readable_chunks(text: str, chunk_size: int = 28) -> list[str]:
    """Split a completed reply into crisp readable chunks for consistent streaming UX."""
    if not text:
        return []
    return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]


async def stream_sandwich_pipeline(
    request: ChatCompletionRequest,
    is_disconnected: Callable[[], Awaitable[bool]] | None = None,
) -> AsyncIterator[str]:
    """Stream the 5-Step Sandwich Air-Gap as Server-Sent Events (stage / token / error / done).

    Watches client disconnect / asyncio.CancelledError and closes upstream streams immediately.
    Applies a 32-character lookbehind buffer (`StreamingVaultRestorer`) on outbound deltas.
    """
    t_total = time.perf_counter()

    async def _aborted() -> bool:
        return bool(is_disconnected and await is_disconnected())

    raw_user_prompt = _extract_latest_user_prompt(request)
    conversation_dicts = [
        {"role": msg.role, "content": msg.text_content()}
        for msg in request.messages
    ]
    temperature = request.temperature if request.temperature is not None else 0.2
    max_tokens = request.max_tokens if request.max_tokens is not None else 1024

    try:
        # Step 1: Local MCP
        yield _format_sse("stage", {"stage": "routing", "detail": "Checking local tools & routing lane…"})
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
        if await _aborted():
            return

        # Step 2: Kev Router
        t_kev = time.perf_counter()
        kev_decision = await evaluate_route(
            raw_prompt=raw_user_prompt,
            local_context=mcp_result.context_text,
        )
        if _should_force_dag_from_local(kev_decision, raw_user_prompt):
            kev_decision = kev_decision.model_copy(
                update={
                    "route": "CLOUD_HEAVY",
                    "reason": f"{kev_decision.reason} [DAG gate: structured technical prompt escalated for decomposition]",
                }
            )
        kev_ms = _ms_since(t_kev)
        if await _aborted():
            return

        scrub_ms = 0
        cloud_ms = 0
        rehydrate_ms = 0
        fallback_triggered = False
        cloud_timeout_error: str | None = None
        bridge_diagnostic: str | None = None
        subtask_split: str | None = None
        cloud_tokens_sent = 0
        sanitized_payload = ""
        engine_used = f"local:{settings.LOCAL_LLM_MODEL}"
        cloud_transport_used = "local_only"
        active_vault: dict[str, str] = {}
        emitted_parts: list[str] = []

        # --------------------------------------------------------------
        # Lane A: LOCAL_ONLY — true token-by-token streaming from local LLM
        # --------------------------------------------------------------
        if kev_decision.route == "LOCAL_ONLY":
            sanitized_payload = "ZERO EGRESS — PROCESSED 100% ON DEVICE"
            local_tier, tier_reason = select_local_tier(
                raw_user_prompt,
                memory_pressure=get_memory_pressure_level(),
            )
            _, active_local_model, tier_tag = local_client.resolve_local_model(local_tier)
            short_model = active_local_model.split("/")[-1]
            stage_detail = (
                f"Waking local reasoner ({short_model})…"
                if local_tier == "reason"
                else f"Streaming locally ({short_model})…"
            )
            yield _format_sse("stage", {"stage": "running_local", "detail": stage_detail})
            t_local = time.perf_counter()
            local_max_tokens = min(
                max_tokens,
                384 if is_cpu_under_pressure() else (768 if local_tier == "reason" else 512),
            )
            sys_content = LOCAL_ANSWER_SYSTEM_PROMPT
            if mcp_result.context_text:
                sys_content += f"\n\nPRIVATE LOCAL CONTEXT (ON-DEVICE ONLY):\n{mcp_result.context_text}"
            llm_messages = [{"role": "system", "content": sys_content}] + [
                m for m in conversation_dicts if m.get("role") != "system"
            ]

            try:
                async with local_inference_slot(f"local_stream_{local_tier}"):
                    async for delta in local_client.stream_generate(
                        messages=llm_messages,
                        temperature=temperature,
                        max_tokens=local_max_tokens,
                        local_tier=local_tier,
                    ):
                        if await _aborted():
                            return
                        emitted_parts.append(delta)
                        yield _format_sse("token", {"delta": delta})
            except Exception as exc:
                logger.warning("Local stream_generate failed (%s); falling back to answer_locally.", exc)
                fallback_text = await local_client.answer_locally(
                    conversation_messages=conversation_dicts,
                    local_context=mcp_result.context_text,
                    temperature=temperature,
                    max_tokens=local_max_tokens,
                    local_tier=local_tier,
                )
                emitted_parts.append(fallback_text)
                for chunk in _iter_readable_chunks(fallback_text):
                    if await _aborted():
                        return
                    yield _format_sse("token", {"delta": chunk})

            rehydrate_ms = _ms_since(t_local)
            cloud_tokens_sent = 0
            engine_used = f"{tier_tag}:{active_local_model}"
            cloud_transport_used = "local_only"

        # --------------------------------------------------------------
        # Lane B: Depth-1 Subtask DAG (1 batched cloud stream + ordered assembly)
        # --------------------------------------------------------------
        elif settings.USE_SUBTASK_DECOMPOSER and kev_decision.route == "CLOUD_HEAVY":
            yield _format_sse("stage", {"stage": "decomposing", "detail": "Decomposing into local & sterile cloud subtasks…"})
            t_dec = time.perf_counter()
            plan = await decompose_prompt(
                raw_prompt=raw_user_prompt,
                local_context=mcp_result.context_text,
                use_llm=True,
                parent_route=kev_decision.route,
            )
            active_vault = plan.vault
            scrub_ms = _ms_since(t_dec)
            if await _aborted():
                return

            local_tasks = [st for st in plan.subtasks if st.lane == "local"]
            cloud_tasks = [st for st in plan.subtasks if st.lane == "cloud"]
            order_map = {st.id: idx for idx, st in enumerate(plan.subtasks, start=1)}

            # Partition local tasks into leading (before first cloud task) vs trailing (after)
            # so final output always renders in strict logical order (e.g. t1 -> t2 -> t3 -> t4).
            first_cloud_idx = next(
                (i for i, st in enumerate(plan.subtasks) if st.lane == "cloud"),
                len(plan.subtasks),
            )
            leading_local = [
                st for st in plan.subtasks[:first_cloud_idx] if st.lane == "local"
            ]
            trailing_local = [
                st for st in plan.subtasks[first_cloud_idx:] if st.lane == "local"
            ]

            batched_cloud_prompt = build_batched_cloud_prompt(cloud_tasks)
            cloud_tokens_sent = estimate_tokens(batched_cloud_prompt) if cloud_tasks else 0
            sanitized_payload = (
                batched_cloud_prompt
                or "ZERO EGRESS — ALL SUBTASKS KEPT LOCAL"
            )

            async def _run_local_subtask_bg(st):
                async with local_inference_slot(f"dag_bg_{st.id}"):
                    ans = await local_client.answer_locally(
                        conversation_messages=[{"role": "user", "content": st.abstract_query}],
                        local_context=mcp_result.context_text,
                        temperature=temperature,
                        max_tokens=min(max_tokens, 384),
                    )
                return fast_rehydrate_text(ans.strip(), plan.vault)

            emitted_any_section = False

            # 1. Stream any leading local subtasks (e.g. t0 checklist) first
            for st in leading_local:
                if await _aborted():
                    return
                yield _format_sse("stage", {"stage": "running_local", "detail": f"Streaming local section ({st.id})…"})
                sep = "\n\n---\n\n" if emitted_any_section else ""
                heading = f"{sep}{format_subtask_heading(st, order_map[st.id])}\n\n"
                emitted_parts.append(heading)
                yield _format_sse("token", {"delta": heading})
                emitted_any_section = True

                restorer = StreamingVaultRestorer(plan.vault, lookbehind=32)
                try:
                    async with local_inference_slot(f"dag_stream_{st.id}"):
                        async for delta in local_client.stream_generate(
                            messages=[
                                {"role": "system", "content": LOCAL_ANSWER_SYSTEM_PROMPT},
                                {"role": "user", "content": st.abstract_query},
                            ],
                            temperature=temperature,
                            max_tokens=min(max_tokens, 384),
                        ):
                            if await _aborted():
                                return
                            safe_delta = restorer.feed(delta)
                            if safe_delta:
                                emitted_parts.append(safe_delta)
                                yield _format_sse("token", {"delta": safe_delta})
                    tail = restorer.flush()
                    if tail:
                        emitted_parts.append(tail)
                        yield _format_sse("token", {"delta": tail})
                except Exception:
                    ans = await local_client.answer_locally(
                        conversation_messages=[{"role": "user", "content": st.abstract_query}],
                        local_context=mcp_result.context_text,
                        temperature=temperature,
                        max_tokens=min(max_tokens, 384),
                    )
                    restored_ans = fast_rehydrate_text(ans.strip(), plan.vault)
                    emitted_parts.append(restored_ans)
                    yield _format_sse("token", {"delta": restored_ans})

            # 2. Launch trailing local subtasks in background so they overlap with cloud network I/O
            trailing_futures: list[tuple[object, asyncio.Task[str]]] = [
                (st, asyncio.create_task(_run_local_subtask_bg(st)))
                for st in trailing_local
            ]

            # 3. Stream ONE batched cloud job token-by-token through StreamingVaultRestorer
            if cloud_tasks:
                yield _format_sse(
                    "stage",
                    {
                        "stage": "running_cloud",
                        "detail": f"Streaming {len(cloud_tasks)} batched cloud part(s)…",
                    },
                )
                t_cloud = time.perf_counter()
                stream_replacements = {
                    **plan.vault,
                    **{f"[{st.id}]": f"Part {order_map[st.id]}" for st in cloud_tasks},
                }
                restorer = StreamingVaultRestorer(stream_replacements, lookbehind=32)
                rehyd_accum = 0.0

                try:
                    if emitted_any_section:
                        emitted_parts.append("\n\n---\n\n")
                        yield _format_sse("token", {"delta": "\n\n---\n\n"})
                    if len(cloud_tasks) == 1:
                        single_heading = f"{format_subtask_heading(cloud_tasks[0], order_map[cloud_tasks[0].id])}\n\n"
                        emitted_parts.append(single_heading)
                        yield _format_sse("token", {"delta": single_heading})
                    emitted_any_section = True

                    if settings.MULTI_PROVIDER_FANOUT:
                        ans, _, _ = await cloud_client.complete_fanout(
                            lane="CLOUD_HEAVY",
                            sanitized_payload=batched_cloud_prompt,
                            temperature=temperature,
                            max_tokens=max_tokens,
                        )
                        for raw_chunk in _iter_readable_chunks(ans):
                            if await _aborted():
                                for _, fut in trailing_futures:
                                    fut.cancel()
                                return
                            t_r = time.perf_counter()
                            safe_chunk = restorer.feed(raw_chunk)
                            rehyd_accum += time.perf_counter() - t_r
                            if safe_chunk:
                                emitted_parts.append(safe_chunk)
                                yield _format_sse("token", {"delta": safe_chunk})
                            await asyncio.sleep(0)
                    else:
                        async for raw_delta, _, _ in cloud_client.stream_sanitized(
                            lane="CLOUD_HEAVY",
                            sanitized_payload=batched_cloud_prompt,
                            temperature=temperature,
                            max_tokens=max_tokens,
                        ):
                            if await _aborted():
                                for _, fut in trailing_futures:
                                    fut.cancel()
                                return
                            t_r = time.perf_counter()
                            safe_chunk = restorer.feed(raw_delta)
                            rehyd_accum += time.perf_counter() - t_r
                            if safe_chunk:
                                emitted_parts.append(safe_chunk)
                                yield _format_sse("token", {"delta": safe_chunk})

                    t_r = time.perf_counter()
                    tail = restorer.flush()
                    rehyd_accum += time.perf_counter() - t_r
                    if tail:
                        emitted_parts.append(tail)
                        yield _format_sse("token", {"delta": tail})
                except CloudWatchdogError as exc:
                    err_msg = str(exc)
                    fallback_triggered = True
                    cloud_timeout_error = err_msg
                    bridge_diagnostic = exc.diagnostic
                    err_block = f"**Cloud request timed out:** {err_msg}\n\n"
                    emitted_parts.append(err_block)
                    yield _format_sse("error", {"error": err_msg, "diagnostic": bridge_diagnostic})
                    yield _format_sse("token", {"delta": err_block})

                cloud_ms = _ms_since(t_cloud)
                rehydrate_ms = int(round(rehyd_accum * 1000))

            # 4. Emit trailing local subtasks (e.g. t4) in strict logical order after cloud parts
            for st, fut in trailing_futures:
                if await _aborted():
                    fut.cancel()
                    return
                ans = await fut
                sep = "\n\n---\n\n" if emitted_any_section else ""
                heading = f"{sep}{format_subtask_heading(st, order_map[st.id])}\n\n"
                emitted_parts.append(heading)
                yield _format_sse("token", {"delta": heading})
                emitted_any_section = True
                for chunk in _iter_readable_chunks(ans):
                    if await _aborted():
                        return
                    emitted_parts.append(chunk)
                    yield _format_sse("token", {"delta": chunk})
                    await asyncio.sleep(0)

            cloud_transport_used = f"dag:{len(cloud_tasks)}cloud+{len(local_tasks)}local"
            subtask_split = f"{len(cloud_tasks)}C / {len(local_tasks)}L"
            engine_used = f"{plan.decomposer_engine} -> {cloud_transport_used}"

        # --------------------------------------------------------------
        # Lane C: Standard CLOUD_FAST / CLOUD_HEAVY
        # --------------------------------------------------------------
        else:
            yield _format_sse("stage", {"stage": "decomposing", "detail": "Scrubbing PII & preparing sterile cloud query…"})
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
                sanitized_payload = fast_scrub_text(sanitized_payload).sanitized_text
            scrub_ms = _ms_since(t_scrub)
            cloud_tokens_sent = estimate_tokens(sanitized_payload)
            if await _aborted():
                return

            yield _format_sse("stage", {"stage": "running_cloud", "detail": f"Querying {kev_decision.route} blindly…"})
            t_cloud = time.perf_counter()
            cloud_answer: str | None = None
            cloud_engine_label = ""
            has_pdf_context = bool(mcp_result.chunks)
            can_stream_bridge_live = (
                settings.CLOUD_TRANSPORT == "bridge"
                and not settings.MULTI_PROVIDER_FANOUT
                and (settings.SCRUB_MODE == "fast" or not has_pdf_context)
            )
            streamed_live_cloud = False

            try:
                if can_stream_bridge_live:
                    restorer = StreamingVaultRestorer(scrub_vault, lookbehind=32)
                    rehyd_accum = 0.0
                    async for raw_delta, label, transport_used in cloud_client.stream_sanitized(
                        lane=kev_decision.route,
                        sanitized_payload=sanitized_payload,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    ):
                        if await _aborted():
                            return
                        streamed_live_cloud = True
                        cloud_engine_label = label
                        cloud_transport_used = transport_used
                        t_r = time.perf_counter()
                        safe_chunk = restorer.feed(raw_delta)
                        rehyd_accum += time.perf_counter() - t_r
                        if safe_chunk:
                            emitted_parts.append(safe_chunk)
                            yield _format_sse("token", {"delta": safe_chunk})
                    t_r = time.perf_counter()
                    tail = restorer.flush()
                    rehyd_accum += time.perf_counter() - t_r
                    if tail:
                        emitted_parts.append(tail)
                        yield _format_sse("token", {"delta": tail})
                    rehydrate_ms = int(round(rehyd_accum * 1000))
                    engine_used = f"{scrub_engine} -> {cloud_engine_label} -> local:fast-vault (<1ms)"
                    cloud_answer = "".join(emitted_parts)
                elif settings.MULTI_PROVIDER_FANOUT:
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
                fallback_triggered = True
                cloud_timeout_error = str(exc)
                bridge_diagnostic = exc.diagnostic
                cloud_transport_used = "cloud_timeout"
            cloud_ms = _ms_since(t_cloud)
            if await _aborted():
                return

            if streamed_live_cloud and not fallback_triggered:
                pass
            elif fallback_triggered or cloud_answer is None:
                if kev_decision.route == "CLOUD_HEAVY" and not request.force_local_fallback:
                    rehydrate_ms = 0
                    engine_used = f"timeout:{kev_decision.route}"
                    timeout_msg = (
                        f"**Cloud Heavy timed out** ({cloud_timeout_error or 'No response from cloud provider'}).\n\n"
                        f"- **Diagnostic:** `{bridge_diagnostic or 'cloud_timeout'}`\n"
                        "- **Why we stopped:** Refused to silently fall back to a tiny local model for a `CLOUD_HEAVY` task.\n"
                        "- **Next step:** Click **Retry Cloud**, check/switch your open cloud tab, or click **Force Local Anyway**."
                    )
                    yield _format_sse(
                        "error",
                        {
                            "error": cloud_timeout_error or "Cloud Heavy timed out",
                            "diagnostic": bridge_diagnostic or "cloud_timeout",
                        },
                    )
                    emitted_parts.append(timeout_msg)
                    yield _format_sse("token", {"delta": timeout_msg})
                else:
                    cloud_transport_used = "local_fallback"
                    fb_tier, _ = select_local_tier(
                        raw_user_prompt,
                        force_reason=(kev_decision.route == "CLOUD_HEAVY"),
                        memory_pressure=get_memory_pressure_level(),
                    )
                    _, fb_model, fb_tag = local_client.resolve_local_model(fb_tier)
                    yield _format_sse("stage", {"stage": "running_local", "detail": f"Falling back to {fb_model.split('/')[-1]}…"})
                    t_fb = time.perf_counter()
                    fb_text = await local_client.answer_locally(
                        conversation_messages=conversation_dicts,
                        local_context=mcp_result.context_text,
                        temperature=temperature,
                        max_tokens=min(max_tokens, 512) if is_cpu_under_pressure() else max_tokens,
                        local_tier=fb_tier,
                    )
                    rehydrate_ms = _ms_since(t_fb)
                    engine_used = f"{fb_tag}:{fb_model} (fallback from {kev_decision.route})"
                    emitted_parts.append(fb_text)
                    for chunk in _iter_readable_chunks(fb_text):
                        if await _aborted():
                            return
                        yield _format_sse("token", {"delta": chunk})
            else:
                yield _format_sse("stage", {"stage": "rehydrating", "detail": "Restoring private vault locally…"})
                t_rehyd = time.perf_counter()
                has_pdf_context = bool(mcp_result.chunks)
                used_fanout = cloud_engine_label.startswith("fanout[")
                if settings.SCRUB_MODE == "fast" or (not has_pdf_context and not used_fanout):
                    restorer = StreamingVaultRestorer(scrub_vault, lookbehind=32)
                    for raw_chunk in _iter_readable_chunks(cloud_answer):
                        if await _aborted():
                            return
                        safe_chunk = restorer.feed(raw_chunk)
                        if safe_chunk:
                            emitted_parts.append(safe_chunk)
                            yield _format_sse("token", {"delta": safe_chunk})
                        await asyncio.sleep(0)
                    tail = restorer.flush()
                    if tail:
                        emitted_parts.append(tail)
                        yield _format_sse("token", {"delta": tail})
                    engine_used = f"{scrub_engine} -> {cloud_engine_label} -> local:fast-vault (<1ms)"
                else:
                    vault_restored = fast_rehydrate_text(cloud_answer, scrub_vault)
                    async with local_inference_slot("local_rehydrate"):
                        merged_text = await local_client.rehydrate_response(
                            generic_cloud_answer=vault_restored,
                            raw_prompt=raw_user_prompt,
                            local_context=mcp_result.context_text,
                            temperature=temperature,
                            max_tokens=max_tokens,
                        )
                    emitted_parts.append(merged_text)
                    for chunk in _iter_readable_chunks(merged_text):
                        if await _aborted():
                            return
                        yield _format_sse("token", {"delta": chunk})
                    engine_used = f"{scrub_engine} -> {cloud_engine_label} -> local:{settings.LOCAL_LLM_MODEL}"
                rehydrate_ms = _ms_since(t_rehyd)

        final_answer = "".join(emitted_parts).strip()
        if active_vault:
            t_final_vault = time.perf_counter()
            final_answer = fast_rehydrate_text(final_answer, active_vault)
            rehydrate_ms += _ms_since(t_final_vault)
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
            peak_rss_mb=get_peak_rss_mb(),
            memory_pressure=get_memory_pressure_level(),
            subtask_split=subtask_split,
            latency_breakdown_ms=LatencyBreakdownMs(
                mcp=mcp_ms,
                kev_route=kev_ms,
                scrub=scrub_ms,
                cloud=cloud_ms,
                rehydrate=rehydrate_ms,
                total=total_ms,
            ),
        )

        done_response = ChatCompletionResponse(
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
        yield _format_sse("done", done_response.model_dump())

    except asyncio.CancelledError:
        logger.info("SSE stream cancelled by client disconnect; upstream generation halted.")
        raise
