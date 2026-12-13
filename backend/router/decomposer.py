"""Depth-1 JSON Subtask Decomposer & Resource-Aware DAG Runner.

Shifts Sandwich Gateway from prompt-level routing to a resource-aware Subtask DAG:
  1. Separates private/narrative branches (lane="local", 0 cloud tokens) from sterile
     technical sub-questions (lane="cloud") so NO personal context ("investor demo",
     "seed budget", "moving private repo") ever leaves the laptop.
  2. Caps recursion depth at 1 (max 4 leaf subtasks) with constrained JSON schema validation.
  3. Serializes local subtasks behind Semaphore(1) + macOS memory pressure while overlapping
     cloud I/O concurrently, recording Peak RSS (MB) and swap pageouts per run.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Literal

from config import estimate_tokens, settings
from engines.cloud_client import CloudWatchdogError, cloud_client
from engines.fast_scrubber import fast_rehydrate_text, fast_scrub_text
from engines.local_client import local_client, parse_llm_json
from engines.resource_guard import (
    get_memory_pressure_level,
    get_peak_rss_mb,
    get_swap_pageouts,
    local_inference_slot,
)

logger = logging.getLogger(__name__)

SubtaskLane = Literal["local", "cloud"]

MAX_LEAF_SUBTASKS = 4

DECOMPOSER_SYSTEM_PROMPT = """You are a strict JSON Subtask Decomposer for a local-first AI privacy gateway.
DO NOT ANSWER the user's question. ONLY emit a JSON object decomposing the request into 1 to 4 independent leaf subtasks.

RULES:
1. Context Separation: Move any personal story, business context ("investor demo", "seed budget", "board review", "private repo migration", secret hygiene) into a `lane: "local"` subtask OR drop it completely from `lane: "cloud"` subtasks.
2. Sterile Cloud Subtasks: Every `lane: "cloud"` `abstract_query` MUST be a standalone, neutral technical question with ZERO personal narrative, ZERO PII, and ZERO project/company names.
3. 100% Technical Anchor Preservation: Keep EVERY library/crate/framework name, API endpoint (`/v1/messages`), OS API (`AXUIElement`, `App Sandbox`), protocol (`Unix domain sockets vs. HTTP/2`), and hardware constraint (`8 GB M1`, `cosine similarity`) intact inside the relevant cloud `abstract_query`.
4. Output ONLY valid JSON matching this exact schema:
{
  "subtasks": [
    {
      "id": "t1",
      "lane": "local" | "cloud",
      "depends_on": [],
      "abstract_query": "sterile standalone query"
    }
  ]
}"""

# Narrative/business phrases that must NEVER leak into outbound cloud subtasks
_NARRATIVE_MARKERS = re.compile(
    r"\b(?:investor\s+demo|seed\s+budget|board\s+review|moving\s+(?:our\s+|a\s+)?private\s+repo|"
    r"porting\s+\[PROJECT_\d+\]|completely\s+swamped|sign-off|before\s+\[DATE_\d+\]|"
    r"escrow|staff\s+id|deploy\s+token|staging\s+vpc|seed\s+round|fundraising|"
    r"private\s+repo|secret\s+hygiene|commit(?:ting)?\s+secrets|"
    r"(?:geneva|zurich)\s+(?:compliance\s+)?(?:call|board\s+review)|call-prep(?:\s+checklist)?)\b",
    re.IGNORECASE,
)

_LOCAL_SUBTASK_HINTS = (
    "checklist", "call-prep", "email", "follow-up", "summarize", "summary", "migrate",
    "migration", "secret", "gitignore", "repo", "draft", "bullet", "board",
    "investor", "budget", "meeting", "notes", "compliance call", "slack", "slack message",
)

_CLOUD_SUBTASK_HINTS = (
    "architect", "architecture", "compare", "design", "rust", "tauri", "mlx",
    "axum", "tokio", "unix domain", "http/2", "sse", "axuielement", "sandbox",
    "tcc", "cosine similarity", "vector index", "kubernetes", "postgresql",
    "raft", "quorum", "wal", "pytorch", "fsdp", "distributed", "failover",
    "split-brain", "legal", "liability", "indemnity", "gdpr", "contract",
    "protocol", "latency", "concurrency", "lock-free", "memory pressure",
    "arcswap", "ahocorasick", "entitlements", "notarytool", "codesign",
    "hardened runtime", "finma", "fadp", "systemd", "ebpf",
    "tla+", "hotstuff", "byzantine", "zero-knowledge", "bft", "fastapi",
    "cryptographic", "state machine", "consensus", "invariants", "liveness",
    "session keys", "throughput", "trade-off",
)

# Extracts compact hardware/stack context phrases (e.g. "Rust + Tauri v2 + MLX", "8 GB M1")
_TECH_CONTEXT_RE = re.compile(
    r"(?:Rust\s*\+\s*Tauri\s*v\d+(?:\s*\+\s*MLX)?|8\s*GB\s*(?:M1|unified memory)[^.,;:\n]*|"
    r"macOS\s+Apple\s+Silicon|Kubernetes\s*\+\s*PostgreSQL\s*\d+(?:\s*\+\s*Redis\s*Streams)?|"
    r"PyTorch\s+FSDP2?)",
    re.IGNORECASE,
)


@dataclass
class Subtask:
    id: str
    lane: SubtaskLane
    abstract_query: str
    depends_on: list[str] = field(default_factory=list)


@dataclass
class SubtaskPlan:
    subtasks: list[Subtask]
    vault: dict[str, str]
    decomposer_engine: str
    entities_redacted: list[str] = field(default_factory=list)


@dataclass
class DagExecutionResult:
    final_answer: str
    plan: SubtaskPlan
    subtask_outputs: dict[str, str]
    cloud_tokens_sent: int
    local_subtasks_run: int
    cloud_subtasks_run: int
    peak_rss_mb: float
    max_memory_pressure: int
    swap_pageouts_delta: int
    decompose_ms: int
    execute_ms: int
    merge_ms: int


def _strip_narrative_clauses(text: str) -> str:
    """Remove personal narrative sentences/clauses while keeping technical clauses intact."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
    kept: list[str] = []
    for sent in sentences:
        # Drop sentences dominated by personal narrative & vaulted PII with no heavy tech anchors
        has_narrative = bool(_NARRATIVE_MARKERS.search(sent))
        has_placeholders = bool(re.search(r"\[(?:PERSON|EMAIL|PHONE|IBAN|SECRET|REPO_URL|REF_ID|AMOUNT|DATE|ORG|PROJECT|CIDR)_\d+\]", sent))
        has_heavy_tech = any(h in sent.lower() for h in _CLOUD_SUBTASK_HINTS)

        if has_narrative and not has_heavy_tech:
            continue
        if has_placeholders and not has_heavy_tech:
            continue

        # If a sentence mixes narrative preamble + technical clause separated by ":" or "—", keep technical tail
        if has_narrative or has_placeholders:
            if ":" in sent:
                tail = sent.split(":", 1)[1].strip()
                if tail and any(h in tail.lower() for h in _CLOUD_SUBTASK_HINTS):
                    kept.append(tail)
                    continue
            # Strip leftover placeholder tokens and narrative phrases inline
            cleaned = _NARRATIVE_MARKERS.sub("", sent)
            cleaned = re.sub(r"\([^)]*\[(?:PERSON|EMAIL|PHONE|IBAN|SECRET|REPO_URL|REF_ID|AMOUNT|DATE|ORG|PROJECT|CIDR)_\d+\][^)]*\)", "", cleaned)
            cleaned = re.sub(r"\[(?:PERSON|EMAIL|PHONE|IBAN|SECRET|REPO_URL|REF_ID|AMOUNT|DATE|ORG|PROJECT|CIDR)_\d+\]", "", cleaned)
            cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,;:-—")
            if cleaned and len(cleaned.split()) >= 4:
                kept.append(cleaned)
        else:
            kept.append(sent)

    return " ".join(kept).strip()


def _extract_tech_anchors(text: str) -> list[str]:
    """Extract high-signal technical anchors (APIs, paths, crates, hardware specs) for verification."""
    anchors: set[str] = set()
    for pat in (
        r"/v\d+/[A-Za-z0-9_/-]+",
        r"\b[A-Z]{2,}[A-Za-z0-9]*[a-z][A-Za-z0-9]*\b",  # AXUIElement, NSPanel
        r"\b[a-z0-9_]+::[a-z0-9_:]+\b",                 # tokio::net::UnixStream
        r"\b[a-z0-9_-]+/[a-z0-9_-]+\b",                 # axum/tokio, HTTP/2
        r"\b\d+\s*GB\b",                                # 8 GB
    ):
        for match in re.findall(pat, text):
            if not match.startswith("[") and len(match) >= 3:
                anchors.add(match)
    return sorted(anchors)


def _classify_subtask_lane(text: str) -> SubtaskLane:
    lower = text.lower()
    cloud_score = sum(1 for h in _CLOUD_SUBTASK_HINTS if h in lower)
    local_score = sum(1 for h in _LOCAL_SUBTASK_HINTS if h in lower)
    if cloud_score >= 1 and cloud_score >= local_score:
        return "cloud"
    return "local"


def _deterministic_decompose(scrubbed_prompt: str, raw_prompt: str) -> list[Subtask]:
    """Fast <1ms structural depth-1 decomposer that strictly separates narrative from tech specs."""
    subtasks: list[Subtask] = []

    # Extract shared compact technical stack/hardware header (never personal narrative)
    tech_headers = list(dict.fromkeys(_TECH_CONTEXT_RE.findall(scrubbed_prompt)))
    stack_prefix = f"Target stack/hardware: {', '.join(tech_headers)}. " if tech_headers else ""

    # Detect if prompt has private narrative / repo / secret-hygiene context -> local subtask t0
    has_private_narrative = bool(_NARRATIVE_MARKERS.search(scrubbed_prompt)) or bool(
        re.search(r"\[(?:SECRET|REPO_URL|IBAN)_\d+\]", scrubbed_prompt)
    )
    if has_private_narrative and any(
        w in raw_prompt.lower()
        for w in ("repo", "migrate", "porting", "secret", "board", "investor", "summary", "checklist", "call-prep", "compliance call")
    ):
        subtasks.append(
            Subtask(
                id="t0",
                lane="local",
                abstract_query=(
                    "Provide a brief on-device privacy & operational checklist for the user's "
                    "private context (secrets hygiene, redaction boundaries, and stakeholder summary)."
                ),
            )
        )

    # Split numbered sections: "1. ... 2. ... 3. ..." OR "(1) ... (2) ... (3) ..."
    parts = re.split(r"(?:^|\n|\s)(?=(?:\d+\.\s+|\(\d+\)\s+))", scrubbed_prompt)
    parts = [p.strip() for p in parts if p.strip()]
    numbered_items = [p for p in parts if re.match(r"^(?:\d+\.\s+|\(\d+\)\s+)", p)]

    if len(numbered_items) >= 2:
        max_items = MAX_LEAF_SUBTASKS - len(subtasks)
        for idx, item in enumerate(numbered_items[:max_items], start=1):
            clean_item = re.sub(r"^(?:\d+\.\s+|\(\d+\)\s+)", "", item).strip()
            lane = _classify_subtask_lane(clean_item)
            if lane == "cloud":
                sterile = _strip_narrative_clauses(clean_item) or clean_item
                query = f"{stack_prefix}{sterile}".strip()
            else:
                query = clean_item
            subtasks.append(Subtask(id=f"t{idx}", lane=lane, abstract_query=query))
        return subtasks

    # Non-numbered prompt: single sterile cloud or local subtask
    lane = _classify_subtask_lane(scrubbed_prompt)
    if lane == "cloud":
        sterile = _strip_narrative_clauses(scrubbed_prompt)
        query = f"{stack_prefix}{sterile}".strip() if sterile else scrubbed_prompt
    else:
        query = scrubbed_prompt

    subtasks.append(Subtask(id="t1", lane=lane, abstract_query=query))
    return subtasks[:MAX_LEAF_SUBTASKS]


def _normalize_subtask_lane(raw_lane: Any, query: str) -> SubtaskLane:
    """Normalize LLM lane strings and enforce heuristic promotion for heavy technical subtasks."""
    val = str(raw_lane or "").strip().lower()
    if val in ("cloud", "cloud_fast", "cloud_heavy", "remote", "external", "api"):
        lane: SubtaskLane = "cloud"
    elif val in ("local", "local_only", "on_device", "device"):
        lane = "local"
    else:
        lane = _classify_subtask_lane(query)

    # Prevent a tiny 1.5B planner from downgrading clearly heavy engineering/proof/legal subtasks to local
    if lane == "local" and _classify_subtask_lane(query) == "cloud":
        lower = query.lower()
        cloud_hits = sum(1 for h in _CLOUD_SUBTASK_HINTS if h in lower)
        local_hits = sum(1 for h in _LOCAL_SUBTASK_HINTS if h in lower)
        if cloud_hits >= 2 and local_hits == 0:
            lane = "cloud"
    return lane


def _validate_llm_subtasks(
    parsed: dict[str, Any] | None,
    required_anchors: list[str],
    parent_route: str = "CLOUD_HEAVY",
) -> list[Subtask] | None:
    """Validate constrained JSON output from local LLM decomposer; enforce CLOUD_HEAVY contract."""
    if not parsed or not isinstance(parsed.get("subtasks"), list):
        return None

    validated: list[Subtask] = []
    for idx, raw in enumerate(parsed["subtasks"][:MAX_LEAF_SUBTASKS], start=1):
        if not isinstance(raw, dict):
            continue
        query = str(raw.get("abstract_query", "")).strip()
        if not query:
            continue
        lane = _normalize_subtask_lane(raw.get("lane"), query)
        # Reject if cloud subtask leaked personal narrative markers
        if lane == "cloud" and _NARRATIVE_MARKERS.search(query):
            return None
        deps = raw.get("depends_on", [])
        if not isinstance(deps, list):
            deps = []
        validated.append(
            Subtask(
                id=str(raw.get("id") or f"t{idx}"),
                lane=lane,
                abstract_query=query,
                depends_on=[str(d) for d in deps],
            )
        )

    if not validated:
        return None

    # Router -> DAG Escalation Contract: if top-level router classified CLOUD_HEAVY,
    # never accept a 0-cloud (0C / NL) plan from a tiny 1.5B planner.
    cloud_subtasks = [st for st in validated if st.lane == "cloud"]
    if parent_route == "CLOUD_HEAVY" and not cloud_subtasks:
        logger.info(
            "LLM decomposer returned 0 cloud subtasks for CLOUD_HEAVY prompt; falling back to deterministic DAG."
        )
        return None

    # Ensure technical anchors survived into the decomposed cloud subtasks
    cloud_blob = " ".join(st.abstract_query for st in cloud_subtasks)
    if cloud_blob and required_anchors:
        missing = [a for a in required_anchors if a not in cloud_blob]
        if len(missing) > max(1, len(required_anchors) // 3):
            logger.info("LLM decomposer dropped technical anchors %s; falling back to deterministic DAG.", missing[:4])
            return None

    return validated


async def decompose_prompt(
    raw_prompt: str,
    local_context: str = "",
    use_llm: bool = True,
    custom_terms: dict[str, str] | list[str] | None = None,
    parent_route: str = "CLOUD_HEAVY",
) -> SubtaskPlan:
    """Decompose a complex prompt into depth-1 local/cloud subtasks with strict privacy isolation."""
    scrub = fast_scrub_text(
        raw_prompt=raw_prompt,
        local_context=local_context,
        custom_terms=custom_terms,
    )
    anchors = _extract_tech_anchors(scrub.sanitized_text)

    if use_llm and settings.SCRUB_MODE != "fast":
        try:
            async with local_inference_slot("json_decomposer"):
                raw_json = await local_client.chat_completion(
                    messages=[
                        {"role": "system", "content": DECOMPOSER_SYSTEM_PROMPT},
                        {"role": "user", "content": scrub.sanitized_text},
                    ],
                    temperature=0.0,
                    max_tokens=320,
                    json_mode=True,
                )
            parsed = parse_llm_json(raw_json)
            validated = _validate_llm_subtasks(parsed, anchors, parent_route=parent_route)
            if validated:
                # Re-scrub every cloud subtask as a final zero-leak belt
                for st in validated:
                    if st.lane == "cloud":
                        st.abstract_query = fast_scrub_text(
                            st.abstract_query, custom_terms=custom_terms
                        ).sanitized_text
                return SubtaskPlan(
                    subtasks=validated,
                    vault=scrub.vault,
                    decomposer_engine=f"local-json:{settings.LOCAL_LLM_MODEL}",
                    entities_redacted=scrub.entities_redacted,
                )
        except Exception as exc:
            logger.debug("LLM JSON decomposer unavailable (%s); using <1ms deterministic DAG.", exc)

    subtasks = _deterministic_decompose(scrub.sanitized_text, raw_prompt)
    return SubtaskPlan(
        subtasks=subtasks,
        vault=scrub.vault,
        decomposer_engine="deterministic-dag (<1ms)",
        entities_redacted=scrub.entities_redacted,
    )


def build_batched_cloud_prompt(cloud_tasks: list[Subtask]) -> str:
    """Combine all cloud subtasks from a DAG into ONE structured prompt.

    Prevents multiple concurrent jobs from colliding on a shared browser tab (e.g. Gemini)
    while instructing the cloud model to answer each subtask in strict order.
    """
    if not cloud_tasks:
        return ""
    if len(cloud_tasks) == 1:
        return cloud_tasks[0].abstract_query

    lines = [
        "Answer each of the following independent technical parts in strict order.",
        "Begin each part with its exact Markdown heading (`### [t1]`, `### [t2]`, etc.):",
        "",
    ]
    for st in cloud_tasks:
        lines.append(f"### [{st.id}]")
        lines.append(st.abstract_query)
        lines.append("")
    return "\n".join(lines).strip()


def parse_batched_cloud_response(
    response_text: str,
    cloud_tasks: list[Subtask],
) -> dict[str, str]:
    """Split a batched cloud response back into per-subtask bodies by `### [tN]` headers."""
    if not cloud_tasks:
        return {}
    clean = (response_text or "").strip()
    if len(cloud_tasks) == 1:
        return {cloud_tasks[0].id: clean}

    id_pattern = "|".join(re.escape(st.id) for st in cloud_tasks)
    header_re = re.compile(
        rf"(?mi)^\s*(?:#{{1,6}}\s*|\*\*\s*)?\[({id_pattern})\](?:\s*\*\*)?\s*:?\s*$"
    )
    matches = list(header_re.finditer(clean))
    if not matches:
        # Model answered as one unified block without explicit [tN] tags — avoid duplicating it
        return {cloud_tasks[0].id: clean}

    sections: dict[str, str] = {}
    for idx, match in enumerate(matches):
        st_id = match.group(1)
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(clean)
        body = clean[start:end].strip()
        if body:
            sections[st_id] = body
    return sections


def format_subtask_heading(st: Subtask, order_index: int) -> str:
    """Return a clean user-facing Markdown heading (no raw `[t1 · bridge:gemini]` clutter)."""
    lower = st.abstract_query.lower()
    if st.id == "t0" or "privacy & operational checklist" in lower or "call-prep" in lower:
        return "### Privacy & Operational Checklist"
    if st.lane == "local" and any(
        k in lower for k in ("summary", "executive", "slack", "email", "draft", "checklist")
    ):
        return "### Summary & Action Items"
    return f"### Part {order_index}"


async def execute_subtask_dag(
    raw_prompt: str,
    local_context: str = "",
    temperature: float = 0.2,
    max_tokens: int = 1024,
    use_llm_decomposer: bool = True,
    custom_terms: dict[str, str] | list[str] | None = None,
) -> DagExecutionResult:
    """Decompose prompt and execute ONE batched cloud job + local subtasks behind Semaphore(1)."""
    swap_before = get_swap_pageouts()
    max_pressure = get_memory_pressure_level()

    t_dec = time.perf_counter()
    plan = await decompose_prompt(
        raw_prompt=raw_prompt,
        local_context=local_context,
        use_llm=use_llm_decomposer,
        custom_terms=custom_terms,
    )
    decompose_ms = int(round((time.perf_counter() - t_dec) * 1000))
    max_pressure = max(max_pressure, get_memory_pressure_level())

    local_tasks = [st for st in plan.subtasks if st.lane == "local"]
    cloud_tasks = [st for st in plan.subtasks if st.lane == "cloud"]
    batched_cloud_prompt = build_batched_cloud_prompt(cloud_tasks)
    cloud_tokens_sent = estimate_tokens(batched_cloud_prompt) if cloud_tasks else 0

    t_exec = time.perf_counter()
    outputs: dict[str, str] = {}

    async def _run_batched_cloud() -> dict[str, str]:
        if not cloud_tasks:
            return {}
        try:
            if settings.MULTI_PROVIDER_FANOUT:
                ans, _, _ = await cloud_client.complete_fanout(
                    lane="CLOUD_HEAVY",
                    sanitized_payload=batched_cloud_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            else:
                ans, _, _ = await cloud_client.complete_sanitized(
                    lane="CLOUD_HEAVY",
                    sanitized_payload=batched_cloud_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            return parse_batched_cloud_response(ans, cloud_tasks)
        except CloudWatchdogError as exc:
            return {cloud_tasks[0].id: f"Cloud request timed out: {exc}"}

    # 1. Fire ONE batched cloud job (network I/O — zero tab collisions)
    cloud_task_fut = asyncio.create_task(_run_batched_cloud()) if cloud_tasks else None

    # 2. Execute local subtasks strictly sequentially behind Semaphore(1) + memory pressure gate
    for st in local_tasks:
        async with local_inference_slot(f"dag_local_{st.id}"):
            max_pressure = max(max_pressure, get_memory_pressure_level())
            ans = await local_client.answer_locally(
                conversation_messages=[{"role": "user", "content": st.abstract_query}],
                local_context=local_context,
                temperature=temperature,
                max_tokens=min(max_tokens, 384),
            )
            outputs[st.id] = ans.strip()

    # 3. Await the single batched cloud job
    if cloud_task_fut is not None:
        cloud_sections = await cloud_task_fut
        outputs.update(cloud_sections)

    execute_ms = int(round((time.perf_counter() - t_exec) * 1000))
    max_pressure = max(max_pressure, get_memory_pressure_level())

    # 4. Deterministic <1ms strict-order assembly (t1 -> t2 -> t3 -> t4) + vault restoration
    t_merge = time.perf_counter()
    ordered_sections: list[str] = []
    for idx, st in enumerate(plan.subtasks, start=1):
        body = outputs.get(st.id, "").strip()
        if not body:
            continue
        heading = format_subtask_heading(st, idx)
        ordered_sections.append(f"{heading}\n\n{body}")
    merged = fast_rehydrate_text("\n\n---\n\n".join(ordered_sections), plan.vault)
    merge_ms = int(round((time.perf_counter() - t_merge) * 1000))

    peak_rss_mb = get_peak_rss_mb()
    swap_delta = max(0, get_swap_pageouts() - swap_before)

    return DagExecutionResult(
        final_answer=merged,
        plan=plan,
        subtask_outputs=outputs,
        cloud_tokens_sent=cloud_tokens_sent,
        local_subtasks_run=len(local_tasks),
        cloud_subtasks_run=len(cloud_tasks),
        peak_rss_mb=peak_rss_mb,
        max_memory_pressure=max_pressure,
        swap_pageouts_delta=swap_delta,
        decompose_ms=decompose_ms,
        execute_ms=execute_ms,
        merge_ms=merge_ms,
    )
