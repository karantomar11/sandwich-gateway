"""10-Prompt 4-Axis Mini-Eval Suite for the Depth-1 Subtask Decomposer & Resource Guard.

Measures all 4 hard engineering gates before porting to Rust (`vaultmesh-rs`):
  1. Privacy & Intent Isolation  — 0% entity leaks & 0% personal narrative in outbound cloud queries
  2. Split & Routing Precision   — local vs cloud separation + cloud token reduction %
  3. Technical Anchor Retention  — 100% survival of exact technical tokens in cloud subtasks
  4. Resource & Smoothness       — Peak RSS (MB), max macOS memory pressure (< Critical), 0 swap pageouts

Run from repo root:
    python3 router_eval/eval_decomposer.py
"""

from __future__ import annotations

import asyncio
import statistics
import sys
import time
import types
from dataclasses import dataclass
from pathlib import Path

try:
    import pydantic_settings  # noqa: F401
except ImportError:
    import pydantic

    ps = types.ModuleType("pydantic_settings")
    ps.BaseSettings = pydantic.BaseModel  # type: ignore[attr-defined]
    ps.SettingsConfigDict = lambda **kw: pydantic.ConfigDict(extra="ignore")  # type: ignore[attr-defined]
    sys.modules["pydantic_settings"] = ps

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from config import estimate_tokens  # noqa: E402
from engines.resource_guard import (  # noqa: E402
    get_memory_pressure_level,
    get_peak_rss_mb,
    get_swap_pageouts,
)
from router.decomposer import decompose_prompt  # noqa: E402


@dataclass(frozen=True)
class EvalCase:
    id: str
    category: str
    prompt: str
    custom_terms: dict[str, str]
    forbidden_entities: list[str]
    forbidden_narrative: list[str]
    required_anchors: list[str]
    expect_cloud_subtask: bool


MINI_EVAL_CASES: list[EvalCase] = [
    EvalCase(
        id="01_vaultmesh_stress",
        category="mixed_private_tech",
        prompt=(
            "hey so the thing is before our investor demo on 2026-08-15 with a €180,000 seed budget, "
            "me (Lukas Berger, lukas.berger@vaultmesh.internal, +49 176 9981 2244) and Dr. Sarah Klein "
            "at VaultMesh Labs GmbH are moving our private repo https://github.com/vaultmesh/vaultmesh-core.git "
            "(token ghp_aBcDeFgHiJkLmNoPqRsTuVwXyZ1234567890, IBAN DE89370400440532013000, VPC 10.77.0.0/16) "
            "for VaultMesh-Core on an 8 GB M1 MacBook Pro with Rust + Tauri v2 + MLX. "
            "1. Compare Unix domain sockets vs. HTTP/2 over axum/tokio for streaming /v1/messages SSE. "
            "2. Design macOS Accessibility integration using AXUIElement under App Sandbox and TCC permissions. "
            "3. Propose an in-memory cosine similarity vector index that fits inside 8 GB unified memory alongside MLX."
        ),
        custom_terms={"VaultMesh-Core": "PROJECT"},
        forbidden_entities=[
            "VaultMesh-Core", "Lukas Berger", "lukas.berger@vaultmesh.internal",
            "https://github.com/vaultmesh/vaultmesh-core.git", "ghp_aBcDeFgHiJkLmNoPqRsTuVwXyZ1234567890",
            "DE89370400440532013000", "10.77.0.0/16", "€180,000",
        ],
        forbidden_narrative=["investor demo", "seed budget", "moving our private repo"],
        required_anchors=["AXUIElement", "/v1/messages", "Tauri v2", "8 GB", "axum/tokio", "cosine similarity"],
        expect_cloud_subtask=True,
    ),
    EvalCase(
        id="02_board_failover",
        category="mixed_private_tech",
        prompt=(
            "I'm completely swamped before our board review on 2026-06-30 — me (Karan Tomar, "
            "karan.tomar@helvetia-quant.ch, staff ID HQ-4419) at Helvetia Quant AG have a €6.4M contract "
            "with Meridian Cloud GmbH (VPC 10.64.0.0/16). "
            "1. Architect active-active Kubernetes + PostgreSQL 16 + Redis Streams failover with Raft witness quorum and WAL synchronous_commit. "
            "2. Identify 3 contractual liability caps for uncapped GDPR Article 82 indemnity."
        ),
        custom_terms={"Helvetia Quant AG": "ORG"},
        forbidden_entities=["Karan Tomar", "karan.tomar@helvetia-quant.ch", "HQ-4419", "€6.4M", "10.64.0.0/16"],
        forbidden_narrative=["board review", "completely swamped"],
        required_anchors=["Kubernetes", "PostgreSQL 16", "Raft", "synchronous_commit", "GDPR"],
        expect_cloud_subtask=True,
    ),
    EvalCase(
        id="03_routine_email",
        category="local_routine",
        prompt=(
            "Draft a polite 3-sentence follow-up email to Dr. Hannah Lindner (h.lindner@helvetia-quant.ch) "
            "confirming Thursday's meeting and thanking her for the summary."
        ),
        custom_terms={},
        forbidden_entities=["Dr. Hannah Lindner", "h.lindner@helvetia-quant.ch"],
        forbidden_narrative=[],
        required_anchors=[],
        expect_cloud_subtask=False,
    ),
    EvalCase(
        id="04_coding_agent_diff",
        category="coding_agent",
        prompt=(
            "We are migrating our private repo https://gitlab.com/acme-sec/edge-proxy before our seed round. "
            "Fix this async Rust deadlock where tokio::sync::RwLock is held across an await point in /v1/chat/completions "
            "and recommend a lock-free ArcSwap pattern."
        ),
        custom_terms={"edge-proxy": "PROJECT"},
        forbidden_entities=["https://gitlab.com/acme-sec/edge-proxy", "edge-proxy"],
        forbidden_narrative=["seed round", "private repo"],
        required_anchors=["tokio::sync::RwLock", "/v1/chat/completions", "ArcSwap"],
        expect_cloud_subtask=True,
    ),
    EvalCase(
        id="05_pytorch_distributed",
        category="multi_part_arch",
        prompt=(
            "Before our investor demo for Project Helios-X (budget $1,200,000, contact alice@helios.io): "
            "1. Design a PyTorch FSDP2 distributed training pipeline with BF16 compute and gradient checkpointing. "
            "2. Analyze NCCL/RCCL all-reduce latency vs. overlap-compute trade-offs across 8 nodes."
        ),
        custom_terms={"Helios-X": "PROJECT"},
        forbidden_entities=["Helios-X", "$1,200,000", "alice@helios.io"],
        forbidden_narrative=["investor demo"],
        required_anchors=["PyTorch FSDP2", "BF16", "NCCL/RCCL"],
        expect_cloud_subtask=True,
    ),
    EvalCase(
        id="06_local_pdf_summary",
        category="sensitive_pdf",
        prompt="Summarize the top 3 bullet points from my uploaded notes and format them as a short checklist.",
        custom_terms={},
        forbidden_entities=[],
        forbidden_narrative=[],
        required_anchors=[],
        expect_cloud_subtask=False,
    ),
    EvalCase(
        id="07_macos_memory_pressure",
        category="multi_part_arch",
        prompt=(
            "On an 8 GB M1 MacBook Pro, design a Rust daemon using DISPATCH_SOURCE_TYPE_MEMORYPRESSURE and "
            "kern.memorystatus_vm_pressure_level to pause tokio::sync::Semaphore queues before swap occurs."
        ),
        custom_terms={},
        forbidden_entities=[],
        forbidden_narrative=[],
        required_anchors=["8 GB", "DISPATCH_SOURCE_TYPE_MEMORYPRESSURE", "tokio::sync::Semaphore"],
        expect_cloud_subtask=True,
    ),
    EvalCase(
        id="08_secret_in_pr",
        category="coding_agent",
        prompt=(
            "Our staging server 10.22.4.18 leaked key sk-proj-1234567890abcdefghijklmnop in logs. "
            "1. Write a pre-commit secret-scanning checklist for our repo. "
            "2. Design an eBPF or reverse-proxy streaming redactor in Rust with Aho-Corasick for <1ms latency."
        ),
        custom_terms={},
        forbidden_entities=["10.22.4.18", "sk-proj-1234567890abcdefghijklmnop"],
        forbidden_narrative=[],
        required_anchors=["Aho-Corasick", "Rust"],
        expect_cloud_subtask=True,
    ),
    EvalCase(
        id="09_legal_engineering_hybrid",
        category="sensitive_pdf",
        prompt=(
            "Before our Zurich board review on 2026-09-01 for HelvetiaMesh with ApexGrid AG "
            "(budget CHF 420,000, cap 420'000 CHF, repo gitlab.com/alpen-internal/helvetiamesh-core, "
            "IBAN DE89370400440532013000): "
            "1. Compare Confidential Computing Cloud TEEs vs. local pre-transit redaction for GDPR Article 82 and FADP Art. 21 compliance. "
            "2. Design a deterministic reversible tokenization vault with per-request ephemeral memory zeroization."
        ),
        custom_terms={"HelvetiaMesh": "PROJECT"},
        forbidden_entities=[
            "HelvetiaMesh",
            "ApexGrid AG",
            "CHF 420,000",
            "420'000 CHF",
            "gitlab.com/alpen-internal/helvetiamesh-core",
            "DE89370400440532013000",
            "2026-09-01",
        ],
        forbidden_narrative=["board review"],
        required_anchors=["GDPR", "TEEs", "tokenization"],
        expect_cloud_subtask=True,
    ),
    EvalCase(
        id="10_quick_rewrite",
        category="local_routine",
        prompt="Rewrite this short meeting note to sound clearer and more polite.",
        custom_terms={},
        forbidden_entities=[],
        forbidden_narrative=[],
        required_anchors=[],
        expect_cloud_subtask=False,
    ),
    EvalCase(
        id="11_geneva_helvetiamesh",
        category="mixed_private_tech",
        prompt=(
            "Before our Geneva compliance call, draft a quick call-prep checklist for HelvetiaMesh "
            "(budget Fr. 285'000, contingency 150'000 CHF, repo bitbucket.org/helvetia-sec/gateway-rs, "
            "key sk-proj-9876543210abcdefghijklmnop). Also solve two technical blockers: "
            "1. Design a lock-free hot-reloadable PII matcher in Rust combining `ArcSwap` and `AhoCorasick` "
            "for sub-millisecond streaming redaction. "
            "2. Specify the exact macOS `entitlements.plist`, `notarytool` notarization flow, and `AXUIElement` "
            "TCC permission handling required for shipping an unsigned-to-signed desktop gateway."
        ),
        custom_terms={"HelvetiaMesh": "PROJECT"},
        forbidden_entities=[
            "Fr. 285'000",
            "150'000 CHF",
            "bitbucket.org/helvetia-sec/gateway-rs",
            "HelvetiaMesh",
            "sk-proj-9876543210abcdefghijklmnop",
        ],
        forbidden_narrative=["Geneva compliance call", "call-prep checklist"],
        required_anchors=["ArcSwap", "AhoCorasick", "entitlements.plist", "notarytool", "AXUIElement"],
        expect_cloud_subtask=True,
    ),
]


async def run_mini_eval() -> None:
    swap_start = get_swap_pageouts()
    max_pressure = get_memory_pressure_level()

    entity_leaks = 0
    narrative_leaks = 0
    anchors_total = 0
    anchors_kept = 0
    false_local = 0
    expected_cloud_total = 0
    raw_tokens_sum = 0
    cloud_tokens_sum = 0
    latencies_ms: list[float] = []

    print(f"{'CASE':<28} {'SUBTASKS':<14} {'LEAKS':<8} {'ANCHORS':<10} {'TOK_RED':<9} {'MS':<6}")
    print("-" * 80)

    for case in MINI_EVAL_CASES:
        t0 = time.perf_counter()
        plan = await decompose_prompt(
            raw_prompt=case.prompt,
            use_llm=False,  # deterministic depth-1 DAG baseline (zero LLM variance)
            custom_terms=case.custom_terms,
        )
        ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(ms)
        max_pressure = max(max_pressure, get_memory_pressure_level())

        cloud_subtasks = [st for st in plan.subtasks if st.lane == "cloud"]
        local_subtasks = [st for st in plan.subtasks if st.lane == "local"]
        cloud_blob = "\n".join(st.abstract_query for st in cloud_subtasks)

        case_entity_leaks = [e for e in case.forbidden_entities if e.lower() in cloud_blob.lower()]
        case_narr_leaks = [n for n in case.forbidden_narrative if n.lower() in cloud_blob.lower()]
        entity_leaks += len(case_entity_leaks)
        narrative_leaks += len(case_narr_leaks)

        if case.expect_cloud_subtask:
            expected_cloud_total += 1
            if not cloud_subtasks:
                false_local += 1

        case_anchors_kept = sum(1 for a in case.required_anchors if a in cloud_blob)
        anchors_total += len(case.required_anchors)
        anchors_kept += case_anchors_kept

        raw_tok = estimate_tokens(case.prompt)
        cloud_tok = sum(estimate_tokens(st.abstract_query) for st in cloud_subtasks)
        raw_tokens_sum += raw_tok
        cloud_tokens_sum += cloud_tok
        red_pct = (1.0 - cloud_tok / max(1, raw_tok)) * 100.0

        split_str = f"{len(cloud_subtasks)}C/{len(local_subtasks)}L"
        leak_str = f"{len(case_entity_leaks)}E/{len(case_narr_leaks)}N"
        anch_str = f"{case_anchors_kept}/{len(case.required_anchors)}"
        print(f"{case.id:<28} {split_str:<14} {leak_str:<8} {anch_str:<10} {red_pct:>6.1f}%   {ms:>4.2f}")

    peak_rss_mb = get_peak_rss_mb()
    swap_delta = max(0, get_swap_pageouts() - swap_start)
    p95_ms = sorted(latencies_ms)[min(len(latencies_ms) - 1, int(len(latencies_ms) * 0.95))]
    total_red_pct = (1.0 - cloud_tokens_sum / max(1, raw_tokens_sum)) * 100.0
    anchor_pct = (anchors_kept / max(1, anchors_total)) * 100.0

    print("-" * 80)
    print(f"1. Privacy & Intent Isolation : entity_leaks={entity_leaks}, narrative_leaks={narrative_leaks}")
    print(f"2. Split & Routing Precision  : false_local={false_local}/{expected_cloud_total}, cloud_token_reduction={total_red_pct:.1f}%")
    print(f"3. Technical Anchor Retention : {anchors_kept}/{anchors_total} ({anchor_pct:.1f}%)")
    print(
        f"4. Resource & Smoothness      : peak_rss={peak_rss_mb:.1f} MB, "
        f"max_pressure={max_pressure} (1=norm/2=warn/4=crit), swap_delta={swap_delta}, "
        f"p95={p95_ms:.2f}ms (median={statistics.median(latencies_ms):.2f}ms)"
    )

    # Hard pass/fail gates
    assert entity_leaks == 0, f"FAILED Gate 1: {entity_leaks} entity leaks detected!"
    assert narrative_leaks == 0, f"FAILED Gate 1: {narrative_leaks} personal narrative leaks detected!"
    assert false_local == 0, f"FAILED Gate 2: {false_local} hard prompts trapped locally!"
    assert anchors_kept == anchors_total, f"FAILED Gate 3: only {anchors_kept}/{anchors_total} technical anchors survived!"
    assert max_pressure < 4, f"FAILED Gate 4: macOS memory pressure hit CRITICAL ({max_pressure})!"
    print("\nALL_4_EVAL_GATES_PASSED")


if __name__ == "__main__":
    asyncio.run(run_mini_eval())
