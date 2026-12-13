"""Regression tests for Bug 1 (0cloud+3local downgrade) and Bug 2 (unrestored local DAG vault).

Run from repo root:
    python3 router_eval/test_dag_bugs.py
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
import types
from pathlib import Path
from unittest.mock import AsyncMock, patch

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

from fastapi.testclient import TestClient  # noqa: E402

from config import settings  # noqa: E402
from engines.fast_scrubber import _RUNTIME_CUSTOM_TERMS, fast_scrub_text  # noqa: E402
from main import app  # noqa: E402
from router.decomposer import Subtask, SubtaskPlan, decompose_prompt  # noqa: E402
from schemas import KevDecision  # noqa: E402


HYBRID_PROMPT = (
    "For Helvetia Clearing AG (contact: Dr. Martin Keller, m.keller@helvetia-clearing.ch, "
    "budget CHF 18,500,000, repo git.helvetia-clearing.ch/core/bft-vault): "
    "1. Architect a FastAPI + PostgreSQL 16 zero-downtime failover service with FINMA & GDPR Article 82 audit invariants. "
    "2. Draft a short Slack message letting the team know the standup moved to 10:30."
)

BFT_PARENTHESIZED_PROMPT = (
    "Architect a formal zero-knowledge proof protocol and distributed consensus state machine for "
    "Helvetia Clearing AG (contact: Dr. Martin Keller, m.keller@helvetia-clearing.ch, settlement account "
    "IBAN CH93 0076 2011 6238 5295 7, daily liquidity cap CHF 18,500,000) to guarantee Byzantine fault "
    "tolerance across 7 active-active Citrix RDS nodes under asynchronous network partitions. Provide: "
    "(1) a formal safety and liveness proof sketch using TLA+ invariants, "
    "(2) an exact cryptographic message-flow sequence showing how session keys are rotated without a trusted coordinator, and "
    "(3) a quantitative latency-vs-throughput trade-off analysis comparing HotStuff vs. Raft for our internal repo at git.helvetia-clearing.ch/core/bft-vault."
)


async def _test_bug1_hybrid_prompt_never_downgrades_to_0cloud() -> None:
    """Even if 1.5B planner outputs lane='local' for every subtask or 'cloud_heavy', heavy task MUST route to cloud."""
    orig_mode = settings.SCRUB_MODE
    try:
        settings.SCRUB_MODE = "hybrid"

        # Case A: 1.5B planner labels EVERY subtask as "local"
        all_local_json = json.dumps(
            {
                "subtasks": [
                    {
                        "id": "t1",
                        "lane": "local",
                        "depends_on": [],
                        "abstract_query": "Architect a FastAPI + PostgreSQL 16 zero-downtime failover service with FINMA & GDPR Article 82 audit invariants.",
                    },
                    {
                        "id": "t2",
                        "lane": "local",
                        "depends_on": [],
                        "abstract_query": "Draft a short Slack message letting the team know standup moved to 10:30.",
                    },
                ]
            }
        )
        with patch("router.decomposer.local_client.chat_completion", new=AsyncMock(return_value=all_local_json)):
            plan_a = await decompose_prompt(HYBRID_PROMPT, use_llm=True, parent_route="CLOUD_HEAVY")

        cloud_a = [st for st in plan_a.subtasks if st.lane == "cloud"]
        local_a = [st for st in plan_a.subtasks if st.lane == "local"]
        assert len(cloud_a) >= 1, f"Expected >=1 cloud subtask, got {plan_a.subtasks}"
        assert len(local_a) >= 1, f"Expected >=1 local subtask for Slack message, got {plan_a.subtasks}"
        cloud_blob_a = "\n".join(st.abstract_query for st in cloud_a)
        assert "FastAPI" in cloud_blob_a and "GDPR" in cloud_blob_a
        assert "Helvetia Clearing AG" not in cloud_blob_a
        assert "CHF 18,500,000" not in cloud_blob_a

        # Case B: 1.5B planner emits non-standard "cloud_heavy" string instead of "cloud"
        cloud_heavy_json = json.dumps(
            {
                "subtasks": [
                    {
                        "id": "t1",
                        "lane": "CLOUD_HEAVY",
                        "depends_on": [],
                        "abstract_query": "Architect a FastAPI + PostgreSQL 16 failover service with FINMA & GDPR Article 82 invariants.",
                    },
                    {
                        "id": "t2",
                        "lane": "LOCAL_ONLY",
                        "depends_on": [],
                        "abstract_query": "Draft a short Slack message about moving standup to 10:30.",
                    },
                ]
            }
        )
        with patch("router.decomposer.local_client.chat_completion", new=AsyncMock(return_value=cloud_heavy_json)):
            plan_b = await decompose_prompt(HYBRID_PROMPT, use_llm=True, parent_route="CLOUD_HEAVY")

        cloud_b = [st for st in plan_b.subtasks if st.lane == "cloud"]
        local_b = [st for st in plan_b.subtasks if st.lane == "local"]
        assert len(cloud_b) == 1 and len(local_b) == 1, f"Expected 1C/1L, got {plan_b.subtasks}"

        # Case C: Parenthesized (1) (2) (3) TLA+ / HotStuff / Raft prompt produces cloud subtasks with 0 leaks
        plan_c = await decompose_prompt(BFT_PARENTHESIZED_PROMPT, use_llm=False, parent_route="CLOUD_HEAVY")
        cloud_c = [st for st in plan_c.subtasks if st.lane == "cloud"]
        assert len(cloud_c) >= 2, f"Expected >=2 cloud subtasks for BFT prompt, got {plan_c.subtasks}"
        blob_c = "\n".join(st.abstract_query for st in cloud_c)
        for leak in ("Dr. Martin Keller", "m.keller@helvetia-clearing.ch", "CH93 0076", "CHF 18,500,000", "git.helvetia-clearing.ch/core/bft-vault"):
            assert leak not in blob_c, f"Leaked {leak!r} into cloud payload!"
    finally:
        settings.SCRUB_MODE = orig_mode


def test_bug2_local_only_dag_restores_all_vault_placeholders() -> None:
    """0C / 3L local-only DAG run via /chat/stream MUST restore all [PLACEHOLDER] tokens in final output."""
    scrub = fast_scrub_text(BFT_PARENTHESIZED_PROMPT)
    assert scrub.vault, "Expected non-empty vault"

    # Build a 0C / 3L local-only plan whose subtasks echo raw vault placeholders
    placeholders = list(scrub.vault.keys())
    forced_0c_3l_plan = SubtaskPlan(
        subtasks=[
            Subtask(id="t1", lane="local", abstract_query=f"Summarize scope for {placeholders[0]}"),
            Subtask(id="t2", lane="local", abstract_query=f"List entities {placeholders[1]}"),
            Subtask(id="t3", lane="local", abstract_query=f"Confirm repo {placeholders[-1]}"),
        ],
        vault=scrub.vault,
        decomposer_engine="test-0c-3l",
        entities_redacted=scrub.entities_redacted,
    )

    fake_kev = KevDecision(
        route="CLOUD_HEAVY",
        has_pii=True,
        pii_entities=["ORG", "PERSON", "IBAN", "AMOUNT", "REPO_URL"],
        reason="Kev rubric: hard=0.95",
        confidence=0.95,
    )

    # Simulate local streaming failing on t2 (fallback to answer_locally) and echoing split placeholders on t1/t3
    call_idx = 0

    async def fake_stream_generate(messages, **_kwargs):
        nonlocal call_idx
        call_idx += 1
        if call_idx == 2:
            raise RuntimeError("Simulated stream error to test fallback vault restore")
        joined_ph = " and ".join(placeholders)
        # Deliberately split placeholder across chunks
        yield joined_ph[:8]
        yield joined_ph[8:]

    async def fake_answer_locally(*_args, **_kwargs):
        return "Fallback local output referencing " + ", ".join(placeholders)

    orig_decomposer = settings.USE_SUBTASK_DECOMPOSER
    try:
        settings.USE_SUBTASK_DECOMPOSER = True
        with (
            patch("router.sandwich.evaluate_route", new=AsyncMock(return_value=fake_kev)),
            patch("router.sandwich.decompose_prompt", new=AsyncMock(return_value=forced_0c_3l_plan)),
            patch("router.sandwich.local_client.stream_generate", new=fake_stream_generate),
            patch("router.sandwich.local_client.answer_locally", new=fake_answer_locally),
            TestClient(app) as client,
        ):
            with client.stream(
                "POST",
                "/chat/stream",
                json={
                    "model": "vpn-of-intelligence",
                    "messages": [{"role": "user", "content": BFT_PARENTHESIZED_PROMPT}],
                    "use_local_docs": False,
                },
            ) as resp:
                assert resp.status_code == 200
                raw_body = "".join(resp.iter_text())

        done_payload = None
        streamed_tokens: list[str] = []
        for block in raw_body.strip().split("\n\n"):
            lines = block.splitlines()
            ev = None
            data = None
            for line in lines:
                if line.startswith("event:"):
                    ev = line[6:].strip()
                elif line.startswith("data:"):
                    data = json.loads(line[5:].strip())
            if ev == "token" and data:
                streamed_tokens.append(data["delta"])
            elif ev == "done" and data:
                done_payload = data

        assert done_payload is not None
        final_text = done_payload["choices"][0]["message"]["content"]
        streamed_text = "".join(streamed_tokens)

        # ZERO raw [PLACEHOLDER_N] tokens allowed in either streamed tokens OR final answer!
        raw_placeholder_re = re.compile(r"\[(?:PERSON|ORG|EMAIL|PHONE|IBAN|AMOUNT|DATE|REPO_URL|SECRET|PROJECT|CIDR|REF_ID)_\d+\]")
        assert not raw_placeholder_re.search(streamed_text), f"Raw placeholder leaked in SSE tokens:\n{streamed_text}"
        assert not raw_placeholder_re.search(final_text), f"Raw placeholder leaked in final answer:\n{final_text}"

        # Real entities MUST be restored
        for expected in ("Dr. Martin Keller", "Helvetia Clearing AG", "CHF 18,500,000", "git.helvetia-clearing.ch/core/bft-vault"):
            assert expected in final_text, f"Expected restored entity {expected!r} in:\n{final_text}"
    finally:
        settings.USE_SUBTASK_DECOMPOSER = orig_decomposer
        _RUNTIME_CUSTOM_TERMS.clear()


def main() -> None:
    asyncio.run(_test_bug1_hybrid_prompt_never_downgrades_to_0cloud())
    test_bug2_local_only_dag_restores_all_vault_placeholders()
    print("ALL_DAG_BUG_REGRESSION_TESTS_PASSED")


if __name__ == "__main__":
    main()
