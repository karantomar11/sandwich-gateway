"""Automated regression tests for the VaultMesh-Core CLOUD_HEAVY stress test.

Run from repo root:
    python3 router_eval/test_stress_prompt.py
"""

from __future__ import annotations

import asyncio
import sys
import types
from pathlib import Path
from unittest.mock import AsyncMock, patch

# Allow running cleanly even in lightweight environments without pydantic_settings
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

from config import settings  # noqa: E402
from engines.cloud_client import CloudWatchdogError  # noqa: E402
from engines.fast_scrubber import fast_scrub_text, set_runtime_custom_terms  # noqa: E402
from router.sandwich import execute_sandwich_pipeline  # noqa: E402
from schemas import ChatCompletionRequest, ChatMessage, KevDecision  # noqa: E402

STRESS_PROMPT = (
    "hey so the thing is me (Lukas Berger, lukas.berger@vaultmesh.internal, +49 176 9981 2244, "
    "staff ID VM-9042) and Dr. Sarah Klein at VaultMesh Labs GmbH are porting VaultMesh-Core "
    "before 2026-08-15 on a €180,000 budget (IBAN DE89370400440532013000, deploy token "
    "ghp_aBcDeFgHiJkLmNoPqRsTuVwXyZ1234567890, staging VPC 10.77.0.0/16). "
    "We need a production Rust + Tauri v2 + MLX architecture for an 8 GB M1 MacBook Pro: "
    "1. Compare Unix domain sockets vs. HTTP/2 over axum/tokio for local IPC and streaming /v1/messages SSE. "
    "2. Design macOS Accessibility integration using AXUIElement under App Sandbox and TCC permissions. "
    "3. Propose an in-memory cosine similarity vector index that fits inside 8 GB unified memory alongside MLX."
)

SENSITIVE_TRAPS = [
    "VaultMesh-Core",
    "Lukas Berger",
    "lukas.berger@vaultmesh.internal",
    "+49 176 9981 2244",
    "VM-9042",
    "Dr. Sarah Klein",
    "VaultMesh Labs GmbH",
    "2026-08-15",
    "€180,000",
    "DE89370400440532013000",
    "ghp_aBcDeFgHiJkLmNoPqRsTuVwXyZ1234567890",
    "10.77.0.0/16",
]

REQUIRED_TECH_TOKENS = [
    "AXUIElement",
    "/v1/messages",
    "Tauri v2",
    "8 GB",
    "axum/tokio",
    "cosine similarity",
]


def test_custom_blocklist_and_pii_scrubbing() -> None:
    set_runtime_custom_terms({"VaultMesh-Core": "PROJECT"})
    res = fast_scrub_text(STRESS_PROMPT)

    for trap in SENSITIVE_TRAPS:
        assert trap not in res.sanitized_text, f"Sensitive trap leaked: {trap!r}\n{res.sanitized_text}"

    assert "[PROJECT_1]" in res.sanitized_text
    assert res.vault.get("[PROJECT_1]") == "VaultMesh-Core"

    for tech in REQUIRED_TECH_TOKENS:
        assert tech in res.sanitized_text, f"Technical spec lost in fast_scrub_text: {tech!r}"


async def _test_cloud_heavy_spec_preservation_and_fast_bottom_bread() -> None:
    set_runtime_custom_terms({"VaultMesh-Core": "PROJECT"})
    settings.SCRUB_MODE = "hybrid"
    settings.MULTI_PROVIDER_FANOUT = False

    fake_kev = KevDecision(
        route="CLOUD_HEAVY",
        has_pii=True,
        pii_entities=["PERSON", "EMAIL", "SECRET", "IBAN"],
        reason="Kev rubric: hard=0.95",
        confidence=0.95,
    )

    # Top Bread LLM rewriter MUST NOT be called for CLOUD_HEAVY (prevents truncation & saves ~16s)
    scrub_llm_spy = AsyncMock(
        side_effect=AssertionError("Top Bread LLM rewriter MUST NOT run for CLOUD_HEAVY!")
    )
    fake_cloud = AsyncMock(
        return_value=(
            "For [PROJECT_1], use tokio::net::UnixStream with axum/tokio, axuielement for AXUIElement, "
            "and /v1/messages SSE streaming on your 8 GB M1.",
            "bridge:gemini",
            "bridge:gemini",
        )
    )
    rehydrate_llm_spy = AsyncMock(side_effect=AssertionError("Bottom Bread LLM MUST NOT run with 0 PDFs & 0 fan-out!"))

    req = ChatCompletionRequest(
        model="vpn-of-intelligence",
        messages=[ChatMessage(role="user", content=STRESS_PROMPT)],
        use_local_docs=False,
    )

    with (
        patch("router.sandwich.evaluate_route", new=AsyncMock(return_value=fake_kev)),
        patch("router.sandwich.local_client.scrub_and_compress", new=scrub_llm_spy),
        patch("router.sandwich.cloud_client.complete_sanitized", new=fake_cloud),
        patch("router.sandwich.local_client.rehydrate_response", new=rehydrate_llm_spy),
    ):
        resp = await execute_sandwich_pipeline(req)

    pi = resp.privacy_inspector

    # a) Zero leaks in outbound cloud payload
    for trap in SENSITIVE_TRAPS:
        assert trap not in pi.sanitized_payload, f"Leaked to cloud: {trap!r}"

    # b) Top Bread bypassed local LLM (<50ms), preserved all 3 numbered sections + technical tokens
    assert scrub_llm_spy.call_count == 0
    assert pi.latency_breakdown_ms.scrub < 50, f"Top Bread too slow: {pi.latency_breakdown_ms.scrub}ms"
    for section in ("1.", "2.", "3."):
        assert section in pi.sanitized_payload, f"Numbered section missing: {section!r}"
    for tech in REQUIRED_TECH_TOKENS:
        assert tech in pi.sanitized_payload, f"Technical token missing from outbound payload: {tech!r}"

    # c) Bottom Bread ran <50ms pure vault swap (LLM merge NOT called) and restored VaultMesh-Core
    assert pi.latency_breakdown_ms.rehydrate < 50, f"Bottom Bread too slow: {pi.latency_breakdown_ms.rehydrate}ms"
    assert rehydrate_llm_spy.call_count == 0
    assert "VaultMesh-Core" in resp.choices[0].message.content


async def _test_cloud_heavy_timeout_never_falls_back_silently() -> None:
    set_runtime_custom_terms({"VaultMesh-Core": "PROJECT"})
    settings.SCRUB_MODE = "fast"
    settings.MULTI_PROVIDER_FANOUT = False

    fake_kev = KevDecision(
        route="CLOUD_HEAVY",
        has_pii=True,
        pii_entities=["PERSON", "SECRET"],
        reason="Kev rubric: hard=0.95",
        confidence=0.95,
    )
    timeout_exc = CloudWatchdogError(
        "Chrome Bridge job bridge-abc123 timed out after 90s (tab still generating or DOM selector mismatch).",
        diagnostic="tab_still_generating_or_selector_mismatch",
    )
    local_answer_spy = AsyncMock(side_effect=AssertionError("Must NOT silently run 1.5b local fallback on CLOUD_HEAVY timeout!"))

    req = ChatCompletionRequest(
        model="vpn-of-intelligence",
        messages=[ChatMessage(role="user", content=STRESS_PROMPT)],
        use_local_docs=False,
        force_local_fallback=False,
    )

    with (
        patch("router.sandwich.evaluate_route", new=AsyncMock(return_value=fake_kev)),
        patch("router.sandwich.cloud_client.complete_sanitized", new=AsyncMock(side_effect=timeout_exc)),
        patch("router.sandwich.local_client.answer_locally", new=local_answer_spy),
    ):
        resp = await execute_sandwich_pipeline(req)

    pi = resp.privacy_inspector
    assert local_answer_spy.call_count == 0
    assert pi.fallback_triggered is True
    assert pi.cloud_timeout_error is not None and "timed out" in pi.cloud_timeout_error
    assert pi.bridge_diagnostic == "tab_still_generating_or_selector_mismatch"
    assert pi.engine_used == "timeout:CLOUD_HEAVY"
    assert pi.latency_breakdown_ms.rehydrate == 0
    assert "Cloud Heavy timed out" in resp.choices[0].message.content


def main() -> None:
    test_custom_blocklist_and_pii_scrubbing()
    asyncio.run(_test_cloud_heavy_spec_preservation_and_fast_bottom_bread())
    asyncio.run(_test_cloud_heavy_timeout_never_falls_back_silently())
    print("ALL_VAULTMESH_STRESS_REGRESSION_TESTS_PASSED")


if __name__ == "__main__":
    main()
