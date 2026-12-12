"""Tests for token-by-token SSE streaming, 32-char lookbehind vault restoration,
client disconnect cancellation, and redact_terms.json persistence.

Run from repo root:
    python3 router_eval/test_sse_stream.py
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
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
from engines.fast_scrubber import (  # noqa: E402
    StreamingVaultRestorer,
    _RUNTIME_CUSTOM_TERMS,
    get_custom_redact_terms,
    set_runtime_custom_terms,
)
from main import app  # noqa: E402
from router.sandwich import stream_sandwich_pipeline  # noqa: E402
from schemas import ChatCompletionRequest, ChatMessage, KevDecision  # noqa: E402


def test_streaming_vault_restorer_split_placeholder() -> None:
    vault = {"[PROJECT_1]": "VaultMesh-Core", "[EMAIL_1]": "lukas@vaultmesh.io"}
    restorer = StreamingVaultRestorer(vault, lookbehind=32)

    # Deliberately split placeholders across token boundaries
    deltas = ["Deploying ", "[PRO", "JECT_1]", " for ", "[EMA", "IL_1]", " on M1."]
    out = "".join(restorer.feed(d) for d in deltas) + restorer.flush()
    assert out == "Deploying VaultMesh-Core for lukas@vaultmesh.io on M1.", repr(out)


def test_redact_terms_disk_persistence() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_file = Path(tmpdir) / "redact_terms.json"
        orig = settings.REDACT_TERMS_FILE
        try:
            settings.REDACT_TERMS_FILE = str(tmp_file)
            set_runtime_custom_terms({"VaultMesh-Core": "PROJECT"}, persist=True)
            assert tmp_file.exists()

            # Simulate uvicorn restart by clearing in-memory runtime dict
            _RUNTIME_CUSTOM_TERMS.clear()
            reloaded = get_custom_redact_terms()
            assert reloaded.get("VaultMesh-Core") == "PROJECT", reloaded
        finally:
            settings.REDACT_TERMS_FILE = orig
            _RUNTIME_CUSTOM_TERMS.clear()


def test_sse_endpoint_emits_stage_token_done() -> None:
    async def fake_stream_generate(*_args, **_kwargs):
        for tok in ("Hello ", "from ", "streaming ", "M1!"):
            yield tok

    fake_kev = KevDecision(
        route="LOCAL_ONLY",
        has_pii=False,
        pii_entities=[],
        reason="Kev rubric: easy=0.92",
        confidence=0.92,
    )

    with (
        patch("router.sandwich.evaluate_route", new=AsyncMock(return_value=fake_kev)),
        patch("router.sandwich.local_client.stream_generate", new=fake_stream_generate),
        TestClient(app) as client,
    ):
        with client.stream(
            "POST",
            "/chat/stream",
            json={
                "model": "vpn-of-intelligence",
                "messages": [{"role": "user", "content": "Say hello"}],
                "use_local_docs": False,
            },
        ) as resp:
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers["content-type"]
            assert resp.headers.get("x-accel-buffering") == "no"
            raw_body = "".join(resp.iter_text())

    events = []
    for block in raw_body.strip().split("\n\n"):
        ev_name = None
        ev_data = None
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                ev_data = json.loads(line[5:].strip())
        if ev_name:
            events.append((ev_name, ev_data))

    names = [n for n, _ in events]
    assert "stage" in names, names
    assert "token" in names, names
    assert names[-1] == "done", names

    tokens = "".join(d["delta"] for n, d in events if n == "token")
    assert tokens == "Hello from streaming M1!", repr(tokens)

    done_payload = events[-1][1]
    pi = done_payload["privacy_inspector"]
    assert pi["peak_rss_mb"] is not None and pi["peak_rss_mb"] > 0
    assert pi["memory_pressure"] in (1, 2, 4)


async def _test_client_disconnect_stops_upstream_generation() -> None:
    generated_count = 0

    async def infinite_stream(*_args, **_kwargs):
        nonlocal generated_count
        for i in range(100):
            generated_count += 1
            yield f"tok{i} "
            await asyncio.sleep(0)

    fake_kev = KevDecision(
        route="LOCAL_ONLY",
        has_pii=False,
        pii_entities=[],
        reason="Kev rubric: easy=0.9",
        confidence=0.9,
    )

    checks = 0

    async def disconnected_after_3() -> bool:
        nonlocal checks
        checks += 1
        return checks >= 5

    req = ChatCompletionRequest(
        model="vpn-of-intelligence",
        messages=[ChatMessage(role="user", content="Stream forever")],
        use_local_docs=False,
    )

    with (
        patch("router.sandwich.evaluate_route", new=AsyncMock(return_value=fake_kev)),
        patch("router.sandwich.local_client.stream_generate", new=infinite_stream),
    ):
        emitted = []
        async for chunk in stream_sandwich_pipeline(req, is_disconnected=disconnected_after_3):
            emitted.append(chunk)

    assert generated_count < 10, f"Upstream stream did not stop on disconnect! generated={generated_count}"


def main() -> None:
    test_streaming_vault_restorer_split_placeholder()
    test_redact_terms_disk_persistence()
    test_sse_endpoint_emits_stage_token_done()
    asyncio.run(_test_client_disconnect_stops_upstream_generation())
    print("ALL_SSE_STREAM_TESTS_PASSED")


if __name__ == "__main__":
    main()
