"""Regression tests for the 4 Chrome Bridge & DAG assembly fixes:

1. Per-tab FIFO mutex in ChromeBridgeQueue (no concurrent collisions on the same tab)
   + 3C/1L DAG sends ONE batched cloud job (not 3 colliding jobs).
2. Incremental token-by-token streaming from Chrome Bridge (/bridge/chunk -> SSE token)
   with 32-char lookbehind vault restoration across split placeholders.
3. KaTeX `.katex-mathml` DOM stripping in `extension/content.js` (zero doubled math symbols).
4. Strict logical ordering (t1 -> t2 -> t3 -> t4) with clean Markdown headings
   (no `[t1 · bridge:gemini]` debug clutter) and 100% vault restoration.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT / "backend"
EXTENSION_DIR = ROOT / "extension"
sys.path.insert(0, str(BACKEND_DIR))

# Lightweight pydantic_settings shim when running outside full backend venv
try:
    import pydantic_settings  # noqa: F401
except ModuleNotFoundError:
    from pydantic import BaseModel

    shim = types.ModuleType("pydantic_settings")

    class _BaseSettings(BaseModel):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)

    shim.BaseSettings = _BaseSettings
    shim.SettingsConfigDict = lambda **kwargs: {}
    sys.modules["pydantic_settings"] = shim

from config import settings  # noqa: E402
from engines.chrome_bridge import ChromeBridgeQueue, chrome_bridge  # noqa: E402
from engines.local_client import local_client  # noqa: E402
import router.sandwich as sandwich_mod  # noqa: E402
from router.decomposer import Subtask, SubtaskPlan, build_batched_cloud_prompt  # noqa: E402
from router.kev_router import select_local_tier  # noqa: E402
from schemas import ChatCompletionRequest, ChatMessage, KevDecision  # noqa: E402


async def test_per_tab_fifo_mutex() -> None:
    """Two jobs for the same tab ('gemini') must NEVER be leased concurrently."""
    q = ChromeBridgeQueue()

    t1 = asyncio.create_task(q.submit_and_wait("prompt 1", lane="CLOUD_HEAVY", target="gemini", timeout_seconds=5.0))
    t2 = asyncio.create_task(q.submit_and_wait("prompt 2", lane="CLOUD_HEAVY", target="gemini", timeout_seconds=5.0))
    t3 = asyncio.create_task(q.submit_and_wait("prompt 3", lane="CLOUD_HEAVY", target="chatgpt", timeout_seconds=5.0))
    await asyncio.sleep(0)

    # First pop gets gemini job 1
    job1 = await q.pop_next()
    assert job1 is not None and job1.target == "gemini" and job1.sanitized_payload == "prompt 1"

    # Second pop MUST skip gemini job 2 (tab locked!) and lease chatgpt job 3
    job3 = await q.pop_next()
    assert job3 is not None and job3.target == "chatgpt" and job3.sanitized_payload == "prompt 3"

    # Third pop MUST return None while gemini job 1 is still active
    blocked = await q.pop_next()
    assert blocked is None, f"Expected None while gemini tab locked, got {blocked}"

    # Completing job 1 unlocks gemini tab for job 2
    assert q.complete_job(job1.job_id, content="ans 1", provider="gemini") is True
    job2 = await q.pop_next()
    assert job2 is not None and job2.target == "gemini" and job2.sanitized_payload == "prompt 2"

    assert q.complete_job(job2.job_id, content="ans 2", provider="gemini") is True
    assert q.complete_job(job3.job_id, content="ans 3", provider="chatgpt") is True

    r1, r2, r3 = await asyncio.gather(t1, t2, t3)
    assert r1[0] == "ans 1" and r2[0] == "ans 2" and r3[0] == "ans 3"


async def test_3c_1l_batched_stream_ordered_and_clean() -> None:
    """3C/1L DAG must send 1 batched bridge job, stream chunks live, and render t1->t2->t3->t4."""
    orig_transport = settings.CLOUD_TRANSPORT
    orig_decomposer = settings.USE_SUBTASK_DECOMPOSER
    orig_fanout = settings.MULTI_PROVIDER_FANOUT
    orig_target = settings.BRIDGE_TARGET

    settings.CLOUD_TRANSPORT = "bridge"
    settings.USE_SUBTASK_DECOMPOSER = True
    settings.MULTI_PROVIDER_FANOUT = False
    settings.BRIDGE_TARGET = "gemini"

    plan = SubtaskPlan(
        subtasks=[
            Subtask(id="t1", lane="cloud", abstract_query="Formal TLA+ safety and liveness proof sketch."),
            Subtask(id="t2", lane="cloud", abstract_query="Cryptographic session key rotation without coordinator."),
            Subtask(id="t3", lane="cloud", abstract_query="Quantitative HotStuff vs Raft latency-throughput analysis."),
            Subtask(id="t4", lane="local", abstract_query="Draft a concise Slack summary for [PERSON_1] at [ORG_1]."),
        ],
        vault={
            "[PERSON_1]": "Dr. Martin Keller",
            "[ORG_1]": "Helvetia Clearing AG",
        },
        decomposer_engine="deterministic-dag (<1ms)",
        entities_redacted=["PERSON", "ORG"],
    )

    orig_eval = sandwich_mod.evaluate_route
    orig_decomp = sandwich_mod.decompose_prompt
    orig_answer_local = local_client.answer_locally

    async def fake_eval(*args, **kwargs):
        return KevDecision(
            route="CLOUD_HEAVY",
            has_pii=True,
            pii_entities=["PERSON", "ORG"],
            reason="Complex BFT + Slack summary",
            confidence=0.95,
        )

    async def fake_decomp(*args, **kwargs):
        return plan

    async def fake_answer_local(*args, **kwargs):
        return "Quick Slack update for [PERSON_1] at [ORG_1]: BFT review ready."

    sandwich_mod.evaluate_route = fake_eval
    sandwich_mod.decompose_prompt = fake_decomp
    local_client.answer_locally = fake_answer_local

    popped_jobs: list[str] = []

    async def fake_extension_worker():
        # Wait for the single batched job to appear in chrome_bridge
        job = None
        for _ in range(100):
            job = await chrome_bridge.pop_next()
            if job is not None:
                break
            await asyncio.sleep(0.01)
        assert job is not None, "Expected 1 batched bridge job, got none"
        popped_jobs.append(job.sanitized_payload)

        # Ensure NO second colliding job was queued
        await asyncio.sleep(0.03)
        extra = await chrome_bridge.pop_next()
        assert extra is None, "Expected ONLY 1 batched cloud job, not multiple colliding jobs!"

        # Stream incremental chunks including split [t1] header and split [ORG_1] placeholder
        chunks = [
            "### [t",
            "1]\nTLA+ safety invariant holds for [OR",
            "G_1].\n\n### [t2]\nECDH ratchet rotates session keys.\n\n",
            "### [t3]\nHotStuff achieves linear view change vs Raft.",
        ]
        full_reply = "".join(chunks)
        for ch in chunks:
            assert chrome_bridge.push_chunk(job.job_id, ch, provider="gemini") is True
            await asyncio.sleep(0.01)

        assert chrome_bridge.complete_job(job.job_id, content=full_reply, provider="gemini") is True

    try:
        worker_task = asyncio.create_task(fake_extension_worker())

        req = ChatCompletionRequest(
            messages=[ChatMessage(role="user", content="1. TLA+ proof 2. Key rotation 3. HotStuff vs Raft 4. Slack summary")],
            use_local_docs=False,
        )
        token_events: list[str] = []
        done_payload: dict | None = None

        async for raw_sse in sandwich_mod.stream_sandwich_pipeline(req):
            event_name = ""
            data_str = ""
            for line in raw_sse.strip().splitlines():
                if line.startswith("event: "):
                    event_name = line[7:].strip()
                elif line.startswith("data: "):
                    data_str = line[6:].strip()
            if event_name == "token":
                token_events.append(json.loads(data_str)["delta"])
            elif event_name == "done":
                done_payload = json.loads(data_str)

        await worker_task

        # 1. Verify ONLY 1 batched cloud job was sent containing all 3 cloud subtasks
        assert len(popped_jobs) == 1, f"Expected 1 batched cloud job, got {len(popped_jobs)}"
        assert "### [t1]" in popped_jobs[0] and "### [t2]" in popped_jobs[0] and "### [t3]" in popped_jobs[0]

        # 2. Verify incremental streaming occurred (>2 token deltas)
        assert len(token_events) >= 3, f"Expected incremental streaming deltas, got {len(token_events)}"

        # 3. Verify strict logical order t1 -> t2 -> t3 -> t4
        assembled = "".join(token_events)
        idx_1 = assembled.find("TLA+ safety invariant")
        idx_2 = assembled.find("ECDH ratchet rotates")
        idx_3 = assembled.find("HotStuff achieves linear")
        idx_4 = assembled.find("Quick Slack update")
        assert 0 <= idx_1 < idx_2 < idx_3 < idx_4, (
            f"Out-of-order assembly: t1={idx_1}, t2={idx_2}, t3={idx_3}, t4={idx_4}\n{assembled}"
        )

        # 4. Verify clean headings (no raw [t1 · bridge:gemini] / [t4 · local on-device] clutter)
        assert "bridge:gemini" not in assembled, f"Raw debug tag leaked into user answer:\n{assembled}"
        assert "local on-device" not in assembled, f"Raw local debug tag leaked into user answer:\n{assembled}"
        assert "### Part 1" in assembled and "### Part 2" in assembled and "### Part 3" in assembled

        # 5. Verify 100% vault restoration (including across split chunk [OR + G_1])
        assert "[ORG_1]" not in assembled and "[PERSON_1]" not in assembled
        assert "Helvetia Clearing AG" in assembled and "Dr. Martin Keller" in assembled

        # 6. Verify inspector metadata
        assert done_payload is not None
        assert done_payload["privacy_inspector"]["subtask_split"] == "3C / 1L"
    finally:
        sandwich_mod.evaluate_route = orig_eval
        sandwich_mod.decompose_prompt = orig_decomp
        local_client.answer_locally = orig_answer_local
        settings.CLOUD_TRANSPORT = orig_transport
        settings.USE_SUBTASK_DECOMPOSER = orig_decomposer
        settings.MULTI_PROVIDER_FANOUT = orig_fanout
        settings.BRIDGE_TARGET = orig_target


def test_extension_js_syntax_and_katex_strip() -> None:
    """Check extension JS syntax and verify extractCleanText strips .katex-mathml duplicates."""
    # 1. Syntax check both extension scripts with node --check
    for fname in ("background.js", "content.js"):
        res = subprocess.run(
            ["node", "--check", str(EXTENSION_DIR / fname)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"Syntax error in {fname}: {res.stderr}"

    # 2. Unit-test the exact extractCleanText logic from extension/content.js against a KaTeX DOM tree
    node_script = r"""
const fs = require('fs');
const src = fs.readFileSync(process.argv[1], 'utf8');

// Extract BLOCK_TAGS, serializeBlockText, and extractCleanText from content.js
const start = src.indexOf('const BLOCK_TAGS =');
const end = src.indexOf('function sleep(');
if (start === -1 || end === -1) throw new Error('Could not locate extractCleanText in content.js');
const fnCode = src.slice(start, end) + '\nreturn extractCleanText;';
const extractCleanText = new Function(fnCode)();

// Minimal DOM mock implementing cloneNode, querySelector, querySelectorAll, remove, textContent
class FakeEl {
  constructor(tag, classes = [], children = []) {
    this.nodeType = 1;
    this.tagName = tag.toUpperCase();
    this.classes = new Set(classes);
    this.childNodes = [];
    this.parentNode = null;
    for (const c of children) this.appendChild(c);
  }
  appendChild(c) {
    if (typeof c === 'string') {
      this.childNodes.push({ nodeType: 3, nodeValue: c, parentNode: this });
    } else {
      c.parentNode = this;
      this.childNodes.push(c);
    }
  }
  remove() {
    if (!this.parentNode) return;
    this.parentNode.childNodes = this.parentNode.childNodes.filter((n) => n !== this);
    this.parentNode = null;
  }
  cloneNode(deep) {
    const copy = new FakeEl(this.tagName, Array.from(this.classes));
    if (deep) {
      for (const c of this.childNodes) {
        copy.appendChild(c.nodeType === 3 ? c.nodeValue : c.cloneNode(true));
      }
    }
    return copy;
  }
  matchesOne(sel) {
    sel = sel.trim();
    if (sel.startsWith('.')) return this.classes.has(sel.slice(1));
    return this.tagName === sel.toUpperCase();
  }
  querySelectorAll(selector) {
    const sels = selector.split(',').map((s) => s.trim());
    const out = [];
    const walk = (n) => {
      for (const c of n.childNodes) {
        if (c.nodeType === 1) {
          if (sels.some((s) => c.matchesOne(s))) out.push(c);
          walk(c);
        }
      }
    };
    walk(this);
    return out;
  }
  querySelector(selector) {
    return this.querySelectorAll(selector)[0] || null;
  }
  get textContent() {
    return this.childNodes.map((c) => (c.nodeType === 3 ? c.nodeValue : c.textContent)).join('');
  }
  set textContent(v) {
    this.childNodes = [{ nodeType: 3, nodeValue: String(v), parentNode: this }];
  }
}

// Simulate Gemini KaTeX block that has BOTH .katex-mathml and .katex-html
const root = new FakeEl('div', ['markdown'], [
  new FakeEl('p', [], [
    'Compute ',
    new FakeEl('span', ['katex'], [
      new FakeEl('span', ['katex-mathml'], [
        new FakeEl('annotation', [], ['ECDH(SK, PK)']),
        '𝑒',
      ]),
      new FakeEl('span', ['katex-html'], ['ECDH(\nSK,\nPK)']),
    ]),
    ' securely.',
  ]),
  new FakeEl('p', [], ['Second paragraph intact.']),
]);

const cleaned = extractCleanText(root);
if (cleaned.includes('𝑒')) throw new Error('Hidden .katex-mathml symbol leaked: ' + cleaned);
const count = (cleaned.match(/ECDH/g) || []).length;
if (count !== 1) throw new Error('Expected single ECDH formula, got ' + count + ': ' + cleaned);
if (!cleaned.includes('Second paragraph intact.') || !cleaned.includes('\n')) {
  throw new Error('Paragraph newline lost: ' + JSON.stringify(cleaned));
}
console.log('KATEX_CLEAN_OK:', JSON.stringify(cleaned));
"""
    res = subprocess.run(
        ["node", "-e", node_script, str(EXTENSION_DIR / "content.js")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"KaTeX strip test failed: {res.stderr}\n{res.stdout}"
    assert "KATEX_CLEAN_OK:" in res.stdout


def test_design_b_dual_model_mlx_wakeup() -> None:
    """Verify Kev keeps summaries/emails on fast 1.7B and wakes 4B reasoner only for hard local tasks."""
    orig_fast = settings.LOCAL_FAST_MODEL
    orig_reason = settings.LOCAL_REASON_MODEL
    try:
        settings.LOCAL_FAST_MODEL = "mlx-community/Qwen3-1.7B-4bit"
        settings.LOCAL_REASON_MODEL = "mlx-community/Qwen3-4B-4bit"

        # 1. Routine summary / email stays on fast 1.7B
        tier, _ = select_local_tier("Summarize these meeting notes into 3 bullet points.", memory_pressure=1)
        assert tier == "fast", f"Expected fast for summary, got {tier}"
        _, model, tag = local_client.resolve_local_model(tier)
        assert model == "mlx-community/Qwen3-1.7B-4bit" and tag == "local-fast"

        tier, _ = select_local_tier("Draft a short follow-up email to the team.", memory_pressure=1)
        assert tier == "fast", f"Expected fast for email, got {tier}"

        # 2. Local coding / debugging wakes up 4B reasoner
        tier, _ = select_local_tier("Debug this async race condition in `tokio::sync::Mutex` and refactor it.", memory_pressure=1)
        assert tier == "reason", f"Expected reason for debugging, got {tier}"
        _, model, tag = local_client.resolve_local_model(tier)
        assert model == "mlx-community/Qwen3-4B-4bit" and tag == "local-reason"

        # 3. macOS memory pressure CRITICAL (4) refuses to wake 4B and stays safely on 1.7B
        tier, _ = select_local_tier("Debug this async race condition and refactor it.", memory_pressure=4)
        assert tier == "fast", f"Expected fast under CRITICAL memory pressure, got {tier}"
    finally:
        settings.LOCAL_FAST_MODEL = orig_fast
        settings.LOCAL_REASON_MODEL = orig_reason


async def main() -> None:
    await test_per_tab_fifo_mutex()
    await test_3c_1l_batched_stream_ordered_and_clean()
    test_extension_js_syntax_and_katex_strip()
    test_design_b_dual_model_mlx_wakeup()
    print("ALL_BRIDGE_BATCH_STREAM_TESTS_PASSED")


if __name__ == "__main__":
    asyncio.run(main())
