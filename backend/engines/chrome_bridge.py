"""In-memory asyncio.Future job queue for the Zero-API Chrome Extension Bridge."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from config import settings

logger = logging.getLogger(__name__)


class BridgeTimeoutError(RuntimeError):
    """Raised when the Chrome Extension worker does not return a result within timeout."""

    def __init__(self, message: str, diagnostic: str = "bridge_timeout") -> None:
        super().__init__(message)
        self.diagnostic = diagnostic


@dataclass
class BridgeJob:
    """Single scrubbed prompt waiting for the Chrome Extension worker."""

    job_id: str
    target: str
    lane: str
    sanitized_payload: str
    future: asyncio.Future[tuple[str, str]]
    queued_at: float = 0.0
    picked_up_at: float | None = None
    chunk_queue: asyncio.Queue[str | None] = field(default_factory=asyncio.Queue)
    streamed_text: list[str] = field(default_factory=list)


class ChromeBridgeQueue:
    """Zero-dependency in-memory async job queue for browser-tab cloud inference.

    Enforces a strict per-target FIFO mutex so two jobs targeting the same browser
    tab (e.g. ``gemini``) can never be leased concurrently and collide in the DOM.
    Supports incremental token streaming via ``push_chunk`` + ``submit_and_stream``.
    """

    def __init__(self) -> None:
        self._pending_jobs: list[BridgeJob] = []
        self._inflight: dict[str, BridgeJob] = {}
        self._active_by_target: dict[str, str] = {}

    @property
    def pending_count(self) -> int:
        return len(self._inflight)

    def _release_job(self, job: BridgeJob) -> None:
        self._inflight.pop(job.job_id, None)
        if self._active_by_target.get(job.target) == job.job_id:
            self._active_by_target.pop(job.target, None)
        try:
            self._pending_jobs.remove(job)
        except ValueError:
            pass

    def _build_timeout_error(self, job: BridgeJob, timeout: float) -> BridgeTimeoutError:
        if job.picked_up_at is None:
            diagnostic = "extension_not_polling"
            detail = (
                f"Chrome Bridge job {job.job_id} timed out after {timeout:.0f}s: "
                f"extension never polled /bridge/next for target '{job.target}'."
            )
        else:
            wait_after_pickup = time.monotonic() - job.picked_up_at
            diagnostic = "tab_still_generating_or_selector_mismatch"
            detail = (
                f"Chrome Bridge job {job.job_id} timed out after {timeout:.0f}s "
                f"({wait_after_pickup:.1f}s after pickup on '{job.target}' tab — "
                "tab still generating or DOM selector mismatch)."
            )
        logger.warning("%s [diagnostic=%s]", detail, diagnostic)
        return BridgeTimeoutError(detail, diagnostic=diagnostic)

    def _enqueue_job(
        self,
        sanitized_payload: str,
        lane: str,
        target: str | None = None,
    ) -> BridgeJob:
        loop = asyncio.get_running_loop()
        job_id = f"bridge-{uuid.uuid4().hex[:12]}"
        resolved_target = (target or settings.BRIDGE_TARGET).strip().lower()
        future: asyncio.Future[tuple[str, str]] = loop.create_future()
        job = BridgeJob(
            job_id=job_id,
            target=resolved_target,
            lane=lane,
            sanitized_payload=sanitized_payload,
            future=future,
            queued_at=time.monotonic(),
        )
        self._inflight[job_id] = job
        self._pending_jobs.append(job)
        return job

    async def submit_and_wait(
        self,
        sanitized_payload: str,
        lane: str,
        target: str | None = None,
        timeout_seconds: float | None = None,
    ) -> tuple[str, str]:
        """Enqueue a scrubbed prompt and await the Chrome Extension result.

        Returns:
            (answer_text, engine_label)
        Raises:
            BridgeTimeoutError: if timeout expires or extension reports an error.
        """
        timeout = timeout_seconds or settings.BRIDGE_TIMEOUT_SECONDS
        job = self._enqueue_job(sanitized_payload, lane=lane, target=target)
        logger.info(
            "Enqueued Chrome Bridge job %s (target=%s, lane=%s, timeout=%.1fs)",
            job.job_id,
            job.target,
            lane,
            timeout,
        )

        try:
            return await asyncio.wait_for(job.future, timeout=timeout)
        except asyncio.TimeoutError as exc:
            raise self._build_timeout_error(job, timeout) from exc
        finally:
            self._release_job(job)

    async def submit_and_stream(
        self,
        sanitized_payload: str,
        lane: str,
        target: str | None = None,
        timeout_seconds: float | None = None,
    ) -> AsyncIterator[tuple[str, str]]:
        """Enqueue a scrubbed prompt and yield ``(delta, engine_label)`` live as chunks arrive.

        If the worker only calls ``POST /bridge/result`` without streaming chunks,
        yields the completed text cleanly on completion.
        """
        timeout = timeout_seconds or settings.BRIDGE_TIMEOUT_SECONDS
        job = self._enqueue_job(sanitized_payload, lane=lane, target=target)
        deadline = time.monotonic() + timeout
        label = f"bridge:{job.target}"
        logger.info(
            "Enqueued streaming Chrome Bridge job %s (target=%s, lane=%s, timeout=%.1fs)",
            job.job_id,
            job.target,
            lane,
            timeout,
        )

        emitted = ""
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise self._build_timeout_error(job, timeout)
                try:
                    chunk = await asyncio.wait_for(job.chunk_queue.get(), timeout=remaining)
                except asyncio.TimeoutError as exc:
                    raise self._build_timeout_error(job, timeout) from exc

                if chunk is None:
                    break
                if chunk:
                    emitted += chunk
                    yield chunk, label

            # Reconcile final completed result (raises if job errored)
            if job.future.done():
                final_text, final_label = job.future.result()
                if final_text and not emitted:
                    yield final_text, final_label
                elif final_text and final_text.startswith(emitted) and len(final_text) > len(emitted):
                    yield final_text[len(emitted) :], final_label
        finally:
            self._release_job(job)

    async def pop_next(self, target: str | None = None) -> BridgeJob | None:
        """Non-blocking FIFO dequeue for GET /bridge/next with strict per-target mutex.

        Never leases a second job for a target that already has an active leased job,
        preventing race conditions on shared browser tabs (e.g. two jobs hitting the
        same Gemini tab simultaneously).
        """
        resolved_filter = target.strip().lower() if target else None
        i = 0
        while i < len(self._pending_jobs):
            job = self._pending_jobs[i]
            # Drop stale/cancelled jobs
            if job.job_id not in self._inflight or job.future.done():
                self._pending_jobs.pop(i)
                continue

            if resolved_filter and job.target != resolved_filter:
                i += 1
                continue

            # Per-tab mutex: skip if another job is currently leased on this target
            active_id = self._active_by_target.get(job.target)
            if active_id is not None:
                active_job = self._inflight.get(active_id)
                if active_job is not None and not active_job.future.done():
                    i += 1
                    continue
                self._active_by_target.pop(job.target, None)

            self._pending_jobs.pop(i)
            job.picked_up_at = time.monotonic()
            self._active_by_target[job.target] = job.job_id
            return job

        return None

    def push_chunk(
        self,
        job_id: str,
        delta: str,
        provider: str | None = None,
    ) -> bool:
        """Accept an incremental streaming text delta from POST /bridge/chunk."""
        job = self._inflight.get(job_id)
        if job is None or job.future.done():
            return False
        if delta:
            job.streamed_text.append(delta)
            job.chunk_queue.put_nowait(delta)
        return True

    def complete_job(
        self,
        job_id: str,
        content: str | None = None,
        error: str | None = None,
        provider: str | None = None,
    ) -> bool:
        """Resolve an in-flight job Future when POST /bridge/result arrives."""
        job = self._inflight.get(job_id)
        if job is None or job.future.done():
            return False

        if self._active_by_target.get(job.target) == job.job_id:
            self._active_by_target.pop(job.target, None)

        if error or not (content and content.strip()):
            job.future.set_exception(
                BridgeTimeoutError(error or "Chrome Bridge returned empty response.")
            )
            job.chunk_queue.put_nowait(None)
            return True

        label = f"bridge:{provider or job.target}"
        job.future.set_result((content.strip(), label))
        job.chunk_queue.put_nowait(None)
        return True


chrome_bridge = ChromeBridgeQueue()
