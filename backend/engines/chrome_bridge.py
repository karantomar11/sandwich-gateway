"""In-memory asyncio.Future job queue for the Zero-API Chrome Extension Bridge."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass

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


class ChromeBridgeQueue:
    """Zero-dependency in-memory async job queue for browser-tab cloud inference."""

    def __init__(self) -> None:
        self._pending_queue: asyncio.Queue[BridgeJob] = asyncio.Queue()
        self._inflight: dict[str, BridgeJob] = {}

    @property
    def pending_count(self) -> int:
        return self._pending_queue.qsize() + len(self._inflight)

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
        loop = asyncio.get_running_loop()
        job_id = f"bridge-{uuid.uuid4().hex[:12]}"
        resolved_target = target or settings.BRIDGE_TARGET
        timeout = timeout_seconds or settings.BRIDGE_TIMEOUT_SECONDS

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
        await self._pending_queue.put(job)
        logger.info(
            "Enqueued Chrome Bridge job %s (target=%s, lane=%s, timeout=%.1fs)",
            job_id,
            resolved_target,
            lane,
            timeout,
        )

        try:
            return await asyncio.wait_for(future, timeout=timeout)
        except asyncio.TimeoutError as exc:
            if job.picked_up_at is None:
                diagnostic = "extension_not_polling"
                detail = (
                    f"Chrome Bridge job {job_id} timed out after {timeout:.0f}s: "
                    f"extension never polled /bridge/next for target '{resolved_target}'."
                )
            else:
                wait_after_pickup = time.monotonic() - job.picked_up_at
                diagnostic = "tab_still_generating_or_selector_mismatch"
                detail = (
                    f"Chrome Bridge job {job_id} timed out after {timeout:.0f}s "
                    f"({wait_after_pickup:.1f}s after pickup on '{resolved_target}' tab — "
                    "tab still generating or DOM selector mismatch)."
                )
            logger.warning("%s [diagnostic=%s]", detail, diagnostic)
            raise BridgeTimeoutError(detail, diagnostic=diagnostic) from exc
        finally:
            self._inflight.pop(job_id, None)

    async def pop_next(self) -> BridgeJob | None:
        """Non-blocking dequeue of the next still-active job for GET /bridge/next."""
        while not self._pending_queue.empty():
            job = self._pending_queue.get_nowait()
            # Skip jobs that already timed out while waiting in queue
            if job.job_id in self._inflight and not job.future.done():
                job.picked_up_at = time.monotonic()
                return job
        return None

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

        if error or not (content and content.strip()):
            job.future.set_exception(
                BridgeTimeoutError(error or "Chrome Bridge returned empty response.")
            )
            return True

        label = f"bridge:{provider or job.target}"
        job.future.set_result((content.strip(), label))
        return True


chrome_bridge = ChromeBridgeQueue()
