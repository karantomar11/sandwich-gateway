"""Resource guard: CPU thread caps, concurrency serialization, and load-pressure checks.

Prevents race conditions, thread explosions (OpenBLAS/Whisper/ONNX), and unified memory
bandwidth saturation so the host laptop stays snappy during local AI inference.
"""

from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from typing import AsyncIterator

import psutil

from config import settings

logger = logging.getLogger(__name__)

_semaphore: asyncio.Semaphore | None = None
_semaphore_loop: asyncio.AbstractEventLoop | None = None


def apply_thread_and_memory_caps() -> None:
    """Cap BLAS/OpenMP/ONNX thread pools before heavy numerical libraries spawn workers."""
    cap = str(max(1, settings.MAX_CPU_THREADS))
    for env_var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "ORT_NUM_THREADS",
    ):
        os.environ.setdefault(env_var, cap)

    # Gently lower background worker priority on POSIX so OS UI & browser stay responsive
    if hasattr(os, "nice"):
        try:
            current_nice = os.nice(0)
            if current_nice < 5:
                os.nice(5 - current_nice)
        except OSError:
            pass

    logger.info(
        "Resource guard active: MAX_CPU_THREADS=%s, MAX_CONCURRENT_LOCAL_INFERENCE=%d, CPU_PRESSURE_THRESHOLD=%.0f%%",
        cap,
        settings.MAX_CONCURRENT_LOCAL_INFERENCE,
        settings.CPU_PRESSURE_THRESHOLD_PCT,
    )


def _get_semaphore() -> asyncio.Semaphore:
    """Return an asyncio.Semaphore bound to the active event loop."""
    global _semaphore, _semaphore_loop
    loop = asyncio.get_running_loop()
    if _semaphore is None or _semaphore_loop is not loop:
        _semaphore = asyncio.Semaphore(max(1, settings.MAX_CONCURRENT_LOCAL_INFERENCE))
        _semaphore_loop = loop
    return _semaphore


@asynccontextmanager
async def local_inference_slot(label: str = "local_inference") -> AsyncIterator[None]:
    """Serialize heavy local compute (LLM / Whisper / Kokoro) to prevent race conditions & RAM thrash."""
    sem = _get_semaphore()
    if sem.locked():
        logger.info("Resource guard queuing '%s' until active local inference completes...", label)
    async with sem:
        yield


def is_cpu_under_pressure() -> bool:
    """Return True when aggregate CPU load exceeds the configured pressure threshold."""
    try:
        cpu_pct = psutil.cpu_percent(interval=None)
        return cpu_pct >= settings.CPU_PRESSURE_THRESHOLD_PCT
    except Exception:
        return False
