"""Resource guard: CPU thread caps, Semaphore(1) serialization, macOS memory pressure & Peak RSS.

Prevents race conditions, thread explosions (OpenBLAS/Whisper/ONNX), and unified memory
bandwidth saturation so an 8 GB Apple Silicon laptop never swaps or stutters during AI work.
"""

from __future__ import annotations

import asyncio
import gc
import logging
import os
import platform
import re
import resource
import subprocess
import time
from contextlib import asynccontextmanager
from typing import AsyncIterator

import psutil

from config import settings

logger = logging.getLogger(__name__)

_semaphore: asyncio.Semaphore | None = None
_semaphore_loop: asyncio.AbstractEventLoop | None = None
_pressure_cache: tuple[float, int] = (0.0, 1)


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

    # Lower background worker scheduling priority on POSIX so OS UI & editor stay snappy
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


def get_peak_rss_mb() -> float:
    """Return process high-water Peak RSS in MB via getrusage(RUSAGE_SELF).ru_maxrss."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports KiB
    divisor = (1024 ** 2) if platform.system() == "Darwin" else 1024
    return round(rss / divisor, 2)


def get_memory_pressure_level() -> int:
    """Read macOS kern.memorystatus_vm_pressure_level (1=normal, 2=warn, 4=critical).

    Cached for 2 seconds to avoid subprocess overhead. Returns 1 on non-macOS hosts.
    """
    global _pressure_cache
    if platform.system() != "Darwin":
        return 1

    now = time.monotonic()
    if now - _pressure_cache[0] < 2.0:
        return _pressure_cache[1]

    level = 1
    try:
        out = subprocess.run(
            ["sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
            capture_output=True,
            text=True,
            timeout=1.0,
            check=False,
        )
        if out.returncode == 0 and out.stdout.strip().isdigit():
            level = int(out.stdout.strip())
    except Exception:
        level = 1

    _pressure_cache = (now, level)
    return level


def get_swap_pageouts() -> int:
    """Return cumulative swap pageouts (macOS vm_stat Pageouts or psutil swap sout)."""
    if platform.system() == "Darwin":
        try:
            out = subprocess.run(
                ["vm_stat"],
                capture_output=True,
                text=True,
                timeout=1.0,
                check=False,
            )
            if out.returncode == 0:
                match = re.search(r"Pageouts:\s+(\d+)", out.stdout)
                if match:
                    return int(match.group(1))
        except Exception:
            pass
    try:
        return int(psutil.swap_memory().sout)
    except Exception:
        return 0


def release_local_memory() -> None:
    """Trigger Python GC and MLX Metal cache release when memory pressure rises."""
    gc.collect()
    try:
        import mlx.core as mx  # type: ignore[import-not-found]

        mx.metal.clear_cache()
    except Exception:
        pass


async def wait_if_memory_pressure_high(max_wait_s: float = 4.0) -> int:
    """Gate local inference on macOS memory pressure (1=normal, 2=warn, 4=critical)."""
    level = get_memory_pressure_level()
    if level <= 1:
        return level

    release_local_memory()
    if level == 2:
        logger.warning("macOS memory pressure WARN (2); cleared caches before local subtask.")
        await asyncio.sleep(0.15)
        return get_memory_pressure_level()

    # Critical (4): briefly yield so active streams can drain before starting new local work
    logger.warning("macOS memory pressure CRITICAL (4); holding queued local subtask briefly.")
    deadline = time.monotonic() + max_wait_s
    while time.monotonic() < deadline:
        await asyncio.sleep(0.5)
        release_local_memory()
        level = get_memory_pressure_level()
        if level < 4:
            break
    return level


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
    """Serialize heavy local compute behind Semaphore(1) + macOS memory-pressure gate."""
    sem = _get_semaphore()
    if sem.locked():
        logger.info("Resource guard queuing '%s' until active local inference completes...", label)
    async with sem:
        await wait_if_memory_pressure_high()
        yield


def is_cpu_under_pressure() -> bool:
    """Return True when aggregate CPU load exceeds the configured pressure threshold."""
    try:
        cpu_pct = psutil.cpu_percent(interval=None)
        return cpu_pct >= settings.CPU_PRESSURE_THRESHOLD_PCT
    except Exception:
        return False
