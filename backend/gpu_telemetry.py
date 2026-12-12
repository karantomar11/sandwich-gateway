"""Best-effort GPU readings for the laptop that runs the gateway.

Tries, in order, and returns the first one that answers:
  1. AMD on Linux   - amdgpu sysfs files (no extra tools needed)
  2. NVIDIA         - `nvidia-smi`
  3. Apple Silicon  - `ioreg` (no sudo needed)

Returns None when no GPU can be read, so the UI can grey the GPU panel out.
Results are cached for a second because the UI polls every 1-2 s.
"""

from __future__ import annotations

import glob
import re
import shutil
import subprocess
import sys
import time

from schemas import GpuSnapshot

_CACHE_TTL_SECONDS = 2.5
_cache: tuple[float, GpuSnapshot | None] = (0.0, None)
_APPLE_TOTAL_MEM_GB: float | None = None
_GB = 1024 ** 3


def _read_text(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8") as fh:
            return fh.read().strip()
    except OSError:
        return None


def _read_int(path: str) -> int | None:
    raw = _read_text(path)
    try:
        return int(raw) if raw is not None else None
    except ValueError:
        return None


def _run(cmd: list[str]) -> str | None:
    if not shutil.which(cmd[0]):
        return None
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=1.5, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout if out.returncode == 0 else None


def _amd_sysfs() -> GpuSnapshot | None:
    for device in sorted(glob.glob("/sys/class/drm/card[0-9]*/device")):
        busy = _read_int(f"{device}/gpu_busy_percent")
        if busy is None:
            continue
        used = _read_int(f"{device}/mem_info_vram_used")
        total = _read_int(f"{device}/mem_info_vram_total")
        name = _read_text(f"{device}/product_name") or "AMD Radeon GPU"
        return GpuSnapshot(
            name=name,
            vendor="amd",
            util_pct=float(busy),
            mem_used_gb=round(used / _GB, 2) if used is not None else None,
            mem_total_gb=round(total / _GB, 2) if total else None,
            source="amdgpu sysfs",
        )
    return None


def _nvidia_smi() -> GpuSnapshot | None:
    out = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ]
    )
    if not out:
        return None
    first = out.strip().splitlines()[0]
    parts = [p.strip() for p in first.split(",")]
    if len(parts) < 4:
        return None
    try:
        util, used_mib, total_mib = float(parts[1]), float(parts[2]), float(parts[3])
    except ValueError:
        return None
    return GpuSnapshot(
        name=parts[0],
        vendor="nvidia",
        util_pct=util,
        mem_used_gb=round(used_mib / 1024, 2),
        mem_total_gb=round(total_mib / 1024, 2),
        source="nvidia-smi",
    )


def _apple_ioreg() -> GpuSnapshot | None:
    if sys.platform != "darwin":
        return None
    out = _run(["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"])
    if not out:
        return None
    util = re.search(r'"Device Utilization %"=(\d+)', out)
    if not util:
        return None
    model = re.search(r'"model" = "([^"]+)"', out)
    in_use = re.search(r'"In use system memory"=(\d+)', out)
    global _APPLE_TOTAL_MEM_GB
    # Apple Silicon shares one pool of memory between CPU and GPU — cache hw.memsize once.
    if _APPLE_TOTAL_MEM_GB is None:
        total = _run(["sysctl", "-n", "hw.memsize"])
        try:
            _APPLE_TOTAL_MEM_GB = round(int(total.strip()) / _GB, 1) if total else None
        except ValueError:
            _APPLE_TOTAL_MEM_GB = None
    total_gb = _APPLE_TOTAL_MEM_GB
    return GpuSnapshot(
        name=model.group(1) if model else "Apple GPU",
        vendor="apple",
        util_pct=float(util.group(1)),
        mem_used_gb=round(int(in_use.group(1)) / _GB, 2) if in_use else None,
        mem_total_gb=total_gb,
        source="ioreg",
    )


def get_gpu_snapshot() -> GpuSnapshot | None:
    """Return the current GPU reading, or None if this machine's GPU can't be read."""
    global _cache
    now = time.monotonic()
    if now - _cache[0] < _CACHE_TTL_SECONDS:
        return _cache[1]
    snapshot = None
    for reader in (_amd_sysfs, _nvidia_smi, _apple_ioreg):
        try:
            snapshot = reader()
        except Exception:  # a broken reader must never break /telemetry
            snapshot = None
        if snapshot is not None:
            break
    _cache = (now, snapshot)
    return snapshot
