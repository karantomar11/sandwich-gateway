"""System and process telemetry via psutil for Linux / macOS hosts."""

import os
import psutil

from config import settings
from gpu_telemetry import get_gpu_snapshot
from schemas import ActiveEndpoints, TelemetryResponse

_PROCESS = psutil.Process(os.getpid())


def prime_telemetry() -> None:
    """Prime psutil CPU counters so subsequent non-blocking reads are accurate."""
    psutil.cpu_percent(interval=None, percpu=True)
    psutil.cpu_percent(interval=None, percpu=False)
    _PROCESS.cpu_percent(interval=None)


def get_telemetry_snapshot() -> TelemetryResponse:
    """Collect per-core CPU, system RAM, and current gateway process metrics."""
    per_core = [round(v, 1) for v in psutil.cpu_percent(interval=None, percpu=True)]
    cpu_total = round(
        sum(per_core) / len(per_core) if per_core else psutil.cpu_percent(interval=None),
        1,
    )

    vm = psutil.virtual_memory()
    gb_div = 1024 ** 3
    ram_used_gb = round(vm.used / gb_div, 2)
    ram_total_gb = round(vm.total / gb_div, 2)
    ram_pct = round(vm.percent, 1)

    try:
        proc_rss_mb = round(_PROCESS.memory_info().rss / (1024 ** 2), 2)
        proc_cpu_pct = round(_PROCESS.cpu_percent(interval=None), 1)
    except psutil.Error:
        proc_rss_mb = None
        proc_cpu_pct = None

    return TelemetryResponse(
        cpu_per_core_pct=per_core,
        cpu_total_pct=cpu_total,
        ram_used_gb=ram_used_gb,
        ram_total_gb=ram_total_gb,
        ram_pct=ram_pct,
        isolation_mode=settings.ISOLATION_MODE,
        active_endpoints=ActiveEndpoints(
            local_llm=settings.LOCAL_LLM_URL,
            embed=settings.EMBED_URL,
            kev=settings.KEV_URL,
        ),
        process_rss_mb=proc_rss_mb,
        process_cpu_pct=proc_cpu_pct,
        gpu=get_gpu_snapshot(),
    )
