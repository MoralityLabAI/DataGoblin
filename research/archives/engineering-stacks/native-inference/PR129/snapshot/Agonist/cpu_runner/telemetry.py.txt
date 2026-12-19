"""Direct hardware telemetry, OS performance counters, and explicitly-labeled analytical
cache-residency modeling for CPU-LOOP-02.

Strictly separates:
  1. Direct OS/hardware telemetry (per-CCX CPU frequency in MHz, per-CCX utilization,
     process RSS / peak working set, Windows memory cache-fault & page-read counters,
     thermal/PMC availability probe).
  2. Explicitly-labeled analytical cache-residency estimates when raw L2/L3/DRAM PMCs
     require privileged kernel drivers (e.g. AMD uProf / PerfMon MSR access).
"""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import time
from typing import Any

import psutil


def _query_win_perf_counters() -> dict[str, Any]:
    """Query Windows WMI/Perf counters for live per-CCX turbo MHz & memory fault rates."""
    if platform.system() != "Windows":
        return {"available": False, "reason": "non-windows host"}
    ps_cmd = (
        "$p = Get-CimInstance Win32_PerfFormattedData_Counters_ProcessorInformation -ErrorAction SilentlyContinue "
        "| Where-Object { $_.Name -match '^0,\\d+$' } "
        "| ForEach-Object { @{ name=$_.Name; freq_mhz=[int]($_.ProcessorFrequency * $_.PercentProcessorPerformance / "
        "100); util=$_.PercentProcessorUtility; perf_pct=$_.PercentProcessorPerformance } }; "
        "$m = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory -ErrorAction SilentlyContinue "
        "| Select-Object CacheFaultsPersec, PageFaultsPersec, PageReadsPersec, PagesInputPersec, AvailableMBytes, "
        "CommittedBytes; "
        "$t = Get-CimInstance -Namespace root/wmi -ClassName MSAcpi_ThermalZoneTemperature -ErrorAction "
        "SilentlyContinue "
        "| ForEach-Object { @{ zone=$_.InstanceName; temp_c=[math]::Round(($_.CurrentTemperature / 10.0) - 273.15, "
        "1) } }; "
        "@{ cpus=$p; memory=$m; thermals=$t } | ConvertTo-Json -Depth 4 -Compress"
    )
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            text=True,
            timeout=10,
            stderr=subprocess.DEVNULL,
        ).strip()
        import json
        data = json.loads(out) if out else {}
    except Exception as exc:
        return {"available": False, "error": str(exc)}

    cpus = data.get("cpus") or []
    if isinstance(cpus, dict):
        cpus = [cpus]
    ccx0_mhz = [c["freq_mhz"] for c in cpus if int(c["name"].split(",")[1]) < 8]
    ccx1_mhz = [c["freq_mhz"] for c in cpus if int(c["name"].split(",")[1]) >= 8]
    thermals = data.get("thermals")
    if isinstance(thermals, dict):
        thermals = [thermals]
    return {
        "available": True,
        "ccx0_zen5_mean_mhz": round(sum(ccx0_mhz) / len(ccx0_mhz), 1) if ccx0_mhz else None,
        "ccx0_zen5_max_mhz": max(ccx0_mhz) if ccx0_mhz else None,
        "ccx1_zen5c_mean_mhz": round(sum(ccx1_mhz) / len(ccx1_mhz), 1) if ccx1_mhz else None,
        "ccx1_zen5c_max_mhz": max(ccx1_mhz) if ccx1_mhz else None,
        "os_memory_counters": data.get("memory"),
        "acpi_thermals": thermals if thermals else "unavailable_without_admin_or_msr_driver",
    }


def probe_hardware_pmc_capabilities() -> dict[str, Any]:
    """Audit what direct hardware PMC / cache-miss tools are available on this host."""
    tools = {name: shutil.which(name) for name in ("AMDuProfCLI", "pcm", "typeperf", "wpr", "perf")}
    has_direct_l2_l3_pmc = bool(tools["AMDuProfCLI"] or tools["pcm"] or tools["perf"])
    return {
        "tools_found": {k: bool(v) for k, v in tools.items()},
        "direct_l2_l3_dram_pmc_available": has_direct_l2_l3_pmc,
        "telemetry_mode": (
            "direct_hardware_pmc"
            if has_direct_l2_l3_pmc
            else "direct_os_perf_counters_plus_labeled_analytical_cache_model"
        ),
        "note": (
            "Unprivileged Windows host lacks kernel MSR driver (AMDuProfCLI/PCM absent); "
            "per-CCX MHz, utilization, process RSS, OS memory fault counters, and empirical "
            "effective-GB/s residency proxies are measured directly, while L2/L3 miss counts "
            "and DRAM read/write traffic are reported as explicitly-labeled analytical estimates."
        ),
    }


def snapshot_host_telemetry(label: str = "") -> dict[str, Any]:
    """Capture a direct snapshot of host CPU contention, per-CCX MHz, RAM, and process RSS."""
    per_cpu = psutil.cpu_percent(interval=0.25, percpu=True)
    vm = psutil.virtual_memory()
    proc = psutil.Process(os.getpid())
    mi = proc.memory_info()
    win = _query_win_perf_counters()
    ccx0_util = per_cpu[:8] if len(per_cpu) >= 8 else per_cpu
    ccx1_util = per_cpu[8:] if len(per_cpu) > 8 else []
    return {
        "label": label,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "measurement_kind": "direct_hardware_and_os_telemetry",
        "host_cpu_total_pct": round(sum(per_cpu) / max(1, len(per_cpu)), 1),
        "ccx0_zen5_util_pct": round(sum(ccx0_util) / max(1, len(ccx0_util)), 1),
        "ccx1_zen5c_util_pct": round(sum(ccx1_util) / max(1, len(ccx1_util)), 1) if ccx1_util else None,
        "ram_available_gb": round(vm.available / 1e9, 2),
        "ram_used_pct": round(vm.percent, 1),
        "swap_used_pct": round(psutil.swap_memory().percent, 1),
        "process_rss_mb": round(mi.rss / 1e6, 2),
        "process_peak_wset_mb": round(getattr(mi, "peak_wset", mi.rss) / 1e6, 2),
        "win_perf": win,
    }


def analytical_cache_residency_model(
    *,
    block_bytes: int,
    lm_head_bytes: int,
    kv_active_bytes: int,
    loops_r: int,
    measured_tps: float,
    dram_wall_gb_s: float = 42.0,
    ccx0_l3_bytes: int = 16 * 1024 * 1024,
    total_l3_bytes: int = 24 * 1024 * 1024,
    l2_per_core_bytes: int = 1024 * 1024,
) -> dict[str, Any]:
    """Explicitly-labeled analytical estimate of L2/L3 residency and DRAM traffic per token."""
    logical_weight_bytes_per_tok = loops_r * block_bytes + lm_head_bytes
    eff_weight_bw_gb_s = (logical_weight_bytes_per_tok * measured_tps) / 1e9

    if block_bytes <= 4 * l2_per_core_bytes:
        regime = "analytical_l2_resident_blocks"
        est_l3_hit_rate_blocks = 0.99
        est_dram_block_reads_per_tok = block_bytes if lm_head_bytes > ccx0_l3_bytes else 0
    elif block_bytes <= ccx0_l3_bytes:
        regime = "analytical_ccx0_l3_resident_blocks"
        est_l3_hit_rate_blocks = max(0.0, (loops_r - 1) / max(1, loops_r))
        est_dram_block_reads_per_tok = block_bytes
    elif block_bytes <= total_l3_bytes:
        regime = "analytical_cross_ccx_l3_straddling"
        est_l3_hit_rate_blocks = 0.5 * max(0.0, (loops_r - 1) / max(1, loops_r))
        est_dram_block_reads_per_tok = int(block_bytes * (1.0 + 0.5 * max(0, loops_r - 1)))
    else:
        regime = "analytical_dram_streaming_blocks"
        est_l3_hit_rate_blocks = 0.0
        est_dram_block_reads_per_tok = loops_r * block_bytes

    est_dram_total_read_bytes = est_dram_block_reads_per_tok + lm_head_bytes + kv_active_bytes
    unrolled_dram_read_bytes = loops_r * block_bytes + lm_head_bytes + kv_active_bytes
    dram_reduction_pct = (
        100.0 * (1.0 - est_dram_total_read_bytes / max(1, unrolled_dram_read_bytes))
    )

    return {
        "measurement_kind": "analytical_estimate_not_pmc",
        "regime": regime,
        "block_bytes_mb": round(block_bytes / 1e6, 2),
        "lm_head_bytes_mb": round(lm_head_bytes / 1e6, 2),
        "kv_active_bytes_mb": round(kv_active_bytes / 1e6, 2),
        "logical_weight_mb_per_tok": round(logical_weight_bytes_per_tok / 1e6, 2),
        "empirical_eff_weight_bw_gb_s": round(eff_weight_bw_gb_s, 2),
        "empirical_bw_vs_dram_wall": round(eff_weight_bw_gb_s / max(1e-6, dram_wall_gb_s), 2),
        "estimated_block_l3_hit_rate": round(est_l3_hit_rate_blocks, 3),
        "estimated_dram_read_mb_per_tok": round(est_dram_total_read_bytes / 1e6, 2),
        "unrolled_dram_read_mb_per_tok": round(unrolled_dram_read_bytes / 1e6, 2),
        "estimated_dram_traffic_reduction_pct": round(dram_reduction_pct, 1),
    }
