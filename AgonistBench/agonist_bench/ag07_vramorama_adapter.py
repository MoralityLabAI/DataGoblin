"""AGONIST-07 VRAMorama Physical Execution Environment Adapter.

Mirrors the exact JSON contracts of `vramorama` (`src/power.rs`, `src/run.rs`, `src/admit.rs`,
`src/doctor.rs`):
  - `power --json`: `name`, `draw_w`, `enforced_limit_w`, `default_limit_w`, `util_pct`,
    `capped` (`enforced_limit_w <= default_limit_w * 0.5`), `clock_events`, `read_at`.
  - `leases --json`: `adapter`, `total_mib`, `used_mib`, `reserved_mib`, `headroom_mib`
    (default `512`), `available_mib`, `unleased_mib`, `spilled`, `power`, `leases`.
  - `admit.rs` health blockers: spill, thrash, power cap, commit charge (`max_commit_pct = 92`).

Treats `cpu`, `gpu`, and `npu` as strictly separate resource pools with explicit VRAM/RAM limits,
NPU exclusive single-lease ownership, disk-space floors, thermal limits (plus NVML thermal/brake
clock events), and foreground-user reserved capacity. Unreadable or timed-out telemetry stays
`None` (`UNKNOWN`) and blocks unsafe admission rather than assuming a clear/cool machine.

Dry-run only: NEVER launches GPU/NPU jobs or kills any live host processes.
"""

from __future__ import annotations

import json
import math
import subprocess
from dataclasses import dataclass, field
from typing import Any, Literal

AG07_ADAPTER_SCHEMA = "datagoblin.agonist_07.vramorama_adapter.v1"

ResourcePool = Literal["cpu", "gpu", "npu"]
RESOURCE_POOLS: tuple[ResourcePool, ...] = ("cpu", "gpu", "npu")

DEFAULT_VRAM_HEADROOM_MIB = 512
DEFAULT_MAX_COMMIT_PCT = 92.0
DEFAULT_DISK_FLOOR_GB = 20.0
DEFAULT_RAM_FLOOR_MIB = 2048
DEFAULT_CPU_TEMP_LIMIT_C = 90.0
DEFAULT_GPU_TEMP_LIMIT_C = 85.0
DEFAULT_NPU_TEMP_LIMIT_C = 85.0
CAPPED_BELOW_RATIO = 0.5

THERMAL_THROTTLE_CLOCK_EVENTS: frozenset[str] = frozenset(
    {"sw_thermal_slowdown", "hw_thermal_slowdown", "hw_power_brake_slowdown"}
)


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


@dataclass(frozen=True)
class CpuPoolState:
    cores_total: float
    cores_used: float
    ram_total_mib: int
    ram_free_mib: int | None
    commit_pct: float | None
    temp_c: float | None
    ram_floor_mib: int = DEFAULT_RAM_FLOOR_MIB
    max_commit_pct: float = DEFAULT_MAX_COMMIT_PCT
    temp_limit_c: float = DEFAULT_CPU_TEMP_LIMIT_C
    foreground_reserved_cores: float = 0.0
    foreground_reserved_ram_mib: int = 0

    def available_cores(self, *, for_foreground: bool = False) -> float:
        reserve = 0.0 if for_foreground else self.foreground_reserved_cores
        return max(0.0, self.cores_total - self.cores_used - reserve)

    def available_ram_mib(self, *, for_foreground: bool = False) -> int | None:
        if self.ram_free_mib is None:
            return None
        reserve = 0 if for_foreground else self.foreground_reserved_ram_mib
        return self.ram_free_mib - self.ram_floor_mib - reserve

    def to_dict(self) -> dict[str, Any]:
        return {
            "cores_total": self.cores_total,
            "cores_used": self.cores_used,
            "ram_total_mib": self.ram_total_mib,
            "ram_free_mib": self.ram_free_mib,
            "ram_floor_mib": self.ram_floor_mib,
            "commit_pct": self.commit_pct,
            "max_commit_pct": self.max_commit_pct,
            "temp_c": self.temp_c,
            "temp_limit_c": self.temp_limit_c,
            "foreground_reserved_cores": self.foreground_reserved_cores,
            "foreground_reserved_ram_mib": self.foreground_reserved_ram_mib,
        }


@dataclass(frozen=True)
class GpuPoolState:
    adapter_name: str
    vram_total_mib: int
    vram_used_mib: int
    vram_reserved_mib: int = 0
    vram_headroom_mib: int = DEFAULT_VRAM_HEADROOM_MIB
    draw_w: float | None = None
    enforced_limit_w: float | None = None
    default_limit_w: float | None = None
    util_pct: int | None = None
    power_capped: bool | None = None
    clock_events: tuple[str, ...] = ()
    spill_mib: int | None = 0
    thrashing: bool | None = False
    temp_c: float | None = None
    temp_limit_c: float = DEFAULT_GPU_TEMP_LIMIT_C
    foreground_gpu_active: bool = False

    @property
    def available_vram_mib(self) -> int:
        return max(0, self.vram_total_mib - self.vram_used_mib - self.vram_reserved_mib - self.vram_headroom_mib)

    @property
    def thermal_throttled(self) -> bool:
        return any(ev in THERMAL_THROTTLE_CLOCK_EVENTS for ev in self.clock_events)

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter_name": self.adapter_name,
            "vram_total_mib": self.vram_total_mib,
            "vram_used_mib": self.vram_used_mib,
            "vram_reserved_mib": self.vram_reserved_mib,
            "vram_headroom_mib": self.vram_headroom_mib,
            "available_vram_mib": self.available_vram_mib,
            "draw_w": self.draw_w,
            "enforced_limit_w": self.enforced_limit_w,
            "default_limit_w": self.default_limit_w,
            "util_pct": self.util_pct,
            "power_capped": self.power_capped,
            "clock_events": list(self.clock_events),
            "spill_mib": self.spill_mib,
            "thrashing": self.thrashing,
            "temp_c": self.temp_c,
            "temp_limit_c": self.temp_limit_c,
            "thermal_throttled": self.thermal_throttled,
            "foreground_gpu_active": self.foreground_gpu_active,
        }


@dataclass(frozen=True)
class NpuPoolState:
    device_name: str
    lease_holder: str | None = None
    temp_c: float | None = None
    temp_limit_c: float = DEFAULT_NPU_TEMP_LIMIT_C
    memory_free_mib: int | None = 8192
    exclusive_only: bool = True

    @property
    def exclusive_free(self) -> bool:
        return self.lease_holder is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_name": self.device_name,
            "lease_holder": self.lease_holder,
            "exclusive_only": self.exclusive_only,
            "exclusive_free": self.exclusive_free,
            "temp_c": self.temp_c,
            "temp_limit_c": self.temp_limit_c,
            "memory_free_mib": self.memory_free_mib,
        }


@dataclass(frozen=True)
class HostResourceSnapshot:
    timestamp_s: float
    cpu: CpuPoolState
    gpu: GpuPoolState
    npu: NpuPoolState
    disk_free_gb: float | None
    disk_floor_gb: float = DEFAULT_DISK_FLOOR_GB
    foreground_user_active: bool = False
    telemetry_source: str = "synthetic"
    telemetry_errors: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": AG07_ADAPTER_SCHEMA,
            "timestamp_s": self.timestamp_s,
            "cpu": self.cpu.to_dict(),
            "gpu": self.gpu.to_dict(),
            "npu": self.npu.to_dict(),
            "disk_free_gb": self.disk_free_gb,
            "disk_floor_gb": self.disk_floor_gb,
            "foreground_user_active": self.foreground_user_active,
            "telemetry_source": self.telemetry_source,
            "telemetry_errors": list(self.telemetry_errors),
        }


def parse_vramorama_power_json(payload: dict[str, Any]) -> dict[str, Any]:
    """Parse exact `vramorama power --json` output (`src/power.rs`)."""
    enforced = float(payload["enforced_limit_w"]) if _is_finite_num(payload.get("enforced_limit_w")) else None
    default = float(payload["default_limit_w"]) if _is_finite_num(payload.get("default_limit_w")) else None
    raw_capped = payload.get("capped")
    if isinstance(raw_capped, bool):
        capped: bool | None = raw_capped
    elif enforced is not None and default is not None and default > 0.0 and enforced > 0.0:
        capped = enforced <= default * CAPPED_BELOW_RATIO
    else:
        capped = None
    raw_events = payload.get("clock_events")
    events = tuple(str(e) for e in raw_events) if isinstance(raw_events, list) else ()
    return {
        "adapter_name": str(payload.get("name") or "unknown_gpu"),
        "draw_w": float(payload["draw_w"]) if _is_finite_num(payload.get("draw_w")) else None,
        "enforced_limit_w": enforced,
        "default_limit_w": default,
        "util_pct": int(payload["util_pct"]) if _is_finite_num(payload.get("util_pct")) else None,
        "power_capped": capped,
        "clock_events": events,
    }


def parse_vramorama_leases_json(payload: dict[str, Any]) -> dict[str, Any]:
    """Parse exact `vramorama leases --json` output (`src/run.rs:1337-1348`)."""
    spilled_raw = payload.get("spilled")
    if isinstance(spilled_raw, list):
        spill_mib = 0
        for item in spilled_raw:
            if isinstance(item, dict) and _is_finite_num(item.get("mib")):
                spill_mib += int(item["mib"])
            elif isinstance(item, dict) and _is_finite_num(item.get("shared_mib")):
                spill_mib += int(item["shared_mib"])
    elif _is_finite_num(spilled_raw):
        spill_mib = int(spilled_raw)
    else:
        spill_mib = None

    power_raw = payload.get("power")
    power = parse_vramorama_power_json(power_raw) if isinstance(power_raw, dict) else {}
    leases_raw = payload.get("leases")
    active_leases = [x for x in leases_raw if isinstance(x, dict)] if isinstance(leases_raw, list) else []

    return {
        "adapter_name": str(payload.get("adapter") or power.get("adapter_name") or "unknown_gpu"),
        "vram_total_mib": int(payload.get("total_mib") or 0),
        "vram_used_mib": int(payload.get("used_mib") or 0),
        "vram_reserved_mib": int(payload.get("reserved_mib") or 0),
        "vram_headroom_mib": int(payload.get("headroom_mib", DEFAULT_VRAM_HEADROOM_MIB)),
        "available_mib": int(payload.get("available_mib") or 0),
        "unleased_mib": int(payload.get("unleased_mib") or 0),
        "spill_mib": spill_mib,
        "power": power,
        "lease_count": len(active_leases),
    }


def collect_vramorama_read_only(
    *,
    vramorama_bin: str = "vramorama",
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Read-only, timeout-guarded query of `vramorama power --json` and `leases --json`.

    Never raises on timeouts or missing binaries; records explicit errors so callers treat
    missing telemetry as `UNKNOWN` rather than silently safe.
    """
    out: dict[str, Any] = {"power": None, "leases": None, "errors": []}
    for key, subcmd in (("power", ("power", "--json")), ("leases", ("leases", "--json"))):
        try:
            proc = subprocess.run(
                [vramorama_bin, *subcmd],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                raw = json.loads(proc.stdout)
                out[key] = (
                    parse_vramorama_power_json(raw) if key == "power" else parse_vramorama_leases_json(raw)
                )
            else:
                out["errors"].append(f"{key}:rc={proc.returncode}")
        except (subprocess.TimeoutExpired, OSError, json.JSONDecodeError, KeyError, ValueError) as exc:
            out["errors"].append(f"{key}:{type(exc).__name__}")
    return out


def build_vramorama_run_command(
    *,
    owner: str,
    pool: ResourcePool,
    vram_mib: int,
    command: list[str],
    vramorama_bin: str = "vramorama",
    headroom_mib: int = DEFAULT_VRAM_HEADROOM_MIB,
    max_commit_pct: int = int(DEFAULT_MAX_COMMIT_PCT),
    guard_power_secs: int = 60,
    restart_n: int = 0,
    pending_secs: int | None = None,
) -> list[str]:
    """Construct a dry-run `vramorama run` command preview (never executes the command!).

    GPU jobs MUST go through `vramorama run` so VRAM leasing, commit-charge gating, power-cap
    gating, wake-lock, and Job Object cleanup are enforced by VRAMorama itself.
    """
    if pool != "gpu":
        raise ValueError(f"build_vramorama_run_command is for GPU pool only; got pool={pool!r}")
    if vram_mib <= 0:
        raise ValueError(f"GPU job requires positive vram_mib, got {vram_mib}")
    if not owner.strip():
        raise ValueError("owner label must be non-empty")
    if not command:
        raise ValueError("command must be non-empty")

    cmd = [
        vramorama_bin,
        "run",
        "--vram",
        f"{vram_mib}M",
        "--owner",
        owner.strip(),
        "--headroom",
        str(int(headroom_mib)),
        "--max-commit",
        str(int(max_commit_pct)),
    ]
    if guard_power_secs > 0:
        cmd.extend(["--guard-power", str(int(guard_power_secs))])
    if restart_n > 0:
        cmd.extend(["--restart", str(int(restart_n))])
    if pending_secs is not None:
        cmd.extend(["--pending-secs", str(int(pending_secs))])
    cmd.extend(["--", *command])
    return cmd
