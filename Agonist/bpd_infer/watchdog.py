"""Process RAM & wall-time watchdog for local native Aleph checkpoint studies."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

import psutil


class ResourceLimitExceeded(RuntimeError):
    """Raised cleanly before a native checkpoint study triggers swap thrash or OOM."""


@dataclass
class RAMWatchdog:
    """Enforces process RSS, system free RAM, and wall-time budgets."""

    max_rss_gib: float = 12.0
    min_free_ram_gib: float = 2.0
    max_wall_seconds: float = 1800.0
    _start: float = field(default_factory=time.perf_counter)
    peak_rss_bytes: int = 0
    min_observed_free_bytes: int = 1 << 62
    checks: int = 0
    _proc: psutil.Process = field(default_factory=lambda: psutil.Process(os.getpid()))

    def snapshot(self) -> dict[str, Any]:
        rss = int(self._proc.memory_info().rss)
        vm = psutil.virtual_memory()
        avail = int(vm.available)
        elapsed = time.perf_counter() - self._start
        self.peak_rss_bytes = max(self.peak_rss_bytes, rss)
        self.min_observed_free_bytes = min(self.min_observed_free_bytes, avail)
        self.checks += 1
        return {
            "rss_gib": round(rss / (1024.0**3), 4),
            "peak_rss_gib": round(self.peak_rss_bytes / (1024.0**3), 4),
            "available_ram_gib": round(avail / (1024.0**3), 4),
            "total_ram_gib": round(vm.total / (1024.0**3), 4),
            "elapsed_seconds": round(elapsed, 3),
            "checks": self.checks,
        }

    def check(self, label: str = "") -> dict[str, Any]:
        snap = self.snapshot()
        if snap["rss_gib"] > self.max_rss_gib:
            raise ResourceLimitExceeded(
                f"RAM watchdog [{label}]: RSS {snap['rss_gib']:.2f} GiB > {self.max_rss_gib:.2f} GiB"
            )
        if snap["available_ram_gib"] < self.min_free_ram_gib:
            raise ResourceLimitExceeded(
                f"RAM watchdog [{label}]: free RAM "
                f"{snap['available_ram_gib']:.2f} GiB < {self.min_free_ram_gib:.2f} GiB"
            )
        if snap["elapsed_seconds"] > self.max_wall_seconds:
            raise ResourceLimitExceeded(
                f"Wall watchdog [{label}]: {snap['elapsed_seconds']:.1f}s > {self.max_wall_seconds:.1f}s"
            )
        return snap
