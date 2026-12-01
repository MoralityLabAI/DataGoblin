"""NVML power/energy sampler, CUDA event timers, session budget guard, and paired bootstrap."""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import random
import statistics
import threading
import time
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def digest_json(obj) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


class BudgetExceeded(TimeoutError):
    """Raised cleanly when the 45-minute session wall cap is reached."""


class SessionBudget:
    """Enforces the hard 45-minute wall budget while preserving partial receipts."""

    def __init__(self, max_seconds: float = 2700.0, reserve_seconds: float = 60.0):
        self.started = time.monotonic()
        self.max_seconds = float(max_seconds)
        self.soft_limit = max(10.0, self.max_seconds - float(reserve_seconds))

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self.started

    @property
    def remaining(self) -> float:
        return max(0.0, self.soft_limit - self.elapsed)

    def check(self, where: str = "") -> None:
        if self.elapsed >= self.soft_limit:
            raise BudgetExceeded(
                f"FG-GPU-04 session budget reached ({self.elapsed:.1f}s >= {self.soft_limit:.1f}s) at {where}"
            )


class NVMLMonitor:
    """Lightweight ctypes NVML reader for power (mW), temperature (C), and memory."""

    def __init__(self, index: int = 0):
        self._lib = None
        self._handle = None
        self.available = False
        try:
            for name in ("nvml.dll", "libnvidia-ml.so.1"):
                try:
                    lib = ctypes.CDLL(name)
                    break
                except OSError:
                    lib = None
            if lib is None:
                return
            if lib.nvmlInit_v2() != 0:
                return
            handle = ctypes.c_void_p()
            if lib.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(handle)) != 0:
                return
            self._lib = lib
            self._handle = handle
            self.available = True
        except Exception:
            self.available = False

    def sample(self) -> dict | None:
        if not self.available:
            return None
        power_mw = ctypes.c_uint(0)
        temp_c = ctypes.c_uint(0)
        ok_p = self._lib.nvmlDeviceGetPowerUsage(self._handle, ctypes.byref(power_mw)) == 0
        ok_t = self._lib.nvmlDeviceGetTemperature(self._handle, 0, ctypes.byref(temp_c)) == 0
        return {
            "power_w": (power_mw.value / 1000.0) if ok_p else None,
            "temperature_c": int(temp_c.value) if ok_t else None,
        }


class EnergyTracker:
    """Background NVML power integrator returning total Joules during a timed region."""

    def __init__(self, monitor: NVMLMonitor, interval_s: float = 0.05):
        self.monitor = monitor
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples: list[tuple[float, float]] = []
        self.max_temp_c: int | None = None

    def __enter__(self) -> EnergyTracker:
        if not self.monitor.available:
            return self
        self._stop.clear()
        self.samples.clear()
        self.max_temp_c = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.is_set():
            s = self.monitor.sample()
            if s and s["power_w"] is not None:
                self.samples.append((time.perf_counter(), float(s["power_w"])))
            if s and s["temperature_c"] is not None:
                self.max_temp_c = max(self.max_temp_c or 0, s["temperature_c"])
            self._stop.wait(self.interval_s)

    def __exit__(self, *_exc) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=1.0)
            self._thread = None

    def joules(self, fallback_wall_s: float) -> float | None:
        if not self.samples:
            return None
        if len(self.samples) == 1:
            return self.samples[0][1] * fallback_wall_s
        total = 0.0
        for (t0, p0), (t1, p1) in zip(self.samples[:-1], self.samples[1:], strict=True):
            total += 0.5 * (p0 + p1) * (t1 - t0)
        covered = self.samples[-1][0] - self.samples[0][0]
        if covered > 1e-6 and fallback_wall_s > covered:
            total *= fallback_wall_s / covered
        return total


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    idx = min(len(xs) - 1, max(0, math.ceil((pct / 100.0) * len(xs)) - 1))
    return float(xs[idx])


def paired_root_bootstrap(
    arm_by_root: dict[str, dict[str, float]],
    base_by_root: dict[str, dict[str, float]],
    *,
    resamples: int = 10000,
    seed: int = 20261201,
) -> dict:
    """Paired bootstrap over independent roots for aggregate committed tok/s speedup."""
    roots = sorted(set(arm_by_root) & set(base_by_root))
    if not roots:
        return {"roots": 0, "point": 0.0, "lo95": 0.0, "hi95": 0.0, "resamples": resamples}

    def ratio(selected: list[str]) -> float:
        a_tok = sum(arm_by_root[r]["tokens"] for r in selected)
        a_sec = sum(arm_by_root[r]["seconds"] for r in selected)
        b_tok = sum(base_by_root[r]["tokens"] for r in selected)
        b_sec = sum(base_by_root[r]["seconds"] for r in selected)
        if a_sec <= 0 or b_sec <= 0 or b_tok <= 0:
            return 0.0
        return (a_tok / a_sec) / (b_tok / b_sec)

    point = ratio(roots)
    rng = random.Random(seed)
    n = len(roots)
    draws = [ratio([roots[rng.randrange(n)] for _ in range(n)]) for _ in range(resamples)]
    draws.sort()
    lo = draws[int(0.025 * (resamples - 1))]
    hi = draws[int(0.975 * (resamples - 1))]
    return {
        "roots": n,
        "point": round(point, 6),
        "lo95": round(lo, 6),
        "hi95": round(hi, 6),
        "resamples": resamples,
        "seed": seed,
    }


def summarize_tps(by_root: dict[str, dict[str, float]], *, resamples: int = 5000, seed: int = 20261201) -> dict:
    roots = sorted(by_root)
    if not roots:
        return {"point": 0.0, "lo95": 0.0, "hi95": 0.0}

    def rate(selected: list[str]) -> float:
        tok = sum(by_root[r]["tokens"] for r in selected)
        sec = sum(by_root[r]["seconds"] for r in selected)
        return tok / sec if sec > 0 else 0.0

    point = rate(roots)
    rng = random.Random(seed)
    n = len(roots)
    draws = sorted(rate([roots[rng.randrange(n)] for _ in range(n)]) for _ in range(resamples))
    return {
        "point": round(point, 4),
        "lo95": round(draws[int(0.025 * (resamples - 1))], 4),
        "hi95": round(draws[int(0.975 * (resamples - 1))], 4),
        "median_root_tps": round(
            statistics.median(by_root[r]["tokens"] / max(by_root[r]["seconds"], 1e-9) for r in roots), 4
        ),
    }
