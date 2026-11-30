"""Offline recurrent-memory diagnostics. Does not load or modify checkpoints."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

Mode = Literal["asym", "symmetric", "scalar"]
Array = NDArray[np.float64]


def _validated(key: Array, gate: Array) -> tuple[Array, Array]:
    k = np.asarray(key, dtype=np.float64)
    b = np.asarray(gate, dtype=np.float64)
    if k.ndim != 1 or k.size == 0 or b.shape != k.shape:
        raise ValueError("expected nonempty matching key and gate vectors")
    if not np.isfinite(k).all() or not np.isfinite(b).all():
        raise ValueError("nonfinite key or gate")
    if not np.isclose(np.linalg.norm(k), 1.0, rtol=0.0, atol=1e-6):
        raise ValueError("key must be unit norm")
    if np.any((b < 0) | (b > 1)):
        raise ValueError("gate must lie in [0, 1]")
    return k, b


def factors(key: Array, gate: Array, mode: Mode) -> tuple[Array, Array]:
    """Return left/right factors of I - l r^T, with no writes."""
    k, b = _validated(key, gate)
    if mode == "asym":
        return k, b * k
    if mode == "symmetric":
        u = np.sqrt(b) * k
        return u, u
    if mode == "scalar":
        return float(np.dot(b, k * k)) * k, k
    raise ValueError(f"unknown erase mode: {mode}")


def rank_one_gain(left: Array, right: Array) -> float:
    """Largest singular value of I - l r^T, using a two-dimensional reduction."""
    l = np.asarray(left, dtype=np.float64)
    r = np.asarray(right, dtype=np.float64)
    if l.ndim != 1 or l.size == 0 or l.shape != r.shape:
        raise ValueError("expected nonempty matching factor vectors")
    if not np.isfinite(l).all() or not np.isfinite(r).all():
        raise ValueError("nonfinite factors")
    a = float(np.linalg.norm(l))
    if a == 0:
        return 1.0
    dot = float(l @ r)
    if l.size == 1:
        return abs(1 - dot)
    perp = r - (dot / a) * (l / a)
    off = a * float(np.linalg.norm(perp))
    return float((np.hypot(2 - dot, off) + np.hypot(dot, off)) / 2)


def _norm(state: Array) -> float:
    scale = float(np.max(np.abs(state)))
    return 0.0 if scale == 0 else float(scale * np.linalg.norm(state / scale))


def aligned_delta(state: Array, key: Array, gate: Array, value: Array) -> Array:
    """Scalar-key residual write. Inputs are never mutated."""
    k, b = _validated(key, gate)
    s = np.asarray(state, dtype=np.float64)
    v = np.asarray(value, dtype=np.float64)
    if s.ndim != 2 or s.shape != (k.size, v.size) or v.ndim != 1:
        raise ValueError("state/key/value dimensions disagree")
    if not np.isfinite(s).all() or not np.isfinite(v).all():
        raise ValueError("nonfinite state or value")
    c = float(np.dot(b, k * k))
    result = s + c * np.outer(k, v - k @ s)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite residual write")
    return result


@dataclass(frozen=True)
class ReplayReceipt:
    steps: int
    initial_norm: float
    final_log10_ratio: float | None
    max_log10_ratio: float | None
    max_step_gain: float
    expansive_steps: int
    annihilated: bool


def erase_replay(state: Array, keys: Array, gates: Array, mode: Mode) -> ReplayReceipt:
    """Scaled float64 erase-only replay; do not interpret as raw dtype overflow evidence.

    The caller supplies a post-warmup state and frozen key/gate traces. This is a
    conditional replay of those traces, not a free-running nonlinear Jacobian test.
    """
    s = np.array(state, dtype=np.float64, copy=True)
    ks = np.asarray(keys, dtype=np.float64)
    bs = np.asarray(gates, dtype=np.float64)
    if (
        s.ndim != 2 or s.size == 0 or ks.ndim != 2
        or ks.shape != bs.shape or ks.shape[1] != s.shape[0]
    ):
        raise ValueError("state and trace dimensions disagree")
    if not np.isfinite(s).all():
        raise ValueError("nonfinite initial state")
    if mode not in ("asym", "symmetric", "scalar"):
        raise ValueError(f"unknown erase mode: {mode}")
    initial = _norm(s)
    if not np.isfinite(initial):
        raise ValueError("initial norm exceeds float64 diagnostic range")
    zero = initial == 0.0
    if not zero:
        s /= initial
    log_ratio = 0.0
    high = 0.0
    max_gain = 0.0
    expansive = 0
    for k, b in zip(ks, bs, strict=True):
        l, r = factors(k, b, mode)
        gain = rank_one_gain(l, r)
        max_gain = max(max_gain, gain)
        expansive += int(gain > 1 + 1e-6)
        if zero:
            continue
        s -= np.outer(l, r @ s)
        n = _norm(s)
        if n == 0:
            zero = True
            continue
        s /= n
        log_ratio += float(np.log10(n))
        high = max(high, log_ratio)
    return ReplayReceipt(
        len(ks), initial, None if zero else log_ratio,
        None if initial == 0 else high, max_gain, expansive, zero and initial > 0,
    )
