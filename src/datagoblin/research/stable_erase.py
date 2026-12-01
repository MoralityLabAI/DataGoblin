"""Offline recurrent-memory diagnostics and SE13 counterfactual operators.

Does not load or modify checkpoints on import.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

Mode = Literal["asym", "symmetric", "scalar"]
CounterfactualArm = Literal[
    "A_native_asym",
    "B_symmetric",
    "C_scalar_key",
    "D_spectral_norm",
    "E_key_aligned_proj",
    "F_aligned_residual",
    "G_native_reset",
    "H_erase_disabled",
]
COUNTERFACTUAL_ARMS: tuple[CounterfactualArm, ...] = (
    "A_native_asym",
    "B_symmetric",
    "C_scalar_key",
    "D_spectral_norm",
    "E_key_aligned_proj",
    "F_aligned_residual",
    "G_native_reset",
    "H_erase_disabled",
)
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
    """Return left/right factors of I - left @ right^T, with no writes."""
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
    """Largest singular value of I - left @ right^T, using a two-dimensional reduction."""
    left_vec = np.asarray(left, dtype=np.float64)
    right_vec = np.asarray(right, dtype=np.float64)
    if left_vec.ndim != 1 or left_vec.size == 0 or left_vec.shape != right_vec.shape:
        raise ValueError("expected nonempty matching factor vectors")
    if not np.isfinite(left_vec).all() or not np.isfinite(right_vec).all():
        raise ValueError("nonfinite factors")
    norm_l = float(np.linalg.norm(left_vec))
    if norm_l == 0:
        return 1.0
    dot = float(left_vec @ right_vec)
    if left_vec.size == 1:
        return abs(1 - dot)
    perp = right_vec - (dot / norm_l) * (left_vec / norm_l)
    off = norm_l * float(np.linalg.norm(perp))
    return float((np.hypot(2 - dot, off) + np.hypot(dot, off)) / 2)


def _norm(state: Array) -> float:
    scale = float(np.max(np.abs(state)))
    return 0.0 if scale == 0 else float(scale * np.linalg.norm(state / scale))


def aligned_delta(state: Array, key: Array, gate: Array, value: Array, *, decay: float = 1.0) -> Array:
    """Scalar-key aligned residual write S' = alpha*S + c*k*(v - alpha*k^T S)^T.

    Inputs are never mutated.
    """
    k, b = _validated(key, gate)
    if not (0.0 <= decay <= 1.0):
        raise ValueError("decay must lie in [0, 1]")
    s = np.asarray(state, dtype=np.float64)
    v = np.asarray(value, dtype=np.float64)
    if s.ndim != 2 or s.shape != (k.size, v.size) or v.ndim != 1:
        raise ValueError("state/key/value dimensions disagree")
    if not np.isfinite(s).all() or not np.isfinite(v).all():
        raise ValueError("nonfinite state or value")
    c = float(np.dot(b, k * k))
    decayed = decay * s
    result = decayed + c * np.outer(k, v - k @ decayed)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite residual write")
    return result


def arm_transition_gain(key: Array, gate: Array, arm: CounterfactualArm, *, decay: float = 1.0) -> float:
    """Exact spectral norm of the linear state-transition operator for a counterfactual arm."""
    k, b = _validated(key, gate)
    if not (0.0 <= decay <= 1.0):
        raise ValueError("decay must lie in [0, 1]")
    if arm == "A_native_asym":
        return float(decay * rank_one_gain(k, b * k))
    if arm == "B_symmetric":
        u = np.sqrt(b) * k
        return float(decay * rank_one_gain(u, u))
    if arm in ("C_scalar_key", "F_aligned_residual"):
        c = float(np.dot(b, k * k))
        return float(decay * rank_one_gain(c * k, k))
    if arm == "D_spectral_norm":
        raw_gain = rank_one_gain(k, b * k)
        return float(decay * raw_gain / max(1.0, raw_gain))
    if arm == "E_key_aligned_proj":
        return float(decay * rank_one_gain(k, k))
    if arm == "G_native_reset":
        return 0.0
    if arm == "H_erase_disabled":
        return float(decay)
    raise ValueError(f"unknown counterfactual arm: {arm}")


def apply_counterfactual_step(
    state: Array,
    key: Array,
    gate: Array,
    arm: CounterfactualArm,
    *,
    write_left: Array | None = None,
    write_right: Array | None = None,
    value: Array | None = None,
    decay: float = 1.0,
    reset: bool = False,
) -> Array:
    """Apply one matched counterfactual state transition for arms A-H.

    Additive writes (write_left @ write_right^T) are held identical across arms A-E and H.
    Arm F (aligned residual write) is a distinct write architecture using ``value`` when present,
    and reduces to scalar-key erase when ``value is None`` (write-suppressed erase replay).
    Arm G is a deterministic reset control.
    """
    k, b = _validated(key, gate)
    if not (0.0 <= decay <= 1.0):
        raise ValueError("decay must lie in [0, 1]")
    s = np.asarray(state, dtype=np.float64)
    if s.ndim != 2 or s.shape[0] != k.size:
        raise ValueError("state and key dimensions disagree")

    if arm == "G_native_reset":
        out = np.zeros_like(s) if reset else decay * s.copy()
        if write_left is not None and write_right is not None:
            out = out + np.outer(write_left, write_right)
        return out

    if arm == "H_erase_disabled":
        out = decay * s.copy()
        if write_left is not None and write_right is not None:
            out = out + np.outer(write_left, write_right)
        return out

    if arm == "F_aligned_residual":
        c = float(np.dot(b, k * k))
        decayed = decay * s
        if value is not None:
            v = np.asarray(value, dtype=np.float64)
            return decayed + c * np.outer(k, v - k @ decayed)
        return decayed - c * np.outer(k, k @ decayed)

    if arm == "A_native_asym":
        left_vec, right_vec = k, b * k
        erased = decay * (s - np.outer(left_vec, right_vec @ s))
    elif arm == "B_symmetric":
        u = np.sqrt(b) * k
        erased = decay * (s - np.outer(u, u @ s))
    elif arm == "C_scalar_key":
        c = float(np.dot(b, k * k))
        erased = decay * (s - c * np.outer(k, k @ s))
    elif arm == "D_spectral_norm":
        raw_gain = rank_one_gain(k, b * k)
        scale = max(1.0, raw_gain)
        erased = (decay / scale) * (s - np.outer(k, (b * k) @ s))
    elif arm == "E_key_aligned_proj":
        erased = decay * (s - np.outer(k, k @ s))
    else:
        raise ValueError(f"unknown counterfactual arm: {arm}")

    if write_left is not None and write_right is not None:
        return erased + np.outer(write_left, write_right)
    return erased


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
        s.ndim != 2
        or s.size == 0
        or ks.ndim != 2
        or ks.shape != bs.shape
        or ks.shape[1] != s.shape[0]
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
        left_vec, right_vec = factors(k, b, mode)
        gain = rank_one_gain(left_vec, right_vec)
        max_gain = max(max_gain, gain)
        expansive += int(gain > 1 + 1e-6)
        if zero:
            continue
        s -= np.outer(left_vec, right_vec @ s)
        n = _norm(s)
        if n == 0:
            zero = True
            continue
        s /= n
        log_ratio += float(np.log10(n))
        high = max(high, log_ratio)
    return ReplayReceipt(
        len(ks),
        initial,
        None if zero else log_ratio,
        None if initial == 0 else high,
        max_gain,
        expansive,
        zero and initial > 0,
    )
