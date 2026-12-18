"""Fixed-input aligned residual write derivatives for offline SE14 qualification.

The key, value, decay and input contribution to the logit must be fixed
with respect to the memory state. No checkpoint I/O occurs here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


@dataclass(frozen=True)
class AlignedWriteDiagnostic:
    key: np.ndarray
    read: np.ndarray
    residual: np.ndarray
    decay: float
    gate: float
    logit: float
    gate_lipschitz: float
    gradient: np.ndarray | None
    read_gain: float | None
    full_gain: float | None
    frozen_gain: float

    def ball_gain_bound(self, radius: float) -> float:
        """Conservative real-arithmetic Lipschitz bound on a state ball.

        Floating point evaluation is not outward-rounded interval arithmetic.
        """
        if not math.isfinite(radius) or radius < 0:
            raise ValueError("radius must be finite and nonnegative")
        c_min = _sigmoid(self.logit - 4.0 * self.gate_lipschitz * radius)
        r_max = float(np.linalg.norm(self.residual)) + self.decay * radius
        return max(self.decay, self.decay * (1.0 - c_min) + r_max * self.gate_lipschitz)

    def _direction(self, direction: np.ndarray) -> np.ndarray:
        d = np.asarray(direction, dtype=np.float64)
        if d.shape != (self.key.size, self.read.size) or not np.isfinite(d).all():
            raise ValueError("invalid direction shape or values")
        if self.gradient is None:
            raise ValueError("norm nondifferentiability: point derivative not qualified")
        return d

    def jvp(self, direction: np.ndarray) -> np.ndarray:
        d = self._direction(direction)
        assert self.gradient is not None
        dr = self.key @ d
        return self.decay * d + np.outer(
            self.key, self.residual * float(self.gradient @ dr) - self.decay * self.gate * dr
        )

    def vjp(self, cotangent: np.ndarray) -> np.ndarray:
        d = self._direction(cotangent)
        assert self.gradient is not None
        dr = self.key @ d
        return self.decay * d + np.outer(
            self.key, self.gradient * float(self.residual @ dr) - self.decay * self.gate * dr
        )


def diagnose_aligned_write(
    state: np.ndarray,
    key: np.ndarray,
    value: np.ndarray,
    *,
    bias: float,
    read_weight: float,
    residual_weight: float,
    decay: float = 1.0,
    zero_tol: float = 1e-12,
) -> AlignedWriteDiagnostic:
    """Analyze the complete state Jacobian for the fixed-input contract.

    Gate = sigmoid(bias + read_weight * ||k^T S||
                         + residual_weight * ||v - decay * k^T S||).
    At non-smooth norms return a conservative bound and withhold the point gain.
    """
    s = np.asarray(state, dtype=np.float64)
    k = np.asarray(key, dtype=np.float64)
    v = np.asarray(value, dtype=np.float64)
    if k.ndim != 1 or v.ndim != 1 or not k.size or not v.size or s.shape != (k.size, v.size):
        raise ValueError("incompatible state, key, value dimensions")
    if not all(np.isfinite(a).all() for a in (s, k, v)):
        raise ValueError("nonfinite state, key or value")
    if not all(math.isfinite(x) for x in (bias, read_weight, residual_weight, decay, zero_tol)):
        raise ValueError("nonfinite scalar")
    if not 0.0 <= decay <= 1.0 or zero_tol <= 0.0:
        raise ValueError("invalid decay or zero tolerance")
    if not math.isclose(float(np.linalg.norm(k)), 1.0, rel_tol=0.0, abs_tol=1e-10):
        raise ValueError("key must be unit normalized in diagnostic arithmetic")
    y = k @ s
    r = v - decay * y
    ny, nr = float(np.linalg.norm(y)), float(np.linalg.norm(r))
    logit = bias + read_weight * ny + residual_weight * nr
    if not all(math.isfinite(x) for x in (ny, nr, logit)):
        raise ValueError("nonfinite derived norm or logit")
    c = _sigmoid(logit)
    a = decay * (1.0 - c)
    lip = (abs(read_weight) + decay * abs(residual_weight)) / 4.0
    frozen = decay if k.size > 1 else a
    g = None
    read_gain = None
    full_gain = None
    smooth = (read_weight == 0 or ny > zero_tol) and (
        decay * residual_weight == 0 or nr > zero_tol
    )
    if smooth:
        g = np.zeros_like(y)
        if read_weight != 0:
            g += read_weight * y / ny
        if decay * residual_weight != 0:
            g -= decay * residual_weight * r / nr
        g *= c * (1.0 - c)
        d = float(r @ g)
        if v.size == 1:
            read_gain = abs(a + d)
        else:
            off = nr * float(np.linalg.norm(g - (d / nr) * (r / nr))) if nr > 0 else 0.0
            read_gain = 0.5 * (math.hypot(2.0 * a + d, off) + math.hypot(d, off))
        full_gain = max(decay, read_gain) if k.size > 1 else read_gain
    return AlignedWriteDiagnostic(k.copy(), y, r, decay, c, logit, lip, g, read_gain, full_gain, frozen)
