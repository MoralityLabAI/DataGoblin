"""SE17-NATIVE Stages A, B, and C: Norm-corrected residual retention, exact dyadic
finite-precision postcondition verification, and evidence-conditioned bounded writes.

1. Stage A (Norm-Corrected Retention for Arbitrary Nonzero Key k):
       r = v - alpha * (k @ S)
       q = (gamma * tau / (tau + ||r||_2)) * r
       S_next = alpha * S + outer(k / dot(k, k), r - q)
   Rejects zero and numerically degenerate keys (||k||_2 < min_key_norm or nonfinite).
   In real arithmetic, k @ S_next = v - q identically for ANY nonzero non-unit key k,
   so ||r_post||_2 <= gamma * tau, ||J_key||_2 <= alpha * gamma, and ||J_full||_2 <= alpha.

2. Stage B (Exact Dyadic Postconditions & Storage/Compute Precision Separation):
   Every IEEE-754 float (FP64, FP32, FP16, BF16) and affine quantized state (INT8, INT4)
   decodes bit-exactly into Python `fractions.Fraction` dyadic rationals. The decoded
   stored-state residual r_post = v - k @ S_decoded is verified EXACTLY with zero rounding:
       sum_j (r_post[j])^2 <= (gamma * tau)^2.
   Supports deterministic precision escalation and explicit abstention/rejection.

3. Stage C (Evidence-Conditioned Bounded Writes):
       s = ||r||_2,  L = B * ||k||_2
       h = max(gamma * tau * s / (tau + s), s - L)
       q = (h / s) * r  (or 0 if s == 0)
       S_next = alpha * S + outer(k / dot(k, k), r - q)
   Guarantees ||Delta S_write||_F <= B unconditionally, ||J_full||_2 <= alpha everywhere,
   and ||r_post||_2 <= gamma * tau if and only if ||r||_2 <= B * ||k||_2 + gamma * tau.
"""
from __future__ import annotations

import hashlib
import math
import struct
import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np

try:
    import torch
    from torch import Tensor
except ImportError:  # pragma: no cover - optional neural extra
    torch = None  # type: ignore[assignment]
    Tensor = Any  # type: ignore[misc, assignment]

from datagoblin.domain.evidence import EvidenceClaim, EvidenceType
from datagoblin.domain.experiments import LifecycleStatus
from datagoblin.research.membrane import (
    EvidenceVerification,
    ProposalAction,
    ResearchMembrane,
    ResearchProposal,
)
from datagoblin.research.state import ResearchState, TransitionAuthority

MIN_KEY_NORM: float = 1e-6


class DegenerateKeyError(ValueError):
    """Raised when key k is zero, non-finite, or numerically degenerate."""


def validate_nonzero_key(k: np.ndarray, *, min_norm: float = MIN_KEY_NORM) -> float:
    kv = np.asarray(k, dtype=np.float64)
    if kv.ndim != 1 or kv.size == 0 or not np.isfinite(kv).all():
        raise DegenerateKeyError("key must be a finite 1-D vector")
    kn = float(np.linalg.norm(kv))
    if not math.isfinite(kn) or kn < min_norm:
        raise DegenerateKeyError(f"degenerate key norm {kn} < {min_norm}")
    k_dot = float(np.dot(kv, kv))
    if not math.isfinite(k_dot) or k_dot <= 0.0:
        raise DegenerateKeyError(f"degenerate key squared norm {k_dot}")
    return kn


def _validate_scalars(alpha: float, gamma: float, tau: float, bound_b: float | None = None) -> None:
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must lie in [0, 1], got {alpha}")
    if not (0.0 <= gamma <= 1.0):
        raise ValueError(f"gamma must lie in [0, 1], got {gamma}")
    if tau <= 0.0 or not math.isfinite(tau):
        raise ValueError(f"tau must be finite > 0, got {tau}")
    if bound_b is not None and (bound_b < 0.0 or not math.isfinite(bound_b)):
        raise ValueError(f"B must be finite >= 0, got {bound_b}")


# ---------------------------------------------------------------------------
# Stage A: Norm-Corrected Retention & Analytical Jacobian
# ---------------------------------------------------------------------------


def norm_corrected_retention_np(
    state: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    alpha: float = 1.0,
    gamma: float = 0.5,
    tau: float = 0.5,
    min_key_norm: float = MIN_KEY_NORM,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Norm-corrected residual retention in float64 returning (S_next, r_pre, r_post)."""
    s = np.asarray(state, dtype=np.float64)
    kv = np.asarray(k, dtype=np.float64)
    vv = np.asarray(v, dtype=np.float64)
    validate_nonzero_key(kv, min_norm=min_key_norm)
    _validate_scalars(alpha, gamma, tau)
    r = vv - alpha * (kv @ s)
    rn = float(np.linalg.norm(r))
    q = (gamma * tau / (tau + rn)) * r
    k_scaled = kv / float(np.dot(kv, kv))
    s_next = alpha * s + np.outer(k_scaled, r - q)
    r_post = vv - (kv @ s_next)
    return s_next, r, r_post


def norm_corrected_retention_torch(
    state: Tensor,
    k: Tensor,
    v: Tensor,
    alpha: Tensor | float,
    gamma: Tensor | float,
    tau: Tensor | float,
) -> Tensor:
    """Differentiable PyTorch norm-corrected residual retention (exact at r=0)."""
    if torch is None:
        raise ImportError("norm_corrected_retention_torch requires optional 'torch'")
    k_dot = torch.dot(k, k)
    r = v - alpha * (k @ state)
    sq = r.square().sum(dim=-1, keepdim=True)
    rn = torch.where(sq > 0, torch.sqrt(torch.where(sq > 0, sq, sq.new_ones(()))), sq.new_zeros(()))
    q = (gamma * tau / (tau + rn)) * r
    return alpha * state + torch.outer(k / k_dot, r - q)


def analytical_norm_corrected_jacobian(
    state: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    alpha: float = 1.0,
    gamma: float = 0.5,
    tau: float = 0.5,
    bound_b: float | None = None,
    min_key_norm: float = MIN_KEY_NORM,
) -> tuple[np.ndarray, dict[str, float]]:
    """Exact (d*m, d*m) Jacobian for norm-corrected retention (and optional Stage C B-bound)."""
    s = np.asarray(state, dtype=np.float64)
    kv = np.asarray(k, dtype=np.float64)
    vv = np.asarray(v, dtype=np.float64)
    kn = validate_nonzero_key(kv, min_norm=min_key_norm)
    _validate_scalars(alpha, gamma, tau, bound_b)
    d, m = s.shape
    r = vv - alpha * (kv @ s)
    rn = float(np.linalg.norm(r))

    cap_active = False
    if bound_b is not None:
        lim = bound_b * kn
        h_ret = (gamma * tau * rn / (tau + rn)) if rn > 0.0 else 0.0
        if rn > 0.0 and (rn - lim) > h_ret:
            cap_active = True
            nu_tan = (rn - lim) / rn
            nu_rad = 1.0
        elif rn == 0.0:
            nu_tan = gamma
            nu_rad = gamma
        else:
            nu_tan = gamma * tau / (tau + rn)
            nu_rad = gamma * (tau * tau) / ((tau + rn) ** 2)
    else:
        if rn == 0.0:
            nu_tan = gamma
            nu_rad = gamma
        else:
            nu_tan = gamma * tau / (tau + rn)
            nu_rad = gamma * (tau * tau) / ((tau + rn) ** 2)

    if rn == 0.0:
        j_q = nu_tan * np.eye(m, dtype=np.float64)
    else:
        r_hat = r / rn
        j_q = nu_tan * np.eye(m, dtype=np.float64) + (nu_rad - nu_tan) * np.outer(r_hat, r_hat)

    k_hat = kv / kn
    p_k = np.outer(k_hat, k_hat)
    eye_d = np.eye(d, dtype=np.float64)
    eye_m = np.eye(m, dtype=np.float64)
    jac = alpha * (np.kron(eye_d, eye_m) - np.kron(p_k, eye_m - j_q))

    sv_key = float(np.linalg.norm(alpha * j_q, 2))
    sv_full = float(np.linalg.norm(jac, 2))
    return jac, {
        "key_norm": kn,
        "r_pre_norm": rn,
        "displacement_cap_active": float(cap_active),
        "nu_tan": nu_tan,
        "nu_rad": nu_rad,
        "key_aligned_gain": sv_key,
        "full_jacobian_gain": sv_full,
        "bound_alpha": alpha,
        "bound_alpha_gamma": alpha * gamma,
        "bound_gamma_tau": gamma * tau,
    }


def validate_stage_a_norm_corrected() -> dict[str, Any]:
    """Validate Stage A theorem for non-unit keys (||k|| in [0.05..20.0]), zero residual,
    extreme residual, d=1, degenerate key rejection, and direct SE16 vs SE17 drift comparison."""
    if torch is None:
        raise ImportError("validate_stage_a_norm_corrected requires optional 'torch'")
    from torch.func import jacrev

    rng = np.random.default_rng(1701)

    # 1) Reject zero and degenerate keys
    rej_ok = True
    for bad_k in (np.zeros(6), np.full(6, 1e-12), np.array([math.nan, 1.0, 0.0, 0.0, 0.0, 0.0])):
        try:
            norm_corrected_retention_np(np.zeros((6, 4)), bad_k, np.ones(4))
            rej_ok = False
        except DegenerateKeyError:
            pass

    # 2) Exact validation across arbitrary nonzero non-unit keys
    cases = [
        ("nonunit_small_k_0.2", 6, 4, 0.2, 0.95, 0.6, 0.5, "generic"),
        ("nonunit_large_k_5.0", 6, 4, 5.0, 0.95, 0.6, 0.5, "generic"),
        ("nonunit_extreme_k_20.0", 5, 4, 20.0, 1.0, 0.7, 0.5, "large_r"),
        ("nonunit_zero_r_k_3.5", 5, 4, 3.5, 1.0, 0.7, 0.5, "zero_r"),
        ("nonunit_extreme_r_1e6_k_0.5", 5, 4, 0.5, 1.0, 0.8, 0.5, "extreme_r"),
        ("nonunit_scalar_d1_k_4.0", 1, 4, 4.0, 0.9, 0.6, 0.5, "generic"),
        ("nonunit_alpha1_gamma1_k_0.1", 5, 4, 0.1, 1.0, 1.0, 0.25, "generic"),
    ]
    rows: list[dict[str, Any]] = []
    for name, d, m, k_scale, alpha, gamma, tau, mode in cases:
        s_np = rng.normal(size=(d, m)).astype(np.float64)
        k_np = rng.normal(size=d).astype(np.float64)
        k_np = (k_np / np.linalg.norm(k_np)) * k_scale
        u = rng.normal(size=m)
        u /= np.linalg.norm(u)
        if mode == "zero_r":
            v_np = alpha * (k_np @ s_np)
        elif mode == "large_r":
            v_np = alpha * (k_np @ s_np) + 1e3 * u
        elif mode == "extreme_r":
            v_np = alpha * (k_np @ s_np) + 1e6 * u
        else:
            v_np = rng.normal(size=m).astype(np.float64) * 5.0

        _, _, rp = norm_corrected_retention_np(s_np, k_np, v_np, alpha=alpha, gamma=gamma, tau=tau)
        rp_norm = float(np.linalg.norm(rp))
        j_ana, diag = analytical_norm_corrected_jacobian(s_np, k_np, v_np, alpha=alpha, gamma=gamma, tau=tau)

        s_t = torch.from_numpy(s_np)
        k_t = torch.from_numpy(k_np)
        v_t = torch.from_numpy(v_np)

        def _f(
            st: Tensor,
            _k: Tensor = k_t,
            _v: Tensor = v_t,
            _a: float = alpha,
            _g: float = gamma,
            _t: float = tau,
        ) -> Tensor:
            return norm_corrected_retention_torch(st, _k, _v, _a, _g, _t)

        j_rev = jacrev(_f)(s_t).reshape(d * m, d * m).numpy()
        diff_jacrev = float(np.max(np.abs(j_ana - j_rev)))

        fd_h = 1e-8 if mode == "zero_r" else (1e-3 if mode == "extreme_r" else (1e-5 if mode == "large_r" else 1e-7))
        j_fd = np.zeros_like(j_ana)
        for col in range(d * m):
            e = np.zeros((d, m), dtype=np.float64)
            e.ravel()[col] = fd_h
            sp, _, _ = norm_corrected_retention_np(s_np + e, k_np, v_np, alpha=alpha, gamma=gamma, tau=tau)
            sm, _, _ = norm_corrected_retention_np(s_np - e, k_np, v_np, alpha=alpha, gamma=gamma, tau=tau)
            j_fd[:, col] = ((sp - sm) / (2.0 * fd_h)).ravel()
        diff_fd = float(np.max(np.abs(j_ana - j_fd)))

        passed = (
            rp_norm <= gamma * tau + 1e-9
            and diag["key_aligned_gain"] <= alpha * gamma + 1e-12
            and diag["full_jacobian_gain"] <= alpha + 1e-12
            and (d > 1 or diag["full_jacobian_gain"] <= alpha * gamma + 1e-12)
            and diff_jacrev <= 1e-10
            and diff_fd <= 1e-5
        )
        rows.append(
            {
                "case": name,
                "key_norm": k_scale,
                "d": d,
                "r_post_norm": round(rp_norm, 10),
                "bound_gamma_tau": round(gamma * tau, 10),
                "key_aligned_gain": round(diag["key_aligned_gain"], 10),
                "bound_alpha_gamma": round(alpha * gamma, 10),
                "full_jacobian_gain": round(diag["full_jacobian_gain"], 10),
                "bound_alpha": alpha,
                "max_abs_diff_vs_jacrev": diff_jacrev,
                "max_abs_diff_vs_fd": diff_fd,
                "passed": passed,
            }
        )

    # 3) Direct SE16 vs SE17 comparison under key quantization (INT8 / BF16) and norm drift delta_k
    drift_rows: list[dict[str, Any]] = []
    s0 = rng.normal(size=(16, 8)).astype(np.float64)
    k_base = rng.normal(size=16).astype(np.float64)
    k_base /= np.linalg.norm(k_base)
    v0 = rng.normal(size=8).astype(np.float64) * 20.0
    for label, k_mod in (
        ("exact_unit", k_base),
        ("drift_+1pct", k_base * 1.01),
        ("drift_-1pct", k_base * 0.99),
        ("drift_+5pct", k_base * 1.05),
        ("drift_-5pct", k_base * 0.95),
        ("int8_quantized_key", np.round(k_base / (np.max(np.abs(k_base)) / 127.0)) * (np.max(np.abs(k_base)) / 127.0)),
        ("bf16_quantized_key", torch.from_numpy(k_base).to(torch.bfloat16).double().numpy()),
    ):
        r16 = v0 - (k_mod @ s0)
        q16 = (0.5 * 0.5 / (0.5 + float(np.linalg.norm(r16)))) * r16
        s16_next = s0 + np.outer(k_mod, r16 - q16)
        rp16 = float(np.linalg.norm(v0 - (k_mod @ s16_next)))
        _, _, rp17_v = norm_corrected_retention_np(s0, k_mod, v0, alpha=1.0, gamma=0.5, tau=0.5)
        rp17 = float(np.linalg.norm(rp17_v))
        drift_rows.append(
            {
                "perturbation": label,
                "key_norm": round(float(np.linalg.norm(k_mod)), 8),
                "bound_gamma_tau": 0.25,
                "se16_r_post_norm": round(rp16, 8),
                "se16_excess": round(max(0.0, rp16 - 0.25), 8),
                "se17_norm_corrected_r_post_norm": round(rp17, 8),
                "se17_excess": round(max(0.0, rp17 - 0.25), 8),
            }
        )

    return {
        "degenerate_keys_rejected": rej_ok,
        "all_exact_cases_passed": all(r["passed"] for r in rows),
        "exact_cases": rows,
        "se16_vs_se17_key_drift_comparison": drift_rows,
    }


# ---------------------------------------------------------------------------
# Stage B: Exact Dyadic Postconditions & Packed Multi-Precision Storage
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EncodedStateBlob:
    storage_format: str
    shape: tuple[int, int]
    payload: bytes
    stored_bytes: int


def encode_state_storage(state: np.ndarray, storage_format: str) -> EncodedStateBlob:
    """Genuinely serialize state matrix S into precision-specific wire bytes."""
    arr = np.asarray(state, dtype=np.float64)
    d, m = arr.shape
    hdr = struct.pack("<4sHH", storage_format.encode("ascii")[:4].ljust(4, b"_"), d, m)
    if storage_format == "fp64":
        body = arr.astype("<f8").tobytes()
    elif storage_format == "fp32":
        body = arr.astype("<f4").tobytes()
    elif storage_format == "fp16":
        body = arr.astype("<f2").tobytes()
    elif storage_format == "bf16":
        if torch is None:
            raise ImportError("bf16 requires torch")
        raw_u16 = torch.from_numpy(arr.astype(np.float32)).to(torch.bfloat16).view(torch.uint16).numpy()
        body = raw_u16.astype("<u2").tobytes()
    elif storage_format == "int8_tensor":
        max_abs = float(np.max(np.abs(arr)))
        sc = float(np.float32(max_abs / 127.0 if max_abs > 0.0 else 1.0))
        q = np.clip(np.round(arr / sc), -127, 127).astype(np.int8)
        body = struct.pack("<f", sc) + q.tobytes()
    elif storage_format == "int8_row":
        max_r = np.max(np.abs(arr), axis=1)
        scales = np.where(max_r > 0.0, max_r / 127.0, 1.0).astype("<f4")
        q = np.clip(np.round(arr / scales[:, None].astype(np.float64)), -127, 127).astype(np.int8)
        body = scales.tobytes() + q.tobytes()
    elif storage_format == "int4_row":
        # Genuine nibble-packed symmetric signed INT4 [-7, 7] + FP16 per-row scales
        max_r = np.max(np.abs(arr), axis=1)
        scales = np.where(max_r > 0.0, max_r / 7.0, 1.0).astype("<f2")
        q = np.clip(np.round(arr / scales[:, None].astype(np.float64)), -7, 7).astype(np.int8)
        flat = (q.ravel() + 8).astype(np.uint8)  # shift to [1..15]
        if flat.size % 2 == 1:
            flat = np.append(flat, np.uint8(8))
        packed = ((flat[0::2] & 0x0F) | ((flat[1::2] & 0x0F) << 4)).astype(np.uint8)
        body = scales.tobytes() + packed.tobytes()
    else:
        raise ValueError(f"unsupported storage_format: {storage_format}")
    blob = hdr + body
    return EncodedStateBlob(storage_format=storage_format, shape=(d, m), payload=blob, stored_bytes=len(blob))


def decode_state_storage(blob: EncodedStateBlob) -> np.ndarray:
    """Decode genuinely serialized bytes back to float64 exact representation of stored numbers."""
    d, m = blob.shape
    raw = blob.payload[8:]
    fmt = blob.storage_format
    if fmt == "fp64":
        return np.frombuffer(raw, dtype="<f8").reshape(d, m).copy()
    if fmt == "fp32":
        return np.frombuffer(raw, dtype="<f4").reshape(d, m).astype(np.float64)
    if fmt == "fp16":
        return np.frombuffer(raw, dtype="<f2").reshape(d, m).astype(np.float64)
    if fmt == "bf16":
        if torch is None:
            raise ImportError("bf16 requires torch")
        u16 = np.frombuffer(raw, dtype="<u2").reshape(d, m).copy()
        return torch.from_numpy(u16).view(torch.bfloat16).double().numpy()
    if fmt == "int8_tensor":
        (sc,) = struct.unpack_from("<f", raw, 0)
        q = np.frombuffer(raw, dtype=np.int8, offset=4).reshape(d, m)
        return q.astype(np.float64) * float(sc)
    if fmt == "int8_row":
        scales = np.frombuffer(raw, dtype="<f4", count=d)
        q = np.frombuffer(raw, dtype=np.int8, offset=4 * d).reshape(d, m)
        return q.astype(np.float64) * scales[:, None].astype(np.float64)
    if fmt == "int4_row":
        scales = np.frombuffer(raw, dtype="<f2", count=d)
        packed = np.frombuffer(raw, dtype=np.uint8, offset=2 * d)
        lo = (packed & 0x0F).astype(np.int8) - 8
        hi = ((packed >> 4) & 0x0F).astype(np.int8) - 8
        unpacked = np.empty(packed.size * 2, dtype=np.int8)
        unpacked[0::2] = lo
        unpacked[1::2] = hi
        q = unpacked[: d * m].reshape(d, m)
        return q.astype(np.float64) * scales[:, None].astype(np.float64)
    raise ValueError(f"unsupported storage_format: {fmt}")


def verify_exact_dyadic_residual_cap(
    decoded_state: np.ndarray,
    k_canonical: np.ndarray,
    v_canonical: np.ndarray,
    *,
    gamma: float,
    tau: float,
) -> dict[str, Any]:
    """Verify decoded stored-state residual ||v - k @ S_decoded||_2 <= gamma * tau using
    EXACT dyadic rational arithmetic (zero floating-point rounding in verification!)."""
    t0 = time.perf_counter()
    d, m = decoded_state.shape
    k_f = [Fraction.from_float(float(x)) for x in k_canonical]
    v_f = [Fraction.from_float(float(x)) for x in v_canonical]
    cap_f = Fraction.from_float(float(gamma)) * Fraction.from_float(float(tau))
    cap_sq_f = cap_f * cap_f

    r_sq_f = Fraction(0)
    for j in range(m):
        acc = Fraction(0)
        for i in range(d):
            acc += k_f[i] * Fraction.from_float(float(decoded_state[i, j]))
        diff = v_f[j] - acc
        r_sq_f += diff * diff

    passed = r_sq_f <= cap_sq_f
    r_norm_approx = math.sqrt(float(r_sq_f))
    cap_approx = float(cap_f)
    verify_s = time.perf_counter() - t0
    return {
        "exact_dyadic_passed": passed,
        "r_post_norm_from_exact_dyadic": round(r_norm_approx, 10),
        "cap_gamma_tau": round(cap_approx, 10),
        "exact_excess": round(max(0.0, r_norm_approx - cap_approx), 10),
        "r_post_sq_exact_ratio_to_cap_sq": round(float(r_sq_f / cap_sq_f), 8) if cap_sq_f > 0 else None,
        "verify_wall_s": round(verify_s, 6),
    }


def compute_update_in_precision(
    state: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    compute_prec: str,
    alpha: float,
    gamma: float,
    tau: float,
) -> np.ndarray:
    """Compute Stage A norm-corrected update in a specified arithmetic precision."""
    if compute_prec == "fp64":
        sn, _, _ = norm_corrected_retention_np(state, k, v, alpha=alpha, gamma=gamma, tau=tau)
        return sn
    if torch is None:
        raise ImportError(f"compute_prec={compute_prec} requires torch")
    dt_map = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    dt = dt_map[compute_prec]
    st = torch.from_numpy(np.asarray(state, dtype=np.float64)).to(dt)
    kt = torch.from_numpy(np.asarray(k, dtype=np.float64)).to(dt)
    vt = torch.from_numpy(np.asarray(v, dtype=np.float64)).to(dt)
    a_t = st.new_tensor(alpha)
    g_t = st.new_tensor(gamma)
    t_t = st.new_tensor(tau)
    r = vt - a_t * (kt @ st)
    rn = torch.sqrt(torch.sum(r * r))
    q = (g_t * t_t / (t_t + rn)) * r
    k_dot = torch.dot(kt, kt)
    sn = a_t * st + torch.outer(kt / k_dot, r - q)
    return sn.double().numpy()


def certified_escalating_write(
    state: np.ndarray,
    k_canonical: np.ndarray,
    v_canonical: np.ndarray,
    *,
    alpha: float,
    gamma: float,
    tau: float,
    storage_ladder: tuple[str, ...] = ("int4_row", "int8_row", "bf16", "fp16", "fp32", "fp64"),
    compute_prec: str = "fp32",
    max_bytes: int | None = None,
) -> dict[str, Any]:
    """Attempt storage formats along the ladder; verify each decoded state via exact dyadic
    arithmetic; escalate on failure or abstain/reject if budget or cap cannot be certified."""
    fallbacks = 0
    total_verify_s = 0.0
    for idx, fmt in enumerate(storage_ladder):
        c_prec = "fp64" if fmt == "fp64" else compute_prec
        cand = compute_update_in_precision(
            state, k_canonical, v_canonical, compute_prec=c_prec, alpha=alpha, gamma=gamma, tau=tau
        )
        blob = encode_state_storage(cand, fmt)
        if max_bytes is not None and blob.stored_bytes > max_bytes:
            return {
                "accepted": False,
                "status": "ABSTAIN_BUDGET_EXCEEDED_ON_ESCALATION",
                "attempted_format": fmt,
                "stored_bytes": blob.stored_bytes,
                "fallbacks": fallbacks,
                "verify_wall_s": round(total_verify_s, 6),
                "decoded_state": None,
            }
        dec = decode_state_storage(blob)
        chk = verify_exact_dyadic_residual_cap(dec, k_canonical, v_canonical, gamma=gamma, tau=tau)
        total_verify_s += chk["verify_wall_s"]
        if chk["exact_dyadic_passed"]:
            return {
                "accepted": True,
                "status": "CERTIFIED_EXACT_DYADIC",
                "selected_format": fmt,
                "compute_prec": c_prec,
                "stored_bytes": blob.stored_bytes,
                "fallbacks": fallbacks,
                "escalated": idx > 0,
                "verify_wall_s": round(total_verify_s, 6),
                "dyadic_check": chk,
                "decoded_state": dec,
            }
        fallbacks += 1
    return {
        "accepted": False,
        "status": "REJECT_CAP_UNSATISFIED_ALL_FORMATS",
        "fallbacks": fallbacks,
        "verify_wall_s": round(total_verify_s, 6),
        "decoded_state": None,
    }


# ---------------------------------------------------------------------------
# Stage C: Evidence-Conditioned Bounded Writes + Membrane Trust Binding
# ---------------------------------------------------------------------------


def bounded_write_retention_np(
    state: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    alpha: float = 1.0,
    gamma: float = 0.5,
    tau: float = 0.5,
    bound_b: float = 1.0,
    min_key_norm: float = MIN_KEY_NORM,
) -> dict[str, Any]:
    """Evidence-conditioned bounded-write radial retention returning updated state & certificates."""
    s = np.asarray(state, dtype=np.float64)
    kv = np.asarray(k, dtype=np.float64)
    vv = np.asarray(v, dtype=np.float64)
    kn = validate_nonzero_key(kv, min_norm=min_key_norm)
    _validate_scalars(alpha, gamma, tau, bound_b)

    r = vv - alpha * (kv @ s)
    rn = float(np.linalg.norm(r))
    lim = bound_b * kn
    feasible_for_cap = rn <= (lim + gamma * tau + 1e-12)

    if rn > 0.0:
        h_val = max(gamma * tau * rn / (tau + rn), rn - lim)
        q = (h_val / rn) * r
    else:
        q = np.zeros_like(r)

    delta_s = np.outer(kv / float(np.dot(kv, kv)), r - q)
    s_next = alpha * s + delta_s
    r_post = vv - (kv @ s_next)
    disp = float(np.linalg.norm(delta_s))
    rp_norm = float(np.linalg.norm(r_post))
    return {
        "state_next": s_next,
        "r_pre_norm": rn,
        "r_post_norm": rp_norm,
        "displacement_fro": disp,
        "bound_b": bound_b,
        "feasible_for_gamma_tau_cap": feasible_for_cap,
        "cap_certified": feasible_for_cap and (rp_norm <= gamma * tau + 1e-9),
        "abstained_from_cap_certificate": not feasible_for_cap,
    }


def bounded_write_retention_torch(
    state: Tensor,
    k: Tensor,
    v: Tensor,
    alpha: Tensor | float,
    gamma: Tensor | float,
    tau: Tensor | float,
    bound_b: Tensor | float,
) -> Tensor:
    """Differentiable PyTorch Stage C bounded-write retention."""
    if torch is None:
        raise ImportError("bounded_write_retention_torch requires optional 'torch'")
    k_dot = torch.dot(k, k)
    kn = torch.sqrt(k_dot)
    r = v - alpha * (k @ state)
    sq = r.square().sum(dim=-1, keepdim=True)
    rn = torch.where(sq > 0, torch.sqrt(torch.where(sq > 0, sq, sq.new_ones(()))), sq.new_zeros(()))
    h_ret = (gamma * tau * rn) / (tau + rn)
    h_cap = rn - bound_b * kn
    h_val = torch.maximum(h_ret, h_cap)
    safe_rn = torch.where(rn > 0, rn, rn.new_ones(()))
    q = torch.where(rn > 0, (h_val / safe_rn) * r, torch.zeros_like(r))
    return alpha * state + torch.outer(k / k_dot, r - q)


class EvidenceBoundWriteGate:
    """Binds high-trust write budget B_high to independently verified record content SHA-256
    via DataGoblin's ResearchMembrane; unverified writes are strictly restricted to B_low."""

    def __init__(self, *, b_low: float = 0.75, b_high: float = 25.0) -> None:
        self.b_low = float(b_low)
        self.b_high = float(b_high)
        self.membrane = ResearchMembrane(
            verification_authorities={
                "se17_independent_verifier": frozenset({EvidenceType.INDEPENDENT_HARNESS}),
            }
        )
        self.state = ResearchState(
            state_id="se17_evidence_write_gate",
            lifecycle_status=LifecycleStatus.DRAFT,
            candidate_hypothesis_ids=(),
            frozen_evaluation_hash=None,
            public_payload={},
        )
        self.authorized_high_writes = 0
        self.downgraded_unverified_writes = 0

    @staticmethod
    def record_content_digest(record_id: int, k: np.ndarray, v: np.ndarray) -> str:
        h = hashlib.sha256()
        h.update(b"SE17WRT1")
        h.update(struct.pack("<I", int(record_id)))
        h.update(np.asarray(k, dtype="<f8").tobytes())
        h.update(np.asarray(v, dtype="<f8").tobytes())
        return h.hexdigest()

    def resolve_write_budget(
        self,
        record_id: int,
        k: np.ndarray,
        v: np.ndarray,
        *,
        proposer_id: str,
        verifier_id: str | None,
        valid_proof: bool,
        tamper_content: bool = False,
    ) -> tuple[float, bool]:
        """Return (authorized_B, is_high_trust_verified)."""
        digest = self.record_content_digest(record_id, k, v)
        claimed = ("0" * 64) if tamper_content else digest
        proposal = ResearchProposal(
            action=ProposalAction.PROPOSE_HYPOTHESIS,
            payload={"record_id": int(record_id), "canonical_write_digest": claimed},
            claimed_evidence=EvidenceClaim(
                evidence_type=EvidenceType.INDEPENDENT_HARNESS if valid_proof else EvidenceType.MODEL_INFERRED,
                source_component="se17_evidence_write_gate",
                artifact_refs=(f"se17://write/{record_id}/{digest[:16]}",),
                asserted_by=proposer_id,
                note=f"write_{record_id}",
            ),
            requested_status=None,
        )
        verification: EvidenceVerification | None = None
        if valid_proof and verifier_id is not None:
            verification = EvidenceVerification.issue(
                self.state,
                proposal,
                evidence_type=EvidenceType.INDEPENDENT_HARNESS,
                verifier_id=verifier_id,
                artifact_refs=(f"se17://write/{record_id}/{digest[:16]}",),
            )
        dec = self.membrane.apply(
            self.state,
            proposal,
            verification=verification,
            authority=TransitionAuthority.ENVIRONMENT if verification else TransitionAuthority.MODEL,
        )
        if dec.accepted and dec.verification_receipt_hash and proposal.payload["canonical_write_digest"] == digest:
            self.state = dec.after
            self.authorized_high_writes += 1
            return self.b_high, True
        self.downgraded_unverified_writes += 1
        return self.b_low, False
