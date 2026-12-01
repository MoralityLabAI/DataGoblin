"""SE16-NATIVE Stages A & B: Provably contractive residual-retention memory update.

Smooth residual-retention update:
    r = v - alpha * (k @ S)
    q(r) = (gamma * tau / (tau + ||r||_2)) * r
    S_next = alpha * S + outer(k, r - q(r))

Clipped residual-retention update:
    q_clip(r) = gamma * min(1, tau / ||r||_2) * r
    S_next = alpha * S + outer(k, r - q_clip(r))

Exact key-aligned overwrite (gamma = 0):
    S_next = alpha * S + outer(k, r)

Real-Arithmetic Theorem (for alpha, gamma in [0, 1], tau > 0, ||k||_2 = 1):
1. Remaining Residual Bound:
   k @ S_next = alpha * (k @ S) + ||k||_2^2 * (r - q(r)) = v - q(r),
   so r_post = v - k @ S_next = q(r) satisfies
       ||r_post||_2 = ||q(r)||_2 = gamma * tau * ||r||_2 / (tau + ||r||_2) <= gamma * tau
   (strictly < gamma * tau for finite ||r||_2 in the smooth variant, and <= gamma * tau
   for the clipped variant).

2. Complete Fixed-Input & Key-Aligned Jacobian Bounds:
   Decompose dS = P_perp dS + k dx^T with P_perp = I - k k^T and dx = dS^T k.
   Then dr = -alpha dx and
       dS_next = alpha * P_perp dS + alpha * k (J_q(r) dx)^T.
   For smooth residual retention, J_q(0) = gamma * I and for r != 0:
       J_q(r) = nu_tan * I + (nu_rad - nu_tan) * r_hat r_hat^T,
       nu_tan = gamma * tau / (tau + ||r||_2),
       nu_rad = gamma * tau^2 / (tau + ||r||_2)^2.
   Since 0 < nu_rad <= nu_tan <= gamma <= 1:
     - Key-aligned Jacobian norm: ||d(k @ S_next) / d(k @ S)||_2 = alpha * nu_tan <= alpha * gamma.
     - Complete fixed-input Jacobian norm: ||dS_next / dS||_2 = alpha (for d > 1)
       or alpha * nu_tan <= alpha * gamma (for d = 1), hence <= alpha <= 1 everywhere.
   For clipped residual retention:
     - For ||r|| < tau: nu_rad = nu_tan = gamma.
     - For ||r|| > tau: nu_rad = 0, nu_tan = gamma * tau / ||r|| < gamma.
     - Same bounds <= alpha * gamma (key-aligned) and <= alpha (complete) hold a.e.
       and for the Clarke generalized Jacobian at ||r|| = tau.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

try:
    import torch
    from torch import Tensor
except ImportError:  # pragma: no cover - optional neural extra
    torch = None  # type: ignore[assignment]
    Tensor = Any  # type: ignore[misc, assignment]

from datagoblin.research.se13_adapters import stable_norm_np


def _validate_retention_params(
    k: np.ndarray,
    alpha: float,
    gamma: float,
    tau: float,
    *,
    key_tol: float = 1e-5,
) -> None:
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must lie in [0, 1], got {alpha}")
    if not (0.0 <= gamma <= 1.0):
        raise ValueError(f"gamma must lie in [0, 1], got {gamma}")
    if tau <= 0.0 or not math.isfinite(tau):
        raise ValueError(f"tau must be finite and > 0, got {tau}")
    if key_tol >= 0.0 and not np.isclose(np.linalg.norm(k), 1.0, rtol=0.0, atol=key_tol):
        raise ValueError("key k must be unit norm within tolerance")


def smooth_retention_step_np(
    state: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    alpha: float = 1.0,
    gamma: float = 0.5,
    tau: float = 0.5,
    key_tol: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth residual retention in float64 returning (S_next, r_pre, r_post)."""
    s = np.asarray(state, dtype=np.float64)
    kv = np.asarray(k, dtype=np.float64)
    vv = np.asarray(v, dtype=np.float64)
    _validate_retention_params(kv, alpha, gamma, tau, key_tol=key_tol)
    r = vv - alpha * (kv @ s)
    r_norm = float(np.linalg.norm(r))
    q = (gamma * tau / (tau + r_norm)) * r
    s_next = alpha * s + np.outer(kv, r - q)
    r_post = vv - (kv @ s_next)
    return s_next, r, r_post


def clipped_retention_step_np(
    state: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    alpha: float = 1.0,
    gamma: float = 0.5,
    tau: float = 0.5,
    key_tol: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Clipped residual retention in float64 returning (S_next, r_pre, r_post)."""
    s = np.asarray(state, dtype=np.float64)
    kv = np.asarray(k, dtype=np.float64)
    vv = np.asarray(v, dtype=np.float64)
    _validate_retention_params(kv, alpha, gamma, tau, key_tol=key_tol)
    r = vv - alpha * (kv @ s)
    r_norm = float(np.linalg.norm(r))
    scale = gamma if r_norm <= tau else (gamma * tau / r_norm)
    q = scale * r
    s_next = alpha * s + np.outer(kv, r - q)
    r_post = vv - (kv @ s_next)
    return s_next, r, r_post


def exact_overwrite_step_np(
    state: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    alpha: float = 1.0,
    key_tol: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact key-aligned overwrite (gamma = 0) returning (S_next, r_pre, r_post)."""
    s = np.asarray(state, dtype=np.float64)
    kv = np.asarray(k, dtype=np.float64)
    vv = np.asarray(v, dtype=np.float64)
    _validate_retention_params(kv, alpha, 0.0, 1.0, key_tol=key_tol)
    r = vv - alpha * (kv @ s)
    s_next = alpha * s + np.outer(kv, r)
    r_post = vv - (kv @ s_next)
    return s_next, r, r_post


def smooth_retention_step_torch(
    state: Tensor,
    k: Tensor,
    v: Tensor,
    alpha: Tensor | float,
    gamma: Tensor | float,
    tau: Tensor | float,
) -> Tensor:
    """Differentiable PyTorch smooth residual retention (exact Fréchet derivative at r=0)."""
    if torch is None:
        raise ImportError("smooth_retention_step_torch requires optional 'torch'")
    r = v - alpha * (k @ state)
    sq = r.square().sum(dim=-1, keepdim=True)
    r_norm = torch.where(sq > 0, torch.sqrt(torch.where(sq > 0, sq, sq.new_ones(()))), sq.new_zeros(()))
    q = (gamma * tau / (tau + r_norm)) * r
    return alpha * state + torch.outer(k, r - q)


def clipped_retention_step_torch(
    state: Tensor,
    k: Tensor,
    v: Tensor,
    alpha: Tensor | float,
    gamma: Tensor | float,
    tau: Tensor | float,
) -> Tensor:
    """Differentiable PyTorch clipped residual retention."""
    if torch is None:
        raise ImportError("clipped_retention_step_torch requires optional 'torch'")
    r = v - alpha * (k @ state)
    sq = r.square().sum(dim=-1, keepdim=True)
    r_norm = torch.where(sq > 0, torch.sqrt(torch.where(sq > 0, sq, sq.new_ones(()))), sq.new_zeros(()))
    safe_norm = torch.where(r_norm > tau, r_norm, r_norm.new_ones(()))
    scale = torch.where(r_norm > tau, gamma * tau / safe_norm, gamma * r_norm.new_ones(()))
    q = scale * r
    return alpha * state + torch.outer(k, r - q)


def analytical_retention_jacobian(
    state: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    alpha: float = 1.0,
    gamma: float = 0.5,
    tau: float = 0.5,
    variant: str = "smooth",
    key_tol: float = 1e-5,
) -> tuple[np.ndarray, dict[str, float]]:
    """Construct exact (d*m, d*m) Jacobian d vec(S_next) / d vec(S) and key-aligned Jacobian.

    Works for both exact unit keys (||k|| = 1) and perturbed non-unit keys (key_tol = -1.0).
    """
    s = np.asarray(state, dtype=np.float64)
    kv = np.asarray(k, dtype=np.float64)
    vv = np.asarray(v, dtype=np.float64)
    _validate_retention_params(kv, alpha, gamma, tau, key_tol=key_tol)
    d, m = s.shape
    r = vv - alpha * (kv @ s)
    r_norm = float(np.linalg.norm(r))

    if variant == "smooth":
        if r_norm == 0.0:
            nu_tan = gamma
            nu_rad = gamma
            j_q = gamma * np.eye(m, dtype=np.float64)
        else:
            denom = tau + r_norm
            nu_tan = gamma * tau / denom
            nu_rad = gamma * (tau * tau) / (denom * denom)
            r_hat = r / r_norm
            j_q = nu_tan * np.eye(m, dtype=np.float64) + (nu_rad - nu_tan) * np.outer(r_hat, r_hat)
    elif variant == "clipped":
        if r_norm <= tau:
            nu_tan = gamma
            nu_rad = gamma
            j_q = gamma * np.eye(m, dtype=np.float64)
        else:
            nu_tan = gamma * tau / r_norm
            nu_rad = 0.0
            r_hat = r / r_norm
            j_q = nu_tan * (np.eye(m, dtype=np.float64) - np.outer(r_hat, r_hat))
    else:
        raise ValueError(f"unknown retention variant: {variant}")

    # Exact general formula (even when ||k|| != 1):
    # S_next = alpha * S + outer(k, r - q(r)), dr = -alpha * (k^T dS)
    # => dS_next = alpha * dS - alpha * outer(k, ((I - J_q(r)) dS^T k))
    # In vec(row-major) coordinates: J = alpha * (I_d kron I_m - (k k^T) kron (I_m - J_q(r)))
    k_outer = np.outer(kv, kv)
    eye_d = np.eye(d, dtype=np.float64)
    eye_m = np.eye(m, dtype=np.float64)
    jac = alpha * (np.kron(eye_d, eye_m) - np.kron(k_outer, eye_m - j_q))

    # Key-aligned Jacobian mapping d(k_hat^T S) -> d(k_hat^T S_next):
    # When ||k|| = 1, J_key = alpha * J_q(r). For general ||k|| = n_k:
    # k_hat^T dS_next = alpha * (I_m - n_k^2 * (I_m - J_q(r))) (k_hat^T dS).
    nk_sq = float(np.dot(kv, kv))
    j_key = alpha * (eye_m - nk_sq * (eye_m - j_q))
    sv_key = float(np.linalg.norm(j_key, 2))
    sv_full = float(np.linalg.norm(jac, 2))

    return jac, {
        "r_norm": r_norm,
        "nu_tan": nu_tan,
        "nu_rad": nu_rad,
        "key_norm": math.sqrt(nk_sq),
        "key_aligned_spectral_norm": sv_key,
        "full_spectral_norm": sv_full,
        "theoretical_key_bound_alpha_gamma": alpha * gamma,
        "theoretical_full_bound_alpha": alpha,
        "theoretical_residual_bound_gamma_tau": gamma * tau,
    }


def validate_retention_theorem() -> dict[str, Any]:
    """Validate Stage B theorem across zero residual, large residual, scalar key d=1,
    clipped vs smooth variants, normalized-key tolerance drift, and quantized execution
    (explicitly distinguishing real-arithmetic guarantees from FP/quantized measurements)."""
    if torch is None:
        raise ImportError("validate_retention_theorem requires optional 'torch'")
    from torch.func import jacrev

    rng = np.random.default_rng(1601)
    cases = [
        ("smooth_generic_d6_m4", "smooth", 6, 4, 0.95, 0.60, 0.50, "generic"),
        ("smooth_zero_residual", "smooth", 5, 4, 1.00, 0.70, 0.50, "zero_r"),
        ("smooth_tiny_residual_1e-6", "smooth", 5, 4, 1.00, 0.70, 0.50, "tiny_r"),
        ("smooth_large_residual_1e3", "smooth", 5, 4, 1.00, 0.80, 0.50, "large_r"),
        ("smooth_extreme_residual_1e6", "smooth", 5, 4, 1.00, 0.80, 0.50, "extreme_r"),
        ("smooth_scalar_key_d1", "smooth", 1, 4, 0.90, 0.60, 0.50, "generic"),
        ("smooth_alpha1_gamma1", "smooth", 5, 4, 1.00, 1.00, 0.25, "generic"),
        ("clipped_inside_ball", "clipped", 5, 4, 0.95, 0.60, 2.00, "small_r"),
        ("clipped_outside_ball", "clipped", 5, 4, 0.95, 0.60, 0.25, "large_r"),
        ("clipped_scalar_key_d1", "clipped", 1, 4, 0.90, 0.50, 0.50, "large_r"),
    ]

    exact_rows: list[dict[str, Any]] = []
    for name, var, d, m, alpha, gamma, tau, mode in cases:
        s_np = rng.normal(size=(d, m)).astype(np.float64)
        k_np = rng.normal(size=d).astype(np.float64)
        k_np /= np.linalg.norm(k_np)
        u = rng.normal(size=m)
        u /= np.linalg.norm(u)
        if mode == "zero_r":
            v_np = alpha * (k_np @ s_np)
        elif mode == "tiny_r":
            v_np = alpha * (k_np @ s_np) + 1e-6 * u
        elif mode == "small_r":
            v_np = alpha * (k_np @ s_np) + 0.5 * u
        elif mode == "large_r":
            v_np = alpha * (k_np @ s_np) + 1e3 * u
        elif mode == "extreme_r":
            v_np = alpha * (k_np @ s_np) + 1e6 * u
        else:
            v_np = rng.normal(size=m).astype(np.float64)

        step_np = smooth_retention_step_np if var == "smooth" else clipped_retention_step_np
        step_th = smooth_retention_step_torch if var == "smooth" else clipped_retention_step_torch
        _, _, r_post = step_np(s_np, k_np, v_np, alpha=alpha, gamma=gamma, tau=tau)
        r_post_norm = float(np.linalg.norm(r_post))

        j_ana, diag = analytical_retention_jacobian(
            s_np, k_np, v_np, alpha=alpha, gamma=gamma, tau=tau, variant=var
        )

        # PyTorch jacrev check in float64
        s_t = torch.from_numpy(s_np)
        k_t = torch.from_numpy(k_np)
        v_t = torch.from_numpy(v_np)

        def _fn(
            st: Tensor,
            _fn_t: Any = step_th,
            _k: Tensor = k_t,
            _v: Tensor = v_t,
            _a: float = alpha,
            _g: float = gamma,
            _t: float = tau,
        ) -> Tensor:
            return _fn_t(st, _k, _v, _a, _g, _t)

        j_rev = jacrev(_fn)(s_t).reshape(d * m, d * m).numpy()
        diff_jacrev = float(np.max(np.abs(j_ana - j_rev)))

        # Central FD check in float64 (scale h on extreme_r to avoid 1e6 cancellation!)
        if mode == "tiny_r":
            fd_h = 1e-9
        elif mode == "zero_r":
            fd_h = 1e-8
        elif mode == "extreme_r":
            fd_h = 1e-3
        elif mode == "large_r":
            fd_h = 1e-5
        else:
            fd_h = 1e-7
        j_fd = np.zeros_like(j_ana)
        for col in range(d * m):
            e_mat = np.zeros((d, m), dtype=np.float64)
            e_mat.ravel()[col] = fd_h
            sp, _, _ = step_np(s_np + e_mat, k_np, v_np, alpha=alpha, gamma=gamma, tau=tau)
            sm, _, _ = step_np(s_np - e_mat, k_np, v_np, alpha=alpha, gamma=gamma, tau=tau)
            j_fd[:, col] = ((sp - sm) / (2.0 * fd_h)).ravel()
        diff_fd = float(np.max(np.abs(j_ana - j_fd)))

        res_ok = r_post_norm <= gamma * tau + 1e-10
        key_ok = diag["key_aligned_spectral_norm"] <= alpha * gamma + 1e-12
        full_ok = diag["full_spectral_norm"] <= alpha + 1e-12
        d1_ok = (d > 1) or (diag["full_spectral_norm"] <= alpha * gamma + 1e-12)
        tol_fd = 1e-5 if mode in ("zero_r", "tiny_r") else 1e-6
        passed = res_ok and key_ok and full_ok and d1_ok and diff_jacrev <= 1e-10 and diff_fd <= tol_fd

        exact_rows.append(
            {
                "case": name,
                "variant": var,
                "d": d,
                "alpha": alpha,
                "gamma": gamma,
                "tau": tau,
                "r_pre_norm": diag["r_norm"],
                "r_post_norm": round(r_post_norm, 10),
                "bound_gamma_tau": round(gamma * tau, 10),
                "key_aligned_gain": round(diag["key_aligned_spectral_norm"], 10),
                "bound_alpha_gamma": round(alpha * gamma, 10),
                "full_jacobian_gain": round(diag["full_spectral_norm"], 10),
                "bound_alpha": round(alpha, 10),
                "max_abs_diff_vs_jacrev": diff_jacrev,
                "max_abs_diff_vs_fd": diff_fd,
                "residual_bound_ok": res_ok,
                "key_bound_ok": key_ok,
                "full_bound_ok": full_ok,
                "passed": passed,
            }
        )

    # 2) Normalized-key tolerance sensitivity: ||k|| = 1 + delta_k
    tol_rows: list[dict[str, Any]] = []
    s_tol = rng.normal(size=(8, 4)).astype(np.float64)
    k_unit = rng.normal(size=8).astype(np.float64)
    k_unit /= np.linalg.norm(k_unit)
    v_tol = rng.normal(size=4).astype(np.float64) * 20.0
    for delta_k in (0.0, 1e-6, -1e-6, 1e-3, -1e-3, 1e-2, -1e-2, 0.05):
        k_pert = k_unit * (1.0 + delta_k)
        _, _, rp = smooth_retention_step_np(
            s_tol, k_pert, v_tol, alpha=1.0, gamma=0.5, tau=0.5, key_tol=-1.0
        )
        _, d_pert = analytical_retention_jacobian(
            s_tol, k_pert, v_tol, alpha=1.0, gamma=0.5, tau=0.5, variant="smooth", key_tol=-1.0
        )
        tol_rows.append(
            {
                "delta_k": delta_k,
                "key_norm": round(1.0 + delta_k, 8),
                "r_post_norm": round(float(np.linalg.norm(rp)), 8),
                "excess_over_gamma_tau": round(max(0.0, float(np.linalg.norm(rp)) - 0.25), 8),
                "key_aligned_gain": round(d_pert["key_aligned_spectral_norm"], 8),
                "full_jacobian_gain": round(d_pert["full_spectral_norm"], 8),
                "exceeds_unit_bound": d_pert["full_spectral_norm"] > 1.0 + 1e-12,
            }
        )

    # 3) Floating-point & quantized execution measurements vs real-arithmetic guarantees
    quant_rows: list[dict[str, Any]] = []
    s_q = rng.normal(size=(16, 8)).astype(np.float64)
    k_q = rng.normal(size=16).astype(np.float64)
    k_q /= np.linalg.norm(k_q)
    v_q = rng.normal(size=8).astype(np.float64) * 50.0  # large residual stress
    alpha_q, gamma_q, tau_q = 1.0, 0.5, 0.5
    bound_gt = gamma_q * tau_q

    for prec in ("float64", "float32", "float16", "bfloat16", "int8_state_quantized"):
        if prec == "int8_state_quantized":
            s_fp, _, _ = smooth_retention_step_np(s_q, k_q, v_q, alpha=alpha_q, gamma=gamma_q, tau=tau_q)
            max_abs = float(np.max(np.abs(s_fp)))
            sc = max_abs / 127.0 if max_abs > 0.0 else 1.0
            s_quant = np.clip(np.round(s_fp / sc), -127, 127) * sc
            rp_q = v_q - (k_q @ s_quant)
            rp_norm = float(np.linalg.norm(rp_q))
            s_ref, _, _ = smooth_retention_step_np(s_q, k_q, v_q, alpha=alpha_q, gamma=gamma_q, tau=tau_q)
            state_err = float(np.linalg.norm(s_quant - s_ref))
        else:
            dt = getattr(torch, prec)
            st_p = torch.from_numpy(s_q).to(dt)
            kt_p = torch.from_numpy(k_q).to(dt)
            vt_p = torch.from_numpy(v_q).to(dt)
            # Re-normalize key in target precision
            kt_p = kt_p / kt_p.float().norm().to(dt)
            r_p = vt_p - (alpha_q * (kt_p @ st_p))
            rn_p = r_p.float().norm().to(dt)
            q_p = ((gamma_q * tau_q) / (tau_q + rn_p)) * r_p
            sn_p = alpha_q * st_p + torch.outer(kt_p, r_p - q_p)
            rp_norm = float((vt_p.float() - (kt_p.float() @ sn_p.float())).norm().item())
            s_ref, _, _ = smooth_retention_step_np(s_q, k_q, v_q, alpha=alpha_q, gamma=gamma_q, tau=tau_q)
            state_err = float(np.linalg.norm(sn_p.float().numpy() - s_ref))

        quant_rows.append(
            {
                "precision": prec,
                "real_bound_gamma_tau": bound_gt,
                "measured_r_post_norm": round(rp_norm, 8),
                "floating_point_excess_over_real_bound": round(max(0.0, rp_norm - bound_gt), 8),
                "state_fro_error_vs_fp64": round(state_err, 8),
            }
        )

    return {
        "real_arithmetic_exact_validation": exact_rows,
        "all_exact_cases_passed": all(r["passed"] for r in exact_rows),
        "normalized_key_tolerance_sweep": tol_rows,
        "floating_point_and_quantized_measurements": quant_rows,
    }


def run_h65536_se16_erase_stress(
    *,
    horizon: int = 65536,
    seed: int = 1600,
    dim: int = 16,
    val_dim: int = 8,
) -> dict[str, Any]:
    """H=65,536 erase-only FP32 stress across all 5 SE16 gates + asymmetric overflow witness."""
    rng = np.random.default_rng(seed)
    s_warm = np.zeros((dim, val_dim), dtype=np.float64)
    for _ in range(64):
        k = rng.normal(size=dim)
        k /= np.linalg.norm(k)
        v = rng.normal(size=val_dim)
        s_warm = s_warm + 0.7 * np.outer(k, v - k @ s_warm)
    warm_norm = stable_norm_np(s_warm)

    ks = np.zeros((horizon, dim), dtype=np.float32)
    ks[0::2, :2] = [0.6, 0.8]
    ks[1::2, :2] = [0.8, 0.6]
    bs = np.zeros((horizon, dim), dtype=np.float32)
    bs[0::2, 0] = 1.0
    bs[1::2, 1] = 1.0

    results: dict[str, Any] = {}
    for gate in (
        "se15_radial_damping",
        "constant_arm_f",
        "smooth_residual_retention",
        "clipped_residual_retention",
        "exact_key_overwrite",
        "asym_erase_reference",
    ):
        s32 = s_warm.astype(np.float32)
        first_nf: int | None = None
        max_norm = stable_norm_np(s32)
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            for t in range(horizon):
                kt = ks[t]
                if gate == "asym_erase_reference":
                    bt = bs[t]
                    s32 = s32 - np.outer(kt, (bt * kt) @ s32)
                elif gate == "se15_radial_damping":
                    r = -(kt @ s32)
                    rn = math.sqrt(float(r @ r))
                    c = np.float32(0.5 / (1.0 + 1.0 * rn))
                    s32 = s32 + np.outer(c * kt, r)
                elif gate == "constant_arm_f":
                    s32 = s32 - np.outer(np.float32(0.5) * kt, kt @ s32)
                elif gate == "smooth_residual_retention":
                    r = -(kt @ s32)
                    rn = math.sqrt(float(r @ r))
                    q = np.float32(0.5 * 0.5 / (0.5 + rn)) * r
                    s32 = s32 + np.outer(kt, r - q)
                elif gate == "clipped_residual_retention":
                    r = -(kt @ s32)
                    rn = math.sqrt(float(r @ r))
                    sc = np.float32(0.5 if rn <= 0.5 else 0.5 * 0.5 / rn)
                    s32 = s32 + np.outer(kt, r - sc * r)
                else:
                    # exact_key_overwrite (v = 0 => exact projection orthogonal to kt)
                    s32 = s32 - np.outer(kt, kt @ s32)

                if not np.isfinite(s32).all():
                    first_nf = 64 + t + 1
                    break
                if (t & 1023) == 1023 or t == horizon - 1:
                    nrm = stable_norm_np(s32)
                    if math.isfinite(nrm):
                        max_norm = max(max_norm, nrm)

        results[gate] = {
            "horizon": horizon,
            "warm_norm": round(warm_norm, 6),
            "fp32_first_nonfinite_step": first_nf,
            "fp32_all_finite": first_nf is None,
            "fp32_final_norm": round(stable_norm_np(s32), 6) if first_nf is None else None,
            "fp32_max_sampled_norm": round(max_norm, 6),
        }
    return results
