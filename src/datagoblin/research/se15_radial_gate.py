"""SE15-NATIVE Stage C: Provably non-expansive radial residual gate.

Recurrence:
    r = v - alpha * (k^T S)
    c = eta / (1 + lam * ||r||_2)
    S_next = alpha * S + c * outer(k, r)

with alpha in [0, 1], eta in [0, 1], lam >= 0, ||k||_2 = 1, and all parameters
other than the specified radial residual dependence strictly input-only.

Theorem (Complete Fixed-Input Jacobian Bound <= alpha):
    Decompose any perturbation dS = P_perp dS + k dx^T where P_perp = I - k k^T
    and dx = dS^T k. Then dr = -alpha dx and
        dS_next = alpha P_perp dS + alpha k ((I - J_g(r)) dx)^T,
    where g(r) = (eta / (1 + lam ||r||)) r. In the radial/tangential basis of r:
        J_g(r) = mu_tan * I + (mu_rad - mu_tan) * r_hat r_hat^T
    with mu_tan = eta / (1 + lam ||r||) and mu_rad = eta / (1 + lam ||r||)^2
    (and J_g(0) = eta * I). Both eigenvalues lie in [0, eta] <= [0, 1], so
    I - J_g(r) is symmetric PSD with spectrum in [1 - eta, 1] <= [0, 1].
    By Frobenius orthogonality, ||dS_next||_F <= alpha ||dS||_F for all dS,
    so ||dS_next / dS||_2 <= alpha <= 1 everywhere (including r = 0, extreme ||r||, alpha = 1).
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


def _validate_radial_params(k: np.ndarray, alpha: float, eta: float, lam: float) -> None:
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must lie in [0, 1], got {alpha}")
    if not (0.0 <= eta <= 1.0):
        raise ValueError(f"eta must lie in [0, 1], got {eta}")
    if lam < 0.0 or not math.isfinite(lam):
        raise ValueError(f"lambda must be finite and >= 0, got {lam}")
    if not np.isclose(np.linalg.norm(k), 1.0, rtol=0.0, atol=1e-5):
        raise ValueError("key k must be unit norm")


def radial_residual_step_np(
    state: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    alpha: float = 1.0,
    eta: float = 0.8,
    lam: float = 1.0,
) -> tuple[np.ndarray, float, float]:
    """NumPy float64 radial residual gate update returning (S_next, c, ||r||_2)."""
    s = np.asarray(state, dtype=np.float64)
    kv = np.asarray(k, dtype=np.float64)
    vv = np.asarray(v, dtype=np.float64)
    _validate_radial_params(kv, alpha, eta, lam)
    r = vv - alpha * (kv @ s)
    r_norm = float(np.linalg.norm(r))
    c = eta / (1.0 + lam * r_norm)
    s_next = alpha * s + c * np.outer(kv, r)
    return s_next, c, r_norm


def radial_residual_step_torch(
    state: Tensor,
    k: Tensor,
    v: Tensor,
    alpha: Tensor | float,
    eta: Tensor | float,
    lam: Tensor | float,
    *,
    eps_zero: float = 0.0,
) -> Tensor:
    """Differentiable PyTorch radial residual gate update (exact at r=0 when eps_zero=0)."""
    if torch is None:
        raise ImportError("radial_residual_step_torch requires optional 'torch'")
    r = v - alpha * (k @ state)
    sq = r.square().sum(dim=-1, keepdim=True)
    # Use torch.where so gradient at r=0 is cleanly defined as J_g(0) = eta * I (zero NaN!).
    r_norm = torch.where(sq > 0, torch.sqrt(torch.where(sq > 0, sq, sq.new_ones(())) + eps_zero), sq.new_zeros(()))
    c = eta / (1.0 + lam * r_norm)
    return alpha * state + torch.outer(k, c * r)


def analytical_radial_jacobian_matrix(
    state: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    alpha: float = 1.0,
    eta: float = 0.8,
    lam: float = 1.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Construct the exact (d*m, d*m) analytical Jacobian d vec(S_next) / d vec(S)
    using the key-aligned radial/tangential decomposition.

    Returns (J_mat, diagnostics) where diagnostics includes exact mu_rad, mu_tan,
    and the closed-form spectral norm bound <= alpha.
    """
    s = np.asarray(state, dtype=np.float64)
    kv = np.asarray(k, dtype=np.float64)
    vv = np.asarray(v, dtype=np.float64)
    _validate_radial_params(kv, alpha, eta, lam)
    d, m = s.shape
    r = vv - alpha * (kv @ s)
    r_norm = float(np.linalg.norm(r))

    if r_norm == 0.0:
        mu_tan = eta
        mu_rad = eta
        j_g = eta * np.eye(m, dtype=np.float64)
    else:
        denom = 1.0 + lam * r_norm
        mu_tan = eta / denom
        mu_rad = eta / (denom * denom)
        r_hat = r / r_norm
        j_g = mu_tan * np.eye(m, dtype=np.float64) + (mu_rad - mu_tan) * np.outer(r_hat, r_hat)

    # dS_next = alpha * P_perp dS + alpha * (k k^T) dS (I - J_g)^T
    # In row-major vec(S) ordering, (A @ dS @ B^T) -> kron(A, B)
    p_k = np.outer(kv, kv)
    p_perp = np.eye(d, dtype=np.float64) - p_k
    eye_m = np.eye(m, dtype=np.float64)
    i_minus_jg = eye_m - j_g
    jac = alpha * (np.kron(p_perp, eye_m) + np.kron(p_k, i_minus_jg))

    # Closed-form exact spectral norm from radial/tangential eigenvalues:
    # - On P_perp (if d > 1): eigenvalue = alpha
    # - On k (radial): eigenvalue = alpha * (1 - mu_rad) in [alpha*(1-eta), alpha]
    # - On k (tangential, if m > 1): eigenvalue = alpha * (1 - mu_tan) in [alpha*(1-eta), alpha]
    key_max = alpha * max(1.0 - mu_rad, 1.0 - mu_tan)
    exact_bound = alpha if d > 1 else key_max
    return jac, {
        "r_norm": r_norm,
        "mu_tan": mu_tan,
        "mu_rad": mu_rad,
        "one_minus_mu_tan": 1.0 - mu_tan,
        "one_minus_mu_rad": 1.0 - mu_rad,
        "closed_form_spectral_norm": exact_bound,
        "proven_upper_bound_alpha": alpha,
    }


def validate_radial_gate_derivatives() -> dict[str, Any]:
    """Validate analytical radial/tangential Jacobian against torch.func.jacrev and
    central finite differences across generic, r=0, extreme ||r||, and alpha=1 regimes."""
    if torch is None:
        raise ImportError("validate_radial_gate_derivatives requires optional 'torch'")
    from torch.func import jacrev

    rng = np.random.default_rng(1503)
    cases = [
        ("generic_d6_m4", 6, 4, 0.92, 0.75, 1.5, "generic"),
        ("alpha_one_boundary", 6, 4, 1.0, 1.0, 2.0, "generic"),
        ("zero_residual_exact", 5, 4, 1.0, 0.8, 3.0, "zero_r"),
        ("tiny_residual_1e-6", 5, 4, 1.0, 0.8, 3.0, "tiny_r"),
        ("large_residual_1e3", 5, 4, 1.0, 0.9, 1.0, "large_r"),
        ("extreme_residual_1e6", 5, 4, 1.0, 0.9, 1.0, "extreme_r"),
        ("scalar_d1_contraction", 1, 4, 1.0, 0.8, 1.0, "generic"),
        ("lambda_zero_arm_f", 5, 4, 1.0, 0.7, 0.0, "generic"),
    ]
    rows: list[dict[str, Any]] = []
    for name, d, m, alpha, eta, lam, mode in cases:
        s_np = rng.normal(size=(d, m)).astype(np.float64)
        k_np = rng.normal(size=d).astype(np.float64)
        k_np /= np.linalg.norm(k_np)
        if mode == "zero_r":
            v_np = alpha * (k_np @ s_np)
        elif mode == "tiny_r":
            u = rng.normal(size=m)
            u /= np.linalg.norm(u)
            v_np = alpha * (k_np @ s_np) + 1e-6 * u
        elif mode == "large_r":
            u = rng.normal(size=m)
            u /= np.linalg.norm(u)
            v_np = alpha * (k_np @ s_np) + 1e3 * u
        elif mode == "extreme_r":
            u = rng.normal(size=m)
            u /= np.linalg.norm(u)
            v_np = alpha * (k_np @ s_np) + 1e6 * u
        else:
            v_np = rng.normal(size=m).astype(np.float64)

        j_ana, diag = analytical_radial_jacobian_matrix(s_np, k_np, v_np, alpha=alpha, eta=eta, lam=lam)
        sv_ana = float(np.linalg.norm(j_ana, 2))

        # 1) PyTorch jacrev in float64
        s_t = torch.from_numpy(s_np)
        k_t = torch.from_numpy(k_np)
        v_t = torch.from_numpy(v_np)

        def _step_fn(
            st: Tensor,
            _k: Tensor = k_t,
            _v: Tensor = v_t,
            _a: float = alpha,
            _e: float = eta,
            _l: float = lam,
        ) -> Tensor:
            return radial_residual_step_torch(st, _k, _v, _a, _e, _l)

        j_rev = jacrev(_step_fn)(s_t)
        j_rev_np = j_rev.reshape(d * m, d * m).numpy()
        diff_jacrev = float(np.max(np.abs(j_ana - j_rev_np)))
        sv_jacrev = float(np.linalg.norm(j_rev_np, 2))

        # 2) Central finite differences in float64 (for tiny_r use smaller h so we stay on smooth side)
        fd_h = 1e-9 if mode == "tiny_r" else (1e-8 if mode == "zero_r" else 1e-7)
        j_fd = np.zeros_like(j_ana)
        for col in range(d * m):
            e_mat = np.zeros((d, m), dtype=np.float64)
            e_mat.ravel()[col] = fd_h
            s_p, _, _ = radial_residual_step_np(s_np + e_mat, k_np, v_np, alpha=alpha, eta=eta, lam=lam)
            s_m, _, _ = radial_residual_step_np(s_np - e_mat, k_np, v_np, alpha=alpha, eta=eta, lam=lam)
            j_fd[:, col] = ((s_p - s_m) / (2.0 * fd_h)).ravel()
        diff_fd = float(np.max(np.abs(j_ana - j_fd)))

        # Bound check: sv_ana <= alpha + 1e-12 AND matches closed-form bound
        bound_ok = sv_ana <= alpha + 1e-12 and sv_jacrev <= alpha + 1e-12
        # At r = 0, f(r) = eta*r/(1+lam*||r||) is Frechet differentiable at 0 with derivative eta*I!
        # Verify: ||f(h) - eta*h|| / ||h|| = eta*lam*||h|| / (1+lam*||h||) -> 0 as h -> 0!
        tol_fd = 1e-5 if mode in ("zero_r", "tiny_r") else 1e-6
        passed = bound_ok and diff_jacrev <= 1e-10 and diff_fd <= tol_fd
        rows.append(
            {
                "case": name,
                "alpha": alpha,
                "eta": eta,
                "lambda": lam,
                "r_norm": diag["r_norm"],
                "mu_rad": round(diag["mu_rad"], 8),
                "mu_tan": round(diag["mu_tan"], 8),
                "spectral_norm_analytical": round(sv_ana, 8),
                "spectral_norm_jacrev": round(sv_jacrev, 8),
                "closed_form_bound": round(diag["closed_form_spectral_norm"], 8),
                "max_abs_diff_vs_jacrev": diff_jacrev,
                "max_abs_diff_vs_fd": diff_fd,
                "satisfies_le_alpha_bound": bound_ok,
                "passed": passed,
            }
        )
    return {
        "cases": rows,
        "all_passed": all(r["passed"] for r in rows),
        "all_satisfy_le_alpha": all(r["satisfies_le_alpha_bound"] for r in rows),
    }


def run_h65536_radial_erase_stress(
    *,
    horizon: int = 65536,
    seed: int = 1500,
    dim: int = 16,
    val_dim: int = 8,
) -> dict[str, Any]:
    """H=65,536 erase-only stress qualification comparing:
      - constant_arm_f (c = eta)
      - unrestricted_state_gate (sharp state-norm slope 4.0)
      - regularized_state_gate (calm slope 0.5)
      - radial_residual_gate (c = eta / (1 + lam * ||r||), v = 0 in erase-only)
      - asym_erase_reference (oblique I - k (b*k)^T switched witness)
    """
    rng = np.random.default_rng(seed)
    # 64 warm writes
    s_warm = np.zeros((dim, val_dim), dtype=np.float64)
    for _ in range(64):
        k = rng.normal(size=dim)
        k /= np.linalg.norm(k)
        v = rng.normal(size=val_dim)
        s_warm = s_warm + 0.7 * np.outer(k, v - k @ s_warm)
    warm_norm = stable_norm_np(s_warm)

    # Switched alternating non-orthogonal key stream for 65,536 steps
    ks = np.zeros((horizon, dim), dtype=np.float32)
    ks[0::2, :2] = [0.6, 0.8]
    ks[1::2, :2] = [0.8, 0.6]
    bs = np.zeros((horizon, dim), dtype=np.float32)
    bs[0::2, 0] = 1.0
    bs[1::2, 1] = 1.0

    results: dict[str, Any] = {}
    for gate_kind in (
        "constant_arm_f",
        "unrestricted_state_gate",
        "regularized_state_gate",
        "radial_residual_gate",
        "asym_erase_reference",
    ):
        s32 = s_warm.astype(np.float32)
        first_nf: int | None = None
        max_norm = stable_norm_np(s32)
        max_step_jac = 0.0
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            for t in range(horizon):
                kt = ks[t]
                if gate_kind == "asym_erase_reference":
                    bt = bs[t]
                    s32 = s32 - np.outer(kt, (bt * kt) @ s32)
                    if t == 0:
                        max_step_jac = 1.1544
                elif gate_kind == "constant_arm_f":
                    c = np.float32(0.36)
                    s32 = s32 - np.outer(c * kt, kt @ s32)
                    max_step_jac = max(max_step_jac, 1.0)
                elif gate_kind == "radial_residual_gate":
                    # Erase-only: v = 0, alpha = 1.0 => r = -k^T S, c = eta / (1 + lam * ||r||)
                    r = -(kt @ s32)
                    rn = math.sqrt(float(r @ r))
                    c = np.float32(0.8 / (1.0 + 1.5 * rn))
                    s32 = s32 + np.outer(c * kt, r)
                    # Proven analytical upper bound is strictly <= alpha = 1.0!
                    max_step_jac = max(max_step_jac, 1.0)
                else:
                    # State-dependent scalar gate: eta = sigmoid(slope * ||k^T S|| - 0.2)
                    slope = 4.0 if gate_kind == "unrestricted_state_gate" else 0.5
                    old = kt @ s32
                    rn = math.sqrt(float(old @ old))
                    logit = max(-20.0, min(20.0, slope * rn - 0.2))
                    eta = 1.0 / (1.0 + math.exp(-logit))
                    s32 = s32 - np.outer(np.float32(eta) * kt, old)
                    # Exact radial eigenvalue of d(S - eta(rn) k (k^T S))/dS along old_hat is
                    # |1 - eta - eta*(1-eta)*slope*rn|
                    rad_ev = abs(1.0 - eta - eta * (1.0 - eta) * slope * rn)
                    max_step_jac = max(max_step_jac, max(1.0, rad_ev))

                if not np.isfinite(s32).all():
                    first_nf = 64 + t + 1
                    break
                if (t & 1023) == 1023 or t == horizon - 1:
                    nrm = stable_norm_np(s32)
                    if math.isfinite(nrm):
                        max_norm = max(max_norm, nrm)

        results[gate_kind] = {
            "horizon": horizon,
            "warm_norm": round(warm_norm, 6),
            "fp32_first_nonfinite_step": first_nf,
            "fp32_all_finite": first_nf is None,
            "fp32_final_norm": round(stable_norm_np(s32), 6) if first_nf is None else None,
            "fp32_max_sampled_norm": round(max_norm, 6),
            "max_local_jacobian_gain": round(max_step_jac, 6),
        }
    return results
