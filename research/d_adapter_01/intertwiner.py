#!/usr/bin/env python3
"""D-ADAPTER-01 Compact Intertwiner D Solver, Equal-Rank Baselines, & Pre-Arena Predictor (Pure NumPy).

Fits compact intertwiner maps `D in R^{k x k}` minimizing `||D J_1 - J_2 D||_F^2` across matched
JVP local Jacobian traces `{J_1(x_n), J_2(x_n)}_{n=1}^N`, subject to hard noncollapse
(`sigma_min(D) >= sigma_min_floor`, motivated by `Transport.lean`'s `Gain`/`noKernel`) and hard
conditioning (`kappa(D) <= max_cond`) constraints via Burg log-det barrier + SVD spectral projection.

Also implements strictly matched baselines:
  - `intertwiner_d_orth`: Strictly orthogonal Stiefel intertwiner (`D in O(k)`, `kappa = 1.0`).
  - `equal_rank_cca`: Regularized rank-`k` CCA on matched activation trajectories.
  - `equal_rank_pca`: Equal-rank PCA subspace principal-angle & Procrustes alignment on activation shifts.
  - `ordinary_adapter_sim`: Exact factored LoRA `Delta W = s B A` Frobenius cosine similarity (0 JVPs).
  - `shuffled_trace_d` & `shuffled_dir_d`: Trace-permuted and probe-direction-rotated intertwiner controls.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from typing import Any

import numpy as np

from . import (
    DEFAULT_MAX_COND,
    DEFAULT_SIGMA_MAX_CEIL,
    DEFAULT_SIGMA_MIN_FLOOR,
    HELDOUT_FAMILIES,
    METHODS_ALL,
)


def _project_conditioned_box(
    D: np.ndarray,
    *,
    sigma_min_floor: float = DEFAULT_SIGMA_MIN_FLOOR,
    sigma_max_ceil: float = DEFAULT_SIGMA_MAX_CEIL,
    orthogonal_only: bool = False,
    canonicalize_sign: bool = False,
) -> np.ndarray:
    """Project `D` onto the certified noncollapse & bounded-conditioning spectral box."""
    u, s, vt = np.linalg.svd(D, full_matrices=False)
    if orthogonal_only:
        s_proj = np.ones_like(s)
    else:
        # RMS-normalize singular values to 1.0 first so scale cannot drift, then clamp into [floor, ceil]
        rms = float(np.sqrt(np.mean(s * s)))
        s_norm = np.ones_like(s) if rms < 1e-12 else s / rms
        s_proj = np.clip(s_norm, sigma_min_floor, sigma_max_ceil)
        # Re-center RMS gently while respecting both bounds
        rms2 = float(np.sqrt(np.mean(s_proj * s_proj)))
        if rms2 > 1e-12:
            s_proj = np.clip(s_proj / rms2, sigma_min_floor, sigma_max_ceil)
    out = (u * s_proj[None, :]) @ vt
    if canonicalize_sign and float(np.trace(out)) < 0.0:
        out = -out
    return out


def intertwiner_objective_and_grad(
    D: np.ndarray,
    J1: np.ndarray,
    J2: np.ndarray,
    *,
    lambda_nc: float = 0.05,
    lambda_cond: float = 0.25,
    max_cond: float = DEFAULT_MAX_COND,
) -> tuple[float, np.ndarray]:
    """Exact objective value and analytical matrix gradient w.r.t. `D in R^{k x k}`.

    J1, J2 have shape `(N, k, k)`.
    """
    k = D.shape[0]
    scale = 0.5 * float(np.sum(J1 * J1) + np.sum(J2 * J2)) + 1e-12

    # Residual R_n = D J1_n - J2_n D  (shape N, k, k)
    DJ1 = np.einsum("ij,njl->nil", D, J1)
    J2D = np.einsum("nij,jl->nil", J2, D)
    R = DJ1 - J2D
    loss_int = float(np.sum(R * R)) / scale

    # Analytical gradient of ||D J1 - J2 D||_F^2: 2 * sum_n (R_n J1_n^T - J2_n^T R_n)
    grad_int = (2.0 / scale) * (np.einsum("nil,njl->ij", R, J1) - np.einsum("nji,njl->il", J2, R))

    # Burg log-det noncollapse barrier: (1/k) * (||D||_F^2 - logdet(D^T D) - k)
    u, s, vt = np.linalg.svd(D, full_matrices=False)
    s_safe = np.maximum(s, 1e-6)
    loss_nc = float(np.mean(s_safe * s_safe - 2.0 * np.log(s_safe) - 1.0))
    # d/dD (||D||_F^2 - logdet(D^T D)) = 2 (D - D^{-T}) = 2 U diag(s - 1/s) V^T
    grad_nc = (2.0 / float(k)) * ((u * (s_safe - 1.0 / s_safe)[None, :]) @ vt)

    # Smooth conditioning hinge: max(0, log(s_max / s_min) - log(max_cond))^2
    log_kappa = float(np.log(s_safe[0] / s_safe[-1]))
    excess = max(0.0, log_kappa - math.log(max_cond))
    loss_cond = excess * excess
    grad_cond = np.zeros_like(D)
    if excess > 0.0:
        d_s = np.zeros_like(s_safe)
        d_s[0] = (2.0 * excess) / s_safe[0]
        d_s[-1] = -(2.0 * excess) / s_safe[-1]
        grad_cond = (u * d_s[None, :]) @ vt

    total_loss = loss_int + lambda_nc * loss_nc + lambda_cond * loss_cond
    total_grad = grad_int + lambda_nc * grad_nc + lambda_cond * grad_cond
    return total_loss, total_grad


def _sylvester_spectral_inits(J1: np.ndarray, J2: np.ndarray, *, n_eigs: int = 3) -> list[np.ndarray]:
    """Exact global Kronecker Sylvester warm-starts: bottom eigenvectors of sum_n ||D J1_n - J2_n D||_F^2.

    For row-major vec(D) of length k^2 (k <= 24 -> k^2 <= 576), the exact quadratic form
    M = sum_n K_n^T K_n where K_n = I_k kron J1_n^T - J2_n kron I_k gives global unconstrained minimizers
    in ~1 ms, eliminating local-minima traps before conditioned noncollapse projection.
    """
    n_traces, k, _ = J1.shape
    eye_k = np.eye(k, dtype=np.float64)
    if k > 24:
        return [eye_k]
    m_dim = k * k
    M = np.zeros((m_dim, m_dim), dtype=np.float64)
    for n in range(n_traces):
        # Row-major vec(D J1 - J2 D) = (I_k kron J1^T - J2 kron I_k) vec(D)
        Kn = np.kron(eye_k, J1[n].T) - np.kron(J2[n], eye_k)
        M += Kn.T @ Kn
    M = 0.5 * (M + M.T)
    _, evecs = np.linalg.eigh(M)
    inits = [eye_k]
    for j in range(min(n_eigs, m_dim)):
        cand = evecs[:, j].reshape(k, k)
        if float(np.trace(cand)) < 0.0:
            cand = -cand
        inits.append(cand)
    return inits


def fit_intertwiner_d(
    J1: np.ndarray,
    J2: np.ndarray,
    *,
    sigma_min_floor: float = DEFAULT_SIGMA_MIN_FLOOR,
    sigma_max_ceil: float = DEFAULT_SIGMA_MAX_CEIL,
    max_cond: float = DEFAULT_MAX_COND,
    lambda_nc: float = 0.05,
    lambda_cond: float = 0.25,
    orthogonal_only: bool = False,
    steps: int = 160,
    lr: float = 0.06,
) -> dict[str, Any]:
    """Fit compact conditioned intertwiner `D` minimizing `||D J_1 - J_2 D||` across matched traces."""
    J1_f = np.asarray(J1, dtype=np.float64)
    J2_f = np.asarray(J2, dtype=np.float64)
    assert J1_f.ndim == 3 and J1_f.shape == J2_f.shape and J1_f.shape[1] == J1_f.shape[2]
    n_traces, k, _ = J1_f.shape

    inits = _sylvester_spectral_inits(J1_f, J2_f, n_eigs=3)

    best_D: np.ndarray | None = None
    best_obj = float("inf")

    for D0 in inits:
        D = _project_conditioned_box(
            D0,
            sigma_min_floor=sigma_min_floor,
            sigma_max_ceil=sigma_max_ceil,
            orthogonal_only=orthogonal_only,
            canonicalize_sign=False,
        )
        m = np.zeros_like(D)
        v = np.zeros_like(D)
        b1, b2, eps_adam = 0.9, 0.999, 1e-8
        local_best_D = D.copy()
        local_best_obj = float("inf")

        for t in range(1, steps + 1):
            obj, grad = intertwiner_objective_and_grad(
                D,
                J1_f,
                J2_f,
                lambda_nc=lambda_nc,
                lambda_cond=lambda_cond,
                max_cond=max_cond,
            )
            if obj < local_best_obj:
                local_best_obj = obj
                local_best_D = D.copy()
            # Cosine LR decay
            cur_lr = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (t - 1) / max(steps, 1))))
            m = b1 * m + (1.0 - b1) * grad
            v = b2 * v + (1.0 - b2) * (grad * grad)
            m_hat = m / (1.0 - b1**t)
            v_hat = v / (1.0 - b2**t)
            D = D - cur_lr * m_hat / (np.sqrt(v_hat) + eps_adam)
            D = _project_conditioned_box(
                D,
                sigma_min_floor=sigma_min_floor,
                sigma_max_ceil=sigma_max_ceil,
                orthogonal_only=orthogonal_only,
                canonicalize_sign=False,
            )

        final_obj, _ = intertwiner_objective_and_grad(
            D, J1_f, J2_f, lambda_nc=lambda_nc, lambda_cond=lambda_cond, max_cond=max_cond
        )
        if final_obj < local_best_obj:
            local_best_obj = final_obj
            local_best_D = D.copy()

        if local_best_obj < best_obj:
            best_obj = local_best_obj
            best_D = local_best_D

    assert best_D is not None
    D = -best_D if float(np.trace(best_D)) < 0.0 else best_D
    # Compute exact diagnostics on the certified feasible D
    DJ1 = np.einsum("ij,njl->nil", D, J1_f)
    J2D = np.einsum("nij,jl->nil", J2_f, D)
    R = DJ1 - J2D
    denom = float(np.sqrt(0.5 * (np.sum(DJ1 * DJ1) + np.sum(J2D * J2D)))) + 1e-12
    rel_comm_err = float(np.sqrt(np.sum(R * R)) / denom)

    # Identity reference residual (D = I)
    R_id = J1_f - J2_f
    denom_id = float(np.sqrt(0.5 * (np.sum(J1_f * J1_f) + np.sum(J2_f * J2_f)))) + 1e-12
    id_comm_err = float(np.sqrt(np.sum(R_id * R_id)) / denom_id)

    per_trace_rel = []
    for n in range(n_traces):
        rn = float(np.linalg.norm(R[n], "fro"))
        dn = float(np.sqrt(0.5 * (np.sum(DJ1[n] ** 2) + np.sum(J2D[n] ** 2)))) + 1e-12
        per_trace_rel.append(rn / dn)

    s = np.linalg.svd(D, compute_uv=False)
    s_min = float(s[-1])
    s_max = float(s[0])
    cond = float(s_max / max(s_min, 1e-12))
    log_vol_dist = float(abs(np.sum(np.log(np.maximum(s, 1e-12)))) / float(k))
    id_dev = float(np.linalg.norm(D - np.eye(k), "fro") / math.sqrt(k))
    # Polar rotation angle of D's orthogonal factor U V^T
    u_p, _, vt_p = np.linalg.svd(D, full_matrices=False)
    q_orth = u_p @ vt_p
    cos_mean = float(np.clip(np.trace(q_orth) / float(k), -1.0, 1.0))
    polar_angle_deg = float(math.degrees(math.acos(cos_mean)))

    return {
        "D": D,
        "rel_commutativity_err": round(rel_comm_err, 6),
        "id_commutativity_err": round(id_comm_err, 6),
        "commutativity_gain_vs_id": round(id_comm_err - rel_comm_err, 6),
        "trace_consistency_std": round(float(np.std(per_trace_rel)), 6),
        "id_deviation": round(id_dev, 6),
        "polar_angle_deg": round(polar_angle_deg, 3),
        "sigma_min": round(s_min, 6),
        "sigma_max": round(s_max, 6),
        "cond_number": round(cond, 6),
        "log_vol_distortion": round(log_vol_dist, 6),
        "noncollapse_certified": bool(s_min >= sigma_min_floor - 1e-5),
        "conditioning_certified": bool(cond <= max_cond + 1e-4),
        "orthogonal_only": bool(orthogonal_only),
    }


def evaluate_intertwiner_heldout_jvp(D: np.ndarray, J1_ho: np.ndarray, J2_ho: np.ndarray) -> dict[str, float]:
    """Evaluate a frozen operator `D` on held-out local Jacobians `J1_ho, J2_ho` (shape N, k, k)."""
    DJ1 = np.einsum("ij,njl->nil", D, J1_ho)
    J2D = np.einsum("nij,jl->nil", J2_ho, D)
    R = DJ1 - J2D
    denom = float(np.sqrt(0.5 * (np.sum(DJ1 * DJ1) + np.sum(J2D * J2D)))) + 1e-12
    rel_err = float(np.sqrt(np.sum(R * R)) / denom)
    num_cos = float(np.sum(DJ1 * J2D))
    den_cos = float(np.linalg.norm(DJ1) * np.linalg.norm(J2D)) + 1e-12
    cos_sim = num_cos / den_cos
    # R^2 predicting J2 D from D J1
    ss_res = float(np.sum((J2D - DJ1) ** 2))
    ss_tot = float(np.sum((J2D - np.mean(J2D, axis=0, keepdims=True)) ** 2)) + 1e-12
    r2 = 1.0 - ss_res / ss_tot
    return {
        "heldout_rel_comm_err": round(rel_err, 6),
        "heldout_tangent_cosine": round(cos_sim, 6),
        "heldout_tangent_r2": round(r2, 6),
    }


def fit_equal_rank_cca(
    H1: np.ndarray,
    H2: np.ndarray,
    Q_basis: np.ndarray,
    *,
    reg: float = 1e-3,
) -> dict[str, Any]:
    """Equal-rank `k` regularized CCA on matched hidden-state trajectories projected onto `Q_basis` (`d x k`).

    Returns canonical correlations AND the equal-rank canonical transport map `T_cca in R^{k x k}`
    for direct intervention-fidelity comparison against intertwiner `D`.
    """
    X = np.asarray(H1, dtype=np.float64) @ np.asarray(Q_basis, dtype=np.float64)
    Y = np.asarray(H2, dtype=np.float64) @ np.asarray(Q_basis, dtype=np.float64)
    n, k = X.shape
    Xc = X - np.mean(X, axis=0, keepdims=True)
    Yc = Y - np.mean(Y, axis=0, keepdims=True)
    denom = max(n - 1, 1)
    sxx = (Xc.T @ Xc) / denom + reg * np.eye(k)
    syy = (Yc.T @ Yc) / denom + reg * np.eye(k)
    sxy = (Xc.T @ Yc) / denom

    def _inv_sqrt_psd(M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w, v = np.linalg.eigh(0.5 * (M + M.T))
        w = np.maximum(w, 1e-8)
        return (v * (1.0 / np.sqrt(w))[None, :]) @ v.T, (v * np.sqrt(w)[None, :]) @ v.T

    sxx_inv_sqrt, _ = _inv_sqrt_psd(sxx)
    syy_inv_sqrt, syy_sqrt = _inv_sqrt_psd(syy)
    K_mat = sxx_inv_sqrt @ sxy @ syy_inv_sqrt
    u, corrs, vt = np.linalg.svd(K_mat, full_matrices=False)
    corrs = np.clip(corrs, 0.0, 1.0)

    # Canonical transport operator mapping Xc -> Yc in R^k: T_cca = S_yy^{1/2} V diag(corrs) U^T S_xx^{-1/2}
    # (exact minimum-MSE CCA linear map, projected to same noncollapse box when used for causal intervention)
    T_cca_raw = syy_sqrt @ vt.T @ (corrs[:, None] * (u.T @ sxx_inv_sqrt))
    pred_Y = Xc @ T_cca_raw.T
    proj_err = float(np.linalg.norm(Yc - pred_Y, "fro") / (np.linalg.norm(Yc, "fro") + 1e-12))

    return {
        "T_cca": T_cca_raw,
        "T_cca_conditioned": _project_conditioned_box(T_cca_raw),
        "canonical_corrs": [round(float(c), 6) for c in corrs],
        "mean_cca_corr": round(float(np.mean(corrs)), 6),
        "top4_cca_corr": round(float(np.mean(corrs[: min(4, k)])), 6),
        "min_cca_corr": round(float(np.min(corrs)), 6),
        "cca_proj_err": round(proj_err, 6),
    }


def fit_equal_rank_pca(
    H1: np.ndarray,
    H2: np.ndarray,
    H0: np.ndarray,
    Q_basis: np.ndarray,
) -> dict[str, Any]:
    """Equal-rank `k` PCA subspace & Orthogonal Procrustes alignment on matched activation shifts."""
    D1 = (np.asarray(H1, dtype=np.float64) - np.asarray(H0, dtype=np.float64)) @ np.asarray(Q_basis, dtype=np.float64)
    D2 = (np.asarray(H2, dtype=np.float64) - np.asarray(H0, dtype=np.float64)) @ np.asarray(Q_basis, dtype=np.float64)
    k = Q_basis.shape[1]

    # Top-r principal subspaces in R^d directly (strictly equal rank k)
    raw1 = np.asarray(H1, dtype=np.float64) - np.asarray(H0, dtype=np.float64)
    raw2 = np.asarray(H2, dtype=np.float64) - np.asarray(H0, dtype=np.float64)
    _, s1, vt1 = np.linalg.svd(raw1 - np.mean(raw1, axis=0, keepdims=True), full_matrices=False)
    _, s2, vt2 = np.linalg.svd(raw2 - np.mean(raw2, axis=0, keepdims=True), full_matrices=False)
    r_eff = min(k, vt1.shape[0], vt2.shape[0])
    U1 = vt1[:r_eff].T  # (d, r_eff)
    U2 = vt2[:r_eff].T  # (d, r_eff)
    sv_ang = np.linalg.svd(U1.T @ U2, compute_uv=False)
    grassmann_cos = float(np.mean(np.clip(sv_ang, 0.0, 1.0)))

    # Orthogonal Procrustes in the shared rank-k coordinate basis: min_{R in O(k)} ||D1 R^T - D2||_F
    u_p, _, vt_p = np.linalg.svd(D2.T @ D1, full_matrices=False)
    T_pca = u_p @ vt_p
    if float(np.trace(T_pca)) < 0.0:
        T_pca = -T_pca
    pred_D2 = D1 @ T_pca.T
    procrustes_err = float(np.linalg.norm(D2 - pred_D2, "fro") / (np.linalg.norm(D2, "fro") + 1e-12))

    n1 = float(np.linalg.norm(raw1, "fro")) + 1e-12
    n2 = float(np.linalg.norm(raw2, "fro")) + 1e-12
    norm_ratio = min(n1, n2) / max(n1, n2)
    var_ratio = float(np.sum(s1[:r_eff] ** 2) / (np.sum(s1**2) + 1e-12)) * float(
        np.sum(s2[:r_eff] ** 2) / (np.sum(s2**2) + 1e-12)
    )

    return {
        "T_pca": T_pca,
        "grassmann_cos": round(grassmann_cos, 6),
        "procrustes_err": round(procrustes_err, 6),
        "var_ratio": round(var_ratio, 6),
        "shift_norm_ratio": round(norm_ratio, 6),
    }


def compute_ordinary_adapter_similarity(
    state_a: dict[str, np.ndarray],
    state_b: dict[str, np.ndarray],
    *,
    scaling: float = 2.0,
) -> dict[str, float]:
    """Exact low-rank factored LoRA `Delta W = s * B @ A` Frobenius cosine similarity (zero JVPs).

    Uses identity `tr((B1 A1)^T (B2 A2)) = tr((B1^T B2) (A2 A1^T))` so no `d_out x d_in` matrix
    is ever materialized.
    """
    modules = sorted({k.rsplit(".", 2)[0] for k in state_a if k.endswith(".p0.A")})
    assert modules, "Expected pass-conditioned LoRA keys ending in .p0.A"

    def _branch_sim(tag: str) -> tuple[float, float, float]:
        dot = 0.0
        na2 = 0.0
        nb2 = 0.0
        for mod in modules:
            A1 = np.asarray(state_a[f"{mod}.{tag}.A"], dtype=np.float64)
            B1 = np.asarray(state_a[f"{mod}.{tag}.B"], dtype=np.float64)
            A2 = np.asarray(state_b[f"{mod}.{tag}.A"], dtype=np.float64)
            B2 = np.asarray(state_b[f"{mod}.{tag}.B"], dtype=np.float64)
            s2 = scaling * scaling
            dot += s2 * float(np.sum((B1.T @ B2) * (A1 @ A2.T)))
            na2 += s2 * float(np.sum((B1.T @ B1) * (A1 @ A1.T)))
            nb2 += s2 * float(np.sum((B2.T @ B2) * (A2 @ A2.T)))
        cos = dot / (math.sqrt(max(na2, 0.0) * max(nb2, 0.0)) + 1e-12)
        return cos, math.sqrt(max(na2, 0.0)), math.sqrt(max(nb2, 0.0))

    cos_p0, na0, nb0 = _branch_sim("p0")
    cos_p1, na1, nb1 = _branch_sim("p1")
    # Combined inner product across both branches
    dot_both = cos_p0 * na0 * nb0 + cos_p1 * na1 * nb1
    na_tot = math.sqrt(na0 * na0 + na1 * na1) + 1e-12
    nb_tot = math.sqrt(nb0 * nb0 + nb1 * nb1) + 1e-12
    cos_comb = dot_both / (na_tot * nb_tot)
    norm_ratio = min(na_tot, nb_tot) / max(na_tot, nb_tot)

    return {
        "dw_cos_combined": round(float(cos_comb), 6),
        "dw_cos_p0": round(float(cos_p0), 6),
        "dw_cos_p1": round(float(cos_p1), 6),
        "norm_ratio": round(float(norm_ratio), 6),
        "norm_a": round(float(na_tot), 6),
        "norm_b": round(float(nb_tot), 6),
    }


def _random_orthogonal(k: int, rng: np.random.Generator) -> np.ndarray:
    g = rng.standard_normal((k, k))
    q, r = np.linalg.qr(g)
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    return q * signs[None, :]


def fit_shuffled_intertwiner_controls(
    J1: np.ndarray,
    J2: np.ndarray,
    *,
    seed: int = 12345,
    n_repeats: int = 2,
) -> dict[str, dict[str, Any]]:
    """Trace-shuffled and probe-direction-shuffled intertwiner controls."""
    rng = np.random.default_rng(seed)
    n_traces, k, _ = J1.shape

    trace_runs = []
    dir_runs = []
    for _ in range(n_repeats):
        perm = rng.permutation(n_traces)
        # Ensure derangement if n_traces > 1
        if n_traces > 1 and np.all(perm == np.arange(n_traces)):
            perm = np.roll(perm, 1)
        trace_runs.append(fit_intertwiner_d(J1, J2[perm], steps=120))

        R = _random_orthogonal(k, rng)
        J2_rot = np.einsum("ij,njl,kl->nik", R, J2, R)
        dir_runs.append(fit_intertwiner_d(J1, J2_rot, steps=120))

    def _agg(runs: list[dict[str, Any]]) -> dict[str, Any]:
        keys = ("rel_commutativity_err", "id_deviation", "log_vol_distortion", "cond_number", "sigma_min")
        out: dict[str, Any] = {key: round(float(np.mean([r[key] for r in runs])), 6) for key in keys}
        out["D"] = runs[0]["D"]
        return out

    return {
        "shuffled_trace_d": _agg(trace_runs),
        "shuffled_dir_d": _agg(dir_runs),
    }


def _ridge_fit_predict(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    *,
    alpha: float = 1.0,
) -> np.ndarray:
    """Standardized 4-feature Ridge regression (identical capacity across every method)."""
    mu = np.mean(X_train, axis=0, keepdims=True)
    sd = np.std(X_train, axis=0, keepdims=True) + 1e-8
    Xt = (X_train - mu) / sd
    Xe = (X_test - mu) / sd
    y_mu = float(np.mean(y_train))
    yc = y_train - y_mu
    d = Xt.shape[1]
    w = np.linalg.solve(Xt.T @ Xt + alpha * np.eye(d), Xt.T @ yc)
    return y_mu + Xe @ w


def _zscore(vals: list[float]) -> list[float]:
    arr = np.asarray(vals, dtype=np.float64)
    sd = float(np.std(arr))
    if sd < 1e-12:
        return [0.0 for _ in vals]
    mu = float(np.mean(arr))
    return [float((v - mu) / sd) for v in arr]


def build_pre_arena_predictions(
    *,
    adapter_names: list[str],
    calib_pairs: list[dict[str, str]],
    arena_combinations: list[dict[str, str]],
    pair_geometry: dict[str, dict[str, Any]],
    single_geometry: dict[str, dict[str, Any]],
    calib_single_scores: dict[str, dict[str, float]],
    calib_pair_scores: dict[str, dict[str, float]],
    zeroshot_beta: float = 0.10,
    ridge_alpha: float = 1.0,
) -> dict[str, Any]:
    """Build and SHA-256-commit ALL single & combination predictions BEFORE running the held-out arena.

    Produces TWO strictly pre-registered tracks for EVERY method in `METHODS_ALL`:
      1. `zeroshot_structural`: 0 combination labels used anywhere! Predicts synergy directly from
         each method's pre-registered geometric formula, added to the shared parent single prior.
      2. `calibrated_transfer`: Equal-capacity 4-feature Ridge head fitted STRICTLY on `calib_pairs`
         on the C1 calibration mini-arena (`calib_eval`), then frozen to predict all 51 arena
         combinations (including all 45 fresh pairs) on fresh held-out families `F1..F4`.
    """
    # 1. Single-adapter predictions (global + per held-out family F1..F4)
    single_preds: dict[str, dict[str, Any]] = {
        m: {"global": {}, "by_family": {f: {} for f in HELDOUT_FAMILIES}} for m in METHODS_ALL
    }
    for m in METHODS_ALL:
        g_raw = []
        for a in adapter_names:
            sg = single_geometry[a][m]
            g_raw.append(float(sg["zeroshot_single_score"]))
        g_z = _zscore(g_raw)
        for a, zv in zip(adapter_names, g_z, strict=True):
            cal_prior_pass = float(calib_single_scores[a]["verified_pass_rate"])
            cal_prior_nll = float(calib_single_scores[a]["gold_nll_gain"])
            single_preds[m]["global"][a] = {
                "zeroshot_structural_score": round(float(single_geometry[a][m]["zeroshot_single_score"]), 6),
                "prior_plus_structural_pass": round(cal_prior_pass + zeroshot_beta * zv, 6),
                "prior_plus_structural_nll": round(cal_prior_nll + zeroshot_beta * zv, 6),
            }
        for fam in HELDOUT_FAMILIES:
            f_raw = [float(single_geometry[a][m]["per_family_score"][fam]) for a in adapter_names]
            f_z = _zscore(f_raw)
            for a, zv in zip(adapter_names, f_z, strict=True):
                cal_prior_pass = float(calib_single_scores[a]["verified_pass_rate"])
                cal_prior_nll = float(calib_single_scores[a]["gold_nll_gain"])
                single_preds[m]["by_family"][fam][a] = {
                    "zeroshot_structural_score": round(float(single_geometry[a][m]["per_family_score"][fam]), 6),
                    "prior_plus_structural_pass": round(cal_prior_pass + zeroshot_beta * zv, 6),
                    "prior_plus_structural_nll": round(cal_prior_nll + zeroshot_beta * zv, 6),
                }

    # 2. Composed combination predictions (Track 1: zeroshot_structural, Track 2: calibrated_transfer)
    combo_preds: dict[str, dict[str, dict[str, float]]] = {m: {} for m in METHODS_ALL}
    for m in METHODS_ALL:
        # Gather calibration training matrices for Track 2 (strictly calib_pairs on calib_eval!)
        X_cal = np.array([pair_geometry[c["combo_id"]][m]["features4"] for c in calib_pairs], dtype=np.float64)
        y_cal_pass = np.array([float(calib_pair_scores[c["combo_id"]]["verified_pass_rate"]) for c in calib_pairs])
        y_cal_syn_pass = np.array(
            [
                float(calib_pair_scores[c["combo_id"]]["verified_pass_rate"])
                - 0.5
                * (
                    float(calib_single_scores[c["a"]]["verified_pass_rate"])
                    + float(calib_single_scores[c["b"]]["verified_pass_rate"])
                )
                for c in calib_pairs
            ]
        )
        y_cal_nll = np.array([float(calib_pair_scores[c["combo_id"]]["gold_nll_gain"]) for c in calib_pairs])
        y_cal_syn_nll = np.array(
            [
                float(calib_pair_scores[c["combo_id"]]["gold_nll_gain"])
                - 0.5
                * (
                    float(calib_single_scores[c["a"]]["gold_nll_gain"])
                    + float(calib_single_scores[c["b"]]["gold_nll_gain"])
                )
                for c in calib_pairs
            ]
        )

        # Parent-prior feature appended identically to EVERY method for absolute score Track 2
        prior_cal_pass = np.array(
            [
                0.5
                * (
                    float(calib_single_scores[c["a"]]["verified_pass_rate"])
                    + float(calib_single_scores[c["b"]]["verified_pass_rate"])
                )
                for c in calib_pairs
            ]
        )
        prior_cal_nll = np.array(
            [
                0.5
                * (
                    float(calib_single_scores[c["a"]]["gold_nll_gain"])
                    + float(calib_single_scores[c["b"]]["gold_nll_gain"])
                )
                for c in calib_pairs
            ]
        )

        X_ar = np.array([pair_geometry[c["combo_id"]][m]["features4"] for c in arena_combinations], dtype=np.float64)
        prior_ar_pass = np.array(
            [
                0.5
                * (
                    float(calib_single_scores[c["a"]]["verified_pass_rate"])
                    + float(calib_single_scores[c["b"]]["verified_pass_rate"])
                )
                for c in arena_combinations
            ]
        )
        prior_ar_nll = np.array(
            [
                0.5
                * (
                    float(calib_single_scores[c["a"]]["gold_nll_gain"])
                    + float(calib_single_scores[c["b"]]["gold_nll_gain"])
                )
                for c in arena_combinations
            ]
        )

        pred_cal_syn_pass = _ridge_fit_predict(X_cal, y_cal_syn_pass, X_ar, alpha=ridge_alpha)
        pred_cal_syn_nll = _ridge_fit_predict(X_cal, y_cal_syn_nll, X_ar, alpha=ridge_alpha)
        # Also direct 5-feature (parent_prior + 4 method features) prediction
        pred_cal_abs_pass = _ridge_fit_predict(
            np.column_stack([prior_cal_pass, X_cal]),
            y_cal_pass,
            np.column_stack([prior_ar_pass, X_ar]),
            alpha=ridge_alpha,
        )
        pred_cal_abs_nll = _ridge_fit_predict(
            np.column_stack([prior_cal_nll, X_cal]),
            y_cal_nll,
            np.column_stack([prior_ar_nll, X_ar]),
            alpha=ridge_alpha,
        )

        zs_raw = [float(pair_geometry[c["combo_id"]][m]["zeroshot_compat_score"]) for c in arena_combinations]
        zs_z = _zscore(zs_raw)

        for idx, c in enumerate(arena_combinations):
            cid = c["combo_id"]
            combo_preds[m][cid] = {
                "zeroshot_compat_score": round(float(zs_raw[idx]), 6),
                "zeroshot_pred_pass": round(float(prior_ar_pass[idx] + zeroshot_beta * zs_z[idx]), 6),
                "zeroshot_pred_nll": round(float(prior_ar_nll[idx] + zeroshot_beta * zs_z[idx]), 6),
                "calibrated_pred_synergy_pass": round(float(pred_cal_syn_pass[idx]), 6),
                "calibrated_pred_synergy_nll": round(float(pred_cal_syn_nll[idx]), 6),
                "calibrated_pred_pass": round(float(pred_cal_abs_pass[idx]), 6),
                "calibrated_pred_nll": round(float(pred_cal_abs_nll[idx]), 6),
            }

    ledger_body = {
        "schema": "d_adapter01.pre_arena_predictions.v1",
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "zeroshot_beta": zeroshot_beta,
        "ridge_alpha": ridge_alpha,
        "n_calib_pairs": len(calib_pairs),
        "n_arena_combinations": len(arena_combinations),
        "n_fresh_combinations": sum(1 for c in arena_combinations if c.get("is_fresh_pair") == "true"),
        "single_predictions": single_preds,
        "combination_predictions": combo_preds,
    }
    canonical = json.dumps(ledger_body, sort_keys=True, separators=(",", ":"))
    ledger_body["commitment_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return ledger_body
