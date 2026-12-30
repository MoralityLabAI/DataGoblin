#!/usr/bin/env python3
"""NANCLOUD-01 Six-Coda Visit-Indexed Calibrator, Cross-Pass Transport Audit & Visit-Aware Router.

Honors CentiBeige (`BPD @ 222f55b7`) and REI-META-01 (`DataGoblin @ 0d0cf38b`):
  - Fits readout-blind per-visit PCA + radial/residual statistics across Nanbeige4.3's 6 coda visits
    `(p0_B07, p0_B14, p0_B22_norm, p1_B07, p1_B14, p1_B22_norm)` — never tying coordinates across
    Nanbeige4.3's ~7.7x scale jump & ~66 deg inter-pass rotation.
  - Empirically tests cross-pass transport (`p0_B22_norm -> p1_B22_norm`) on frozen base AND on every
    cultivated Rei specialist adapter (never assuming 4.2 -> 4.3 pass geometry invariance!).
  - Trains bounded L2/Frobenius-clamped visit-aware routers strictly on independent native-verifier
    outcomes on `dev_routing`:
      1. `visit_aware_discrete`       (top-1 specialist across both passes)
      2. `visit_aware_top2_cross_pass` (Pass-0 specialist a_p0 -> Pass-1 specialist a_p1!)
      3. `visit_aware_top2_blend`     (sparse top-2 convex blend control)
      4. `shuffled_visit_ctrl`        (row-permuted visit null control)
  - Computes Leave-One-Expert-Out (LOEO) **expert marginal value**, paired root bootstrap 95% CIs,
    Wilcoxon signed-rank p-values, and Holm-Bonferroni correction.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import ALL_ROUTER_ARMS, SPECIALIST_ADAPTER_NAMES

SIX_CODA_VISIT_NAMES: tuple[str, ...] = (
    "p0_B07",
    "p0_B14",
    "p0_B22_norm",
    "p1_B07",
    "p1_B14",
    "p1_B22_norm",
)


def _effective_rank_from_svals(svals: np.ndarray) -> float:
    p = svals**2
    tot = float(p.sum())
    if tot <= 1e-18:
        return 0.0
    p = p / tot
    p = p[p > 1e-15]
    return float(math.exp(-float(np.sum(p * np.log(p)))))


def _centered_kurtosis(X: np.ndarray) -> float:
    xc = X - X.mean(axis=0, keepdims=True)
    flat = xc.reshape(-1)
    v = float(np.mean(flat**2))
    if v <= 1e-18:
        return 0.0
    return float(np.mean(flat**4) / (v * v) - 3.0)


class SixCodaVisitCalibrator:
    """Readout-blind per-visit feature calibrator across Nanbeige4.3's 6 CentiBeige visits."""

    def __init__(self, k_per_visit: int = 8) -> None:
        self.k_per_visit = int(k_per_visit)
        self.fitted = False
        self.visit_stats: dict[str, dict[str, Any]] = {}
        self._mu: list[np.ndarray] = []
        self._rms: list[float] = []
        self._basis: list[np.ndarray] = []
        self._pc_std: list[np.ndarray] = []
        self._rad_mu: list[float] = []
        self._rad_std: list[float] = []
        self._res_mu: list[float] = []
        self._res_std: list[float] = []

    def fit_blind(self, H_cal: np.ndarray) -> dict[str, Any]:
        H = np.asarray(H_cal, dtype=np.float64)
        assert H.ndim == 3 and H.shape[1] == len(SIX_CODA_VISIT_NAMES), (
            f"Expected [N, 6, D], got {H.shape}"
        )
        self._mu.clear()
        self._rms.clear()
        self._basis.clear()
        self._pc_std.clear()
        self._rad_mu.clear()
        self._rad_std.clear()
        self._res_mu.clear()
        self._res_std.clear()
        self.visit_stats = {}

        for vi, vname in enumerate(SIX_CODA_VISIT_NAMES):
            X = H[:, vi, :]
            mu = X.mean(axis=0)
            Xc = X - mu[None, :]
            rms = float(np.sqrt(np.mean(X**2)))
            _, svals, Vt = np.linalg.svd(Xc, full_matrices=False)
            k_eff = min(self.k_per_visit, Vt.shape[0])
            U = Vt[:k_eff, :].T
            Z = Xc @ U
            pc_std = np.std(Z, axis=0) + 1e-6

            radii = np.linalg.norm(Xc, axis=1) / max(rms, 1e-6)
            recon = Z @ U.T
            resid = np.linalg.norm(Xc - recon, axis=1) / np.linalg.norm(Xc, axis=1).clip(1e-6)

            self._mu.append(mu)
            self._rms.append(max(rms, 1e-6))
            self._basis.append(U)
            self._pc_std.append(pc_std)
            self._rad_mu.append(float(radii.mean()))
            self._rad_std.append(float(radii.std()) + 1e-6)
            self._res_mu.append(float(resid.mean()))
            self._res_std.append(float(resid.std()) + 1e-6)

            var_exp = float(np.sum(svals[:k_eff] ** 2) / max(float(np.sum(svals**2)), 1e-18))
            self.visit_stats[vname] = {
                "n_samples": int(X.shape[0]),
                "rms": round(rms, 5),
                "effective_rank": round(_effective_rank_from_svals(svals), 4),
                "centered_kurtosis": round(_centered_kurtosis(X), 4),
                "k_pcs": int(k_eff),
                "pca_var_explained": round(var_exp, 5),
                "mean_rel_radius": round(float(radii.mean()), 5),
                "mean_residual_frac": round(float(resid.mean()), 5),
            }

        self.fitted = True
        scale_jump = self.visit_stats["p1_B22_norm"]["rms"] / max(self.visit_stats["p0_B22_norm"]["rms"], 1e-6)
        return {
            "schema": "nancloud.six_coda_visit_calibration.v1",
            "readout_blind_fit": True,
            "k_per_visit": self.k_per_visit,
            "feature_dim_total": int(sum(u.shape[1] + 2 for u in self._basis)),
            "cross_loop_exit_rms_ratio_p1_over_p0": round(scale_jump, 4),
            "per_visit_stats": self.visit_stats,
        }

    def transform(
        self, H: np.ndarray, *, visit_indices: tuple[int, ...] = (0, 1, 2, 3, 4, 5)
    ) -> np.ndarray:
        assert self.fitted, "Call fit_blind on cal_blind first!"
        X_all = np.asarray(H, dtype=np.float64)
        feats: list[np.ndarray] = []
        for vi in visit_indices:
            Xc = X_all[:, vi, :] - self._mu[vi][None, :]
            U = self._basis[vi]
            Z = (Xc @ U) / self._pc_std[vi][None, :]
            rad = ((np.linalg.norm(Xc, axis=1) / self._rms[vi]) - self._rad_mu[vi]) / self._rad_std[vi]
            recon = (Xc @ U) @ U.T
            res = (
                (np.linalg.norm(Xc - recon, axis=1) / np.linalg.norm(Xc, axis=1).clip(1e-6)) - self._res_mu[vi]
            ) / self._res_std[vi]
            block = np.concatenate([Z, rad[:, None], res[:, None]], axis=1)
            feats.append(np.clip(block, -5.0, 5.0))
        return np.concatenate(feats, axis=1)


def test_cross_pass_transport_nb43(H_p0: np.ndarray, H_p1: np.ndarray, rank: int = 8) -> dict[str, Any]:
    """Empirical cross-pass transport test (`p0_B22_norm -> p1_B22_norm`) without assuming 4.2 invariance."""
    X0 = np.asarray(H_p0, dtype=np.float64)
    X1 = np.asarray(H_p1, dtype=np.float64)
    n = X0.shape[0]
    rms0 = float(np.sqrt(np.mean(X0**2)))
    rms1 = float(np.sqrt(np.mean(X1**2)))

    X0c = X0 - X0.mean(axis=0, keepdims=True)
    X1c = X1 - X1.mean(axis=0, keepdims=True)
    cos_raw = float(
        np.mean(np.sum(X0 * X1, axis=1) / (np.linalg.norm(X0, axis=1) * np.linalg.norm(X1, axis=1)).clip(1e-12))
    )
    cos_ctr = float(
        np.mean(np.sum(X0c * X1c, axis=1) / (np.linalg.norm(X0c, axis=1) * np.linalg.norm(X1c, axis=1)).clip(1e-12))
    )

    pooled = np.vstack([X0c / max(rms0, 1e-6), X1c / max(rms1, 1e-6)])
    _, _, Vt = np.linalg.svd(pooled, full_matrices=False)
    r = min(rank, Vt.shape[0], max(n - 2, 2))
    B = Vt[:r, :].T
    A0 = X0c @ B
    A1 = X1c @ B
    reg = 1e-3 * float(np.trace(A0.T @ A0) / max(r, 1))
    W = np.linalg.solve(A0.T @ A0 + reg * np.eye(r), A0.T @ A1)
    J = W.T
    pred = A0 @ W
    r2_lin = float(1.0 - np.sum((A1 - pred) ** 2) / max(float(np.sum(A1**2)), 1e-12))

    U, s, Vt_j = np.linalg.svd(J, full_matrices=False)
    Q = U @ Vt_j
    eigs = np.linalg.eigvals(Q)
    angles_deg = np.degrees(np.abs(np.angle(eigs)))
    s_pos = np.maximum(s, 1e-12)
    log_s = np.log(s_pos)
    c_ag = float(np.mean(s_pos)) / max(float(np.exp(np.mean(log_s))), 1e-12)
    log_std = float(np.std(log_s))

    return {
        "p0_rms": round(rms0, 5),
        "p1_rms": round(rms1, 5),
        "scale_ratio_p1_over_p0": round(rms1 / max(rms0, 1e-6), 4),
        "ambient_cosine_raw": round(cos_raw, 5),
        "ambient_cosine_ctr": round(cos_ctr, 5),
        "subspace_rank": int(r),
        "linear_transport_r2": round(r2_lin, 5),
        "polar_rot_mean_angle_deg": round(float(np.mean(angles_deg)), 3),
        "polar_conformal_log_std": round(log_std, 5),
        "polar_conformal_ag_ratio": round(c_ag, 5),
        "transport_invariant_hypothesis_supported": bool(
            abs(rms1 / max(rms0, 1e-6) - 1.0) < 0.25 and float(np.mean(angles_deg)) < 25.0 and log_std < 0.35
        ),
    }


def _softmax_rows(logits: np.ndarray, temp: float = 0.35) -> np.ndarray:
    z = logits / max(temp, 1e-4)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True).clip(1e-12)


class NanCloudVisitRouter:
    """Visit-aware bounded router over `ALL_ROUTER_ARMS` supporting discrete & top-2 cross-pass routing.

    Trained strictly on independent native-verifier outcomes on `dev_routing`:
      - `route_discrete(X_all)`: argmax single arm `(a*, a*)` across both passes.
      - `route_top2_cross_pass(X_p0, X_all)`: selects Pass-0 specialist `a_p0` from calibrated Pass-0
        visits `(p0_B07, p0_B14, p0_B22_norm)` and Pass-1 specialist `a_p1` from full 6-coda visits
        `(p0 + p1)`, composing top-2 specialists across Nanbeige4.3's two recurrent passes!
      - `route_top2_blend(X_all)`: sparse top-2 convex blend control (`<= 2` active adapters).
    """

    def __init__(
        self,
        name: str,
        arm_names: tuple[str, ...] = ALL_ROUTER_ARMS,
        *,
        l2_reg: float = 4.0,
        max_weight_norm: float = 4.0,
        temperature: float = 0.35,
    ) -> None:
        self.name = name
        self.arm_names = tuple(arm_names)
        self.n_arms = len(self.arm_names)
        self.l2_reg = float(l2_reg)
        self.max_weight_norm = float(max_weight_norm)
        self.temperature = float(temperature)
        self._p0_model: dict[str, np.ndarray] | None = None
        self._full_model: dict[str, np.ndarray] | None = None

    def _fit_ridge_clamped(self, X: np.ndarray, U: np.ndarray) -> tuple[dict[str, np.ndarray], float]:
        Xf = np.asarray(X, dtype=np.float64)
        Uf = np.asarray(U, dtype=np.float64)
        mu = Xf.mean(axis=0)
        sd = Xf.std(axis=0) + 1e-6
        Xs = np.clip((Xf - mu[None, :]) / sd[None, :], -4.0, 4.0)
        n, d = Xs.shape
        X_aug = np.concatenate([Xs, np.ones((n, 1), dtype=np.float64)], axis=1)
        reg = self.l2_reg * np.eye(d + 1, dtype=np.float64)
        reg[-1, -1] = 1e-4
        theta = np.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ Uf)
        W = theta[:d, :]
        b = theta[d, :]
        frob = float(np.linalg.norm(W, ord="fro"))
        if frob > self.max_weight_norm:
            W = W * (self.max_weight_norm / frob)
            frob = self.max_weight_norm
        return {"mu": mu, "sd": sd, "W": W, "b": b}, frob

    def _predict(self, model_d: dict[str, np.ndarray], X: np.ndarray) -> np.ndarray:
        Xf = np.asarray(X, dtype=np.float64)
        Xs = np.clip((Xf - model_d["mu"][None, :]) / model_d["sd"][None, :], -4.0, 4.0)
        return Xs @ model_d["W"] + model_d["b"][None, :]

    def fit(self, X_p0: np.ndarray, X_full: np.ndarray, U_verified: np.ndarray) -> dict[str, Any]:
        assert X_p0.shape[0] == X_full.shape[0] == U_verified.shape[0]
        assert U_verified.shape[1] == self.n_arms
        self._p0_model, frob_p0 = self._fit_ridge_clamped(X_p0, U_verified)
        self._full_model, frob_full = self._fit_ridge_clamped(X_full, U_verified)
        return {
            "router_name": self.name,
            "n_train": int(X_full.shape[0]),
            "n_arms": self.n_arms,
            "p0_feature_dim": int(X_p0.shape[1]),
            "full_feature_dim": int(X_full.shape[1]),
            "l2_reg": self.l2_reg,
            "max_weight_norm": self.max_weight_norm,
            "frob_norm_p0": round(frob_p0, 5),
            "frob_norm_full": round(frob_full, 5),
            "supervised_strictly_on_native_verifiers": True,
        }

    def predict_scores_full(self, X_full: np.ndarray) -> np.ndarray:
        assert self._full_model is not None
        return self._predict(self._full_model, X_full)

    def predict_scores_p0(self, X_p0: np.ndarray) -> np.ndarray:
        assert self._p0_model is not None
        return self._predict(self._p0_model, X_p0)

    def route_discrete(self, X_full: np.ndarray) -> list[tuple[dict[str, float], dict[str, float]]]:
        """Select discrete top-1 specialist `(w, w)` across both passes."""
        idx = np.argmax(self.predict_scores_full(X_full), axis=1)
        out: list[tuple[dict[str, float], dict[str, float]]] = []
        for j in idx:
            arm = self.arm_names[int(j)]
            w = {} if arm == "base" else {arm: 1.0}
            out.append((w, dict(w)))
        return out

    def route_discrete_indices(self, X_full: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_scores_full(X_full), axis=1).astype(np.int64)

    def route_top2_cross_pass(
        self,
        X_p0: np.ndarray,
        X_full: np.ndarray,
        *,
        always_pair_distinct: bool = False,
        close_margin_threshold: float = 0.25,
    ) -> tuple[list[tuple[dict[str, float], dict[str, float]]], list[tuple[str, str]]]:
        """Visit-aware Top-2 cross-pass routing: assigns `a_p0` to Pass 0 and `a_p1` to Pass 1.

        Uses Pass-0 calibrated geometry to pick the Pass-0 specialist and full 6-coda geometry
        to pick the Pass-1 specialist. When `always_pair_distinct=True` (or when top-2 scores
        are within `close_margin_threshold`), pairs the distinct secondary specialist on Pass 0
        with the primary specialist on Pass 1 so both recurrent loops contribute complementary skills.
        """
        s_p0 = self.predict_scores_p0(X_p0)
        s_full = self.predict_scores_full(X_full)
        weights_out: list[tuple[dict[str, float], dict[str, float]]] = []
        pairs_out: list[tuple[str, str]] = []

        for i in range(len(s_full)):
            order_full = np.argsort(-s_full[i])
            order_p0 = np.argsort(-s_p0[i])
            a1 = self.arm_names[int(order_full[0])]
            a2 = self.arm_names[int(order_full[1])]
            p0_top = self.arm_names[int(order_p0[0])]
            gap = float(s_full[i, order_full[0]] - s_full[i, order_full[1]])

            if always_pair_distinct:
                # Choose best non-base complementary specialist for Pass 0 if distinct from Pass 1
                cand_p0 = p0_top if p0_top != a1 else a2
                if cand_p0 == "base" and len(order_full) > 2:
                    cand_p0 = self.arm_names[int(order_full[2])]
                arm_p0, arm_p1 = cand_p0, a1
            elif p0_top != a1:
                # Natural cross-pass disagreement between Pass-0 and Pass-1 observers!
                arm_p0, arm_p1 = p0_top, a1
            elif gap <= close_margin_threshold and a2 != "base":
                arm_p0, arm_p1 = a2, a1
            else:
                arm_p0, arm_p1 = a1, a1

            w0 = {} if arm_p0 == "base" else {arm_p0: 1.0}
            w1 = {} if arm_p1 == "base" else {arm_p1: 1.0}
            weights_out.append((w0, w1))
            pairs_out.append((arm_p0, arm_p1))
        return weights_out, pairs_out

    def route_top2_blend(self, X_full: np.ndarray) -> list[tuple[dict[str, float], dict[str, float]]]:
        """Sparse Top-2 convex blend control (`<= 2` active adapters per pass)."""
        scores = self.predict_scores_full(X_full)
        out: list[tuple[dict[str, float], dict[str, float]]] = []
        for i in range(len(scores)):
            top2 = np.argsort(-scores[i])[:2]
            probs = _softmax_rows(scores[i : i + 1, top2], temp=self.temperature)[0]
            w: dict[str, float] = {}
            for pos, arm_idx in enumerate(top2):
                arm = self.arm_names[int(arm_idx)]
                if arm != "base" and float(probs[pos]) > 1e-4:
                    w[arm] = float(probs[pos])
            out.append((w, dict(w)))
        return out


def compute_expert_marginal_value(
    X_p0_dev: np.ndarray,
    X_full_dev: np.ndarray,
    U_dev: np.ndarray,
    X_full_eval: np.ndarray,
    U_eval: np.ndarray,
    arm_names: tuple[str, ...] = ALL_ROUTER_ARMS,
    *,
    l2_reg: float = 4.0,
) -> dict[str, Any]:
    """Leave-One-Expert-Out (LOEO) exact marginal value of each specialist adapter on held-out eval."""
    full_r = NanCloudVisitRouter("full_bank", arm_names=arm_names, l2_reg=l2_reg)
    full_r.fit(X_p0_dev, X_full_dev, U_dev)
    full_idx = full_r.route_discrete_indices(X_full_eval)
    full_scores = np.array([U_eval[i, int(full_idx[i])] for i in range(len(U_eval))], dtype=np.float64)
    full_mean = float(full_scores.mean())

    per_expert: dict[str, Any] = {}
    for arm in SPECIALIST_ADAPTER_NAMES:
        keep_cols = [j for j, a in enumerate(arm_names) if a != arm]
        sub_names = tuple(arm_names[j] for j in keep_cols)
        sub_r = NanCloudVisitRouter(f"without_{arm}", arm_names=sub_names, l2_reg=l2_reg)
        sub_r.fit(X_p0_dev, X_full_dev, U_dev[:, keep_cols])
        sub_idx = sub_r.route_discrete_indices(X_full_eval)
        sub_scores = np.array(
            [U_eval[i, keep_cols[int(sub_idx[i])]] for i in range(len(U_eval))], dtype=np.float64
        )
        sub_mean = float(sub_scores.mean())
        comp = paired_root_comparison(full_scores, sub_scores, n_boot=3000, seed=42)
        per_expert[arm] = {
            "full_bank_pass_rate": round(full_mean, 5),
            "without_expert_pass_rate": round(sub_mean, 5),
            "marginal_value_delta": round(full_mean - sub_mean, 5),
            "ci95_lo": comp["ci95_lo"],
            "ci95_hi": comp["ci95_hi"],
            "wilcoxon_p": comp["wilcoxon_p"],
            "times_selected_by_full_router": int(np.sum(full_idx == arm_names.index(arm))),
        }
    return {
        "schema": "nancloud.expert_marginal_value.v1",
        "full_bank_discrete_pass_rate": round(full_mean, 5),
        "per_expert": per_expert,
    }


def paired_root_comparison(
    a_scores: list[float] | np.ndarray,
    b_scores: list[float] | np.ndarray,
    *,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        wilcoxon = None

    a = np.asarray(a_scores, dtype=np.float64)
    b = np.asarray(b_scores, dtype=np.float64)
    assert a.shape == b.shape and a.ndim == 1
    d = a - b
    n = len(d)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bmeans = d[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(bmeans, [2.5, 97.5])
    if np.allclose(d, 0.0):
        w_p = 1.0
    elif wilcoxon is not None:
        try:
            w_p = float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)
        except Exception:
            w_p = 1.0
    else:
        obs = abs(float(d.mean()))
        signs = rng.choice([-1.0, 1.0], size=(n_boot, n))
        perm_means = np.abs((signs * d[None, :]).mean(axis=1))
        w_p = float((np.sum(perm_means >= obs - 1e-12) + 1) / (n_boot + 1))
    return {
        "n_roots": int(n),
        "mean_a": round(float(a.mean()), 5),
        "mean_b": round(float(b.mean()), 5),
        "mean_diff_a_minus_b": round(float(d.mean()), 5),
        "ci95_lo": round(float(ci_lo), 5),
        "ci95_hi": round(float(ci_hi), 5),
        "wilcoxon_p": round(w_p, 6),
        "wins_a": int(np.sum(d > 0)),
        "wins_b": int(np.sum(d < 0)),
        "ties": int(np.sum(d == 0)),
    }


def holm_bonferroni(p_map: dict[str, float]) -> dict[str, float]:
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    rmax = 0.0
    for rank, (k, p) in enumerate(items):
        rmax = max(rmax, min(1.0, (m - rank) * float(p)))
        adj[k] = round(rmax, 6)
    return adj
