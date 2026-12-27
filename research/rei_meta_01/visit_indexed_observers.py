#!/usr/bin/env python3
"""REI-META-01 Visit-Indexed Calibration-Only Behavioral Metrics, Cross-Pass Transport & Routing Policies.

Directly honors BAE-05-NANBEIGE (`28701db7`):
  - Never ties linear observer coordinates across Nanbeige's 9.0x scale jump & 83.8 deg rotation!
  - Fits cheap per-visit calibrated PCA + radial/kurtosis metrics strictly on readout-blind `cal_blind`.
  - Tests cross-pass transport (p0_L21_norm -> p1_L21_norm) explicitly as an empirical hypothesis per
    adapter rather than assuming it is invariant.
  - Compares THREE bounded routing policies over candidate adapters `{base, A_annot, B_crit, C_ret}`:
      1. Fixed Routing (`base`, individual adapters, uniform mix, best-single-dev)
      2. Output-Only Routing (uses ONLY output confidence controls — `conf_margin_top12`, `conf_p_top1`,
         `conf_neg_entropy`, `margin` — zero hidden states!)
      3. Bounded Learned Meta-Guide (uses visit-indexed calibrated representations, L2-bounded + simplex-
         clamped, trained strictly on verified West+South semantic outcomes on `dev_routing` — NEVER on
         readout recovery!), plus a shuffled-visit null control!
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

VISIT_NAMES = ("p0_L10", "p0_L21_norm", "p1_L10", "p1_L21_norm")
ADAPTER_ARMS = ("base", "adapter_annotation", "adapter_critique", "adapter_retention")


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


class VisitIndexedCalibrator:
    """Cheap per-visit linear/calibrated behavioral metric extractor (fitted ONLY on `cal_blind`!)."""

    def __init__(self, k_per_visit: int = 8) -> None:
        self.k_per_visit = int(k_per_visit)
        self.fitted = False
        self.visit_stats: dict[str, dict[str, Any]] = {}
        self._mu: list[np.ndarray] = []
        self._rms: list[float] = []
        self._basis: list[np.ndarray] = []  # each [D, k_eff]
        self._pc_std: list[np.ndarray] = []  # each [k_eff]
        self._rad_mu: list[float] = []
        self._rad_std: list[float] = []
        self._res_mu: list[float] = []
        self._res_std: list[float] = []

    def fit_blind(self, H_cal: np.ndarray) -> dict[str, Any]:
        """Fit strictly on readout-blind calibration activations `H_cal` of shape `[N, 4, D]`."""
        H = np.asarray(H_cal, dtype=np.float64)
        assert H.ndim == 3 and H.shape[1] == len(VISIT_NAMES), f"Expected [N, 4, D], got {H.shape}"
        self._mu.clear()
        self._rms.clear()
        self._basis.clear()
        self._pc_std.clear()
        self._rad_mu.clear()
        self._rad_std.clear()
        self._res_mu.clear()
        self._res_std.clear()
        self.visit_stats = {}

        for vi, vname in enumerate(VISIT_NAMES):
            X = H[:, vi, :]  # [N, D]
            mu = X.mean(axis=0)
            Xc = X - mu[None, :]
            rms = float(np.sqrt(np.mean(X**2)))
            _, svals, Vt = np.linalg.svd(Xc, full_matrices=False)
            k_eff = min(self.k_per_visit, Vt.shape[0])
            U = Vt[:k_eff, :].T  # [D, k_eff]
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
        scale_jump = self.visit_stats["p1_L21_norm"]["rms"] / max(self.visit_stats["p0_L21_norm"]["rms"], 1e-6)
        return {
            "schema": "rei-meta-01-visit-indexed-calibration-v1",
            "readout_blind_fit": True,
            "k_per_visit": self.k_per_visit,
            "feature_dim_total": int(sum(u.shape[1] + 2 for u in self._basis)),
            "cross_loop_exit_rms_ratio_p1_over_p0": round(scale_jump, 4),
            "per_visit_stats": self.visit_stats,
        }

    def transform(self, H: np.ndarray, *, visit_indices: tuple[int, ...] = (0, 1, 2, 3)) -> np.ndarray:
        """Extract standardized, clipped visit-indexed features `[N, F]` (no label leakage!)."""
        assert self.fitted, "Calibrator must be fitted on cal_blind first!"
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


def test_cross_pass_transport_hypothesis(H_p0: np.ndarray, H_p1: np.ndarray, rank: int = 8) -> dict[str, Any]:
    """Explicitly test cross-pass transport (p0_L21_norm -> p1_L21_norm) as an empirical hypothesis.

    Keeps orthogonal rotation `Q` strictly distinct from anisotropic stretch `S` (`C_AG`, `log_std`),
    and reports scale ratio, centered ambient cosine, and ridge linear transport R^2.
    """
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

    # Shared pooled centered basis for clean square polar decomposition J = Q S
    pooled = np.vstack([X0c / max(rms0, 1e-6), X1c / max(rms1, 1e-6)])
    _, _, Vt = np.linalg.svd(pooled, full_matrices=False)
    r = min(rank, Vt.shape[0], max(n - 2, 2))
    B = Vt[:r, :].T  # [D, r]
    A0 = X0c @ B
    A1 = X1c @ B
    reg = 1e-3 * float(np.trace(A0.T @ A0) / max(r, 1))
    W = np.linalg.solve(A0.T @ A0 + reg * np.eye(r), A0.T @ A1)  # A0 @ W ~= A1 -> J = W.T
    J = W.T
    pred = A0 @ W
    r2_lin = float(1.0 - np.sum((A1 - pred) ** 2) / max(float(np.sum(A1**2)), 1e-12))

    U, s, Vt_j = np.linalg.svd(J, full_matrices=False)
    Q = U @ Vt_j
    eigs = np.linalg.eigvals(Q)
    angles_deg = np.degrees(np.abs(np.angle(eigs)))
    s_pos = np.maximum(s, 1e-12)
    log_s = np.log(s_pos)
    am = float(np.mean(s_pos))
    gm = float(np.exp(np.mean(log_s)))
    c_ag = am / max(gm, 1e-12)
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


# =============================================================================
# Bounded Routing Policies (Fixed vs Output-Only vs Bounded Learned Meta-Guide)
# =============================================================================

def _softmax_rows(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = logits / max(temp, 1e-4)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True).clip(1e-12)


class BoundedLinearRouter:
    """L2-bounded, Frobenius-clamped simplex router trained strictly on verified West+South utilities.

    Used identically for:
      - `OutputOnlyRouter` (inputs = 4 output-confidence features ONLY)
      - `BoundedMetaGuideRouter` (inputs = visit-indexed calibrated features ONLY)
      - `ShuffledVisitControlRouter` (inputs = row-permuted visit features!)
    Zero readout-recovery supervision; utility = verified West∩South binary outcome per arm!
    """

    def __init__(
        self,
        name: str,
        n_arms: int = 4,
        l2_reg: float = 2.0,
        max_weight_norm: float = 4.0,
        temperature: float = 0.5,
    ) -> None:
        self.name = name
        self.n_arms = int(n_arms)
        self.l2_reg = float(l2_reg)
        self.max_weight_norm = float(max_weight_norm)
        self.temperature = float(temperature)
        self.mu_x: np.ndarray | None = None
        self.sd_x: np.ndarray | None = None
        self.W: np.ndarray | None = None  # [D_feat, n_arms]
        self.b: np.ndarray | None = None  # [n_arms]
        self.weight_frob_norm: float = 0.0

    def fit(self, X: np.ndarray, arm_verified_utilities: np.ndarray) -> dict[str, Any]:
        """Fit ridge utility predictor from features `X [N, F]` to verified outcomes `U [N, n_arms]`."""
        Xf = np.asarray(X, dtype=np.float64)
        U = np.asarray(arm_verified_utilities, dtype=np.float64)
        assert Xf.shape[0] == U.shape[0] and U.shape[1] == self.n_arms
        self.mu_x = Xf.mean(axis=0)
        self.sd_x = Xf.std(axis=0) + 1e-6
        Xs = np.clip((Xf - self.mu_x[None, :]) / self.sd_x[None, :], -4.0, 4.0)

        n, d = Xs.shape
        X_aug = np.concatenate([Xs, np.ones((n, 1), dtype=np.float64)], axis=1)
        reg_mat = self.l2_reg * np.eye(d + 1, dtype=np.float64)
        reg_mat[-1, -1] = 1e-4  # unpenalized intercept
        theta = np.linalg.solve(X_aug.T @ X_aug + reg_mat, X_aug.T @ U)
        W = theta[:d, :]
        b = theta[d, :]

        # Hard Frobenius trust-region clamp so router remains strictly bounded!
        frob = float(np.linalg.norm(W, ord="fro"))
        if frob > self.max_weight_norm:
            W = W * (self.max_weight_norm / frob)
            frob = self.max_weight_norm

        self.W = W
        self.b = b
        self.weight_frob_norm = frob
        return {
            "router_name": self.name,
            "n_train": int(n),
            "feature_dim": int(d),
            "l2_reg": self.l2_reg,
            "max_weight_norm": self.max_weight_norm,
            "actual_weight_frob_norm": round(frob, 5),
            "temperature": self.temperature,
            "supervised_strictly_on_verified_outcomes": True,
        }

    def predict_scores(self, X: np.ndarray) -> np.ndarray:
        assert self.W is not None and self.b is not None and self.mu_x is not None and self.sd_x is not None
        Xf = np.asarray(X, dtype=np.float64)
        Xs = np.clip((Xf - self.mu_x[None, :]) / self.sd_x[None, :], -4.0, 4.0)
        return Xs @ self.W + self.b[None, :]

    def route_discrete(self, X: np.ndarray) -> np.ndarray:
        """Select argmax arm index per root `[N]`."""
        return np.argmax(self.predict_scores(X), axis=1).astype(np.int64)

    def route_simplex(self, X: np.ndarray) -> np.ndarray:
        """Produce bounded convex simplex weights `[N, n_arms]`."""
        return _softmax_rows(self.predict_scores(X), temp=self.temperature)


def paired_root_comparison(
    a_scores: list[float] | np.ndarray,
    b_scores: list[float] | np.ndarray,
    *,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired root bootstrap 95% CI + exact two-sided Wilcoxon signed-rank p-value (`diff = A - B`)."""
    from scipy.stats import wilcoxon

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
    else:
        try:
            w_p = float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)
        except Exception:
            w_p = 1.0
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
