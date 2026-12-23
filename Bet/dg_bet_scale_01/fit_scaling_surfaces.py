#!/usr/bin/env python3
"""DG-BET-SCALE-01: Fit and cross-validate competing multidimensional scaling surfaces.

Evaluates out-of-sample predictive accuracy across three independent panels while
explicitly guarding against checkpoint autocorrelation and family pseudo-replication:
  - Panel A: Prime 28 open base models (18 independent families) via Leave-One-Family-Out
             CV (LOFO-CV) on UncheatableEval (all, code, papers) and Internal Code (16K),
             both full cohort (n=28) and strict published/approximate tokens only (n=16),
             plus held-out OOD test of Inkling 2 Mini (looped Transformer).
  - Panel B: INTELLECT-5-mini longitudinal trajectory (82 raw + 76 EMA checkpoints,
             0.07T -> 5.5T) with Bartlett/AR(1) effective sample size N_eff, Newey-West
             HAC uncertainty, forward-chaining holdout across the 4.4T LR-decay onset,
             and EMA-vs-raw gap analysis.
  - Panel C: Aleph-A-1B longitudinal trajectory (s18..s104, fixed N_phys=1B, L_exec=24)
             testing data-quality/mixture & LR/merge descriptors on (i) prospective A/B/A
             holdout (train <= s82 -> predict s83..s101), (ii) block-clustered LOBO-CV,
             and (iii) first-differenced unmerged single-shard innovations (killing level
             autocorrelation).

Outputs: Bet/dg_bet_scale_01/data/surface_fit_results.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import optimize, stats

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PRIME_PATH = DATA_DIR / "prime_intellect5_normalized.json"
DG_PATH = DATA_DIR / "datagoblin_receipts_index.json"
OUT_PATH = DATA_DIR / "surface_fit_results.json"


# ---------------------------------------------------------------------------
# Generic statistical utilities (OLS, Ridge, HAC, AR(1) N_eff, family bootstrap)
# ---------------------------------------------------------------------------

def fit_ols(X: np.ndarray, y: np.ndarray, ridge_alpha: float = 0.0) -> np.ndarray:
    """Closed-form OLS / Ridge (unpenalized intercept in column 0)."""
    p = X.shape[1]
    reg = np.eye(p) * ridge_alpha
    reg[0, 0] = 0.0
    return np.linalg.solve(X.T @ X + reg, X.T @ y)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def r2_oos(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def lag1_autocorr(residuals: np.ndarray) -> float:
    if len(residuals) < 3:
        return 0.0
    r = residuals - np.mean(residuals)
    denom = float(np.dot(r, r))
    if denom <= 1e-18:
        return 0.0
    return float(np.dot(r[:-1], r[1:]) / denom)


def effective_sample_size_ar1(n: int, rho1: float) -> float:
    """Bartlett effective sample size for AR(1) residuals, clipped to [1, n]."""
    rho_c = max(-0.95, min(0.99, rho1))
    if rho_c <= 0:
        return float(n)
    return max(1.0, min(float(n), n * (1.0 - rho_c) / (1.0 + rho_c)))


def cluster_paired_bootstrap_mse_diff(
    y_true: np.ndarray,
    pred_base: np.ndarray,
    pred_cand: np.ndarray,
    clusters: list[str],
    n_boot: int = 5000,
    seed: int = 20261223,
) -> dict[str, Any]:
    """Cluster-level paired bootstrap of ΔMSE = MSE(base) - MSE(cand).

    Positive ΔMSE means candidate model beats baseline out-of-sample.
    Resamples whole independent clusters (model families or DiLoCo blocks) with replacement.
    """
    uniq_clusters = sorted(set(clusters))
    k = len(uniq_clusters)
    se_base = (y_true - pred_base) ** 2
    se_cand = (y_true - pred_cand) ** 2
    diff = se_base - se_cand  # > 0 => candidate better

    # Cluster-level means (each cluster = 1 independent unit)
    c_diffs = np.array(
        [float(np.mean(diff[[i for i, c in enumerate(clusters) if c == uc]])) for uc in uniq_clusters]
    )
    c_se_base = np.array(
        [float(np.mean(se_base[[i for i, c in enumerate(clusters) if c == uc]])) for uc in uniq_clusters]
    )
    c_se_cand = np.array(
        [float(np.mean(se_cand[[i for i, c in enumerate(clusters) if c == uc]])) for uc in uniq_clusters]
    )

    obs_dmse_obs_weighted = float(np.mean(diff))
    obs_dmse_cluster_equal = float(np.mean(c_diffs))
    obs_drmse_obs = rmse(y_true, pred_base) - rmse(y_true, pred_cand)
    obs_rel_mse_reduction_pct = (
        100.0 * obs_dmse_obs_weighted / float(np.mean(se_base)) if float(np.mean(se_base)) > 0 else 0.0
    )

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(n_boot, k))
    boot_dmse = np.mean(c_diffs[idx], axis=1)
    boot_drmse = np.sqrt(np.mean(c_se_base[idx], axis=1)) - np.sqrt(np.mean(c_se_cand[idx], axis=1))

    ci95_dmse = [float(np.percentile(boot_dmse, 2.5)), float(np.percentile(boot_dmse, 97.5))]
    ci95_drmse = [float(np.percentile(boot_drmse, 2.5)), float(np.percentile(boot_drmse, 97.5))]
    # One-sided bootstrap p-value: P(boot_dmse <= 0)
    p_boot_one_sided = float(np.mean(boot_dmse <= 0.0))
    # Two-sided exact Wilcoxon across independent clusters (if non-zero diffs exist)
    nz = c_diffs[np.abs(c_diffs) > 1e-15]
    if len(nz) >= 5:
        _, p_wilcox_two = stats.wilcoxon(nz)
        p_wilcox_two = float(p_wilcox_two)
    else:
        p_wilcox_two = float("nan")
    wins = int(np.sum(c_diffs > 0))
    return {
        "n_obs": int(len(y_true)),
        "n_clusters": k,
        "obs_drmse_base_minus_cand": round(obs_drmse_obs, 6),
        "obs_rel_mse_reduction_pct": round(obs_rel_mse_reduction_pct, 2),
        "cluster_mean_dmse": round(obs_dmse_cluster_equal, 8),
        "boot_ci95_cluster_drmse": [round(ci95_drmse[0], 6), round(ci95_drmse[1], 6)],
        "boot_ci95_cluster_dmse": [round(ci95_dmse[0], 8), round(ci95_dmse[1], 8)],
        "p_boot_one_sided_cand_better": round(p_boot_one_sided, 4),
        "p_wilcoxon_cluster_two_sided": round(p_wilcox_two, 4) if not math.isnan(p_wilcox_two) else None,
        "cluster_wins_of_total": f"{wins}/{k}",
    }


# ---------------------------------------------------------------------------
# Panel A: Cross-Model UncheatableEval & Internal Code (28 models, 18 families)
# ---------------------------------------------------------------------------

def build_panel_a_design(models: list[dict[str, Any]], spec: str) -> np.ndarray:
    """Design matrices in log-parameter / log-token space."""
    log_nact = np.array([math.log(m["N_act_B"]) for m in models])
    log_nphys = np.array([math.log(m["N_phys_B"]) for m in models])
    log_d = np.array([math.log(m["tokens_T"]) for m in models])
    log_c = np.array([math.log(m["projected_flops_6_Nact_D"]) for m in models])
    log_sparsity = log_nphys - log_nact  # log(N_phys / N_act)
    is_moe = np.array([1.0 if m["is_moe"] else 0.0 for m in models])
    is_looped = np.array([1.0 if m["is_looped"] else 0.0 for m in models])
    ones = np.ones(len(models))

    if spec == "M0_compute_1d":
        return np.column_stack([ones, log_c])
    if spec == "M1_Nact_D":
        return np.column_stack([ones, log_nact, log_d])
    if spec == "M1b_Nphys_D":
        return np.column_stack([ones, log_nphys, log_d])
    if spec == "M2_Nphys_Nact_D_sparsity":
        return np.column_stack([ones, log_nact, log_d, log_sparsity])
    if spec == "M3_Nact_D_isMoE":
        return np.column_stack([ones, log_nact, log_d, is_moe])
    if spec == "M4_full_with_looped":
        return np.column_stack([ones, log_nact, log_d, log_sparsity, is_looped])
    raise ValueError(f"Unknown Panel A spec: {spec}")


def fit_nonlinear_chinchilla(
    N_act: np.ndarray,
    N_phys: np.ndarray,
    D: np.ndarray,
    y: np.ndarray,
    mode: str,
) -> tuple[np.ndarray, Any]:
    """Bounded multi-start nonlinear Chinchilla-style scaling law fit in nats/byte.

    Modes:
      - NL0_compute: L = E + A * (6 * N_act * D)^(-alpha)
      - NL1_Nact_D:  L = E + A * N_act^(-alpha) + B * D^(-beta)
      - NL2_sparse:  L = E + A * N_act^(-alpha) * (N_phys/N_act)^(-gamma) + B * D^(-beta)
    """
    C = 6.0 * N_act * D  # in B*T units (exact up to scalar absorbed into A)
    S = N_phys / N_act

    def pred_fn(theta: np.ndarray, na: np.ndarray, np_: np.ndarray, d: np.ndarray) -> np.ndarray:
        c = 6.0 * na * d
        s = np_ / na
        if mode == "NL0_compute":
            E, logA, alpha = theta
            return E + np.exp(logA) * np.power(c, -alpha)
        if mode == "NL1_Nact_D":
            E, logA, alpha, logB, beta = theta
            return E + np.exp(logA) * np.power(na, -alpha) + np.exp(logB) * np.power(d, -beta)
        if mode == "NL2_sparse":
            E, logA, alpha, gamma, logB, beta = theta
            return (
                E
                + np.exp(logA) * np.power(na, -alpha) * np.power(s, -gamma)
                + np.exp(logB) * np.power(d, -beta)
            )
        raise ValueError(mode)

    y_min = float(np.min(y))
    if mode == "NL0_compute":
        bounds = [(0.0, y_min * 0.95), (-8.0, 5.0), (0.01, 1.5)]
        starts = [[y_min * 0.5, -1.0, 0.1], [0.1, -0.5, 0.08], [0.0, -0.5, 0.05]]
    elif mode == "NL1_Nact_D":
        bounds = [(0.0, y_min * 0.95), (-10.0, 4.0), (0.01, 1.5), (-10.0, 4.0), (0.01, 1.5)]
        starts = [
            [y_min * 0.5, -1.5, 0.2, -1.5, 0.2],
            [0.10, -1.0, 0.15, -2.0, 0.15],
            [0.05, -2.0, 0.3, -1.0, 0.1],
        ]
    else:
        bounds = [
            (0.0, y_min * 0.95),
            (-10.0, 4.0),
            (0.01, 1.5),
            (-0.8, 1.5),
            (-10.0, 4.0),
            (0.01, 1.5),
        ]
        starts = [
            [y_min * 0.5, -1.5, 0.2, 0.15, -1.5, 0.2],
            [0.10, -1.0, 0.15, 0.20, -2.0, 0.15],
            [0.05, -2.0, 0.25, 0.10, -1.0, 0.10],
        ]

    def loss_fn(theta: np.ndarray) -> float:
        p = pred_fn(theta, N_act, N_phys, D)
        return float(np.mean((y - p) ** 2))

    best_res = None
    for s0 in starts:
        res = optimize.minimize(loss_fn, s0, method="L-BFGS-B", bounds=bounds)
        if best_res is None or res.fun < best_res.fun:
            best_res = res
    assert best_res is not None
    return best_res.x, pred_fn


def run_panel_a(prime: dict[str, Any]) -> dict[str, Any]:
    all_models = prime["models_28"]
    cohorts = {
        "full_28_models": all_models,
        "strict_approx_tokens_16_models": [m for m in all_models if m["token_qualifier"] == "approximate"],
        "no_looped_27_models": [m for m in all_models if not m["is_looped"]],
    }
    benchmarks = {
        "uncheatable_all": lambda m: m["uncheatable_eval_nats_per_byte"]["all"],
        "uncheatable_code": lambda m: m["uncheatable_eval_nats_per_byte"]["code"],
        "uncheatable_papers": lambda m: m["uncheatable_eval_nats_per_byte"]["papers"],
        "internal_code_16k": lambda m: m["internal_code_nats_per_byte"],
    }
    lin_specs = [
        "M0_compute_1d",
        "M1_Nact_D",
        "M1b_Nphys_D",
        "M2_Nphys_Nact_D_sparsity",
        "M3_Nact_D_isMoE",
        "M4_full_with_looped",
    ]
    nl_specs = ["NL0_compute", "NL1_Nact_D", "NL2_sparse"]

    results: dict[str, Any] = {}
    for cohort_name, models in cohorts.items():
        families = [m["model_family"] for m in models]
        uniq_fams = sorted(set(families))
        cohort_res: dict[str, Any] = {
            "n_models": len(models),
            "n_families": len(uniq_fams),
            "benchmarks": {},
        }
        N_act = np.array([m["N_act_B"] for m in models])
        N_phys = np.array([m["N_phys_B"] for m in models])
        D = np.array([m["tokens_T"] for m in models])

        for bname, getter in benchmarks.items():
            y = np.array([getter(m) for m in models])
            log_y = np.log(y)

            spec_out: dict[str, Any] = {}
            oof_preds: dict[str, np.ndarray] = {}

            # Log-linear specs with LOFO-CV
            for spec in lin_specs:
                if cohort_name != "full_28_models" and spec == "M4_full_with_looped":
                    continue
                X = build_panel_a_design(models, spec)
                # Full-sample fit (for coefficient inspection)
                beta_full = fit_ols(X, log_y, ridge_alpha=1e-6)
                pred_in = np.exp(X @ beta_full)

                # Leave-One-Family-Out CV
                pred_oof = np.zeros_like(y)
                for fam in uniq_fams:
                    te = np.array([f == fam for f in families])
                    tr = ~te
                    # If a feature is constant in train (e.g., is_looped when Inkling is held out), ridge handles it cleanly
                    b_cv = fit_ols(X[tr], log_y[tr], ridge_alpha=1e-6)
                    pred_oof[te] = np.exp(X[te] @ b_cv)
                oof_preds[spec] = pred_oof
                spec_out[spec] = {
                    "n_params": int(X.shape[1]),
                    "in_sample_rmse_npb": round(rmse(y, pred_in), 6),
                    "in_sample_r2": round(r2_oos(y, pred_in), 4),
                    "lofo_cv_rmse_npb": round(rmse(y, pred_oof), 6),
                    "lofo_cv_mae_npb": round(mae(y, pred_oof), 6),
                    "lofo_cv_r2": round(r2_oos(y, pred_oof), 4),
                    "full_sample_coefs_log_space": [round(float(v), 5) for v in beta_full],
                }

            # Nonlinear Chinchilla specs with LOFO-CV
            for nls in nl_specs:
                th_full, pfn = fit_nonlinear_chinchilla(N_act, N_phys, D, y, nls)
                pred_in = pfn(th_full, N_act, N_phys, D)
                pred_oof = np.zeros_like(y)
                for fam in uniq_fams:
                    te = np.array([f == fam for f in families])
                    tr = ~te
                    th_cv, pfn_cv = fit_nonlinear_chinchilla(N_act[tr], N_phys[tr], D[tr], y[tr], nls)
                    pred_oof[te] = pfn_cv(th_cv, N_act[te], N_phys[te], D[te])
                oof_preds[nls] = pred_oof
                spec_out[nls] = {
                    "n_params": int(len(th_full)),
                    "in_sample_rmse_npb": round(rmse(y, pred_in), 6),
                    "in_sample_r2": round(r2_oos(y, pred_in), 4),
                    "lofo_cv_rmse_npb": round(rmse(y, pred_oof), 6),
                    "lofo_cv_mae_npb": round(mae(y, pred_oof), 6),
                    "lofo_cv_r2": round(r2_oos(y, pred_oof), 4),
                    "full_sample_theta": [round(float(v), 5) for v in th_full],
                }

            # Family-clustered paired bootstrap comparisons
            comparisons = {
                "M2_sparsity_vs_M0_compute_1d": cluster_paired_bootstrap_mse_diff(
                    y, oof_preds["M0_compute_1d"], oof_preds["M2_Nphys_Nact_D_sparsity"], families
                ),
                "M2_sparsity_vs_M1_Nact_D": cluster_paired_bootstrap_mse_diff(
                    y, oof_preds["M1_Nact_D"], oof_preds["M2_Nphys_Nact_D_sparsity"], families
                ),
                "M1b_Nphys_D_vs_M1_Nact_D": cluster_paired_bootstrap_mse_diff(
                    y, oof_preds["M1_Nact_D"], oof_preds["M1b_Nphys_D"], families
                ),
                "M2_sparsity_vs_M1b_Nphys_D": cluster_paired_bootstrap_mse_diff(
                    y, oof_preds["M1b_Nphys_D"], oof_preds["M2_Nphys_Nact_D_sparsity"], families
                ),
                "NL2_sparse_vs_NL1_Nact_D": cluster_paired_bootstrap_mse_diff(
                    y, oof_preds["NL1_Nact_D"], oof_preds["NL2_sparse"], families
                ),
            }

            # Store per-model OOF residuals for M0, M1, M2 so plots can inspect exact outliers!
            per_model_oof = []
            for idx, m in enumerate(models):
                per_model_oof.append(
                    {
                        "model": m["model"],
                        "family": m["model_family"],
                        "arch": m["architecture_class"],
                        "actual_npb": round(float(y[idx]), 6),
                        "pred_M0": round(float(oof_preds["M0_compute_1d"][idx]), 6),
                        "pred_M1": round(float(oof_preds["M1_Nact_D"][idx]), 6),
                        "pred_M1b": round(float(oof_preds["M1b_Nphys_D"][idx]), 6),
                        "pred_M2": round(float(oof_preds["M2_Nphys_Nact_D_sparsity"][idx]), 6),
                        "resid_M2_actual_minus_pred": round(
                            float(y[idx] - oof_preds["M2_Nphys_Nact_D_sparsity"][idx]), 6
                        ),
                    }
                )

            cohort_res["benchmarks"][bname] = {
                "models": spec_out,
                "paired_family_comparisons": comparisons,
                "per_model_oof": per_model_oof,
            }
        results[cohort_name] = cohort_res

    # Special OOD test: train on 27 non-looped models, predict Inkling 2 Mini (looped Transformer!)
    non_looped = [m for m in all_models if not m["is_looped"]]
    inkling = [m for m in all_models if m["is_looped"]][0]
    inkling_ood: dict[str, Any] = {}
    for bname, getter in benchmarks.items():
        y_tr = np.array([getter(m) for m in non_looped])
        y_ink = float(getter(inkling))
        res_b: dict[str, Any] = {"actual_npb": round(y_ink, 6)}
        for spec in ["M0_compute_1d", "M1_Nact_D", "M1b_Nphys_D", "M2_Nphys_Nact_D_sparsity"]:
            X_tr = build_panel_a_design(non_looped, spec)
            X_te = build_panel_a_design([inkling], spec)
            beta = fit_ols(X_tr, np.log(y_tr), ridge_alpha=1e-6)
            pred_ink = float(np.exp((X_te @ beta)[0]))
            tr_resid = y_tr - np.exp(X_tr @ beta)
            sd_resid = float(np.std(tr_resid, ddof=X_tr.shape[1]))
            err = y_ink - pred_ink  # negative means Inkling beats (lower loss than) prediction!
            res_b[spec] = {
                "predicted_npb": round(pred_ink, 6),
                "residual_actual_minus_pred_npb": round(err, 6),
                "z_score_vs_nonlooped_resid_sd": round(err / sd_resid, 3) if sd_resid > 0 else None,
            }
        inkling_ood[bname] = res_b
    results["inkling_2_mini_looped_ood_test"] = inkling_ood
    return results


# ---------------------------------------------------------------------------
# Panel B: INTELLECT-5-mini Within-Trajectory (82 raw + 76 EMA checkpoints)
# ---------------------------------------------------------------------------

def fit_powerlaw_1d(D: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit L(D) = E + B * D^(-beta) with bounded E >= 0."""
    y_min = float(np.min(y))
    bounds = [(0.0, y_min * 0.98), (-8.0, 5.0), (0.01, 2.0)]

    def loss_fn(th: np.ndarray) -> float:
        E, logB, beta = th
        pred = E + np.exp(logB) * np.power(D, -beta)
        return float(np.mean((y - pred) ** 2))

    best = None
    for s0 in [[y_min * 0.7, -1.5, 0.25], [y_min * 0.5, -1.0, 0.15], [0.1, -1.0, 0.1]]:
        r = optimize.minimize(loss_fn, s0, method="L-BFGS-B", bounds=bounds)
        if best is None or r.fun < best.fun:
            best = r
    assert best is not None
    E, logB, beta = best.x
    return best.x, E + np.exp(logB) * np.power(D, -beta)


def run_panel_b(prime: dict[str, Any]) -> dict[str, Any]:
    raw_ckpts = prime["intellect5_mini_raw_checkpoints_82"]
    ema_ckpts = prime["intellect5_mini_ema_checkpoints_76"]
    ema_by_tok = {round(r["tokens_T"], 2): r for r in ema_ckpts}

    D_all = np.array([r["tokens_T"] for r in raw_ckpts])
    out: dict[str, Any] = {"n_raw_checkpoints": len(raw_ckpts), "n_ema_checkpoints": len(ema_ckpts), "domains": {}}

    for dom in ["all", "code", "papers"]:
        y_all = np.array([r["loss_nats_per_byte"][dom] for r in raw_ckpts])

        # 1. Full trajectory power law & AR(1) pseudo-replication diagnosis
        th_full, pred_full = fit_powerlaw_1d(D_all, y_all)
        resid_full = y_all - pred_full
        rho1_full = lag1_autocorr(resid_full)
        neff_full = effective_sample_size_ar1(len(y_all), rho1_full)

        # 2. Forward-chaining holdout: fit strictly on pre-decay stable phase (0.07T <= D <= 3.0T)
        #    Test separately on:
        #      (a) unseen stable continuation (3.0T < D < 4.4T)
        #      (b) unseen LR-decay phase (4.4T <= D <= 5.5T)
        mask_tr = D_all <= 3.0
        mask_stable_te = (D_all > 3.0) & (D_all < 4.4)
        mask_decay_te = D_all >= 4.4

        th_tr, _ = fit_powerlaw_1d(D_all[mask_tr], y_all[mask_tr])
        E, logB, beta = th_tr
        pred_from_tr = E + np.exp(logB) * np.power(D_all, -beta)

        resid_tr = y_all[mask_tr] - pred_from_tr[mask_tr]
        rho1_tr = lag1_autocorr(resid_tr)
        neff_tr = effective_sample_size_ar1(int(np.sum(mask_tr)), rho1_tr)

        err_stable = y_all[mask_stable_te] - pred_from_tr[mask_stable_te]
        err_decay = y_all[mask_decay_te] - pred_from_tr[mask_decay_te]

        # 3. Also test adding an explicit LR-decay hinge regressor max(0, D - 4.4)
        #    on full trajectory vs pure power law (BIC with N_eff, NOT naive n=82!)
        decay_ramp = np.maximum(0.0, D_all - 4.4) / 1.1  # 0 before 4.4T, rises to 1.0 at 5.5T
        def loss_hinge(th: np.ndarray) -> float:
            E_, logB_, beta_, c_dec = th
            p = E_ + np.exp(logB_) * np.power(D_all, -beta_) + c_dec * decay_ramp
            return float(np.mean((y_all - p) ** 2))
        y_min = float(np.min(y_all))
        res_h = optimize.minimize(
            loss_hinge,
            [th_full[0], th_full[1], th_full[2], -0.005],
            method="L-BFGS-B",
            bounds=[(0.0, y_min * 0.98), (-8.0, 5.0), (0.01, 2.0), (-0.1, 0.1)],
        )
        E_h, logB_h, beta_h, c_dec = res_h.x
        pred_hinge = E_h + np.exp(logB_h) * np.power(D_all, -beta_h) + c_dec * decay_ramp
        resid_hinge = y_all - pred_hinge

        # Effective-sample BIC (penalized by log(N_eff), NOT naive n=82!)
        rss0 = float(np.sum(resid_full ** 2))
        rss1 = float(np.sum(resid_hinge ** 2))
        bic_neff_0 = neff_full * math.log(rss0 / len(y_all)) + 3 * math.log(max(2.0, neff_full))
        bic_neff_1 = neff_full * math.log(rss1 / len(y_all)) + 4 * math.log(max(2.0, neff_full))

        # 4. EMA vs Raw weight-averaging gap (direct optimizer-variance observable!)
        paired_toks, gaps_npb, in_decay = [], [], []
        for r in raw_ckpts:
            tk = round(r["tokens_T"], 2)
            if tk in ema_by_tok:
                gap = r["loss_nats_per_byte"][dom] - ema_by_tok[tk]["loss_nats_per_byte"][dom]
                paired_toks.append(tk)
                gaps_npb.append(gap)
                in_decay.append(tk >= 4.4)
        gaps_arr = np.array(gaps_npb)
        dec_arr = np.array(in_decay)
        stable_gap_mean = float(np.mean(gaps_arr[~dec_arr]))
        decay_gap_mean = float(np.mean(gaps_arr[dec_arr]))
        final_gap = float(gaps_arr[-1])

        out["domains"][dom] = {
            "full_powerlaw_fit": {
                "E_npb": round(float(th_full[0]), 6),
                "B": round(float(math.exp(th_full[1])), 6),
                "beta": round(float(th_full[2]), 5),
                "rmse_npb": round(rmse(y_all, pred_full), 6),
                "lag1_autocorr_rho1": round(rho1_full, 4),
                "naive_n": int(len(y_all)),
                "bartlett_N_eff": round(neff_full, 2),
                "pseudo_replication_inflation_factor": round(len(y_all) / neff_full, 2),
            },
            "forward_chain_holdout_train_le_3T": {
                "n_train": int(np.sum(mask_tr)),
                "train_rho1": round(rho1_tr, 4),
                "train_N_eff": round(neff_tr, 2),
                "n_test_stable_3T_to_4p4T": int(np.sum(mask_stable_te)),
                "stable_holdout_rmse_npb": round(float(np.sqrt(np.mean(err_stable ** 2))), 6),
                "stable_holdout_mean_bias_actual_minus_pred": round(float(np.mean(err_stable)), 6),
                "n_test_lr_decay_4p4T_to_5p5T": int(np.sum(mask_decay_te)),
                "lr_decay_holdout_rmse_npb": round(float(np.sqrt(np.mean(err_decay ** 2))), 6),
                "lr_decay_holdout_mean_bias_actual_minus_pred": round(float(np.mean(err_decay)), 6),
                "final_5p5T_actual_npb": round(float(y_all[-1]), 6),
                "final_5p5T_powerlaw_pred_npb": round(float(pred_from_tr[-1]), 6),
                "final_5p5T_lr_decay_bonus_npb": round(float(y_all[-1] - pred_from_tr[-1]), 6),
            },
            "lr_decay_hinge_model": {
                "hinge_drop_at_5p5T_npb": round(float(c_dec), 6),
                "rmse_npb": round(rmse(y_all, pred_hinge), 6),
                "rmse_reduction_pct": round(100.0 * (1.0 - rmse(y_all, pred_hinge) / rmse(y_all, pred_full)), 2),
                "bic_neff_powerlaw": round(bic_neff_0, 3),
                "bic_neff_with_lr_hinge": round(bic_neff_1, 3),
                "delta_bic_neff": round(bic_neff_1 - bic_neff_0, 3),
            },
            "ema_minus_raw_stability_observable": {
                "n_paired_checkpoints": len(paired_toks),
                "mean_raw_minus_ema_stable_phase_npb": round(stable_gap_mean, 6),
                "mean_raw_minus_ema_lr_decay_phase_npb": round(decay_gap_mean, 6),
                "final_5p44T_raw_minus_ema_npb": round(final_gap, 6),
                "gap_collapse_ratio_decay_over_stable": round(decay_gap_mean / stable_gap_mean, 3)
                if abs(stable_gap_mean) > 1e-9
                else None,
            },
        }
    return out


# ---------------------------------------------------------------------------
# Panel C: Aleph-A-1B Longitudinal Trajectory & Prospective A/B/A Holdout
# ---------------------------------------------------------------------------

def run_panel_c(dg: dict[str, Any]) -> dict[str, Any]:
    traj = dg["aleph_1b_canonical_trajectory"]
    legs = dg["aleph_1b_prospective_legs_s83_s104"]

    # -----------------------------------------------------------------------
    # Part C1: Canonical milestones with exact shard compositions (s32..s101)
    # Fixed N_phys=1B, L_exec=24, Prime-RL v0.12 Muon throughout!
    # -----------------------------------------------------------------------
    comp_rows = [r for r in traj if r["composition_available"] and r["dev_panel_gold_lanes_nll_tok"] is not None]
    # Also include s32..s53 serial + s58..s82 Het DiLoCo + s85..s101 anneal canonical milestones
    sh_nums = np.array([r["shard_num"] for r in comp_rows])
    D_B = np.array([r["tokens_B"] for r in comp_rows])
    log_D = np.log(D_B)
    log_lr_ratio = np.array([math.log(r["lr"] / 2.5e-4) for r in comp_rows])
    is_merged = np.array([1.0 if r["is_merged"] else 0.0 for r in comp_rows])
    pers_frac = np.array([float(r["personal_sieve_frac"]) for r in comp_rows])
    sci_frac = np.array([float(r["science_pdf_frac"]) for r in comp_rows])
    # Cumulative personal-sieve exposure (in billions of tokens seen up to shard t)
    # Integrate over ALL shards 32..t from the full shard_gain_index compositions
    sgi = json.loads(
        (BASE_DIR.parents[1] / "papers" / "pretraining" / "data" / "shard_gain_index.json").read_text(encoding="utf-8")
    )
    comps_all = sgi["all_shard_compositions_s32_s101"]
    cum_pers_M: dict[int, float] = {}
    running_p = 0.0
    for s_idx in range(32, 102):
        c = comps_all.get(str(s_idx), {})
        lanes = c.get("lanes_M", {})
        sources = c.get("sources_M", {})
        p_m = float(lanes.get("dec2026_personal_bpd_codex_neon", 0.0))
        if p_m == 0.0:
            p_m = sum(float(v) for k, v in sources.items() if "personal" in k.lower())
        running_p += p_m
        cum_pers_M[s_idx] = running_p
    cum_pers = np.array([math.log1p(cum_pers_M[int(s)] / 100.0) for s in sh_nums])
    clusters = [r["cluster_id"] for r in comp_rows]
    uniq_clusters = sorted(set(clusters))

    def build_c1_X(spec: str) -> np.ndarray:
        ones = np.ones(len(comp_rows))
        if spec == "S0_token_only":
            return np.column_stack([ones, log_D])
        if spec == "S1_token_plus_lr_merge":
            return np.column_stack([ones, log_D, log_lr_ratio, is_merged])
        if spec == "S2_token_plus_data_quality":
            return np.column_stack([ones, log_D, pers_frac, cum_pers])
        if spec == "S3_full_surface":
            return np.column_stack([ones, log_D, log_lr_ratio, is_merged, pers_frac, cum_pers])
        raise ValueError(spec)

    c1_targets = {
        "overall_nll_tok": np.array([r["dev_panel_gold_overall_nll_tok"] for r in comp_rows]),
        "research_taste_gold_tok": np.array([r["dev_panel_gold_lanes_nll_tok"]["research_taste_gold"] for r in comp_rows]),
        "teichai_frontier_gold_tok": np.array([r["dev_panel_gold_lanes_nll_tok"]["teichai_frontier_gold"] for r in comp_rows]),
        "open_swe_resolved_tok": np.array([r["dev_panel_gold_lanes_nll_tok"]["open_swe_resolved"] for r in comp_rows]),
    }

    c1_results: dict[str, Any] = {
        "n_milestones": len(comp_rows),
        "n_independent_clusters": len(uniq_clusters),
        "shard_range": [int(sh_nums[0]), int(sh_nums[-1])],
        "targets": {},
    }
    specs_c1 = ["S0_token_only", "S1_token_plus_lr_merge", "S2_token_plus_data_quality", "S3_full_surface"]

    for tname, y in c1_targets.items():
        # Block-clustered Leave-One-Block-Out CV (LOBO-CV)
        spec_out = {}
        oof_preds = {}
        for spec in specs_c1:
            X = build_c1_X(spec)
            beta_full = fit_ols(X, y, ridge_alpha=1e-4)
            pred_in = X @ beta_full
            resid_in = y - pred_in
            rho1 = lag1_autocorr(resid_in)
            neff = effective_sample_size_ar1(len(y), rho1)

            pred_oof = np.zeros_like(y)
            for cl in uniq_clusters:
                te = np.array([c == cl for c in clusters])
                tr = ~te
                b_cv = fit_ols(X[tr], y[tr], ridge_alpha=1e-4)
                pred_oof[te] = X[te] @ b_cv
            oof_preds[spec] = pred_oof
            spec_out[spec] = {
                "n_params": int(X.shape[1]),
                "in_sample_rmse_tok": round(rmse(y, pred_in), 6),
                "in_sample_rho1": round(rho1, 4),
                "in_sample_bartlett_N_eff": round(neff, 2),
                "lobo_cv_rmse_tok": round(rmse(y, pred_oof), 6),
                "lobo_cv_r2": round(r2_oos(y, pred_oof), 4),
                "full_coefs": [round(float(v), 5) for v in beta_full],
            }

        # Prospective holdout: train strictly on s32..s82, predict prospective s85..s101!
        # Note: LR was constant 2.5e-4 during s32..s82, so LR coefficient CANNOT be learned from s32..s82!
        # Therefore prospectively we compare S0_token_only vs S2_token_plus_data_quality (+ merge)!
        tr_m = sh_nums <= 82
        te_m = sh_nums > 82
        prosp_out = {}
        for spec in ["S0_token_only", "S2_token_plus_data_quality"]:
            X = build_c1_X(spec)
            b_tr = fit_ols(X[tr_m], y[tr_m], ridge_alpha=1e-4)
            p_te = X[te_m] @ b_tr
            prosp_out[spec] = {
                "n_train_le_s82": int(np.sum(tr_m)),
                "n_test_prospective_gt_s82": int(np.sum(te_m)),
                "prospective_rmse_tok": round(rmse(y[te_m], p_te), 6),
                "prospective_mae_tok": round(mae(y[te_m], p_te), 6),
                "predictions_by_shard": {
                    int(sh_nums[te_m][i]): {
                        "actual": round(float(y[te_m][i]), 6),
                        "pred": round(float(p_te[i]), 6),
                    }
                    for i in range(int(np.sum(te_m)))
                },
            }

        c1_results["targets"][tname] = {
            "lobo_cv_models": spec_out,
            "lobo_cv_paired_cluster_tests": {
                "S1_lr_merge_vs_S0_token": cluster_paired_bootstrap_mse_diff(
                    y, oof_preds["S0_token_only"], oof_preds["S1_token_plus_lr_merge"], clusters
                ),
                "S2_data_quality_vs_S0_token": cluster_paired_bootstrap_mse_diff(
                    y, oof_preds["S0_token_only"], oof_preds["S2_token_plus_data_quality"], clusters
                ),
                "S3_full_vs_S0_token": cluster_paired_bootstrap_mse_diff(
                    y, oof_preds["S0_token_only"], oof_preds["S3_full_surface"], clusters
                ),
                "S3_full_vs_S1_lr_merge": cluster_paired_bootstrap_mse_diff(
                    y, oof_preds["S1_token_plus_lr_merge"], oof_preds["S3_full_surface"], clusters
                ),
            },
            "prospective_s85_s101_holdout": prosp_out,
        }

    # -----------------------------------------------------------------------
    # Part C2: First-Differenced Single-Shard Unmerged Innovations (ZERO level autocorrelation!)
    # Combines sgi["all_direct_single_shard"] (s32..s82, pure unmerged->unmerged transitions)
    # + prospective unmerged consecutive worker transitions in s83..s101!
    # -----------------------------------------------------------------------
    direct_rows = [r for r in sgi["all_direct_single_shard"] if int(r["shard"]) >= 32]
    # Add prospective unmerged consecutive A100->A100 transitions in s83..s101 (zero merge bounce!):
    leg_by_sh = {r["shard_num"]: r for r in legs}
    prosp_pairs = [
        (85, 86), (88, 89), (91, 92), (92, 93), (95, 96), (98, 99),
    ]

    innov_rows: list[dict[str, Any]] = []
    for r in direct_rows:
        sh = int(r["shard"])
        if sh == 32:
            # s31->s32 is the massive corpus-regime jump from neon3110m into next6b; record separately too
            is_stage_jump = 1.0
        else:
            is_stage_jump = 0.0
        c = comps_all.get(str(sh), {})
        tot_M = float(c["total_positions"]) / 1e6
        lanes = c.get("lanes_M", {})
        sources = c.get("sources_M", {})
        p_m = float(lanes.get("dec2026_personal_bpd_codex_neon", 0.0))
        if p_m == 0.0:
            p_m = sum(float(v) for k, v in sources.items() if "personal" in k.lower())
        sci_m = (
            float(sources.get("finepdfs_edu", 0.0))
            + float(sources.get("common_pile_pes2o", 0.0))
            + float(sources.get("intellect3_science", 0.0))
        )
        innov_rows.append(
            {
                "shard": sh,
                "split": "train_s32_s82",
                "cluster": f"block_{sh // 4}",
                "inv_D": 1.0 / (sh * 0.1 + 0.8),  # 1/D_t proportional to d(log D)/dt
                "is_stage_jump": is_stage_jump,
                "personal_frac": p_m / tot_M,
                "science_frac": sci_m / tot_M,
                "delta_lr_frac": 0.0,
                "delta_rt": float(r["delta_rt"]),
                "delta_tc": float(r["delta_tc"]),
                "delta_overall": float(r["delta_overall"]),
            }
        )

    for prev_s, cur_s in prosp_pairs:
        if prev_s in leg_by_sh and cur_s in leg_by_sh and str(cur_s) in comps_all:
            r0, r1 = leg_by_sh[prev_s], leg_by_sh[cur_s]
            c = comps_all[str(cur_s)]
            tot_M = float(c["total_positions"]) / 1e6
            lanes = c.get("lanes_M", {})
            sources = c.get("sources_M", {})
            p_m = float(lanes.get("dec2026_personal_bpd_codex_neon", 0.0))
            if p_m == 0.0:
                p_m = sum(float(v) for k, v in sources.items() if "personal" in k.lower())
            sci_m = (
                float(sources.get("finepdfs_edu", 0.0))
                + float(sources.get("common_pile_pes2o", 0.0))
                + float(sources.get("intellect3_science", 0.0))
            )
            innov_rows.append(
                {
                    "shard": cur_s,
                    "split": "prospective_s83_s101",
                    "cluster": r1["cluster_id"],
                    "inv_D": 1.0 / r1["tokens_B_approx"],
                    "is_stage_jump": 0.0,
                    "personal_frac": p_m / tot_M,
                    "science_frac": sci_m / tot_M,
                    "delta_lr_frac": (r1["lr"] - r0["lr"]) / 2.5e-4,
                    "delta_rt": r1["dev_panel_gold_lanes_nll_tok"]["research_taste_gold"]
                    - r0["dev_panel_gold_lanes_nll_tok"]["research_taste_gold"],
                    "delta_tc": r1["dev_panel_gold_lanes_nll_tok"]["teichai_frontier_gold"]
                    - r0["dev_panel_gold_lanes_nll_tok"]["teichai_frontier_gold"],
                    "delta_overall": r1["dev_panel_gold_overall_nll_tok"] - r0["dev_panel_gold_overall_nll_tok"],
                }
            )

    # Evaluate excluding the one-time corpus entry shock s32 so results aren't driven by a single outlier!
    innov_clean = [r for r in innov_rows if r["shard"] != 32]
    cl_innov = [r["cluster"] for r in innov_clean]
    uniq_cl_in = sorted(set(cl_innov))
    inv_d = np.array([r["inv_D"] for r in innov_clean])
    pf = np.array([r["personal_frac"] for r in innov_clean])
    sf = np.array([r["science_frac"] for r in innov_clean])
    dlr = np.array([r["delta_lr_frac"] for r in innov_clean])
    ones_in = np.ones(len(innov_clean))

    c2_results: dict[str, Any] = {
        "n_unmerged_single_shard_transitions_excl_s32": len(innov_clean),
        "n_clusters": len(uniq_cl_in),
        "s32_corpus_entry_shock_excluded_from_fit": {
            "delta_overall_mnats": round(1000.0 * [r for r in innov_rows if r["shard"] == 32][0]["delta_overall"], 2),
            "delta_rt_mnats": round(1000.0 * [r for r in innov_rows if r["shard"] == 32][0]["delta_rt"], 2),
        },
        "targets": {},
    }

    for tkey in ["delta_overall", "delta_rt", "delta_tc"]:
        y_in = np.array([r[tkey] for r in innov_clean])
        X_d0 = np.column_stack([ones_in, inv_d])
        X_d1 = np.column_stack([ones_in, inv_d, pf, sf])
        X_d2 = np.column_stack([ones_in, inv_d, pf, sf, dlr])

        rho1_y = lag1_autocorr(y_in)
        neff_y = effective_sample_size_ar1(len(y_in), rho1_y)

        preds_in = {}
        models_in = {}
        for name, Xm in [("D0_token_rate", X_d0), ("D1_plus_mixture", X_d1), ("D2_plus_mixture_and_dlr", X_d2)]:
            b_all = fit_ols(Xm, y_in, ridge_alpha=1e-4)
            p_oof = np.zeros_like(y_in)
            for cl in uniq_cl_in:
                te = np.array([c == cl for c in cl_innov])
                tr = ~te
                b_cv = fit_ols(Xm[tr], y_in[tr], ridge_alpha=1e-4)
                p_oof[te] = Xm[te] @ b_cv
            preds_in[name] = p_oof
            models_in[name] = {
                "lobo_cv_rmse_tok": round(rmse(y_in, p_oof), 6),
                "lobo_cv_r2": round(r2_oos(y_in, p_oof), 4),
                "full_coefs": [round(float(v), 5) for v in b_all],
            }

        # Direct correlation of personal_frac with delta_rt / delta_tc (negative = lower NLL = better!)
        r_pear, p_pear = stats.pearsonr(pf, y_in)
        r_spear, p_spear = stats.spearmanr(pf, y_in)

        c2_results["targets"][tkey] = {
            "raw_innovation_lag1_rho1": round(rho1_y, 4),
            "raw_innovation_N_eff": round(neff_y, 2),
            "personal_frac_pearson_r": round(float(r_pear), 4),
            "personal_frac_pearson_p": round(float(p_pear), 4),
            "personal_frac_spearman_rho": round(float(r_spear), 4),
            "personal_frac_spearman_p": round(float(p_spear), 4),
            "models": models_in,
            "D1_mixture_vs_D0_token": cluster_paired_bootstrap_mse_diff(
                y_in, preds_in["D0_token_rate"], preds_in["D1_plus_mixture"], cl_innov
            ),
            "D2_mixture_dlr_vs_D0_token": cluster_paired_bootstrap_mse_diff(
                y_in, preds_in["D0_token_rate"], preds_in["D2_plus_mixture_and_dlr"], cl_innov
            ),
        }

    # Explicit prospective A/B/A summary numbers (s82 -> s91 negative control -> s92..s104 re-entry)
    by_s = {r["shard_num"]: r for r in traj}
    aba_summary = {
        "s82_peak_overall": by_s[82]["dev_panel_gold_overall_nll_tok"],
        "s82_peak_rt": by_s[82]["dev_panel_gold_lanes_nll_tok"]["research_taste_gold"],
        "s91_neg_control_end_overall": by_s[91]["dev_panel_gold_overall_nll_tok"],
        "s91_neg_control_end_rt": by_s[91]["dev_panel_gold_lanes_nll_tok"]["research_taste_gold"],
        "s82_to_s91_delta_overall_mnats": round(
            1000.0 * (by_s[91]["dev_panel_gold_overall_nll_tok"] - by_s[82]["dev_panel_gold_overall_nll_tok"]), 2
        ),
        "s82_to_s91_delta_rt_mnats": round(
            1000.0
            * (
                by_s[91]["dev_panel_gold_lanes_nll_tok"]["research_taste_gold"]
                - by_s[82]["dev_panel_gold_lanes_nll_tok"]["research_taste_gold"]
            ),
            2,
        ),
        "s92_reentry_leg_rt": leg_by_sh[92]["dev_panel_gold_lanes_nll_tok"]["research_taste_gold"],
        "s91_to_s92_single_shard_rt_drop_mnats": round(
            1000.0
            * (
                leg_by_sh[92]["dev_panel_gold_lanes_nll_tok"]["research_taste_gold"]
                - leg_by_sh[91]["dev_panel_gold_lanes_nll_tok"]["research_taste_gold"]
            ),
            2,
        ),
        "s104_final_overall": by_s[104]["dev_panel_gold_overall_nll_tok"],
        "s104_final_rt": by_s[104]["dev_panel_gold_lanes_nll_tok"]["research_taste_gold"],
        "s91_to_s104_delta_overall_mnats": round(
            1000.0 * (by_s[104]["dev_panel_gold_overall_nll_tok"] - by_s[91]["dev_panel_gold_overall_nll_tok"]), 2
        ),
    }

    return {
        "canonical_level_surfaces_s32_s101": c1_results,
        "first_difference_innovations_s33_s101": c2_results,
        "prospective_aba_negative_control_summary": aba_summary,
    }


def main() -> None:
    prime = json.loads(PRIME_PATH.read_text(encoding="utf-8"))
    dg = json.loads(DG_PATH.read_text(encoding="utf-8"))

    res = {
        "schema": "dg.bet_scale_01.surface_fit_results.v1",
        "panel_a_cross_model_lofo_cv": run_panel_a(prime),
        "panel_b_intellect5_mini_trajectory": run_panel_b(prime),
        "panel_c_aleph_1b_longitudinal": run_panel_c(dg),
    }
    OUT_PATH.write_text(json.dumps(res, indent=2), encoding="utf-8")

    # Print concise high-signal summary to stdout
    print("=== PANEL A: LOFO-CV (FULL 28 MODELS, 18 FAMILIES) ===")
    for bname, b in res["panel_a_cross_model_lofo_cv"]["full_28_models"]["benchmarks"].items():
        m0 = b["models"]["M0_compute_1d"]["lofo_cv_rmse_npb"]
        m1 = b["models"]["M1_Nact_D"]["lofo_cv_rmse_npb"]
        m1b = b["models"]["M1b_Nphys_D"]["lofo_cv_rmse_npb"]
        m2 = b["models"]["M2_Nphys_Nact_D_sparsity"]["lofo_cv_rmse_npb"]
        cmp_m2_m1 = b["paired_family_comparisons"]["M2_sparsity_vs_M1_Nact_D"]
        cmp_m2_m0 = b["paired_family_comparisons"]["M2_sparsity_vs_M0_compute_1d"]
        print(
            f"  {bname:18s}: M0={m0:.5f}  M1(Nact,D)={m1:.5f}  M1b(Nphys,D)={m1b:.5f}  M2(+sparsity)={m2:.5f} "
            f"| M2 vs M1: relMSE={cmp_m2_m1['obs_rel_mse_reduction_pct']:+.1f}%, p_boot={cmp_m2_m1['p_boot_one_sided_cand_better']}, wins={cmp_m2_m1['cluster_wins_of_total']} "
            f"| M2 vs M0: p_boot={cmp_m2_m0['p_boot_one_sided_cand_better']}"
        )

    print("\n=== PANEL A: STRICT APPROX TOKENS ONLY (16 MODELS, 13 FAMILIES) ===")
    for bname, b in res["panel_a_cross_model_lofo_cv"]["strict_approx_tokens_16_models"]["benchmarks"].items():
        m0 = b["models"]["M0_compute_1d"]["lofo_cv_rmse_npb"]
        m1 = b["models"]["M1_Nact_D"]["lofo_cv_rmse_npb"]
        m2 = b["models"]["M2_Nphys_Nact_D_sparsity"]["lofo_cv_rmse_npb"]
        cmp = b["paired_family_comparisons"]["M2_sparsity_vs_M1_Nact_D"]
        print(
            f"  {bname:18s}: M0={m0:.5f}  M1={m1:.5f}  M2={m2:.5f} "
            f"| M2 vs M1: relMSE={cmp['obs_rel_mse_reduction_pct']:+.1f}%, p_boot={cmp['p_boot_one_sided_cand_better']}, wins={cmp['cluster_wins_of_total']}"
        )

    print("\n=== PANEL A: INKLING 2 MINI (LOOPED) OOD RESIDUAL ===")
    for bname, r in res["panel_a_cross_model_lofo_cv"]["inkling_2_mini_looped_ood_test"].items():
        print(
            f"  {bname:18s}: actual={r['actual_npb']:.5f} | M1_pred={r['M1_Nact_D']['predicted_npb']:.5f} (z={r['M1_Nact_D']['z_score_vs_nonlooped_resid_sd']}) "
            f"| M2_pred={r['M2_Nphys_Nact_D_sparsity']['predicted_npb']:.5f} (z={r['M2_Nphys_Nact_D_sparsity']['z_score_vs_nonlooped_resid_sd']})"
        )

    print("\n=== PANEL B: INTELLECT-5-MINI TRAJECTORY (82 RAW CKPTs) ===")
    for dom, d in res["panel_b_intellect5_mini_trajectory"]["domains"].items():
        fp = d["full_powerlaw_fit"]
        fc = d["forward_chain_holdout_train_le_3T"]
        em = d["ema_minus_raw_stability_observable"]
        print(
            f"  {dom:8s}: rho1={fp['lag1_autocorr_rho1']}, N_eff={fp['bartlett_N_eff']}/82 | "
            f"holdout RMSE stable={fc['stable_holdout_rmse_npb']:.5f} vs decay={fc['lr_decay_holdout_rmse_npb']:.5f} (5.5T bonus={fc['final_5p5T_lr_decay_bonus_npb']:+.5f} npb) | "
            f"EMA-raw gap stable={em['mean_raw_minus_ema_stable_phase_npb']:.5f} -> decay={em['mean_raw_minus_ema_lr_decay_phase_npb']:.5f}"
        )

    print("\n=== PANEL C: ALEPH-A-1B LONGITUDINAL (FIXED N_phys=1B, L_exec=24) ===")
    for tname, t in res["panel_c_aleph_1b_longitudinal"]["canonical_level_surfaces_s32_s101"]["targets"].items():
        s0 = t["lobo_cv_models"]["S0_token_only"]["lobo_cv_rmse_tok"]
        s1 = t["lobo_cv_models"]["S1_token_plus_lr_merge"]["lobo_cv_rmse_tok"]
        s2 = t["lobo_cv_models"]["S2_token_plus_data_quality"]["lobo_cv_rmse_tok"]
        s3 = t["lobo_cv_models"]["S3_full_surface"]["lobo_cv_rmse_tok"]
        cmp30 = t["lobo_cv_paired_cluster_tests"]["S3_full_vs_S0_token"]
        pr0 = t["prospective_s85_s101_holdout"]["S0_token_only"]["prospective_rmse_tok"]
        pr2 = t["prospective_s85_s101_holdout"]["S2_token_plus_data_quality"]["prospective_rmse_tok"]
        print(
            f"  [LEVEL {tname:24s}] LOBO: S0={s0:.5f}, S1(LR+mrg)={s1:.5f}, S2(qual)={s2:.5f}, S3(full)={s3:.5f} "
            f"| S3 vs S0 relMSE={cmp30['obs_rel_mse_reduction_pct']:+.1f}% (p={cmp30['p_boot_one_sided_cand_better']}, wins={cmp30['cluster_wins_of_total']}) "
            f"| Prosp s85-101: S0={pr0:.5f} -> S2={pr2:.5f}"
        )

    for tkey, t in res["panel_c_aleph_1b_longitudinal"]["first_difference_innovations_s33_s101"]["targets"].items():
        d0 = t["models"]["D0_token_rate"]["lobo_cv_rmse_tok"]
        d1 = t["models"]["D1_plus_mixture"]["lobo_cv_rmse_tok"]
        d2 = t["models"]["D2_plus_mixture_and_dlr"]["lobo_cv_rmse_tok"]
        cmp1 = t["D1_mixture_vs_D0_token"]
        print(
            f"  [DIFF  {tkey:24s}] rho1={t['raw_innovation_lag1_rho1']}, N_eff={t['raw_innovation_N_eff']} | "
            f"pers r={t['personal_frac_pearson_r']:+.3f} (p={t['personal_frac_pearson_p']}) | "
            f"LOBO D0={d0:.5f} -> D1(mix)={d1:.5f} -> D2(+dLR)={d2:.5f} (D1 vs D0 relMSE={cmp1['obs_rel_mse_reduction_pct']:+.1f}%, p={cmp1['p_boot_one_sided_cand_better']})"
        )


if __name__ == "__main__":
    main()
