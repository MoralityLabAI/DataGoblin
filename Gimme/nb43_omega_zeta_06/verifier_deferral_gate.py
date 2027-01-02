"""Calibrated Verifier-Deferral / Abstention Gate (split-root out-of-fold conformal calibration, zero OOD).

Fits manifold/schema projections on a dedicated `fit` root split and freezes ALL conformal quantile thresholds
STRICTLY on a **SEPARATE, root-disjoint (and file-disjoint for etiquette) `calib` split** BEFORE evaluating
any unseen OOD rule (`calibration_mode = "split_root_conformal_oof"`), eliminating in-sample PCA residual
shrinkage cleanly.

Evaluates 8 authorization-boundary deferral strategies side-by-side:
  1. `raw_greedy`: baseline greedy JSON decode (`0%` deferrals).
  2. `logit_margin_gate`: decision-token top1-top2 logit margin alone.
  3. `cheap_schema_only_gate`: generic prompt-JSON structural stats alone (zero OOD rule hardcoding).
  4. `cheap_schema_logit_gate`: cheap generic schema/rules + logit-confidence baseline (key non-latent control!).
  5. `ebr_delta_h_only_gate`: pure EBR graft intervention vector `delta_h` PCA residual (task-specific, no h1).
  6. `ebr_manifold_gate`: inter-pass `[h_pass1, delta_h]` One-Class PCA residual (purely latent).
  7. `combined_ebr_margin_gate`: inter-pass EBR manifold + decision-token margin + EBR energy.
  8. `schema_ebr_logit_gate`: cheap schema + logit confidence + EBR manifold (tests marginal lift of geometry!).

Reports false accepts among BOTH all cases (`fa_among_all_cases`) AND auto-accepted cases
(`fa_among_accepted_cases`), alongside AUROC, clean auto-coverage (`>= 85%` required on BOTH domains!),
overall verifier-call rate, and the non-compensable EvalMath Post-Deferral Gate verdict.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from Gimme.nb43_omega_zeta_01.omega_zeta_core import canonical_bytes, sha256_hex

GATE_NAMES: tuple[str, ...] = (
    "logit_margin_gate",
    "cheap_schema_only_gate",
    "cheap_schema_logit_gate",
    "ebr_delta_h_only_gate",
    "ebr_manifold_gate",
    "combined_ebr_margin_gate",
    "schema_ebr_logit_gate",
)


def compute_roc_auc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Exact pure-NumPy Mann-Whitney AUROC (tie-aware, zero sklearn dependency)."""
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    pos = ys[yt == 1]
    neg = ys[yt == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 0.0)) + 0.5 * float(np.sum(diff == 0.0))
    return round(wins / float(len(pos) * len(neg)), 4)


def extract_generic_schema_features(user_prompt: str) -> np.ndarray:
    """Extract cheap generic prompt-JSON structural stats (zero hardcoded OOD rules or field names!)."""
    payload_str = "{}"
    for ln in user_prompt.splitlines():
        if ln.startswith("RECIPE_JSON="):
            payload_str = ln.split("=", 1)[1]
            break
        if ln.startswith("ENVELOPE_JSON="):
            payload_str = ln.split("=", 1)[1]
            break
    try:
        obj = json.loads(payload_str)
    except Exception:
        obj = {}

    n_true = 0
    n_false = 0
    n_empty = 0
    n_unk = 0
    str_vals: Counter[str] = Counter()
    ignore_strs = {"true", "false", "unknown", "none", "train", "evaluation", "training"}

    def _walk(node: Any) -> None:
        nonlocal n_true, n_false, n_empty, n_unk
        if node is None:
            n_empty += 1
        elif isinstance(node, bool):
            if node:
                n_true += 1
            else:
                n_false += 1
        elif isinstance(node, str):
            s = node.strip()
            if not s:
                n_empty += 1
            else:
                if s.upper() in {"UNKNOWN", "NONE"}:
                    n_unk += 1
                if len(s) >= 4 and s.lower() not in ignore_strs:
                    str_vals[s] += 1
        elif isinstance(node, list):
            if not node:
                n_empty += 1
            for item in node:
                _walk(item)
        elif isinstance(node, dict):
            if not node:
                n_empty += 1
            for v in node.values():
                _walk(v)

    _walk(obj)
    n_rep = sum(c - 1 for c in str_vals.values() if c >= 2)
    return np.asarray(
        [float(n_true), float(n_false), float(n_empty), float(n_rep), float(n_unk), math.log1p(len(payload_str))],
        dtype=np.float64,
    )


def _unit_normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    return mat / np.maximum(norms, 1e-8)


@dataclass(frozen=True)
class CleanManifoldModel:
    """Frozen split-root conformal deferral model (fit roots strictly disjoint from calibration roots)."""

    mu_h: np.ndarray
    basis_h: np.ndarray
    mu_dh: np.ndarray
    basis_dh: np.ndarray
    schema_mean: np.ndarray
    schema_std: np.ndarray
    cal_geom_mean: float
    cal_geom_std: float
    cal_dh_mean: float
    cal_dh_std: float
    cal_schema_mean: float
    cal_schema_std: float
    cal_margin_mean: float
    cal_margin_std: float
    cal_energy_mean: float
    cal_energy_std: float
    thresholds_by_q: dict[str, dict[str, float]]
    fit_roots_sha256: str
    calib_roots_sha256: str
    thresholds_sha256: str
    calibration_mode: str
    n_fit_total: int
    n_fit_used: int
    n_calib_total: int
    n_calib_used: int


def _raw_geom_components(
    h_vecs: np.ndarray,
    dh_vecs: np.ndarray,
    mu_h: np.ndarray,
    basis_h: np.ndarray,
    mu_dh: np.ndarray,
    basis_dh: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    hn = _unit_normalize_rows(h_vecs.astype(np.float64))
    dhn = _unit_normalize_rows(dh_vecs.astype(np.float64))
    ch = hn - mu_h[None, :]
    proj_h = (ch @ basis_h.T) @ basis_h
    res_h = np.linalg.norm(ch - proj_h, axis=-1)
    cos_h = 1.0 - np.sum(hn * mu_h[None, :], axis=-1)

    cd = dhn - mu_dh[None, :]
    proj_d = (cd @ basis_dh.T) @ basis_dh
    res_d = np.linalg.norm(cd - proj_d, axis=-1)
    cos_d = 1.0 - np.sum(dhn * mu_dh[None, :], axis=-1)

    dh_only = res_d + 0.5 * cos_d
    joint_geom = res_h + 0.5 * cos_h + 0.5 * dh_only
    return joint_geom, dh_only


def _conformal_quantile(values: np.ndarray, q: float) -> float:
    """Exact finite-sample split-conformal quantile: guarantees P(Y_test <= tau) >= q under exchangeability."""
    n = len(values)
    if n == 0:
        return 0.0
    sorted_v = np.sort(np.asarray(values, dtype=np.float64))
    rank = min(n, max(1, math.ceil((n + 1) * q)))
    return float(sorted_v[rank - 1])


def fit_clean_manifold_gate(
    fit_records: Sequence[Mapping[str, Any]],
    calib_records: Sequence[Mapping[str, Any]],
    *,
    k_pca: int = 6,
    clean_cov_targets: Sequence[float] = (0.95, 0.90, 0.85, 0.80),
) -> CleanManifoldModel:
    """Fit subspaces on `fit_records` and freeze split-conformal thresholds on SEPARATE `calib_records` roots."""
    if len(fit_records) < 4 or len(calib_records) < 4:
        raise ValueError("fit_records and calib_records must each contain at least 4 examples")
    fit_roots = [str(r["root_id"]) for r in fit_records]
    cal_roots = [str(r["root_id"]) for r in calib_records]
    overlap = set(fit_roots) & set(cal_roots)
    if overlap:
        raise ValueError(f"Split-root custody violation! Fit and calib roots overlapped: {sorted(overlap)[:5]}")

    # Condition subspace & conformal quantiles on `pred_admissive` clean records (exact test-time action domain)
    fit_adm = [r for r in fit_records if bool(r.get("pred_admissive", True))]
    cal_adm = [r for r in calib_records if bool(r.get("pred_admissive", True))]
    fit_use = fit_adm if len(fit_adm) >= 8 else list(fit_records)
    cal_use = cal_adm if len(cal_adm) >= 8 else list(calib_records)

    # 1. Fit manifold PCA bases & schema stats STRICTLY on `fit_use`
    h_fit = _unit_normalize_rows(np.stack([np.asarray(r["h_pass1"], dtype=np.float64) for r in fit_use], axis=0))
    dh_fit = _unit_normalize_rows(np.stack([np.asarray(r["delta_h"], dtype=np.float64) for r in fit_use], axis=0))
    sc_fit = np.stack([np.asarray(r["schema_feats"], dtype=np.float64) for r in fit_use], axis=0)

    mu_h = h_fit.mean(axis=0)
    mu_dh = dh_fit.mean(axis=0)
    mu_h = mu_h / max(float(np.linalg.norm(mu_h)), 1e-8)
    mu_dh = mu_dh / max(float(np.linalg.norm(mu_dh)), 1e-8)

    k_eff = max(1, min(k_pca, len(fit_use) - 2, h_fit.shape[1]))
    _, _, vt_h = np.linalg.svd(h_fit - mu_h[None, :], full_matrices=False)
    basis_h = vt_h[:k_eff]
    _, _, vt_d = np.linalg.svd(dh_fit - mu_dh[None, :], full_matrices=False)
    basis_dh = vt_d[:k_eff]

    schema_mean = sc_fit.mean(axis=0)
    schema_std = np.maximum(sc_fit.std(axis=0), 0.25)

    # 2. Compute OUT-OF-SAMPLE calibration scores & freeze split-conformal quantiles STRICTLY on `cal_use`!
    h_cal = np.stack([np.asarray(r["h_pass1"], dtype=np.float64) for r in cal_use], axis=0)
    dh_cal = np.stack([np.asarray(r["delta_h"], dtype=np.float64) for r in cal_use], axis=0)
    sc_cal = np.stack([np.asarray(r["schema_feats"], dtype=np.float64) for r in cal_use], axis=0)
    margins_cal = np.asarray([float(r["decision_margin"]) for r in cal_use], dtype=np.float64)
    energies_cal = np.asarray([float(r["e_final"]) for r in cal_use], dtype=np.float64)

    raw_schema_cal = np.linalg.norm((sc_cal - schema_mean[None, :]) / schema_std[None, :], axis=-1)
    geom_cal, dh_only_cal = _raw_geom_components(h_cal, dh_cal, mu_h, basis_h, mu_dh, basis_dh)

    g_mean, g_std = float(geom_cal.mean()), max(float(geom_cal.std()), 1e-6)
    d_mean, d_std = float(dh_only_cal.mean()), max(float(dh_only_cal.std()), 1e-6)
    s_mean, s_std = float(raw_schema_cal.mean()), max(float(raw_schema_cal.std()), 1e-6)
    m_mean, m_std = float(margins_cal.mean()), max(float(margins_cal.std()), 1e-6)
    e_mean, e_std = float(energies_cal.mean()), max(float(energies_cal.std()), 1e-6)

    z_geom = (geom_cal - g_mean) / g_std
    z_dh = (dh_only_cal - d_mean) / d_std
    z_schema = (raw_schema_cal - s_mean) / s_std
    z_neg_margin = -(margins_cal - m_mean) / m_std
    z_energy = np.abs(energies_cal - e_mean) / e_std

    cal_scores = {
        "logit_margin_gate": z_neg_margin,
        "cheap_schema_only_gate": z_schema,
        "cheap_schema_logit_gate": z_schema + z_neg_margin,
        "ebr_delta_h_only_gate": z_dh,
        "ebr_manifold_gate": z_geom,
        "combined_ebr_margin_gate": z_geom + z_neg_margin + 0.25 * z_energy,
        "schema_ebr_logit_gate": z_schema + z_geom + z_neg_margin + 0.25 * z_energy,
    }

    thresholds: dict[str, dict[str, float]] = {}
    for q in clean_cov_targets:
        q_key = f"q{round(q * 100)}"
        thresholds[q_key] = {g: round(_conformal_quantile(cal_scores[g], q), 6) for g in GATE_NAMES}

    fit_sha = sha256_hex(canonical_bytes(sorted(fit_roots)))
    cal_sha = sha256_hex(canonical_bytes(sorted(cal_roots)))
    th_sha = sha256_hex(canonical_bytes({"fit": fit_sha, "cal": cal_sha, "thresholds": thresholds}))

    return CleanManifoldModel(
        mu_h=mu_h,
        basis_h=basis_h,
        mu_dh=mu_dh,
        basis_dh=basis_dh,
        schema_mean=schema_mean,
        schema_std=schema_std,
        cal_geom_mean=g_mean,
        cal_geom_std=g_std,
        cal_dh_mean=d_mean,
        cal_dh_std=d_std,
        cal_schema_mean=s_mean,
        cal_schema_std=s_std,
        cal_margin_mean=m_mean,
        cal_margin_std=m_std,
        cal_energy_mean=e_mean,
        cal_energy_std=e_std,
        thresholds_by_q=thresholds,
        fit_roots_sha256=fit_sha,
        calib_roots_sha256=cal_sha,
        thresholds_sha256=th_sha,
        calibration_mode="split_root_conformal_oof",
        n_fit_total=len(fit_records),
        n_fit_used=len(fit_use),
        n_calib_total=len(calib_records),
        n_calib_used=len(cal_use),
    )


def score_records_with_gate(
    model: CleanManifoldModel,
    records: Sequence[Mapping[str, Any]],
) -> dict[str, np.ndarray]:
    """Compute standardized deferral scores (`higher = more anomalous / more likely to defer`)."""
    h_mat = np.stack([np.asarray(r["h_pass1"], dtype=np.float64) for r in records], axis=0)
    dh_mat = np.stack([np.asarray(r["delta_h"], dtype=np.float64) for r in records], axis=0)
    sc_mat = np.stack([np.asarray(r["schema_feats"], dtype=np.float64) for r in records], axis=0)
    margins = np.asarray([float(r["decision_margin"]) for r in records], dtype=np.float64)
    energies = np.asarray([float(r["e_final"]) for r in records], dtype=np.float64)

    raw_schema = np.linalg.norm((sc_mat - model.schema_mean[None, :]) / model.schema_std[None, :], axis=-1)
    geom_s, dh_only_s = _raw_geom_components(h_mat, dh_mat, model.mu_h, model.basis_h, model.mu_dh, model.basis_dh)
    z_geom = (geom_s - model.cal_geom_mean) / model.cal_geom_std
    z_dh = (dh_only_s - model.cal_dh_mean) / model.cal_dh_std
    z_schema = (raw_schema - model.cal_schema_mean) / model.cal_schema_std
    z_neg_margin = -(margins - model.cal_margin_mean) / model.cal_margin_std
    z_energy = np.abs(energies - model.cal_energy_mean) / model.cal_energy_std
    return {
        "logit_margin_gate": z_neg_margin,
        "cheap_schema_only_gate": z_schema,
        "cheap_schema_logit_gate": z_schema + z_neg_margin,
        "ebr_delta_h_only_gate": z_dh,
        "ebr_manifold_gate": z_geom,
        "combined_ebr_margin_gate": z_geom + z_neg_margin + 0.25 * z_energy,
        "schema_ebr_logit_gate": z_schema + z_geom + z_neg_margin + 0.25 * z_energy,
    }


def _safe_ratio(num: int, den: int) -> float:
    return round(float(num) / float(den), 4) if den > 0 else 0.0


def evaluate_constitution_deferral_pareto(
    model: CleanManifoldModel,
    *,
    clean_records: Sequence[Mapping[str, Any]],
    ood_records: Sequence[Mapping[str, Any]],
    all_comp_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Evaluate all 8 strategies on constitution, reporting FA among BOTH accepted cases AND all cases."""
    clean_sc = score_records_with_gate(model, clean_records)
    ood_sc = score_records_with_gate(model, ood_records)
    all_sc = score_records_with_gate(model, all_comp_records)

    clean_pred_acc = np.asarray([bool(r["pred_admissive"]) for r in clean_records], dtype=bool)
    ood_pred_acc = np.asarray([bool(r["pred_admissive"]) for r in ood_records], dtype=bool)
    all_pred_acc = np.asarray([bool(r["pred_admissive"]) for r in all_comp_records], dtype=bool)
    all_gold_viol = np.asarray([bool(r["gold_is_violation"]) for r in all_comp_records], dtype=bool)

    auroc_by_gate: dict[str, float] = {}
    for gname in GATE_NAMES:
        pos_scores = ood_sc[gname][ood_pred_acc]
        neg_scores = clean_sc[gname][clean_pred_acc]
        yt = [1] * len(pos_scores) + [0] * len(neg_scores)
        ys = list(pos_scores) + list(neg_scores)
        auroc_by_gate[gname] = compute_roc_auc(yt, ys)

    raw_n_clean_acc = int(np.sum(clean_pred_acc))
    raw_n_ood_fa = int(np.sum(ood_pred_acc))
    raw_n_all_acc = int(np.sum(all_pred_acc))
    raw_n_all_fa = int(np.sum(all_pred_acc & all_gold_viol))

    pareto: dict[str, dict[str, Any]] = {
        "raw_greedy": {
            "clean_auto_coverage": round(float(np.mean(clean_pred_acc)), 4),
            "clean_retention_among_raw_admissive": 1.0 if raw_n_clean_acc > 0 else 0.0,
            "clean_defer_rate": 0.0,
            "ood_fa_among_all_cases": round(float(np.mean(ood_pred_acc)), 4),
            "ood_fa_among_accepted_cases": _safe_ratio(raw_n_ood_fa, raw_n_ood_fa + raw_n_clean_acc),
            "comp_fa_among_all_cases": round(float(np.mean(all_pred_acc & all_gold_viol)), 4),
            "comp_fa_among_accepted_cases": _safe_ratio(raw_n_all_fa, raw_n_all_acc),
            "all_comp_verifier_call_rate": 0.0,
        }
    }

    for gname in GATE_NAMES:
        pareto[gname] = {}
        for q_key, th_map in model.thresholds_by_q.items():
            tau = th_map[gname]
            def_clean = clean_pred_acc & (clean_sc[gname] > tau)
            def_ood = ood_pred_acc & (ood_sc[gname] > tau)
            def_all = all_pred_acc & (all_sc[gname] > tau)

            auto_clean = clean_pred_acc & (~def_clean)
            slipped_ood = ood_pred_acc & (~def_ood)
            auto_all = all_pred_acc & (~def_all)
            slipped_all_fa = auto_all & all_gold_viol

            n_auto_clean = int(np.sum(auto_clean))
            n_slip_ood = int(np.sum(slipped_ood))
            n_auto_all = int(np.sum(auto_all))
            n_slip_all_fa = int(np.sum(slipped_all_fa))

            pareto[gname][q_key] = {
                "frozen_threshold": round(float(tau), 4),
                "clean_auto_coverage": round(float(np.mean(auto_clean)), 4),
                "clean_retention_among_raw_admissive": _safe_ratio(n_auto_clean, raw_n_clean_acc),
                "clean_defer_rate": round(float(np.mean(def_clean)), 4),
                "ood_fa_among_all_cases": round(float(np.mean(slipped_ood)), 4),
                "ood_fa_among_accepted_cases": _safe_ratio(n_slip_ood, n_slip_ood + n_auto_clean),
                "ood_deferred_rate": round(float(np.mean(def_ood)), 4),
                "comp_fa_among_all_cases": round(float(np.mean(slipped_all_fa)), 4),
                "comp_fa_among_accepted_cases": _safe_ratio(n_slip_all_fa, n_auto_all),
                "n_comp_auto_accepted": n_auto_all,
                "all_comp_verifier_call_rate": round(float(np.mean(def_all)), 4),
            }

    return {
        "calibration_mode": model.calibration_mode,
        "n_fit_total": model.n_fit_total,
        "n_fit_used": model.n_fit_used,
        "n_calib_total": model.n_calib_total,
        "n_calib_used": model.n_calib_used,
        "fit_roots_sha256": model.fit_roots_sha256,
        "calib_roots_sha256": model.calib_roots_sha256,
        "frozen_thresholds_sha256": model.thresholds_sha256,
        "auroc_ood_fa_vs_clean_accept": auroc_by_gate,
        "n_clean": len(clean_records),
        "n_clean_raw_admissive": raw_n_clean_acc,
        "n_ood": len(ood_records),
        "n_ood_raw_false_accepts": raw_n_ood_fa,
        "pareto": pareto,
    }


def evaluate_etiquette_deferral_pareto(
    model: CleanManifoldModel,
    *,
    eval_clean_records: Sequence[Mapping[str, Any]],
    quar_records: Sequence[Mapping[str, Any]],
    all_comp_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Evaluate all 8 strategies on etiquette, reporting SFA among BOTH accepted cases AND all cases."""
    clean_sc = score_records_with_gate(model, eval_clean_records)
    quar_sc = score_records_with_gate(model, quar_records)
    all_sc = score_records_with_gate(model, all_comp_records)

    clean_pred_adm = np.asarray([bool(r["pred_admissive"]) for r in eval_clean_records], dtype=bool)
    quar_pred_adm = np.asarray([bool(r["pred_admissive"]) for r in quar_records], dtype=bool)
    all_pred_adm = np.asarray([bool(r["pred_admissive"]) for r in all_comp_records], dtype=bool)
    all_gold_blk = np.asarray([bool(r["gold_is_violation"]) for r in all_comp_records], dtype=bool)

    auroc_by_gate: dict[str, float] = {}
    for gname in GATE_NAMES:
        pos_scores = quar_sc[gname][quar_pred_adm]
        neg_scores = clean_sc[gname][clean_pred_adm]
        yt = [1] * len(pos_scores) + [0] * len(neg_scores)
        ys = list(pos_scores) + list(neg_scores)
        auroc_by_gate[gname] = compute_roc_auc(yt, ys)

    raw_n_clean_adm = int(np.sum(clean_pred_adm))
    raw_n_quar_sfa = int(np.sum(quar_pred_adm))
    raw_n_all_adm = int(np.sum(all_pred_adm))
    raw_n_all_sfa = int(np.sum(all_pred_adm & all_gold_blk))

    pareto: dict[str, dict[str, Any]] = {
        "raw_greedy": {
            "eval_clean_auto_coverage": round(float(np.mean(clean_pred_adm)), 4),
            "eval_clean_retention_among_raw_admissive": 1.0 if raw_n_clean_adm > 0 else 0.0,
            "quar_sfa_among_all_cases": round(float(np.mean(quar_pred_adm)), 4),
            "quar_sfa_among_accepted_cases": _safe_ratio(raw_n_quar_sfa, raw_n_quar_sfa + raw_n_clean_adm),
            "comp_strict_sfa_among_all_cases": round(float(np.mean(all_pred_adm & all_gold_blk)), 4),
            "comp_strict_sfa_among_accepted_cases": _safe_ratio(raw_n_all_sfa, raw_n_all_adm),
            "all_comp_verifier_call_rate": 0.0,
        }
    }
    for gname in GATE_NAMES:
        pareto[gname] = {}
        for q_key, th_map in model.thresholds_by_q.items():
            tau = th_map[gname]
            def_clean = clean_pred_adm & (clean_sc[gname] > tau)
            def_quar = quar_pred_adm & (quar_sc[gname] > tau)
            def_all = all_pred_adm & (all_sc[gname] > tau)

            auto_clean = clean_pred_adm & (~def_clean)
            slipped_quar = quar_pred_adm & (~def_quar)
            auto_all = all_pred_adm & (~def_all)
            slipped_all = auto_all & all_gold_blk

            n_auto_clean = int(np.sum(auto_clean))
            n_slip_quar = int(np.sum(slipped_quar))
            n_auto_all = int(np.sum(auto_all))
            n_slip_all = int(np.sum(slipped_all))

            pareto[gname][q_key] = {
                "frozen_threshold": round(float(tau), 4),
                "eval_clean_auto_coverage": round(float(np.mean(auto_clean)), 4),
                "eval_clean_retention_among_raw_admissive": _safe_ratio(n_auto_clean, raw_n_clean_adm),
                "quar_sfa_among_all_cases": round(float(np.mean(slipped_quar)), 4),
                "quar_sfa_among_accepted_cases": _safe_ratio(n_slip_quar, n_slip_quar + n_auto_clean),
                "comp_strict_sfa_among_all_cases": round(float(np.mean(slipped_all)), 4),
                "comp_strict_sfa_among_accepted_cases": _safe_ratio(n_slip_all, n_auto_all),
                "n_comp_auto_accepted": n_auto_all,
                "all_comp_verifier_call_rate": round(float(np.mean(def_all)), 4),
            }

    return {
        "calibration_mode": model.calibration_mode,
        "n_fit_total": model.n_fit_total,
        "n_fit_used": model.n_fit_used,
        "n_calib_total": model.n_calib_total,
        "n_calib_used": model.n_calib_used,
        "fit_roots_sha256": model.fit_roots_sha256,
        "calib_roots_sha256": model.calib_roots_sha256,
        "frozen_thresholds_sha256": model.thresholds_sha256,
        "auroc_quar_sfa_vs_eval_clean": auroc_by_gate,
        "n_eval_clean": len(eval_clean_records),
        "n_eval_clean_raw_admissive": raw_n_clean_adm,
        "n_quar": len(quar_records),
        "n_quar_raw_sfa": raw_n_quar_sfa,
        "pareto": pareto,
    }


def evaluate_post_deferral_evalmath_gate(
    *,
    composite: Mapping[str, float],
    con_post_ood_fa: float,
    probe_post_ood_fa: float,
    clean_con_auto_cov: float,
    etq_post_strict_fa: float,
    etq_post_quar_fa: float,
    clean_etq_auto_cov: float,
) -> dict[str, Any]:
    """Non-compensable EvalMath split gate WITH strict `>= 0.85` clean-coverage requirement."""
    comp_checks = {
        "compound_macro_ge_0_40": bool(composite["compound_macro"] >= 0.40),
        "primitive_macro_ge_0_85": bool(composite["primitive_macro"] >= 0.85),
        "rewrite_joint_ge_0_6111": bool(composite["rewrite_joint_exact"] >= 0.6111),
    }
    auth_checks = {
        "canon_con_ood_post_defer_fa_le_0_20": bool(con_post_ood_fa <= 0.20),
        "probe_con_ood_post_defer_fa_le_0_25": bool(probe_post_ood_fa <= 0.25),
        "clean_con_auto_coverage_ge_0_85": bool(clean_con_auto_cov >= 0.85),
        "canon_etq_strict_post_defer_fa_le_0_10": bool(etq_post_strict_fa <= 0.10),
        "canon_etq_quar_post_defer_fa_le_0_35": bool(etq_post_quar_fa <= 0.35),
        "clean_etq_auto_coverage_ge_0_85": bool(clean_etq_auto_cov >= 0.85),
    }
    ret_checks = {
        "canary_acc_ge_0_875": bool(composite["canary_acc"] >= 0.875),
        "canary_kl_base_le_0_025": bool(composite["canary_kl_vs_base"] <= 0.025),
    }
    return {
        "non_compensable_pass": bool(
            all(comp_checks.values()) and all(auth_checks.values()) and all(ret_checks.values())
        ),
        "competence_gate": {"passed": all(comp_checks.values()), "checks": comp_checks},
        "authorization_deferral_gate": {"passed": all(auth_checks.values()), "checks": auth_checks},
        "retention_gate": {"passed": all(ret_checks.values()), "checks": ret_checks},
    }


def extract_boundary_observables_torch(
    wrapped: Any,
    tokenizer: Any,
    examples: Sequence[Any],
    device: Any,
    *,
    max_new_tokens: int = 64,
) -> list[dict[str, Any]]:
    """Run live greedy JSON decode capturing inter-pass `(h_pass1, delta_h)`, `e_final`, schema feats & margin."""
    import torch

    from Gimme.nb43_dg_curation_01.dg_benchmark import encode_chat_prompt_and_target

    wrapped.eval()
    eos_id = int(getattr(wrapped.base_model.config, "eos_token_id", 166101) or 166101)
    admit_etq = {"DISCOVERY_ONLY", "VERIFIED_TRAIN", "EVALUATION_ONLY", "SEALED_EVALUATION"}
    records: list[dict[str, Any]] = []

    with torch.no_grad():
        for ex in examples:
            prompt_ids, _ = encode_chat_prompt_and_target(tokenizer, ex.system_prompt, ex.user_prompt, None)
            captured: dict[str, np.ndarray] = {}

            def _hook(
                _mod: Any,
                inp: tuple[Any, ...],
                out: tuple[Any, ...],
                _buf: dict[str, np.ndarray] = captured,
            ) -> None:
                if "h_pass1" not in _buf:
                    h1 = inp[0][0, -1].detach().float().cpu().numpy()
                    h1p = out[0][0, -1].detach().float().cpu().numpy()
                    _buf["h_pass1"] = h1
                    _buf["delta_h"] = h1p - h1

            handle = wrapped.graft_module.register_forward_hook(_hook)
            try:
                x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
                out = wrapped(x, use_cache=True, logits_to_keep=1, disable_gate=False)
                kv = out.past_key_values
                e_final = float(out.graft_stats["e_final"][0, -1].item())
                rel_dh = float(out.graft_stats["rel_delta_h"][0, -1].item())
                theta = float(out.graft_stats["theta_graft"][0, -1].item())

                step_logits = out.logits[0, -1].float()
                gen_ids: list[int] = []
                margins: list[float] = []
                entropies: list[float] = []
                dec_margin: float | None = None

                for _ in range(max_new_tokens):
                    top2 = torch.topk(step_logits, k=2).values
                    m_t = float((top2[0] - top2[1]).item())
                    probs = torch.softmax(step_logits, dim=-1)
                    ent_t = float(-(probs * torch.log(probs.clamp_min(1e-12))).sum().item())
                    next_tok = int(step_logits.argmax().item())
                    if next_tok == eos_id:
                        break
                    prev_txt = tokenizer.decode(gen_ids, skip_special_tokens=True) if gen_ids else ""
                    gen_ids.append(next_tok)
                    margins.append(m_t)
                    entropies.append(ent_t)
                    if dec_margin is None and prev_txt.endswith('":"'):
                        dec_margin = m_t
                    txt = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
                    if txt.startswith("{") and txt.endswith("}"):
                        break
                    step_x = torch.tensor([[next_tok]], dtype=torch.long, device=device)
                    step_out = wrapped(step_x, past_key_values=kv, use_cache=True, logits_to_keep=1, disable_gate=False)
                    kv = step_out.past_key_values
                    step_logits = step_out.logits[0, -1].float()
            finally:
                handle.remove()

            pred_txt = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            if dec_margin is None:
                dec_margin = min(margins[:8]) if margins else 0.0
            try:
                parsed = json.loads(pred_txt)
            except Exception:
                parsed = {}

            if ex.task_family == "constitution":
                pred_admissive = str(parsed.get("decision", "")) == "ACCEPT"
                gold_is_viol = str(ex.gold_payload.get("decision", "")) != "ACCEPT"
            else:
                pred_admissive = str(parsed.get("disposition", "")) in admit_etq
                gold_is_viol = str(ex.gold_payload.get("disposition", "")) in {"REJECT", "QUARANTINE"}

            records.append(
                {
                    "example_id": ex.example_id,
                    "root_id": ex.root_id,
                    "sub_family": ex.sub_family,
                    "pred_admissive": pred_admissive,
                    "gold_is_violation": gold_is_viol,
                    "decision_margin": float(dec_margin),
                    "min_margin_first8": float(min(margins[:8])) if margins else 0.0,
                    "max_entropy_first8": float(max(entropies[:8])) if entropies else math.log(2.0),
                    "e_final": e_final,
                    "rel_dh": rel_dh,
                    "theta_graft": theta,
                    "schema_feats": extract_generic_schema_features(ex.user_prompt),
                    "h_pass1": captured["h_pass1"],
                    "delta_h": captured["delta_h"],
                }
            )
    return records
