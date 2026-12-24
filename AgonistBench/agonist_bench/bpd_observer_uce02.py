"""AGONIST-UCE-02 Phase B: Read-Only BPD vs Cheap Failure Predictors (Strict Split Custody).

Hard invariants:
- `WRITES_ENABLED = False`
- `IN_DECISION_PATH = False`
- `PERMITS_WEIGHT_EDITS = False`
- Zero Theta-200M 3.48s/window reruns unless pre-captured states are explicitly passed.
- Strict custody: fit on `train`, calibrate temperature/Platt on `cal`, pick regularization `C`
  on `dev`, and score ONCE on `confirmation`!
- Reports Brier, AUROC, AUPRC, ECE (10-bin), 5-bin reliability curve, constant-rate baseline,
  project-clustered paired bootstrap 95% CIs, added latency, and coverage.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

WRITES_ENABLED = False
IN_DECISION_PATH = False
PERMITS_WEIGHT_EDITS = False

OBSERVER_FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "logit_margin": ("margin", "logit_entropy"),
    "evidence_packet_features": (
        "prompt_len_norm",
        "neg_cue_count",
        "lexical_overlap",
        "top_dense_sim",
        "top_tfidf_sim",
        "num_eligible",
        "abstain_cue_count",
    ),
    "bpd_scalars": ("bpd_rms_jump", "bpd_l21_delta", "bpd_l14_delta", "bpd_cos01"),
    "margin_plus_bpd": ("margin", "logit_entropy", "bpd_rms_jump", "bpd_l21_delta", "bpd_l14_delta", "bpd_cos01"),
}


def _extract_matrix(rows: Sequence[dict[str, Any]], keys: Sequence[str]) -> np.ndarray:
    mat: list[list[float]] = []
    for r in rows:
        vals: list[float] = []
        for k in keys:
            v = float(r.get(k, 0.0))
            vals.append(v if math.isfinite(v) else 0.0)
        mat.append(vals)
    return np.asarray(mat, dtype=np.float64)


def _ece_binary(probs: np.ndarray, y: np.ndarray, *, n_bins: int = 10) -> float:
    if len(y) == 0:
        return 0.0
    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        m = (probs >= lo) & (probs <= hi if b == n_bins - 1 else probs < hi)
        if np.any(m):
            ece += (float(np.sum(m)) / len(y)) * abs(float(np.mean(y[m])) - float(np.mean(probs[m])))
    return round(float(ece), 5)


def _reliability_bins(probs: np.ndarray, y: np.ndarray, *, n_bins: int = 5) -> list[dict[str, Any]]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, Any]] = []
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        m = (probs >= lo) & (probs <= hi if b == n_bins - 1 else probs < hi)
        if np.any(m):
            bins.append(
                {
                    "bin": f"[{lo:.1f},{hi:.1f}]",
                    "n": int(np.sum(m)),
                    "mean_pred": round(float(np.mean(probs[m])), 4),
                    "obs_rate": round(float(np.mean(y[m])), 4),
                }
            )
    return bins


def _fit_temperature_binary(raw_probs: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(raw_probs, 1e-5, 1.0 - 1e-5)
    z = logit(p)
    if len(y) < 6 or len(np.unique(y)) < 2:
        return 1.0

    def _nll(temp: float) -> float:
        q = np.clip(expit(z / max(0.05, temp)), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(q) + (1.0 - y) * np.log(1.0 - q)))

    res = minimize_scalar(_nll, bounds=(0.1, 10.0), method="bounded")
    return float(res.x) if res.success else 1.0


def _apply_temperature_binary(raw_probs: np.ndarray, temp: float) -> np.ndarray:
    z = logit(np.clip(raw_probs, 1e-5, 1.0 - 1e-5))
    return np.clip(expit(z / max(0.05, temp)), 1e-6, 1.0 - 1e-6)


def _metrics(y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    both = len(np.unique(y)) == 2
    return {
        "n": len(y),
        "pos_count": int(np.sum(y)),
        "pos_rate": round(float(np.mean(y)), 4) if len(y) else 0.0,
        "auroc": round(float(roc_auc_score(y, p)), 4) if both else None,
        "auprc": round(float(average_precision_score(y, p)), 4) if both else None,
        "brier": round(float(np.mean((p - y) ** 2)), 5) if len(y) else None,
        "ece": _ece_binary(p, y),
        "reliability_5bin": _reliability_bins(p, y, n_bins=5),
    }


def _clustered_paired_boot(
    y: np.ndarray,
    p_cand: np.ndarray,
    p_ref: np.ndarray,
    projects: Sequence[str],
    *,
    n_boot: int = 10_000,
    seed: int = 20261224,
) -> dict[str, Any]:
    groups: dict[str, list[int]] = {}
    for i, pr in enumerate(projects):
        groups.setdefault(str(pr), []).append(i)
    projs = sorted(groups)
    k = len(projs)
    both = len(np.unique(y)) == 2
    obs_db = float(np.mean((p_cand - y) ** 2 - (p_ref - y) ** 2))
    obs_da = float(roc_auc_score(y, p_cand) - roc_auc_score(y, p_ref)) if both else 0.0

    rng = random.Random(seed)
    d_brs: list[float] = []
    d_aucs: list[float] = []
    for _ in range(n_boot):
        idx = [i for _ in range(k) for i in groups[projs[rng.randrange(k)]]]
        yb = y[idx]
        d_brs.append(float(np.mean((p_cand[idx] - yb) ** 2 - (p_ref[idx] - yb) ** 2)))
        if len(np.unique(yb)) == 2:
            d_aucs.append(float(roc_auc_score(yb, p_cand[idx]) - roc_auc_score(yb, p_ref[idx])))
    d_brs.sort()
    d_aucs.sort()

    def _q(arr: list[float], q: float) -> float:
        return round(arr[min(len(arr) - 1, max(0, int(q * (len(arr) - 1))))], 5) if arr else 0.0

    return {
        "n_projects": k,
        "delta_brier": round(obs_db, 5),
        "brier_ci95_cluster": [_q(d_brs, 0.025), _q(d_brs, 0.975)],
        "delta_auroc": round(obs_da, 4),
        "auroc_ci95_cluster": [_q(d_aucs, 0.025), _q(d_aucs, 0.975)],
    }


def evaluate_bpd_vs_cheap_strict_splits(
    train_rows: Sequence[dict[str, Any]],
    cal_rows: Sequence[dict[str, Any]],
    dev_rows: Sequence[dict[str, Any]],
    confirm_rows: Sequence[dict[str, Any]],
    *,
    c_grid: Sequence[float] = (0.1, 0.5, 1.0, 2.0),
    n_boot: int = 10_000,
) -> dict[str, Any]:
    """Strict fit(`train`) -> temp-scale(`cal`) -> select C(`dev`) -> score ONCE(`confirmation`)."""
    if WRITES_ENABLED or IN_DECISION_PATH or PERMITS_WEIGHT_EDITS:
        raise RuntimeError("Observer must remain strictly read-only.")

    y_tr = np.asarray([int(r["is_error"]) for r in train_rows], dtype=np.int64)
    y_ca = np.asarray([int(r["is_error"]) for r in cal_rows], dtype=np.int64)
    y_dv = np.asarray([int(r["is_error"]) for r in dev_rows], dtype=np.int64)
    y_cf = np.asarray([int(r["is_error"]) for r in confirm_rows], dtype=np.int64)
    p_cf_projs = [str(r["project"]) for r in confirm_rows]

    base_rate = float(np.mean(y_tr)) if len(y_tr) else 0.5
    preds_cf: dict[str, np.ndarray] = {"constant_rate": np.full(len(y_cf), base_rate, dtype=np.float64)}
    results: dict[str, Any] = {
        "constant_rate": {
            "selected_c": None,
            "cal_temp": 1.0,
            "dev": _metrics(y_dv, np.full(len(y_dv), base_rate, dtype=np.float64)),
            "confirmation": _metrics(y_cf, preds_cf["constant_rate"]),
            "added_latency_ms_mean": 0.0,
        }
    }

    for name, keys in OBSERVER_FEATURE_SETS.items():
        x_tr = _extract_matrix(train_rows, keys)
        x_ca = _extract_matrix(cal_rows, keys)
        x_dv = _extract_matrix(dev_rows, keys)
        x_cf = _extract_matrix(confirm_rows, keys)
        sc = StandardScaler()
        x_tr_s = sc.fit_transform(x_tr)
        x_ca_s = sc.transform(x_ca)
        x_dv_s = sc.transform(x_dv)
        x_cf_s = sc.transform(x_cf)

        best_c = c_grid[0]
        best_temp = 1.0
        best_dev_brier = 1e9
        best_model: LogisticRegression | None = None
        if len(np.unique(y_tr)) < 2:
            p_dv_best = np.full(len(y_dv), base_rate, dtype=np.float64)
            p_cf_best = np.full(len(y_cf), base_rate, dtype=np.float64)
        else:
            for c_val in c_grid:
                clf = LogisticRegression(C=float(c_val), max_iter=1000, random_state=20261224)
                clf.fit(x_tr_s, y_tr)
                p_ca = clf.predict_proba(x_ca_s)[:, 1]
                temp = _fit_temperature_binary(p_ca, y_ca)
                p_dv = _apply_temperature_binary(clf.predict_proba(x_dv_s)[:, 1], temp)
                b_dv = float(np.mean((p_dv - y_dv) ** 2))
                if b_dv < best_dev_brier:
                    best_dev_brier = b_dv
                    best_c = float(c_val)
                    best_temp = float(temp)
                    best_model = clf
            assert best_model is not None
            p_dv_best = _apply_temperature_binary(best_model.predict_proba(x_dv_s)[:, 1], best_temp)
            p_cf_best = _apply_temperature_binary(best_model.predict_proba(x_cf_s)[:, 1], best_temp)

        preds_cf[name] = p_cf_best
        lat_key = "bpd_hook_ms" if "bpd" in name else "cheap_feat_ms"
        add_lat = round(
            sum(float(r.get(lat_key, 0.0)) for r in confirm_rows) / max(1, len(confirm_rows)), 3
        )
        results[name] = {
            "features": list(keys),
            "selected_c": best_c,
            "cal_temp": round(best_temp, 4),
            "dev": _metrics(y_dv, p_dv_best),
            "confirmation": _metrics(y_cf, p_cf_best),
            "added_latency_ms_mean": add_lat,
        }

    # Project-clustered paired bootstrap contrasts on `confirmation` ONLY!
    contrasts = {
        "bpd_vs_constant_rate": _clustered_paired_boot(
            y_cf, preds_cf["bpd_scalars"], preds_cf["constant_rate"], p_cf_projs, n_boot=n_boot
        ),
        "bpd_vs_logit_margin": _clustered_paired_boot(
            y_cf, preds_cf["bpd_scalars"], preds_cf["logit_margin"], p_cf_projs, n_boot=n_boot
        ),
        "bpd_vs_evidence_packet": _clustered_paired_boot(
            y_cf, preds_cf["bpd_scalars"], preds_cf["evidence_packet_features"], p_cf_projs, n_boot=n_boot
        ),
        "margin_plus_bpd_vs_logit_margin": _clustered_paired_boot(
            y_cf, preds_cf["margin_plus_bpd"], preds_cf["logit_margin"], p_cf_projs, n_boot=n_boot
        ),
        "margin_plus_bpd_vs_evidence_packet": _clustered_paired_boot(
            y_cf, preds_cf["margin_plus_bpd"], preds_cf["evidence_packet_features"], p_cf_projs, n_boot=n_boot
        ),
    }

    cf_pos_rate = float(np.mean(y_cf)) if len(y_cf) else 0.0
    non_ceiling = 0.15 <= cf_pos_rate <= 0.85 and len(np.unique(y_cf)) == 2
    bpd_beats_margin = (
        contrasts["margin_plus_bpd_vs_logit_margin"]["brier_ci95_cluster"][1] < 0.0
        and contrasts["margin_plus_bpd_vs_evidence_packet"]["brier_ci95_cluster"][1] < 0.0
    ) or (
        contrasts["margin_plus_bpd_vs_logit_margin"]["auroc_ci95_cluster"][0] > 0.0
        and contrasts["margin_plus_bpd_vs_evidence_packet"]["auroc_ci95_cluster"][0] > 0.0
    )
    return {
        "schema": "datagoblin.agonist_uce_02.bpd_observer_qualification.v1",
        "writes_enabled": WRITES_ENABLED,
        "in_decision_path": IN_DECISION_PATH,
        "permits_weight_edits": PERMITS_WEIGHT_EDITS,
        "theta_200m_npu_rerun": False,
        "theta_note": "Skipped 3.48s/window Theta-200M replay per UCE-02 protocol (no losing configuration rerun).",
        "split_sizes": {
            "train": len(y_tr),
            "cal": len(y_ca),
            "dev": len(y_dv),
            "confirmation": len(y_cf),
        },
        "confirmation_error_rate": round(cf_pos_rate, 4),
        "confirmation_non_ceiling": non_ceiling,
        "coverage": round(len(confirm_rows) / max(1, len(confirm_rows)), 4),
        "models": results,
        "confirmation_contrasts_cluster_boot": contrasts,
        "bpd_validated_over_cheap": bool(non_ceiling and bpd_beats_margin),
        "recommendation": (
            "bpd_read_only_validated_keep_outside_auth_path"
            if (non_ceiling and bpd_beats_margin)
            else "inconclusive_retain_simpler_baseline"
        ),
    }
