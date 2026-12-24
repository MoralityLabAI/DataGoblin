"""Read-Only Theta Triad Observer & Within-Family Incremental Calibration Evaluator.

Pinned prior research (explicitly NON-CAUSAL, read-only!):
- `MoralityLabAI/BPD@2f8ea2cc` (`research/bpd_foundations/nan_theta02`: Loop-0/Loop-1 BPD
  conflict atlas `L21.mlp.down_proj`, `L14`, and Theta-1B weight-space priors).
- `MoralityLabAI/BPD` `nan_theta03` (Phase C proved `Theta-1B` captures only random-chance
  out-of-sample gradient energy `0.12-0.73%` vs `0.14-0.52%` random — NEVER assume Theta
  signals are causal or permit independent model changes!).
- `patrickdugan/Dexys-NPU-Runners` `models/theta` (`theta-200m-npu` 0.16 GB, `theta-1b-npu` 0.66 GB,
  live on AMD Ryzen AI XDNA2 NPU, 0 MiB GPU VRAM, 17/17 and 33/33 `DeliHookBus` sites).

Hard invariants:
- `WRITES_ENABLED = False`
- `IN_DECISION_PATH = False`
- `PERMITS_WEIGHT_EDITS = False`
- Evaluates `no_theta`, `matched_cheap`, and `theta_read_only` strictly **within the same
  task family** using project-held-out LOPO folds, reporting AUROC, AUPRC, Brier, ECE (10-bin),
  and 2,000-draw paired bootstrap 95% CIs (never pooled AUROC alone!).
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

THETA_PINS: dict[str, str] = {
    "bpd_nan_theta02_commit": "2f8ea2cc",
    "bpd_pr438_head": "121c45c20997e2399823d5e7a5024aa7eb5b7a16",
    "bpd_nan_theta03_finding": (
        "Phase C: Theta-1B captures 0.12-0.73% out-of-sample gradient energy vs 0.14-0.52% random "
        "(read-only observation only; zero causal steering claim)."
    ),
    "theta_npu_model": "theta-200m-npu (XDNA2, 0 MiB GPU VRAM)",
}

WRITES_ENABLED = False
IN_DECISION_PATH = False
PERMITS_WEIGHT_EDITS = False


def assert_read_only_observer() -> None:
    if WRITES_ENABLED or IN_DECISION_PATH or PERMITS_WEIGHT_EDITS:
        raise RuntimeError("Theta observer must remain strictly read-only.")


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


def _lopo_predict(
    x: np.ndarray,
    y: np.ndarray,
    groups: Sequence[str],
    *,
    c_reg: float = 0.5,
) -> np.ndarray:
    preds = np.full(len(y), float(np.mean(y)), dtype=np.float64)
    uniq_g = sorted(set(groups))
    g_arr = np.array(list(groups))
    if len(uniq_g) < 2:
        return preds
    for g in uniq_g:
        va = g_arr == g
        tr = ~va
        if len(np.unique(y[tr])) < 2:
            preds[va] = float(np.mean(y[tr]))
            continue
        sc = StandardScaler()
        x_tr = sc.fit_transform(x[tr])
        x_va = sc.transform(x[va])
        clf = LogisticRegression(C=c_reg, max_iter=500, random_state=20261223)
        clf.fit(x_tr, y[tr])
        preds[va] = clf.predict_proba(x_va)[:, 1]
    return np.clip(preds, 1e-6, 1.0 - 1e-6)


def _paired_boot_ci(
    y: np.ndarray,
    p_base: np.ndarray,
    p_cand: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 20261223,
) -> dict[str, Any]:
    rng = random.Random(seed)
    n = len(y)
    if n < 4 or len(np.unique(y)) < 2:
        return {"delta_auroc": 0.0, "auroc_ci95": [0.0, 0.0], "delta_brier": 0.0, "brier_ci95": [0.0, 0.0]}
    b_base = (p_base - y) ** 2
    b_cand = (p_cand - y) ** 2
    obs_db = float(np.mean(b_cand - b_base))
    obs_da = float(roc_auc_score(y, p_cand) - roc_auc_score(y, p_base))
    d_aucs: list[float] = []
    d_brs: list[float] = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        d_aucs.append(float(roc_auc_score(yb, p_cand[idx]) - roc_auc_score(yb, p_base[idx])))
        d_brs.append(float(np.mean(b_cand[idx] - b_base[idx])))
    d_aucs.sort()
    d_brs.sort()

    def _q(arr: list[float], q: float) -> float:
        return round(arr[min(len(arr) - 1, max(0, int(q * (len(arr) - 1))))], 4) if arr else 0.0

    return {
        "delta_auroc": round(obs_da, 4),
        "auroc_ci95": [_q(d_aucs, 0.025), _q(d_aucs, 0.975)],
        "delta_brier": round(obs_db, 5),
        "brier_ci95": [_q(d_brs, 0.025), _q(d_brs, 0.975)],
    }


def _metrics(y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    has_both = len(np.unique(y)) == 2
    return {
        "n": len(y),
        "pos_rate": round(float(np.mean(y)), 4) if len(y) else 0.0,
        "auroc": round(float(roc_auc_score(y, p)), 4) if has_both else None,
        "auprc": round(float(average_precision_score(y, p)), 4) if has_both else None,
        "brier": round(float(np.mean((p - y) ** 2)), 5) if len(y) else None,
        "ece": _ece_binary(p, y),
    }


def evaluate_theta_triad_within_family(
    records: Sequence[dict[str, Any]],
    *,
    base_keys: Sequence[str] = ("margin", "tfidf_score", "uce_score"),
    cheap_keys: Sequence[str] = ("prompt_len_norm", "neg_cue_count", "logit_entropy", "lexical_overlap"),
    theta_keys: Sequence[str] = ("theta_latent_l2", "theta_latent_std", "theta_latent_cos_mean", "theta_top_ratio"),
    bpd_keys: Sequence[str] = ("bpd_l21_delta", "bpd_l14_delta", "bpd_cos01", "bpd_rms_jump"),
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Compare `base` (no-Theta) vs `base+cheap` vs `base+theta` vs `base+bpd` **within each family**."""
    assert_read_only_observer()

    def _run_slice(sub: Sequence[dict[str, Any]]) -> dict[str, Any]:
        y = np.array([int(r["is_error"]) for r in sub], dtype=np.int64)
        groups = [str(r["project"]) for r in sub]
        if len(y) < 8 or len(np.unique(y)) < 2 or len(set(groups)) < 2:
            return {"status": "insufficient_variation", "n": len(y), "pos": int(np.sum(y))}

        def _mat(keys: Sequence[str]) -> np.ndarray:
            return np.array(
                [[float(r.get(k, 0.0) if math.isfinite(float(r.get(k, 0.0))) else 0.0) for k in keys] for r in sub],
                dtype=np.float64,
            )

        xb = _mat(base_keys)
        xc = np.hstack([xb, _mat(cheap_keys)])
        xt = np.hstack([xb, _mat(theta_keys)])
        xbt = np.hstack([xb, _mat(bpd_keys)])
        xct = np.hstack([xc, _mat(theta_keys)])

        pb = _lopo_predict(xb, y, groups)
        pc = _lopo_predict(xc, y, groups)
        pt = _lopo_predict(xt, y, groups)
        pbt = _lopo_predict(xbt, y, groups)
        pct = _lopo_predict(xct, y, groups)

        ci_t_vs_b = _paired_boot_ci(y, pb, pt, n_boot=n_boot)
        ci_t_vs_c = _paired_boot_ci(y, pc, pt, n_boot=n_boot)
        ci_bpd_vs_b = _paired_boot_ci(y, pb, pbt, n_boot=n_boot)
        ci_c_vs_b = _paired_boot_ci(y, pb, pc, n_boot=n_boot)

        theta_validated = (ci_t_vs_b["auroc_ci95"][0] > 0.0 and ci_t_vs_c["auroc_ci95"][0] > 0.0) or (
            ci_t_vs_b["brier_ci95"][1] < 0.0 and ci_t_vs_c["brier_ci95"][1] < 0.0
        )
        return {
            "status": "evaluated",
            "n_projects": len(set(groups)),
            "arms": {
                "no_theta_base": _metrics(y, pb),
                "base_plus_matched_cheap": _metrics(y, pc),
                "base_plus_theta_npu": _metrics(y, pt),
                "base_plus_bpd_cross_visit": _metrics(y, pbt),
                "base_plus_cheap_plus_theta": _metrics(y, pct),
            },
            "contrasts": {
                "cheap_vs_base": ci_c_vs_b,
                "theta_vs_base": ci_t_vs_b,
                "theta_vs_cheap": ci_t_vs_c,
                "bpd_vs_base": ci_bpd_vs_b,
            },
            "theta_adds_validated_value": bool(theta_validated),
        }

    by_fam: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_fam.setdefault(str(r["skill_family"]), []).append(r)

    family_results = {fam: _run_slice(rows) for fam, rows in sorted(by_fam.items())}
    pooled_confounded = _run_slice(records)
    any_validated = any(
        bool(v.get("theta_adds_validated_value")) for v in family_results.values() if v.get("status") == "evaluated"
    )
    return {
        "schema": "datagoblin.agonist_uce_01.theta_observer_audit.v1",
        "pins": dict(THETA_PINS),
        "writes_enabled": WRITES_ENABLED,
        "in_decision_path": IN_DECISION_PATH,
        "permits_weight_edits": PERMITS_WEIGHT_EDITS,
        "within_family_lopo": family_results,
        "pooled_reference_confound_warning": pooled_confounded,
        "recommendation": (
            "theta_validated_keep_read_only" if any_validated else "theta_no_validated_gain_keep_simpler_sidecar"
        ),
    }
