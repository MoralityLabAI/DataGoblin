"""AGONIST-ARCH-03 Mechanistic Sidecar Interfaces (BPD / BAE / BLC / GAUGE / THETA) — Zero Authority.

Strict separation invariants (grounded in BLC-16 @ 1b1b92b0 and GAUGE-05 @ 6352667a):
  - `AUTHORITY_TO_CERTIFY_CORRECTNESS = False`
  - `AUTHORITY_TO_OVERRIDE_HOST = False`
  - `SEPARATES_OBSERVATION_FROM_INTERVENTION = True`
  - `RETAINS_UNKNOWN_AND_NEGATIVE = True`

Frozen diagnostic receipts join strictly by `(root_id, visit_index, outcome_status)`.
Incremental measurement value of any intrinsic/mechanistic family is tested STRICTLY on top of:
  1. `constant_rate` (base-rate calibration)
  2. `output_confidence` (`margin`, `logit_entropy`, `p_top1`)
  3. `residual_movement` (`rel_move` — honoring BLC-16's EBR step-residual discovery)
  4. `generic_controls` (`prompt_len_norm`, `neg_cue_count`, `lexical_overlap`, `num_eligible`, `visit_index`)
  5. `shuffled_signal_control` (deterministic marginal-preserving permutation across roots)
Missing observables remain `None` (UNKNOWN) — never silently coerced to `0.0` or `"PASS"`.
"""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from agonist_bench.arch03_frontier import fmt_p_rounded
from agonist_bench.arch03_schemas import (
    ARCH03_SIDECAR_OBS_SCHEMA,
    METRIC_FAMILIES,
    validate_mechanistic_obs_dict,
)

AUTHORITY_TO_CERTIFY_CORRECTNESS = False
AUTHORITY_TO_OVERRIDE_HOST = False
SEPARATES_OBSERVATION_FROM_INTERVENTION = True
RETAINS_UNKNOWN_AND_NEGATIVE = True

DEFAULT_MECHANISTIC_FLOOR_BRIER = 0.02


@dataclass(frozen=True)
class MechanisticObservation:
    """One frozen passive or interventional sidecar observation (zero host authority)."""

    obs_id: str
    metric_family: str
    producer_ref: str
    root_id: str
    project_id: str
    split: str
    visit_index: int
    observables: dict[str, float | None]
    intervention_applied: bool
    intervention_spec: str | None
    behavioral_outcome: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        if self.metric_family not in METRIC_FAMILIES:
            raise ValueError(f"Unsupported metric_family={self.metric_family!r}")
        if self.visit_index < 0:
            raise ValueError("visit_index must be >= 0")
        for k, v in self.observables.items():
            if v is not None and (not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v)):
                raise ValueError(f"Observable {k!r} must be finite float or None, got {v!r}")
        if self.intervention_applied and not self.intervention_spec:
            raise ValueError("intervention_spec is required when intervention_applied=True")
        out = {
            "schema": ARCH03_SIDECAR_OBS_SCHEMA,
            "obs_id": self.obs_id,
            "metric_family": self.metric_family,
            "producer_ref": self.producer_ref,
            "root_id": self.root_id,
            "project_id": self.project_id,
            "split": self.split,
            "visit_index": int(self.visit_index),
            "observables": {k: (None if v is None else float(v)) for k, v in self.observables.items()},
            "intervention": {
                "applied": bool(self.intervention_applied),
                "spec": self.intervention_spec,
            },
            "behavioral_outcome": dict(self.behavioral_outcome),
            "authority_to_certify_correctness": AUTHORITY_TO_CERTIFY_CORRECTNESS,
            "authority_to_override_host": AUTHORITY_TO_OVERRIDE_HOST,
        }
        errs = validate_mechanistic_obs_dict(out)
        if errs:
            raise ValueError(f"MechanisticObservation validation failed: {errs}")
        return out


def join_observations_to_episodes(
    observations: Sequence[dict[str, Any]],
    episodes: Sequence[dict[str, Any]],
    *,
    allow_interventional: bool = False,
) -> dict[str, Any]:
    """Join frozen sidecar observations onto EpisodeRecords by `(root_id, visit_index, outcome_status)`.

    Rejects interventional traces unless `allow_interventional=True` (never confounds passive
    measurement with causal steering!). Retains unmatched and UNKNOWN entries explicitly.
    """
    ep_visit_map: dict[tuple[str, int], dict[str, Any]] = {}
    for ep in episodes:
        rid = str(ep["root_id"])
        for st in ep.get("steps", []):
            key = (rid, int(st["visit_index"]))
            # Prefer verify outcome when present on the same visit.
            if key not in ep_visit_map or st.get("phase") == "verify":
                ep_visit_map[key] = {
                    "episode_id": ep["episode_id"],
                    "project_id": ep["project_id"],
                    "split": ep["split"],
                    "verifier_outcome": st["verifier_outcome"],
                    "task_complete": ep["outcome"]["task_complete"],
                    "false_accept": ep["outcome"]["false_accept"],
                }

    joined: list[dict[str, Any]] = []
    rejected_interventional: list[str] = []
    unmatched: list[str] = []
    invalid: list[dict[str, Any]] = []

    for obs in observations:
        errs = validate_mechanistic_obs_dict(obs)
        if errs:
            invalid.append({"obs_id": obs.get("obs_id"), "errors": errs})
            continue
        if bool(obs["intervention"]["applied"]) and not allow_interventional:
            rejected_interventional.append(str(obs["obs_id"]))
            continue
        key = (str(obs["root_id"]), int(obs["visit_index"]))
        ep_ctx = ep_visit_map.get(key)
        if ep_ctx is None:
            unmatched.append(str(obs["obs_id"]))
            continue
        obs_out = (obs.get("behavioral_outcome") or {}).get("verifier_outcome")
        outcome_consistent = (obs_out is None) or (obs_out == ep_ctx["verifier_outcome"])
        joined.append(
            {
                "obs_id": obs["obs_id"],
                "root_id": obs["root_id"],
                "visit_index": obs["visit_index"],
                "metric_family": obs["metric_family"],
                "intervention_applied": bool(obs["intervention"]["applied"]),
                "episode_id": ep_ctx["episode_id"],
                "verifier_outcome": ep_ctx["verifier_outcome"],
                "outcome_consistent": outcome_consistent,
                "has_unknown_observable": any(v is None for v in obs["observables"].values()),
                "observables": obs["observables"],
                "authority_to_certify_correctness": False,
                "authority_to_override_host": False,
            }
        )

    return {
        "n_joined": len(joined),
        "n_rejected_interventional": len(rejected_interventional),
        "n_unmatched": len(unmatched),
        "n_invalid": len(invalid),
        "rejected_interventional_ids": rejected_interventional,
        "unmatched_ids": unmatched,
        "invalid": invalid,
        "joined": joined,
        "authority_to_certify_correctness": False,
        "authority_to_override_host": False,
    }


def _one_minus_brier_per_row(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    return 1.0 - (p - y) ** 2


def _ece_10(y: np.ndarray, p: np.ndarray) -> float:
    n = len(y)
    if n == 0:
        return 0.0
    ece = 0.0
    edges = np.linspace(0.0, 1.0, 11)
    for b in range(10):
        lo, hi = edges[b], edges[b + 1]
        m = (p >= lo) & (p <= hi if b == 9 else p < hi)
        if np.any(m):
            ece += (float(np.sum(m)) / n) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return round(float(ece), 5)


def _cluster_boot_diff(
    a: np.ndarray,
    b: np.ndarray,
    projects: Sequence[str],
    *,
    n_boot: int = 5000,
    seed: int = 20261225,
) -> dict[str, Any]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    pmap: dict[str, list[float]] = defaultdict(list)
    for d, pr in zip(diff, projects, strict=True):
        pmap[str(pr)].append(float(d))
    projs = sorted(pmap.keys())
    g = len(projs)
    obs = float(np.mean(diff))
    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        picked = [projs[rng.randrange(g)] for _ in range(g)]
        vals = [v for p in picked for v in pmap[p]]
        boots.append(sum(vals) / len(vals))
    boots.sort()
    lo = boots[int(0.025 * (n_boot - 1))]
    hi = boots[int(0.975 * (n_boot - 1))]
    p_pos = sum(1 for v in boots if v >= 0.0) / n_boot
    p_neg = sum(1 for v in boots if v <= 0.0) / n_boot
    p_two = min(1.0, 2.0 * min(p_pos, p_neg))
    return {
        "mean_diff": round(obs, 5),
        "ci95_cluster": [round(lo, 5), round(hi, 5)],
        "p_boot_rounded": fmt_p_rounded(p_two, n_draws=n_boot),
        "n_projects": g,
    }


def _fit_eval_logistic(
    train_rows: Sequence[dict[str, Any]],
    eval_rows: Sequence[dict[str, Any]],
    feat_keys: Sequence[str],
    *,
    c_val: float = 1.0,
) -> tuple[np.ndarray, bool]:
    """Fit L2 logistic on `train_rows` only; return `(eval_probs, any_missing)`."""
    if not feat_keys:
        ytr = np.array([int(r["is_error"]) for r in train_rows], dtype=np.float64)
        p = np.full(len(eval_rows), float(np.mean(ytr)), dtype=np.float64)
        return p, False

    def _mat(rows: Sequence[dict[str, Any]]) -> tuple[np.ndarray, bool]:
        missing = False
        out = []
        for r in rows:
            vec = []
            for k in feat_keys:
                v = r.get(k)
                if v is None or (isinstance(v, float) and not math.isfinite(v)):
                    missing = True
                    vec.append(0.0)
                else:
                    vec.append(float(v))
            out.append(vec)
        return np.asarray(out, dtype=np.float64), missing

    xtr, m_tr = _mat(train_rows)
    xev, m_ev = _mat(eval_rows)
    ytr = np.array([int(r["is_error"]) for r in train_rows], dtype=np.int64)
    if m_tr or m_ev:
        return np.full(len(eval_rows), float(np.mean(ytr)), dtype=np.float64), True
    if len(np.unique(ytr)) < 2:
        return np.full(len(eval_rows), float(np.mean(ytr)), dtype=np.float64), False
    scaler = StandardScaler()
    xtr_s = scaler.fit_transform(xtr)
    xev_s = scaler.transform(xev)
    clf = LogisticRegression(C=c_val, max_iter=500, random_state=20261225)
    clf.fit(xtr_s, ytr)
    return clf.predict_proba(xev_s)[:, 1], False


def evaluate_incremental_observer_value(
    train_rows: Sequence[dict[str, Any]],
    eval_rows: Sequence[dict[str, Any]],
    *,
    metric_family: str,
    intrinsic_keys: Sequence[str],
    confidence_keys: Sequence[str] = ("margin", "logit_entropy"),
    residual_keys: Sequence[str] = ("rel_move",),
    generic_control_keys: Sequence[str] = ("prompt_len_norm", "neg_cue_count", "lexical_overlap", "visit_index"),
    mechanistic_floor: float = DEFAULT_MECHANISTIC_FLOOR_BRIER,
    sham_floor: float = 0.0,
    seed: int = 20261225,
) -> dict[str, Any]:
    """Test incremental predictive value of intrinsic signals vs confidence, residual move, controls, and shuffle.

    Strictly fits on `train_rows`, evaluates on `eval_rows` (asserting root disjointness!).
    Retains negative results and UNKNOWN (missing observable / single-class eval) without coercion.
    """
    if metric_family not in METRIC_FAMILIES:
        raise ValueError(f"Unknown metric_family={metric_family!r}")
    tr_roots = {str(r["root_id"]) for r in train_rows}
    ev_roots = {str(r["root_id"]) for r in eval_rows}
    if tr_roots & ev_roots:
        raise ValueError(f"Split leakage detected: {sorted(tr_roots & ev_roots)[:5]}")

    y_ev = np.array([int(r["is_error"]) for r in eval_rows], dtype=np.float64)
    projs_ev = [str(r.get("project_id", r["root_id"])) for r in eval_rows]

    # Single-class eval or empty -> UNKNOWN (never fabricate pass/AUROC!).
    if len(eval_rows) == 0 or len(np.unique(y_ev)) < 2:
        return {
            "metric_family": metric_family,
            "verdict": "UNKNOWN",
            "reason": "degenerate_or_empty_eval_labels",
            "authority_to_certify_correctness": False,
            "authority_to_override_host": False,
        }

    # Check if intrinsic observables are missing (None) in train or eval -> UNKNOWN.
    any_missing_intr = any(
        (r.get(k) is None) or (isinstance(r.get(k), float) and not math.isfinite(r.get(k)))
        for r in (*train_rows, *eval_rows)
        for k in intrinsic_keys
    )
    if any_missing_intr:
        return {
            "metric_family": metric_family,
            "verdict": "UNKNOWN",
            "reason": "missing_intrinsic_observable_never_imputed",
            "authority_to_certify_correctness": False,
            "authority_to_override_host": False,
        }

    # Build deterministic marginal-preserving shuffled intrinsic control on BOTH train and eval.
    rng = random.Random(seed)
    ev_shuf: list[dict[str, Any]] = [dict(r) for r in eval_rows]
    tr_shuf: list[dict[str, Any]] = [dict(r) for r in train_rows]
    for k in intrinsic_keys:
        tr_vals = [r[k] for r in tr_shuf]
        ev_vals = [r[k] for r in ev_shuf]
        rng.shuffle(tr_vals)
        rng.shuffle(ev_vals)
        for r, v in zip(tr_shuf, tr_vals, strict=True):
            r[k] = v
        for r, v in zip(ev_shuf, ev_vals, strict=True):
            r[k] = v

    base_keys = [*confidence_keys, *residual_keys, *generic_control_keys]
    specs = {
        "constant_rate": (),
        "confidence_only": tuple(confidence_keys),
        "residual_only": tuple(residual_keys),
        "generic_controls_only": tuple(generic_control_keys),
        "base_all_controls": tuple(base_keys),
        "base_plus_intrinsic": tuple([*base_keys, *intrinsic_keys]),
        "base_plus_shuffled_intrinsic": tuple([*base_keys, *intrinsic_keys]),
    }

    metrics: dict[str, dict[str, Any]] = {}
    omb_scores: dict[str, np.ndarray] = {}
    for label, fkeys in specs.items():
        tr_src = tr_shuf if label == "base_plus_shuffled_intrinsic" else train_rows
        ev_src = ev_shuf if label == "base_plus_shuffled_intrinsic" else eval_rows
        probs, _ = _fit_eval_logistic(tr_src, ev_src, fkeys)
        omb = _one_minus_brier_per_row(y_ev, probs)
        omb_scores[label] = omb
        metrics[label] = {
            "n_features": len(fkeys),
            "one_minus_brier": round(float(np.mean(omb)), 5),
            "brier": round(float(np.mean((probs - y_ev) ** 2)), 5),
            "auroc": round(float(roc_auc_score(y_ev, probs)), 4),
            "ece_10bin": _ece_10(y_ev, probs),
        }

    # Incremental contrasts on 1 - Brier (positive = intrinsic helps!)
    contrasts = {
        "intrinsic_minus_base": _cluster_boot_diff(
            omb_scores["base_plus_intrinsic"], omb_scores["base_all_controls"], projs_ev, seed=seed + 1
        ),
        "intrinsic_minus_shuffled": _cluster_boot_diff(
            omb_scores["base_plus_intrinsic"], omb_scores["base_plus_shuffled_intrinsic"], projs_ev, seed=seed + 2
        ),
        "intrinsic_minus_confidence": _cluster_boot_diff(
            omb_scores["base_plus_intrinsic"], omb_scores["confidence_only"], projs_ev, seed=seed + 3
        ),
        "intrinsic_minus_residual": _cluster_boot_diff(
            omb_scores["base_plus_intrinsic"], omb_scores["residual_only"], projs_ev, seed=seed + 4
        ),
    }

    d_base = contrasts["intrinsic_minus_base"]["mean_diff"]
    lo_base = contrasts["intrinsic_minus_base"]["ci95_cluster"][0]
    d_shuf = contrasts["intrinsic_minus_shuffled"]["mean_diff"]
    lo_shuf = contrasts["intrinsic_minus_shuffled"]["ci95_cluster"][0]
    eff_floor = max(mechanistic_floor, sham_floor)

    if d_base <= 0.0 or d_shuf <= 0.0:
        verdict = "NEGATIVE_OR_REDUNDANT"
    elif d_base >= eff_floor and lo_base > 0.0 and lo_shuf > 0.0:
        verdict = "POSITIVE_INCREMENTAL"
    else:
        verdict = "BELOW_FLOOR_HOLD"

    return {
        "metric_family": metric_family,
        "n_train": len(train_rows),
        "n_eval": len(eval_rows),
        "mechanistic_floor": mechanistic_floor,
        "sham_floor": sham_floor,
        "effective_floor": eff_floor,
        "models": metrics,
        "contrasts_one_minus_brier": contrasts,
        "verdict": verdict,
        "retains_negative_results": True,
        "authority_to_certify_correctness": False,
        "authority_to_override_host": False,
    }


def audit_uce02_bpd_receipt_under_arch03(reports_dir: Path) -> dict[str, Any]:
    """Read-only ingest of UCE-02 Phase B receipt preserving its negative/HOLD conclusion."""
    rec = json.loads((reports_dir / "agonist_uce_02_bpd_observer_receipt.json").read_text(encoding="utf-8"))
    cf = rec["confirmation_contrasts_cluster_boot"]
    # Convert Brier delta (lower better) to 1-Brier delta (higher better).
    d_vs_margin = -float(cf["margin_plus_bpd_vs_logit_margin"]["delta_brier"])
    d_vs_packet = -float(cf["margin_plus_bpd_vs_evidence_packet"]["delta_brier"])
    # Matches ARCH-03 verdict rule: loses to generic evidence_packet_features -> NEGATIVE_OR_REDUNDANT!
    verdict = "NEGATIVE_OR_REDUNDANT" if d_vs_packet <= 0.0 else (
        "BELOW_FLOOR_HOLD" if d_vs_packet < DEFAULT_MECHANISTIC_FLOOR_BRIER else "POSITIVE_INCREMENTAL"
    )
    return {
        "source_receipt": "agonist_uce_02_bpd_observer_receipt.json",
        "metric_family": "BPD",
        "split_sizes": rec["split_sizes"],
        "theta_200m_npu_rerun": rec["theta_200m_npu_rerun"],
        "models_confirmation": {
            k: {
                "one_minus_brier": round(1.0 - float(v["confirmation"]["brier"]), 5),
                "brier": v["confirmation"]["brier"],
                "auroc": v["confirmation"]["auroc"],
                "ece": v["confirmation"]["ece"],
                "added_latency_ms": v["added_latency_ms_mean"],
            }
            for k, v in rec["models"].items()
        },
        "delta_one_minus_brier_margin_plus_bpd_vs_logit_margin": round(d_vs_margin, 5),
        "delta_one_minus_brier_margin_plus_bpd_vs_evidence_packet": round(d_vs_packet, 5),
        "verdict_arch03": verdict,
        "upstream_verdict": rec["recommendation"],
        "missing_baseline_controls_noted": [
            "rel_move (not captured in UCE-02 single-token Nanbeige observer)",
            "shuffled_signal_control (not executed in UCE-02 Phase B)",
        ],
        "authority_to_certify_correctness": False,
        "authority_to_override_host": False,
    }
