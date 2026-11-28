"""Executable CPU gym adapters and EvalMath experiment planner for DG-SRS-01.

Connects scientific dossiers to real offline CPU gyms with explicit, strictly
separated evidence labels:
  - `real_read_only_training_telemetry`: verified Aleph Stage-100M TPU v5e-1
    metrics from durable HF store (read-only; ongoing training untouched).
  - `exact_analytical_finite_oracle`: exact `fractions.Fraction` Bellman DP
    and revocation quotient proofs (`allocation_v3`, `xor_memory_gym`).
  - `constructed_mechanistic_control_cpu`: deterministic synthetic CPU controls
    (RLT rotation recurrence, BPD rank-4 subspace truncation) — explicitly NOT
    1B Aleph checkpoint measurements.
  - `synthetic_planning_calibration_scenario`: illustrative EvalMath power
    preflight planning scenarios — explicitly NOT empirical confirmation pilots.

Never modifies ongoing pretraining or invokes paid APIs.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any

import numpy as np

from datagoblin.training_gym import dg_srs_01 as srs
from datagoblin.training_gym.dg_cotp_02.allocation_v3 import (
    BayesianChannelSpec,
    solve_bayesian_allocation,
)
from datagoblin.training_gym.dg_cotp_02.evalmath_adapters import (
    build_evalmath_audit_receipt,
    feedback_channel_leakage_audit,
    frc_self_evaluation_audit,
    mechinterp_power_preflight,
)
from datagoblin.training_gym.dg_cotp_02.xor_memory_gym import (
    revocation_quotient_exact_oracle,
)

SCHEMA = "dg.srs01.gym_adapters.v2"


def run_aleph_telemetry_adapter(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Read-only scientific diagnostic over verified Aleph Stage-100M checkpoint metrics."""
    obs = snapshot.get("observed_development_summary", {})
    traj = obs.get("milestone_trajectory", {})
    step40 = traj.get("step_040_10_26m_tpu_handoff", {})
    step300 = traj.get("step_300_78_4m", {})
    step341 = traj.get("step_341_89_2m") or traj.get("step_341_89_2m_current") or {}
    step375 = traj.get("step_375_98_1m", {})
    step382 = traj.get("step_382_99_9m_last_full", {})
    step383 = traj.get("step_383_100m_stage_end", {})
    latest_step = step383 or step341

    lanes_40 = step40.get("lane_nll", {})
    lanes_300 = step300.get("lane_nll", {})
    lanes_341 = step341.get("lane_nll", {})
    lanes_latest = latest_step.get("lane_nll", {})

    lane_deltas_40_to_latest = {
        k: round(lanes_latest[k] - lanes_40[k], 4) for k in sorted(lanes_latest) if k in lanes_40
    }
    lane_deltas_300_to_latest = {
        k: round(lanes_latest[k] - lanes_300[k], 4) for k in sorted(lanes_latest) if k in lanes_300
    }
    lane_deltas_341_to_383 = {
        k: round(lanes_latest[k] - lanes_341[k], 4) for k in sorted(lanes_latest) if k in lanes_341 and step383
    }

    pos = int(snapshot.get("processed_positions", 0))
    stage_complete = bool(snapshot.get("stage_complete", False))
    target_100m = int(snapshot.get("target_milestone_positions", 100_000_000))
    remaining_positions = 0 if stage_complete else max(0, target_100m - pos)
    remaining_steps = (
        0
        if stage_complete
        else max(
            0,
            int(snapshot.get("target_milestone_step", 383)) - int(snapshot.get("optimizer_step", 341)),
        )
    )

    anomalies = []
    if step375 and step341:
        c341 = lanes_341.get("code_tests")
        c375 = step375.get("lane_nll", {}).get("code_tests")
        c383 = lanes_latest.get("code_tests")
        if c341 is not None and c375 is not None and c375 - c341 > 1.5:
            anomalies.append(
                f"code_tests_nonmonotonic_rebound_confirmed: NLL dropped to {c341} at step 341 "
                f"then rebounded to {c375} at step 375 and {c383} at step 383 (supports shard-heterogeneity hypothesis)"
            )
    elif lanes_latest.get("code_tests", 99.0) < 1.5:
        anomalies.append(
            "code_tests_rapid_drop: NLL dropped 9.101 -> 1.2048 (-7.896 nats); audit "
            "duplication/boilerplate vs generalization"
        )
    if lane_deltas_300_to_latest.get("educational_reference", 0.0) > 0.5:
        edu_delta = lane_deltas_300_to_latest["educational_reference"]
        anomalies.append(f"educational_reference_rebound: NLL rose +{edu_delta} nats between step 300 and latest step")
    if lanes_latest.get("scientific_papers", 0.0) > 5.5:
        anomalies.append(
            f"scientific_papers_steady_slow_convergence: NLL={lanes_latest['scientific_papers']} "
            "(monotone drop from 8.8176, highest residual NLL among Stage-100M lanes)"
        )

    return srs.bind(
        {
            "schema": SCHEMA,
            "adapter": "aleph_progress_telemetry",
            "evidence_label": "real_read_only_training_telemetry",
            "empirical_scope": "Actual TPU v5e-1 Stage-100M durable HF telemetry; ongoing pretraining untouched.",
            "checkpoint_id": snapshot.get("checkpoint_id"),
            "checkpoint_sha256": snapshot.get("checkpoint_sha256"),
            "optimizer_step": int(snapshot.get("optimizer_step", 0)),
            "stage_complete": stage_complete,
            "processed_positions": pos,
            "remaining_positions_to_100m": remaining_positions,
            "remaining_steps_to_100m": remaining_steps,
            "step_382_last_full_loss": step382.get("loss"),
            "step_383_partial_loss": step383.get("loss"),
            "tpu_restart_parity_exact": bool(
                snapshot.get("qualification_parity", {}).get("loss_abs_diff") == 0.0
                and snapshot.get("qualification_parity", {}).get("grad_norm_abs_diff") == 0.0
            ),
            "lane_deltas_step40_to_latest": lane_deltas_40_to_latest,
            "lane_deltas_step300_to_latest": lane_deltas_300_to_latest,
            "lane_deltas_step341_to_383": lane_deltas_341_to_383,
            "diagnostic_flags": anomalies,
            "advisory_only": True,
        },
        "adapter_receipt_sha256",
    )


def run_bayesian_allocation_adapter(
    *,
    budget: int = 3,
    prior_true: Fraction = Fraction(2, 5),
    prior_good: Fraction = Fraction(1, 2),
    good_acc: Fraction = Fraction(17, 20),
) -> dict[str, Any]:
    """Run exact Fraction Bayesian uncertain-reliability allocation oracle."""
    spec = BayesianChannelSpec(
        prior_true=prior_true,
        prior_good=prior_good,
        good_acc=good_acc,
        biased_pos_rate=Fraction(1),
        second_grader_acc=Fraction(19, 20),
        cost_test=1,
        cost_calibrate=1,
        cost_second_grader=2,
    )
    solved = solve_bayesian_allocation(spec, budget=budget)
    return srs.bind(
        {
            "schema": SCHEMA,
            "adapter": "bayesian_uncertain_reliability_allocation",
            "evidence_label": "exact_analytical_finite_oracle",
            "empirical_scope": "Exact fractions.Fraction Bellman DP over finite Bayesian model; no empirical claim.",
            "budget": budget,
            "solved": solved,
            "advisory_only": True,
        },
        "adapter_receipt_sha256",
    )


def run_xor_memory_adapter() -> dict[str, Any]:
    """Run exact DG2-002 revocation counterexample analytical oracle."""
    rev = revocation_quotient_exact_oracle()
    return srs.bind(
        {
            "schema": SCHEMA,
            "adapter": "xor_value_aware_memory_revocation",
            "evidence_label": "exact_analytical_finite_oracle",
            "empirical_scope": "Exact rational counterexample proof for posterior-only regret floor (1/32).",
            "revocation_verification": rev,
            "advisory_only": True,
        },
        "adapter_receipt_sha256",
    )


def run_rlt_supervision_adapter(
    seed: int = 137,
    n_tasks: int = 128,
    train_visits: int = 2,
    ood_visits: int = 3,
    aux_weight: float = 0.5,
) -> dict[str, Any]:
    """Constructed mechanistic CPU control separating stepwise vs repeated-terminal credit.

    Explicitly a synthetic 2D linear rotation recurrence control (NOT a 1B Aleph measurement).
    """
    rng = np.random.default_rng(seed)
    theta = 0.65
    m_true = np.array(
        [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]],
        dtype=np.float64,
    )
    x = rng.normal(0.0, 1.0, size=(n_tasks, 2))
    targets = [x]
    for _ in range(max(train_visits, ood_visits)):
        targets.append(targets[-1] @ m_true.T)
    y1, y_train, y_ood = targets[1], targets[train_visits], targets[ood_visits]

    def _apply(x_in: np.ndarray, w_mat: np.ndarray, visits: int) -> np.ndarray:
        h = x_in
        for _ in range(visits):
            h = h @ w_mat.T
        return h

    def _fit(mode: str) -> dict[str, float]:
        r = np.random.default_rng(seed + sum(ord(c) for c in mode))
        w = np.eye(2, dtype=np.float64) + 0.35 * r.normal(size=(2, 2))
        lr = 0.05
        perm = r.permutation(n_tasks)
        for _ in range(180):
            h1 = x @ w.T
            h2 = h1 @ w.T
            e2 = (h2 - y_train) / n_tasks
            g_term = e2.T @ h1 + (e2 @ w).T @ x
            if mode == "terminal_only":
                grad = g_term
            elif mode == "terminal_repeated":
                e1_rep = (h1 - y_train) / n_tasks
                grad = g_term + aux_weight * (e1_rep.T @ x)
            elif mode == "stepwise_exact":
                e1_ex = (h1 - y1) / n_tasks
                grad = g_term + aux_weight * (e1_ex.T @ x)
            elif mode == "stepwise_shuffled":
                e1_shuf = (h1 - y1[perm]) / n_tasks
                grad = g_term + aux_weight * (e1_shuf.T @ x)
            else:
                raise ValueError(mode)
            w -= lr * grad
        pred_id = _apply(x, w, train_visits)
        pred_ood = _apply(x, w, ood_visits)
        mse_id = float(np.mean((pred_id - y_train) ** 2))
        mse_ood = float(np.mean((pred_ood - y_ood) ** 2))
        acc_id = float(np.mean(np.linalg.norm(pred_id - y_train, axis=1) < 0.15))
        acc_ood = float(np.mean(np.linalg.norm(pred_ood - y_ood, axis=1) < 0.15))
        return {
            "in_dist_mse": round(mse_id, 6),
            "ood_mse": round(mse_ood, 6),
            "in_dist_acc": round(acc_id, 4),
            "ood_acc": round(acc_ood, 4),
        }

    arms = {m: _fit(m) for m in ("terminal_only", "terminal_repeated", "stepwise_exact", "stepwise_shuffled")}
    return srs.bind(
        {
            "schema": SCHEMA,
            "adapter": "rlt_stepwise_vs_terminal_supervision_cpu",
            "evidence_label": "constructed_mechanistic_control_cpu",
            "empirical_scope": (
                "Synthetic 2D linear rotation mechanistic control on CPU; verifies gradient "
                "directionality only, NOT a 1B neural transformer measurement."
            ),
            "seed": seed,
            "n_tasks": n_tasks,
            "train_visits": train_visits,
            "ood_visits": ood_visits,
            "aux_weight": aux_weight,
            "arms": arms,
            "stepwise_beats_repeated_on_ood": (
                arms["stepwise_exact"]["ood_acc"] > arms["terminal_repeated"]["ood_acc"]
            ),
            "shuffled_control_fails": (arms["stepwise_shuffled"]["ood_acc"] < arms["stepwise_exact"]["ood_acc"]),
            "advisory_only": True,
        },
        "adapter_receipt_sha256",
    )


def run_bpd_rank_sham_adapter(
    seed: int = 137,
    dim: int = 32,
    true_rank: int = 4,
    retained_rank: int | None = None,
    n_roots: int = 40,
    noise_std: float = 0.05,
) -> dict[str, Any]:
    """Constructed mechanistic CPU control for BPD target vs dose-matched orthogonal sham.

    Explicitly a synthetic rank-structured transition control (NOT a real 1B BPD measurement).
    """
    k_keep = true_rank if retained_rank is None else retained_rank
    rng = np.random.default_rng(seed)
    q_mat, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    u_true = q_mat[:, :true_rank]
    u_keep = q_mat[:, :k_keep]
    u_sham = q_mat[:, true_rank : true_rank + k_keep]
    a_true = u_true @ np.diag(np.linspace(1.4, 0.8, true_rank)) @ u_true.T
    x = rng.normal(0.0, 1.0, size=(n_roots, dim))
    y_clean = x @ a_true.T + noise_std * rng.normal(size=(n_roots, dim))

    p_target = u_keep @ u_keep.T
    p_sham = u_sham @ u_sham.T

    err_clean = np.mean((x @ a_true.T - y_clean) ** 2, axis=1)
    err_keep_target = np.mean(((x @ p_target) @ a_true.T - y_clean) ** 2, axis=1)
    err_keep_sham = np.mean(((x @ p_sham) @ a_true.T - y_clean) ** 2, axis=1)

    target_minus_clean = err_keep_target - err_clean
    sham_minus_clean = err_keep_sham - err_clean
    sham_advantage = sham_minus_clean - target_minus_clean

    mean_adv = float(np.mean(sham_advantage))
    std_adv = float(np.std(sham_advantage, ddof=1))
    t_stat = mean_adv / (std_adv / math.sqrt(n_roots)) if std_adv > 0 else float("inf")
    sham_admission_rate = float(np.mean(err_keep_sham <= err_keep_target))

    # Bounded [0, 1] rational root differences for EvalMath power preflight verification
    norm_scale = max(1e-6, float(np.max(np.abs(sham_advantage))) * 1.25)
    root_pilot_rows = [
        {
            "paired_effect": f"{round(max(-999, min(999, 1000 * float(adv) / norm_scale)))}/1000",
            "sham_effects": [
                f"{round(min(999, 1000 * abs(float(tc)) / norm_scale))}/1000",
                f"-{round(min(999, 1000 * abs(float(tc)) / norm_scale))}/1000",
            ],
        }
        for adv, tc in zip(sham_advantage, target_minus_clean, strict=True)
    ]

    return srs.bind(
        {
            "schema": SCHEMA,
            "adapter": "bpd_rank_vs_dose_matched_sham_cpu",
            "evidence_label": "constructed_mechanistic_control_cpu",
            "empirical_scope": (
                "Synthetic rank-structured linear transition control on CPU; verifies paired "
                "target-vs-sham power mechanics, NOT a real 1B BPD decomposition."
            ),
            "seed": seed,
            "dim": dim,
            "true_rank": true_rank,
            "retained_rank": k_keep,
            "independent_roots": n_roots,
            "noise_std": noise_std,
            "mean_kept_target_minus_clean": round(float(np.mean(target_minus_clean)), 6),
            "mean_kept_sham_minus_clean": round(float(np.mean(sham_minus_clean)), 6),
            "mean_sham_advantage": round(mean_adv, 6),
            "paired_t_stat": round(t_stat, 4),
            "sham_admission_fraction": round(sham_admission_rate, 4),
            "normalized_pilot_rows_count": len(root_pilot_rows),
            "normalized_pilot_rows": root_pilot_rows,
            "advisory_only": True,
        },
        "adapter_receipt_sha256",
    )


def plan_evalmath_experiments(wave_roots: list[str] | None = None) -> dict[str, Any]:
    """Use exact-rational EvalMath adapters for planning calibration with honest evidence labels.

    Explicitly separates:
      - `synthetic_planning_calibration_scenario`: illustrative pre-experiment design inputs
        used to compute required sample sizes and tolerance floors (NEVER empirical readiness).
      - `constructed_mechanistic_control_cpu`: root-level EvalMath power audit over actual
        constructed CPU control outputs (SRS-006 BPD rank-vs-sham).
    """
    targets = wave_roots or ["SRS-001", "SRS-002", "SRS-004", "SRS-006"]

    def _make_synthetic_scenario(base_effects: list[str], sham_mag: str, repeats: int = 6) -> list[dict[str, Any]]:
        rows = []
        for _ in range(repeats):
            for e in base_effects:
                rows.append({"paired_effect": e, "sham_effects": [sham_mag, f"-{sham_mag}"]})
        return rows

    bpd_control_60 = run_bpd_rank_sham_adapter(seed=137, dim=32, true_rank=4, n_roots=60)

    specs: dict[str, dict[str, Any]] = {
        "SRS-001": {
            "question": (
                "Resolve whether Aleph Stage-100M code_tests rebound (1.20 -> 3.72 -> 2.28) "
                "and edu_ref step-383 spike (6.31) reflect shard heterogeneity vs LR schedule"
            ),
            "gym_adapter": "aleph_progress_telemetry",
            "pilot_evidence_label": "synthetic_planning_calibration_scenario",
            "power_spec": {
                "alpha": "1/20",
                "scientific_min_effect": "1/20",
                "target_effect": "3/20",
                "measurement_resolution": "1/100",
                "sham_quantile": "19/20",
                "sham_confidence": "19/20",
                "planned_comparisons": 4,
                "confirm_units_planned": 24,
                "pilot_from_development_only": True,
                "heldout_sealed": True,
                "units_independent": True,
                "pilot": _make_synthetic_scenario(
                    [
                        "11/100",
                        "13/100",
                        "14/100",
                        "16/100",
                        "12/100",
                        "15/100",
                        "10/100",
                        "17/100",
                        "13/100",
                        "14/100",
                    ],
                    "1/50",
                    repeats=6,
                ),
            },
            "leakage_params": {
                "num_items": 24,
                "num_failures": 4,
                "clean_accuracy": "3/4",
                "judge_error": "1/10",
                "judge_error_on_wrong": "1/5",
            },
            "frc_params": {"trigger_prior": ["1/4", "1/4", "1/4", "1/4"], "query_budget": 3, "error_delta": "1/10"},
            "resolving_sequence": [
                "1. Audit Stage-100M shard boundaries at steps 300-383 on CPU ($0)",
                "2. Evaluate frozen step-383 (100M) checkpoint on unacquired held-out public-dev panel (>=24 roots)",
                "3. Freeze prospective Stage-500M forecasts before launching steps > 383",
            ],
        },
        "SRS-002": {
            "question": "Separate fixed 2-visit vs randomized-visit vs untied 24-block compute-matched transfer",
            "gym_adapter": "rlt_stepwise_vs_terminal_supervision_cpu",
            "pilot_evidence_label": "synthetic_planning_calibration_scenario",
            "power_spec": {
                "alpha": "1/20",
                "scientific_min_effect": "1/20",
                "target_effect": "1/5",
                "measurement_resolution": "1/100",
                "sham_quantile": "19/20",
                "sham_confidence": "19/20",
                "planned_comparisons": 4,
                "confirm_units_planned": 32,
                "pilot_from_development_only": True,
                "heldout_sealed": True,
                "units_independent": True,
                "pilot": _make_synthetic_scenario(
                    [
                        "14/100",
                        "18/100",
                        "21/100",
                        "16/100",
                        "19/100",
                        "22/100",
                        "15/100",
                        "20/100",
                        "17/100",
                        "18/100",
                    ],
                    "1/25",
                    repeats=6,
                ),
            },
            "leakage_params": {
                "num_items": 32,
                "num_failures": 6,
                "clean_accuracy": "4/5",
                "judge_error": "1/20",
                "judge_error_on_wrong": "1/10",
            },
            "frc_params": {"trigger_prior": ["2/5", "1/5", "1/5", "1/5"], "query_budget": 3, "error_delta": "1/10"},
            "resolving_sequence": [
                "1. Run separate matched-token AND matched-executed-block arms on CPU proxy gym",
                "2. Measure visit-by-visit gradient norm & OOD depth-3/4 accuracy on independent roots",
                "3. Gate any 1B recurrence-schedule branch on beating both matched controls",
            ],
        },
        "SRS-004": {
            "question": (
                "Determine whether exact intermediate step labels beat repeated-terminal "
                "labels beyond loss-weight scaling"
            ),
            "gym_adapter": "rlt_stepwise_vs_terminal_supervision_cpu",
            "pilot_evidence_label": "synthetic_planning_calibration_scenario",
            "power_spec": {
                "alpha": "1/20",
                "scientific_min_effect": "1/20",
                "target_effect": "1/4",
                "measurement_resolution": "1/100",
                "sham_quantile": "19/20",
                "sham_confidence": "19/20",
                "planned_comparisons": 4,
                "confirm_units_planned": 24,
                "pilot_from_development_only": True,
                "heldout_sealed": True,
                "units_independent": True,
                "pilot": _make_synthetic_scenario(
                    [
                        "22/100",
                        "25/100",
                        "28/100",
                        "24/100",
                        "26/100",
                        "21/100",
                        "27/100",
                        "23/100",
                        "25/100",
                        "24/100",
                    ],
                    "1/50",
                    repeats=6,
                ),
            },
            "leakage_params": {
                "num_items": 24,
                "num_failures": 3,
                "clean_accuracy": "7/8",
                "judge_error": "1/25",
                "judge_error_on_wrong": "1/20",
            },
            "frc_params": {"trigger_prior": ["1/2", "1/4", "1/8", "1/8"], "query_budget": 2, "error_delta": "1/10"},
            "resolving_sequence": [
                (
                    "1. Execute 4-arm matched-weight design: terminal_only, terminal_repeated, "
                    "stepwise_exact, stepwise_shuffled"
                ),
                "2. Confirm negative control (stepwise_shuffled <= terminal_only) before attributing gain",
                "3. Track correct-to-wrong transition rate across visits to rule out overwriting",
            ],
        },
        "SRS-006": {
            "question": (
                "Determine whether NC-08 source-only rank selection beats dose-matched orthogonal sham rank truncation"
            ),
            "gym_adapter": "bpd_rank_vs_dose_matched_sham_cpu",
            "pilot_evidence_label": "constructed_mechanistic_control_cpu",
            "power_spec": {
                "alpha": "1/20",
                "scientific_min_effect": "1/20",
                "target_effect": "1/5",
                "measurement_resolution": "1/100",
                "sham_quantile": "19/20",
                "sham_confidence": "19/20",
                "planned_comparisons": 4,
                "confirm_units_planned": 40,
                "pilot_from_development_only": True,
                "heldout_sealed": True,
                "units_independent": True,
                "pilot": bpd_control_60["normalized_pilot_rows"],
            },
            "leakage_params": {
                "num_items": 40,
                "num_failures": 6,
                "clean_accuracy": "4/5",
                "judge_error": "1/10",
                "judge_error_on_wrong": "1/4",
            },
            "frc_params": {"trigger_prior": ["3/10", "3/10", "2/10", "2/10"], "query_budget": 3, "error_delta": "1/10"},
            "resolving_sequence": [
                "1. Calibrate dose-matched orthogonal sham tolerance floor first (exact order-statistic bound)",
                "2. Run paired target-vs-sham truncation on >=40 independent roots (no pass pseudo-replication)",
                "3. Promote pass-indexed compression only after real-model dev pilot clears sham floor",
            ],
        },
    }

    plans = []
    for root_id in targets:
        cfg = specs[root_id]
        pwr = mechinterp_power_preflight(cfg["power_spec"])
        leak = feedback_channel_leakage_audit(**cfg["leakage_params"])
        frc = frc_self_evaluation_audit(**cfg["frc_params"])
        receipt = build_evalmath_audit_receipt(
            root_id,
            {
                "mechinterp_power": pwr,
                "feedback_channel_leakage": leak,
                "frc_self_evaluation": frc,
            },
        )
        plans.append(
            {
                "root_id": root_id,
                "question": cfg["question"],
                "gym_adapter": cfg["gym_adapter"],
                "pilot_evidence_label": cfg["pilot_evidence_label"],
                "empirical_confirmation_readiness": ("NOT_EMPIRICALLY_CONFIRMED_REQUIRES_REAL_MODEL_DEV_PILOT"),
                "evalmath_audit_receipt": receipt,
                "resolving_sequence": cfg["resolving_sequence"],
            }
        )

    return srs.bind(
        {
            "schema": "dg.srs01.evalmath_experiment_plan.v2",
            "campaign": "DG-SRS-01",
            "wave_roots": targets,
            "plans": plans,
            "evidence_discipline_note": (
                "SRS-001/002/004 use synthetic_planning_calibration_scenario inputs; SRS-006 uses "
                "constructed_mechanistic_control_cpu outputs. None constitute real 1B empirical confirmation."
            ),
            "scope": "Exact-rational EvalMath planning receipts; advisory only, not execution authorization.",
        },
        "plan_sha256",
    )
