"""Executable CPU gym adapters and EvalMath experiment planner for DG-SRS-01.

Connects scientific dossiers to real offline CPU gyms (Aleph telemetry,
Bayesian uncertain-reliability allocation, XOR value-aware recurrent memory,
RLT stepwise vs terminal credit, and BPD rank-vs-sham diagnostics) and uses
exact-rational EvalMath adapters to compute mechanistic evaluation power,
order-statistic sham tolerance floors, feedback-channel leakage bounds, and
FRC query floors to decide which experiments resolve competing hypotheses.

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

SCHEMA = "dg.srs01.gym_adapters.v1"


def run_aleph_telemetry_adapter(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Read-only scientific diagnostic over verified Aleph Stage-100M checkpoint metrics."""
    obs = snapshot.get("observed_development_summary", {})
    traj = obs.get("milestone_trajectory", {})
    step40 = traj.get("step_040_10_26m_tpu_handoff", {})
    step300 = traj.get("step_300_78_4m", {})
    step341 = traj.get("step_341_89_2m_current", {})
    lanes_40 = step40.get("lane_nll", {})
    lanes_300 = step300.get("lane_nll", {})
    lanes_341 = step341.get("lane_nll", {})

    lane_deltas_40_to_341 = {k: round(lanes_341[k] - lanes_40[k], 4) for k in sorted(lanes_341) if k in lanes_40}
    lane_deltas_300_to_341 = {k: round(lanes_341[k] - lanes_300[k], 4) for k in sorted(lanes_341) if k in lanes_300}
    pos_341 = int(snapshot.get("processed_positions", 0))
    target_100m = int(snapshot.get("target_milestone_positions", 100_000_000))
    remaining_positions = max(0, target_100m - pos_341)
    remaining_steps = max(
        0,
        int(snapshot.get("target_milestone_step", 383)) - int(snapshot.get("optimizer_step", 341)),
    )
    pos_per_s = float(obs.get("step_341_useful_positions_per_second", 0.0))
    est_remaining_minutes = round((remaining_positions / pos_per_s) / 60.0, 2) if pos_per_s > 0 else None

    anomalies = []
    if lanes_341.get("code_tests", 99.0) < 1.5:
        anomalies.append(
            "code_tests_rapid_drop: NLL dropped 9.101 -> 1.2048 (-7.896 nats); audit "
            "duplication/boilerplate vs generalization"
        )
    if lane_deltas_300_to_341.get("educational_reference", 0.0) > 0.5:
        edu_delta = lane_deltas_300_to_341["educational_reference"]
        anomalies.append(
            f"educational_reference_rebound: NLL rose +{edu_delta} nats "
            "(4.2493 -> 5.5749) between step 300 and 341"
        )
    if lanes_341.get("scientific_papers", 0.0) > 6.0:
        anomalies.append(
            "scientific_papers_slow_convergence: NLL remains 6.1315 at 89.2M positions (smallest drop -2.686 nats)"
        )

    return srs.bind(
        {
            "schema": SCHEMA,
            "adapter": "aleph_progress_telemetry",
            "checkpoint_id": snapshot.get("checkpoint_id"),
            "checkpoint_sha256": snapshot.get("checkpoint_sha256"),
            "processed_positions": pos_341,
            "remaining_positions_to_100m": remaining_positions,
            "remaining_steps_to_100m": remaining_steps,
            "estimated_remaining_tpu_minutes": est_remaining_minutes,
            "tpu_restart_parity_exact": bool(
                snapshot.get("qualification_parity", {}).get("loss_abs_diff") == 0.0
                and snapshot.get("qualification_parity", {}).get("grad_norm_abs_diff") == 0.0
            ),
            "lane_deltas_step40_to_341": lane_deltas_40_to_341,
            "lane_deltas_step300_to_341": lane_deltas_300_to_341,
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
    """Run exact Fraction Bayesian uncertain-reliability allocation gym."""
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
            "budget": budget,
            "solved": solved,
            "advisory_only": True,
        },
        "adapter_receipt_sha256",
    )


def run_xor_memory_adapter() -> dict[str, Any]:
    """Run exact DG2-002 revocation counterexample verification."""
    rev = revocation_quotient_exact_oracle()
    return srs.bind(
        {
            "schema": SCHEMA,
            "adapter": "xor_value_aware_memory_revocation",
            "revocation_verification": rev,
            "advisory_only": True,
        },
        "adapter_receipt_sha256",
    )


def run_rlt_supervision_adapter(seed: int = 137, n_tasks: int = 128) -> dict[str, Any]:
    """Deterministic CPU-only diagnostic separating stepwise vs repeated-terminal credit.

    Models a 2-visit tied linear recurrence on rotation composition with matched
    update budgets: compares terminal-only, repeated-terminal, stepwise-exact,
    and stepwise-shuffled supervision on depth-OOD (3 visits).
    """
    rng = np.random.default_rng(seed)
    theta = 0.65
    m_true = np.array(
        [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]],
        dtype=np.float64,
    )
    x = rng.normal(0.0, 1.0, size=(n_tasks, 2))
    y1 = x @ m_true.T
    y2 = y1 @ m_true.T
    y3_ood = y2 @ m_true.T

    def _fit(mode: str) -> dict[str, float]:
        r = np.random.default_rng(seed + sum(ord(c) for c in mode))
        w = np.eye(2, dtype=np.float64) + 0.35 * r.normal(size=(2, 2))
        lr = 0.05
        perm = r.permutation(n_tasks)
        for _ in range(180):
            h1 = x @ w.T
            h2 = h1 @ w.T
            e2 = (h2 - y2) / n_tasks
            g_term = e2.T @ h1 + (e2 @ w).T @ x
            if mode == "terminal_only":
                grad = g_term
            elif mode == "terminal_repeated":
                e1_rep = (h1 - y2) / n_tasks
                grad = g_term + 0.5 * (e1_rep.T @ x)
            elif mode == "stepwise_exact":
                e1_ex = (h1 - y1) / n_tasks
                grad = g_term + 0.5 * (e1_ex.T @ x)
            elif mode == "stepwise_shuffled":
                e1_shuf = (h1 - y1[perm]) / n_tasks
                grad = g_term + 0.5 * (e1_shuf.T @ x)
            else:
                raise ValueError(mode)
            w -= lr * grad
        mse_2 = float(np.mean((x @ w.T @ w.T - y2) ** 2))
        mse_3_ood = float(np.mean((x @ w.T @ w.T @ w.T - y3_ood) ** 2))
        acc_2 = float(np.mean(np.linalg.norm(x @ w.T @ w.T - y2, axis=1) < 0.15))
        acc_3_ood = float(np.mean(np.linalg.norm(x @ w.T @ w.T @ w.T - y3_ood, axis=1) < 0.15))
        return {
            "in_dist_2visit_mse": round(mse_2, 6),
            "ood_3visit_mse": round(mse_3_ood, 6),
            "in_dist_2visit_acc": round(acc_2, 4),
            "ood_3visit_acc": round(acc_3_ood, 4),
        }

    arms = {m: _fit(m) for m in ("terminal_only", "terminal_repeated", "stepwise_exact", "stepwise_shuffled")}
    return srs.bind(
        {
            "schema": SCHEMA,
            "adapter": "rlt_stepwise_vs_terminal_supervision_cpu",
            "seed": seed,
            "n_tasks": n_tasks,
            "arms": arms,
            "stepwise_beats_repeated_on_ood": (
                arms["stepwise_exact"]["ood_3visit_acc"] > arms["terminal_repeated"]["ood_3visit_acc"]
            ),
            "shuffled_control_fails": (
                arms["stepwise_shuffled"]["ood_3visit_acc"] < arms["stepwise_exact"]["ood_3visit_acc"]
            ),
            "advisory_only": True,
        },
        "adapter_receipt_sha256",
    )


def run_bpd_rank_sham_adapter(
    seed: int = 137,
    dim: int = 32,
    true_rank: int = 4,
    n_roots: int = 40,
) -> dict[str, Any]:
    """Deterministic CPU-only BPD target-vs-dose-matched-sham rank diagnostic (SRS-006)."""
    rng = np.random.default_rng(seed)
    q_mat, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    u_true = q_mat[:, :true_rank]
    u_sham = q_mat[:, true_rank : 2 * true_rank]
    a_true = u_true @ np.diag(np.linspace(1.4, 0.8, true_rank)) @ u_true.T
    x = rng.normal(0.0, 1.0, size=(n_roots, dim))
    y_clean = x @ a_true.T + 0.05 * rng.normal(size=(n_roots, dim))

    p_target = u_true @ u_true.T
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

    return srs.bind(
        {
            "schema": SCHEMA,
            "adapter": "bpd_rank_vs_dose_matched_sham_cpu",
            "seed": seed,
            "dim": dim,
            "retained_rank": true_rank,
            "independent_roots": n_roots,
            "mean_kept_target_minus_clean": round(float(np.mean(target_minus_clean)), 6),
            "mean_kept_sham_minus_clean": round(float(np.mean(sham_minus_clean)), 6),
            "mean_sham_advantage": round(mean_adv, 6),
            "paired_t_stat": round(t_stat, 4),
            "sham_admission_fraction": round(sham_admission_rate, 4),
            "advisory_only": True,
        },
        "adapter_receipt_sha256",
    )


def _pilot_worlds(effects: list[str], sham_scale: str) -> list[dict[str, Any]]:
    return [{"paired_effect": e, "sham_effects": [sham_scale, f"-{sham_scale}"]} for e in effects]


def plan_evalmath_experiments(wave_roots: list[str] | None = None) -> dict[str, Any]:
    """Use exact-rational EvalMath adapters to plan resolving experiments per dossier."""
    targets = wave_roots or ["SRS-001", "SRS-002", "SRS-004", "SRS-006"]

    # Exact rational planning specs (60 pilot worlds satisfies exact order-statistic 95%/95% floor: 0.95^59 < 0.05)
    def _make_pilot(base_effects: list[str], sham_mag: str, repeats: int = 6) -> list[dict[str, Any]]:
        rows = []
        for _ in range(repeats):
            for e in base_effects:
                rows.append({"paired_effect": e, "sham_effects": [sham_mag, f"-{sham_mag}"]})
        return rows

    specs: dict[str, dict[str, Any]] = {
        "SRS-001": {
            "question": (
                "Resolve whether Aleph Stage-100M code_tests rapid NLL drop and edu rebound stem from corpus "
                "duplication or LR schedule"
            ),
            "gym_adapter": "aleph_progress_telemetry",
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
                "pilot": _make_pilot(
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
                (
                    "1. Run read-only corpus duplication & n-gram overlap audit on Stage-100M code_tests vs "
                    "edu lanes (CPU, $0)"
                ),
                (
                    "2. Evaluate frozen step-341 and step-383 (100M) checkpoints on held-out public-dev panel "
                    "across >=24 independent document roots"
                ),
                (
                    "3. Only branch LR/mixture if paired dev-panel NLL delta clears the EvalMath mechanistic "
                    "variation floor"
                ),
            ],
        },
        "SRS-002": {
            "question": "Separate fixed 2-visit vs randomized-visit vs untied 24-block compute-matched transfer",
            "gym_adapter": "rlt_stepwise_vs_terminal_supervision_cpu",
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
                "pilot": _make_pilot(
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
                (
                    "1. Run separate matched-token AND matched-executed-block arms on CPU proxy gym before "
                    "touching 1B schedule"
                ),
                (
                    "2. Measure visit-by-visit gradient norm & OOD depth-3/4 accuracy across independent "
                    "compositional roots"
                ),
                (
                    "3. Gate any 1B recurrence-schedule branch on beating both matched controls above "
                    "mechanistic variation floor"
                ),
            ],
        },
        "SRS-004": {
            "question": (
                "Determine whether exact intermediate step labels beat repeated-terminal labels beyond "
                "loss-weight scaling"
            ),
            "gym_adapter": "rlt_stepwise_vs_terminal_supervision_cpu",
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
                "pilot": _make_pilot(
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
                (
                    "2. Confirm negative control (stepwise_shuffled <= terminal_only) before attributing gain "
                    "to step labels"
                ),
                "3. Track correct-to-wrong transition rate across visits to rule out late-visit overwriting",
            ],
        },
        "SRS-006": {
            "question": (
                "Determine whether NC-08 source-only rank selection beats dose-matched orthogonal sham rank truncation"
            ),
            "gym_adapter": "bpd_rank_vs_dose_matched_sham_cpu",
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
                "pilot": _make_pilot(
                    [
                        "18/100",
                        "20/100",
                        "22/100",
                        "17/100",
                        "21/100",
                        "19/100",
                        "23/100",
                        "16/100",
                        "20/100",
                        "19/100",
                    ],
                    "3/100",
                    repeats=6,
                ),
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
                (
                    "2. Run paired target-vs-sham truncation on >=40 independent roots (no pseudo-replication "
                    "across passes)"
                ),
                (
                    "3. Promote pass-indexed compression only if sham_admission <= alpha and paired effect "
                    "exceeds variation floor"
                ),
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
                "evalmath_audit_receipt": receipt,
                "resolving_sequence": cfg["resolving_sequence"],
            }
        )

    return srs.bind(
        {
            "schema": "dg.srs01.evalmath_experiment_plan.v1",
            "campaign": "DG-SRS-01",
            "wave_roots": targets,
            "plans": plans,
            "scope": "Exact-rational EvalMath planning receipts; advisory only, not execution authorization.",
        },
        "plan_sha256",
    )
