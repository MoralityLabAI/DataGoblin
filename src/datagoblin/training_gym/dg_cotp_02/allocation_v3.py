"""DG-COTP-03: Exact Bayesian adaptive allocation oracle under uncertain verifier reliability.

Extends `allocation_v2.py` to unknown verifier reliability and shared-error risk
(grounded in EvalMath FAW-03 and DG2-003). All state transitions, posteriors,
expected utilities, and regrets use exact `fractions.Fraction` arithmetic.
No model calls or floating-point approximations.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from typing import Any

from datagoblin.hashing import sha256_json


@dataclass(frozen=True)
class BayesianChannelSpec:
    """Exact rational specification of an uncertain-reliability verification channel.

    Latent state: (H in {0, 1}, theta in {Good, Biased}).
    - prior_true: P(H = 1)
    - prior_good: P(theta = Good)
    - gain_tp: payoff for accepting when H = 1 (> 0)
    - loss_fp: magnitude of loss for accepting when H = 0 (> 0)
    - good_acc: accuracy a in (1/2, 1] of Good verifier on both H=1 and H=0
    - biased_pos_rate: P(verdict='+' | theta=Biased), independent of H (1 = rubber stamp)
    - second_grader_acc: accuracy of an independent high-trust second grader
    - cost_test: integer cost of running primary verifier on target claim H
    - cost_calibrate: integer cost of running primary verifier on a known-false gold item
    - cost_second_grader: integer cost of running the independent second grader on H
    """

    prior_true: Fraction
    prior_good: Fraction
    gain_tp: Fraction = Fraction(1)
    loss_fp: Fraction = Fraction(1)
    good_acc: Fraction = Fraction(9, 10)
    biased_pos_rate: Fraction = Fraction(1)
    second_grader_acc: Fraction = Fraction(19, 20)
    cost_test: int = 1
    cost_calibrate: int = 1
    cost_second_grader: int = 2

    def __post_init__(self) -> None:
        if not (0 < self.prior_true < 1):
            raise ValueError("prior_true must lie in (0, 1)")
        if not (0 <= self.prior_good <= 1):
            raise ValueError("prior_good must lie in [0, 1]")
        if self.gain_tp <= 0 or self.loss_fp <= 0:
            raise ValueError("gain_tp and loss_fp must be positive")
        if not (Fraction(1, 2) < self.good_acc <= 1):
            raise ValueError("good_acc must lie in (1/2, 1]")
        if not (0 <= self.biased_pos_rate <= 1):
            raise ValueError("biased_pos_rate must lie in [0, 1]")
        if not (Fraction(1, 2) < self.second_grader_acc <= 1):
            raise ValueError("second_grader_acc must lie in (1/2, 1]")
        if min(self.cost_test, self.cost_calibrate, self.cost_second_grader) < 1:
            raise ValueError("all action costs must be positive integers")

    def initial_measure(self) -> tuple[Fraction, Fraction, Fraction, Fraction]:
        """Return exact unnormalized joint measure (m_1G, m_1B, m_0G, m_0B)."""
        pi, q = self.prior_true, self.prior_good
        return (pi * q, pi * (1 - q), (1 - pi) * q, (1 - pi) * (1 - q))


Measure = tuple[Fraction, Fraction, Fraction, Fraction]


def stop_value(m: Measure, spec: BayesianChannelSpec) -> Fraction:
    """Optimal terminal accept/reject expected payoff on unnormalized measure m."""
    m1 = m[0] + m[1]
    m0 = m[2] + m[3]
    accept = spec.gain_tp * m1 - spec.loss_fp * m0
    return accept if accept > 0 else Fraction(0)


def transition_measures(
    m: Measure,
    action: str,
    spec: BayesianChannelSpec,
) -> tuple[tuple[str, Measure], ...]:
    """Exact Bayesian posterior unnormalized measures for each observation of `action`."""
    m1g, m1b, m0g, m0b = m
    a = spec.good_acc
    b = spec.biased_pos_rate
    a2 = spec.second_grader_acc

    if action == "test_target":
        # Good verifier: P(+|H=1)=a, P(+|H=0)=1-a; Biased verifier: P(+|H)=b
        pos = (m1g * a, m1b * b, m0g * (1 - a), m0b * b)
        neg = (m1g * (1 - a), m1b * (1 - b), m0g * a, m0b * (1 - b))
        return (("target_pos", pos), ("target_neg", neg))

    if action == "calibrate_gold_neg":
        # Known-false gold item (H_gold=0): Good says '-' (pass) with prob a, '+' (fail) with 1-a;
        # Biased says '-' (pass) with prob 1-b, '+' (fail) with b. Independent of target H!
        cal_pass = (m1g * a, m1b * (1 - b), m0g * a, m0b * (1 - b))
        cal_fail = (m1g * (1 - a), m1b * b, m0g * (1 - a), m0b * b)
        return (("cal_pass", cal_pass), ("cal_fail", cal_fail))

    if action == "second_grader_audit":
        # Independent high-trust second grader on target H; independent of primary type theta
        pos = (m1g * a2, m1b * a2, m0g * (1 - a2), m0b * (1 - a2))
        neg = (m1g * (1 - a2), m1b * (1 - a2), m0g * a2, m0b * a2)
        return (("second_pos", pos), ("second_neg", neg))

    raise ValueError(f"unknown action: {action}")


def action_cost(action: str, spec: BayesianChannelSpec) -> int:
    return {
        "test_target": spec.cost_test,
        "calibrate_gold_neg": spec.cost_calibrate,
        "second_grader_audit": spec.cost_second_grader,
    }[action]


def solve_bayesian_allocation(
    spec: BayesianChannelSpec,
    budget: int,
    *,
    allowed_actions: tuple[str, ...] = ("test_target", "calibrate_gold_neg", "second_grader_audit"),
) -> dict[str, Any]:
    """Exact finite-horizon Bellman DP + matched-budget policy comparison."""
    if type(budget) is not int or budget < 0:
        raise ValueError("budget must be a nonnegative integer")

    @cache
    def bellman(m: Measure, rem: int, actions: tuple[str, ...]) -> tuple[Fraction, str]:
        if sum(m) == 0:
            return Fraction(0), "stop"
        best_val = stop_value(m, spec)
        best_act = "stop"
        for act in actions:
            c = action_cost(act, spec)
            if c > rem:
                continue
            val = sum((bellman(m_o, rem - c, actions)[0] for _, m_o in transition_measures(m, act, spec)), Fraction(0))
            if val > best_val:
                best_val = val
                best_act = act
        return best_val, best_act

    def eval_myopic_voi(m: Measure, rem: int) -> Fraction:
        """Greedy 1-step Value-of-Information per unit cost policy."""
        if sum(m) == 0:
            return Fraction(0)
        base = stop_value(m, spec)
        best_act = "stop"
        best_ratio = Fraction(0)
        for act in allowed_actions:
            c = action_cost(act, spec)
            if c > rem:
                continue
            one_step = sum((stop_value(m_o, spec) for _, m_o in transition_measures(m, act, spec)), Fraction(0))
            gain = one_step - base
            if gain > 0:
                ratio = gain / c
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_act = act
        if best_act == "stop":
            return base
        c = action_cost(best_act, spec)
        return sum((eval_myopic_voi(m_o, rem - c) for _, m_o in transition_measures(m, best_act, spec)), Fraction(0))

    def eval_calibrate_first(m: Measure, rem: int, calibrated: bool = False) -> Fraction:
        """Fixed heuristic: spend one calibration first if affordable, then test_target."""
        if sum(m) == 0:
            return Fraction(0)
        if not calibrated and "calibrate_gold_neg" in allowed_actions and spec.cost_calibrate <= rem:
            c = spec.cost_calibrate
            return sum(
                (
                    eval_calibrate_first(m_o, rem - c, True)
                    for _, m_o in transition_measures(m, "calibrate_gold_neg", spec)
                ),
                Fraction(0),
            )
        if "test_target" in allowed_actions and spec.cost_test <= rem:
            c = spec.cost_test
            return sum(
                (eval_calibrate_first(m_o, rem - c, True) for _, m_o in transition_measures(m, "test_target", spec)),
                Fraction(0),
            )
        return stop_value(m, spec)

    m0 = spec.initial_measure()
    opt_val, opt_first = bellman(m0, budget, allowed_actions)
    policies: dict[str, Fraction] = {
        "optimal_bayesian_bellman": opt_val,
        "always_test_uncalibrated": bellman(m0, budget, ("test_target",))[0]
        if "test_target" in allowed_actions
        else stop_value(m0, spec),
        "calibrate_then_test": eval_calibrate_first(m0, budget, False),
        "greedy_myopic_voi": eval_myopic_voi(m0, budget),
        "second_grader_only": (
            bellman(m0, budget, ("second_grader_audit",))[0]
            if "second_grader_audit" in allowed_actions
            else stop_value(m0, spec)
        ),
        "stop_immediately": stop_value(m0, spec),
    }

    # Verify DG2-003 Theorem 1 closed-form crossing threshold when b=1, unit costs, B=2
    dg2_003_check: dict[str, Any] | None = None
    if spec.biased_pos_rate == 1 and spec.cost_test == 1 and spec.cost_calibrate == 1 and budget == 2:
        pi, q, a = spec.prior_true, spec.prior_good, spec.good_acc
        g, loss_w = spec.gain_tp, spec.loss_fp
        a0 = g * pi - loss_w * (1 - pi)
        a_pos = g * pi * a - loss_w * (1 - pi) * (1 - a)
        d_term = loss_w * (1 - pi) * (1 - a) * (2 * a - 1)
        q_dagger = abs(a0) / (abs(a0) + d_term) if (a0 < 0 and a_pos > 0) else None
        u_ct = eval_calibrate_first(m0, 2, False)
        u_tt = bellman(m0, 2, ("test_target",))[0]
        dg2_003_check = {
            "A0": str(a0),
            "A_pos": str(a_pos),
            "D": str(d_term),
            "q_dagger": str(q_dagger) if q_dagger is not None else None,
            "U_CT": str(u_ct),
            "U_TT": str(u_tt),
            "calibrate_strictly_beats_double_test": u_ct > u_tt,
            "theorem1_prediction_matches": (
                (u_ct > u_tt) == (a0 < 0 < a_pos and q_dagger is not None and q < q_dagger)
            ),
        }

    result = {
        "schema_version": "dg.cotp03.bayesian_allocation.v1",
        "evidence": "exact_finite_bayesian_bellman",
        "budget": budget,
        "spec": {
            "prior_true": str(spec.prior_true),
            "prior_good": str(spec.prior_good),
            "gain_tp": str(spec.gain_tp),
            "loss_fp": str(spec.loss_fp),
            "good_acc": str(spec.good_acc),
            "biased_pos_rate": str(spec.biased_pos_rate),
            "second_grader_acc": str(spec.second_grader_acc),
            "costs": {
                "test_target": spec.cost_test,
                "calibrate_gold_neg": spec.cost_calibrate,
                "second_grader_audit": spec.cost_second_grader,
            },
        },
        "optimal_first_action": opt_first,
        "optimal_value": str(opt_val),
        "policy_values": {k: str(v) for k, v in policies.items()},
        "policy_regrets": {k: str(opt_val - v) for k, v in policies.items()},
        "bellman_states_cached": bellman.cache_info().currsize,
        "dg2_003_theorem1_check": dg2_003_check,
    }
    result["receipt_sha256"] = sha256_json(result)
    return result


def verify_dg2_003_theorem1_grid() -> dict[str, Any]:
    """Exhaustive exact rational grid check of DG2-003 Theorem 1 (sceptical regime single-crossing)."""
    checked = 0
    mismatches = 0
    calibration_wins = 0
    for pi_num in (1, 2, 3, 4):
        for a_num in (13, 15, 17, 18, 19):
            for q_num in (2, 5, 8, 9, 10, 14, 17, 19):
                spec = BayesianChannelSpec(
                    prior_true=Fraction(pi_num, 10),
                    prior_good=Fraction(q_num, 20),
                    good_acc=Fraction(a_num, 20),
                    biased_pos_rate=Fraction(1),
                )
                res = solve_bayesian_allocation(spec, budget=2, allowed_actions=("test_target", "calibrate_gold_neg"))
                chk = res["dg2_003_theorem1_check"]
                checked += 1
                if not chk["theorem1_prediction_matches"]:
                    mismatches += 1
                if chk["calibrate_strictly_beats_double_test"]:
                    calibration_wins += 1
    out = {
        "schema_version": "dg.cotp03.dg2_003_grid_verification.v1",
        "grid_points_checked": checked,
        "mismatches": mismatches,
        "calibration_strictly_wins_count": calibration_wins,
        "all_exact_match": mismatches == 0,
    }
    out["receipt_sha256"] = sha256_json(out)
    return out
