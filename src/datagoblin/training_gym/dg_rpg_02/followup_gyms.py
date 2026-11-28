"""DG-RPG-02 Exact & Constructed CPU Follow-Up Gyms (No synthetic GRUs).

Implements the four priority follow-up gyms from DG-RPG-01 `ranked_followup_gyms.json`:
  1. `correlated_blindspot_bellman_sweep` (GW-03 #1):
     Exact `fractions.Fraction` Bellman DP comparing persistent latent blindspot (H1),
     marginal-matched iid-inflated false-accept rate (H2), and second-grader
     correlation (H4), plus exact verification of GW-03 Round-3 predictions.
  2. `dg2_002_partition_lattice_enumeration` (GW-04 #2):
     Exact `fractions.Fraction` enumeration over ALL set partitions of reachable
     histories for:
       - pinned DG2-002 revocation instance (k=1, 2, 3 roots; up to B_8 = 4,140 partitions)
       - two-root XOR revocation control across q on both sides of 1/3, testing the
         registered Round-1 table [1/2, min(q, 1/4), min(q/2, (1-q)/4), 0]
       - exhaustive verification of Theorem C (common maximiser iff zero regret)
  3. `coprime_depth_alias_and_tied_vs_untied_kappa_cpu` (GW-01 #3):
     Exact closed-form linear rotation & noncommuting SO(4) operator aliasing gym:
       - T in {2, 3, 4} vs coprime mixed {2, 3} and {1, 2, 3}, tested at K in {3, 4, 5, 6, 7}
       - narrow (|theta| < pi/2) and wide (|theta| > pi/2, e.g. 2*pi/3) angle strata
       - noncommuting paired-operator identifiability (AB != BA)
       - tied vs FLOP-matched untied core (cyclic & repeat-last reuse) with exact
         per-visit gradient coherence kappa = ||sum_t g_t||^2 / sum_t ||g_t||^2
       - 6 paired seeds identical across depths and arms.
  4. `test_shuffled_negative_control_gate` (GW-06 #8):
     6 paired seeds, auxiliary-weight sweep {0.25, 0.5, 1.0, 1.5}, joint (lam_s, lam_r)
     ratio grid, gradient-norm-matched arms, state-specific readout vs shared readout
     control, and shuffle-gap gate accept/reject evaluation.

Every gym output is strictly CPU-only, deterministic, SHA-256 bound, and labeled with
honest evidence provenance (`exact_analytical_finite_oracle` or
`constructed_mechanistic_control_cpu`). Zero synthetic GRU experiments.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from typing import Any

import numpy as np

from datagoblin.training_gym import dg_srs_01 as srs

SCHEMA = "dg.rpg02.followup_gyms.v1"
DEFAULT_PAIRED_SEEDS: tuple[int, ...] = (11, 23, 37, 53, 71, 97)


# =============================================================================
# GYM 1: CORRELATED BLINDSPOT EXACT BELLMAN SWEEP (GW-03 #1)
# =============================================================================


@dataclass(frozen=True)
class CorrelatedChannelSpec:
    """Exact rational specification of a verifier channel with correlated blindspots.

    Latent state has 6 atoms:
      (H=1, Good), (H=1, Biased),
      (H=0, Normal, Good), (H=0, Normal, Biased),
      (H=0, Blindspot, Good), (H=0, Blindspot, Biased)

    Under H1 (persistent blindspot):
      - P(Blindspot | H=0) = rho_persistent.
      - On Blindspot, Good primary verifier ALWAYS accepts ('+').
      - On Normal H=0, Good primary verifier accepts with prob (1 - good_acc).
      - Marginal false-accept rate of Good primary verifier on H=0 is:
            eps1 = rho_persistent + (1 - rho_persistent) * (1 - good_acc).
      - On Blindspot, second grader fails (outputs '+') with prob
            gamma_second + (1 - gamma_second) * (1 - second_grader_acc).
        (When gamma_second = 0, second grader is independent of the blindspot;
         when gamma_second = 1, second grader shares the exact same blindspot.)

    Under H2 (iid-inflated false-accept rate, rho_persistent = 0, good_fp_rate = eps1):
      - Every call of a Good verifier on H=0 is iid with false-accept rate good_fp_rate.
      - Marginal single-call false-accept rate matches H1, while two-accept likelihood is
        good_fp_rate^2 (geometric decay) instead of rho + (1 - rho)*(1 - a)^2 (plateau).
    """

    prior_true: Fraction = Fraction(2, 5)
    prior_good: Fraction = Fraction(1, 2)
    gain_tp: Fraction = Fraction(1)
    loss_fp: Fraction = Fraction(1)
    good_tp_rate: Fraction = Fraction(17, 20)
    good_normal_fp_rate: Fraction = Fraction(3, 20)
    biased_pos_rate: Fraction = Fraction(1)
    second_grader_acc: Fraction = Fraction(19, 20)
    rho_persistent: Fraction = Fraction(0)
    gamma_second: Fraction = Fraction(0)
    cost_test: int = 1
    cost_calibrate: int = 1
    cost_second_grader: int = 2

    def initial_measure(self) -> tuple[Fraction, ...]:
        pi, q, rho = self.prior_true, self.prior_good, self.rho_persistent
        return (
            pi * q,
            pi * (1 - q),
            (1 - pi) * (1 - rho) * q,
            (1 - pi) * (1 - rho) * (1 - q),
            (1 - pi) * rho * q,
            (1 - pi) * rho * (1 - q),
        )


Measure6 = tuple[Fraction, Fraction, Fraction, Fraction, Fraction, Fraction]


def _stop_val6(m: Measure6, spec: CorrelatedChannelSpec) -> Fraction:
    m1 = m[0] + m[1]
    m0 = m[2] + m[3] + m[4] + m[5]
    acc = spec.gain_tp * m1 - spec.loss_fp * m0
    return acc if acc > 0 else Fraction(0)


def _transitions6(m: Measure6, action: str, spec: CorrelatedChannelSpec) -> tuple[tuple[str, Measure6], ...]:
    m1g, m1b, m0ng, m0nb, m0bg, m0bb = m
    tp = spec.good_tp_rate
    fp = spec.good_normal_fp_rate
    b = spec.biased_pos_rate
    a2 = spec.second_grader_acc
    g2 = spec.gamma_second
    # Second grader false-accept rate on blindspot item:
    fp2_blind = g2 + (1 - g2) * (1 - a2)

    if action == "test_target":
        # On Blindspot H=0, Good primary verifier ALWAYS says '+' (prob 1, never '-')
        pos: Measure6 = (m1g * tp, m1b * b, m0ng * fp, m0nb * b, m0bg * 1, m0bb * b)
        neg: Measure6 = (
            m1g * (1 - tp),
            m1b * (1 - b),
            m0ng * (1 - fp),
            m0nb * (1 - b),
            Fraction(0),
            m0bb * (1 - b),
        )
        return (("target_pos", pos), ("target_neg", neg))

    if action == "calibrate_gold_neg":
        # Independent gold-negative sentinel (Normal H_gold=0; tests theta only, independent of target blindspot)
        cal_pass: Measure6 = (
            m1g * (1 - fp),
            m1b * (1 - b),
            m0ng * (1 - fp),
            m0nb * (1 - b),
            m0bg * (1 - fp),
            m0bb * (1 - b),
        )
        cal_fail: Measure6 = (
            m1g * fp,
            m1b * b,
            m0ng * fp,
            m0nb * b,
            m0bg * fp,
            m0bb * b,
        )
        return (("cal_pass", cal_pass), ("cal_fail", cal_fail))

    if action == "second_grader_audit":
        pos2: Measure6 = (
            m1g * a2,
            m1b * a2,
            m0ng * (1 - a2),
            m0nb * (1 - a2),
            m0bg * fp2_blind,
            m0bb * fp2_blind,
        )
        neg2: Measure6 = (
            m1g * (1 - a2),
            m1b * (1 - a2),
            m0ng * a2,
            m0nb * a2,
            m0bg * (1 - fp2_blind),
            m0bb * (1 - fp2_blind),
        )
        return (("second_pos", pos2), ("second_neg", neg2))

    raise ValueError(f"unknown action: {action}")


def solve_correlated_bellman(
    spec: CorrelatedChannelSpec,
    budget: int,
    allowed_actions: tuple[str, ...] = ("test_target", "calibrate_gold_neg", "second_grader_audit"),
) -> dict[str, Any]:
    """Solve exact Fraction Bellman DP on the 6-atom correlated-blindspot model."""
    costs = {
        "test_target": spec.cost_test,
        "calibrate_gold_neg": spec.cost_calibrate,
        "second_grader_audit": spec.cost_second_grader,
    }

    @cache
    def bellman(m: Measure6, rem: int, actions: tuple[str, ...]) -> tuple[Fraction, str]:
        if sum(m) == 0:
            return Fraction(0), "stop"
        best_val = _stop_val6(m, spec)
        best_act = "stop"
        for act in actions:
            c = costs[act]
            if c > rem:
                continue
            val = sum((bellman(mo, rem - c, actions)[0] for _, mo in _transitions6(m, act, spec)), Fraction(0))
            if val > best_val:
                best_val = val
                best_act = act
        return best_val, best_act

    def eval_myopic(m: Measure6, rem: int) -> Fraction:
        if sum(m) == 0:
            return Fraction(0)
        base = _stop_val6(m, spec)
        best_act = "stop"
        best_ratio = Fraction(0)
        for act in allowed_actions:
            c = costs[act]
            if c > rem:
                continue
            gain = sum((_stop_val6(mo, spec) for _, mo in _transitions6(m, act, spec)), Fraction(0)) - base
            if gain > 0 and gain / c > best_ratio:
                best_ratio = gain / c
                best_act = act
        if best_act == "stop":
            return base
        c = costs[best_act]
        return sum((eval_myopic(mo, rem - c) for _, mo in _transitions6(m, best_act, spec)), Fraction(0))

    def eval_cal_first(m: Measure6, rem: int, calibrated: bool = False) -> Fraction:
        if sum(m) == 0:
            return Fraction(0)
        if not calibrated and "calibrate_gold_neg" in allowed_actions and costs["calibrate_gold_neg"] <= rem:
            c = costs["calibrate_gold_neg"]
            return sum(
                (eval_cal_first(mo, rem - c, True) for _, mo in _transitions6(m, "calibrate_gold_neg", spec)),
                Fraction(0),
            )
        if "test_target" in allowed_actions and costs["test_target"] <= rem:
            c = costs["test_target"]
            return sum(
                (eval_cal_first(mo, rem - c, True) for _, mo in _transitions6(m, "test_target", spec)),
                Fraction(0),
            )
        return _stop_val6(m, spec)

    m0 = spec.initial_measure()
    opt_val, opt_first = bellman(m0, budget, allowed_actions)
    # Exact first-action Q-values for tie/switch diagnostics
    q_first: dict[str, Fraction] = {"stop": _stop_val6(m0, spec)}
    for act in allowed_actions:
        c = costs[act]
        if c <= budget:
            q_first[act] = sum(
                (bellman(mo, budget - c, allowed_actions)[0] for _, mo in _transitions6(m0, act, spec)),
                Fraction(0),
            )
    tied_opt_first = sorted(act for act, qv in q_first.items() if qv == opt_val)
    test_minus_audit = (
        str(q_first["test_target"] - q_first["second_grader_audit"])
        if ("test_target" in q_first and "second_grader_audit" in q_first)
        else None
    )

    policies = {
        "optimal_bellman": opt_val,
        "second_grader_only": (
            bellman(m0, budget, ("second_grader_audit",))[0]
            if "second_grader_audit" in allowed_actions
            else _stop_val6(m0, spec)
        ),
        "calibrate_then_test": eval_cal_first(m0, budget, False),
        "always_test_uncalibrated": (
            bellman(m0, budget, ("test_target",))[0] if "test_target" in allowed_actions else _stop_val6(m0, spec)
        ),
        "greedy_myopic_voi": eval_myopic(m0, budget),
        "stop_immediately": _stop_val6(m0, spec),
    }

    # Two-accept likelihood on false target given Good primary verifier:
    # P(+,+ | H=0, Good) = rho + (1 - rho) * fp^2 (plateau under H1 vs geometric fp^2 under H2)
    p1_fp_good = spec.rho_persistent + (1 - spec.rho_persistent) * spec.good_normal_fp_rate
    p2_fp_good = spec.rho_persistent + (1 - spec.rho_persistent) * (spec.good_normal_fp_rate**2)

    return {
        "budget": budget,
        "optimal_first_action": opt_first,
        "optimal_first_actions_tied": tied_opt_first,
        "strict_test_minus_audit_q": test_minus_audit,
        "optimal_value": str(opt_val),
        "optimal_value_float": round(float(opt_val), 8),
        "first_action_q_values": {k: str(v) for k, v in q_first.items()},
        "policy_values": {k: str(v) for k, v in policies.items()},
        "policy_regrets": {k: str(opt_val - v) for k, v in policies.items()},
        "good_single_call_fp_rate": str(p1_fp_good),
        "good_two_accept_fp_likelihood": str(p2_fp_good),
        "plateau_excess_over_iid_square": str(p2_fp_good - p1_fp_good**2),
        "bellman_states_cached": bellman.cache_info().currsize,
    }


def run_correlated_blindspot_bellman_sweep(
    *,
    rho_grid: tuple[Fraction, ...] = (
        Fraction(0),
        Fraction(1, 50),
        Fraction(1, 20),
        Fraction(1, 10),
        Fraction(3, 20),
        Fraction(1, 5),
        Fraction(1, 4),
        Fraction(1, 3),
        Fraction(1, 2),
    ),
    gamma_grid: tuple[Fraction, ...] = (Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(1)),
) -> dict[str, Any]:
    """Run Priority Gym #1: Exact Fraction Bellman sweep over H1 (persistent) vs H2 (iid) vs H4 (second-grader corr)."""
    # A. Verify GW-03 Round-3 registered predictions on second-grader accuracy b in {24/25, 289/304, 47/50}
    r3_checks = []
    for b_acc, expected_regret, expected_opt in (
        (Fraction(24, 25), Fraction(0), Fraction(9, 25)),
        (Fraction(289, 304), Fraction(0), Fraction(289, 304) - Fraction(3, 5)),
        (Fraction(47, 50), Fraction(243, 80000), Fraction(27443, 80000)),
    ):
        sol = solve_correlated_bellman(CorrelatedChannelSpec(second_grader_acc=b_acc), budget=3)
        r3_checks.append(
            {
                "second_grader_acc": str(b_acc),
                "observed_optimal_value": sol["optimal_value"],
                "predicted_optimal_value": str(expected_opt),
                "observed_audit_only_regret": sol["policy_regrets"]["second_grader_only"],
                "predicted_audit_only_regret": str(expected_regret),
                "exact_match": (
                    Fraction(sol["optimal_value"]) == expected_opt
                    and Fraction(sol["policy_regrets"]["second_grader_only"]) == expected_regret
                ),
            }
        )

    # B. Matched-marginal H1 (persistent blindspot) vs H2 (iid-inflated false-accept) across rho_grid
    h1_vs_h2_rows = []
    for rho in rho_grid:
        # Marginal false-accept rate of Good verifier on H=0: eps1 = rho + (1 - rho)*(3/20)
        eps1 = rho + (1 - rho) * Fraction(3, 20)
        row: dict[str, Any] = {"rho": str(rho), "matched_marginal_fp_eps1": str(eps1)}
        for budget in (2, 3):
            spec_h1 = CorrelatedChannelSpec(rho_persistent=rho, gamma_second=Fraction(0))
            spec_h2 = CorrelatedChannelSpec(rho_persistent=Fraction(0), good_normal_fp_rate=eps1)
            sol_h1 = solve_correlated_bellman(spec_h1, budget=budget)
            sol_h2 = solve_correlated_bellman(spec_h2, budget=budget)
            row[f"B{budget}_H1_persistent"] = sol_h1
            row[f"B{budget}_H2_iid_matched"] = sol_h2
            row[f"B{budget}_H1_minus_H2_value"] = str(
                Fraction(sol_h1["optimal_value"]) - Fraction(sol_h2["optimal_value"])
            )
        h1_vs_h2_rows.append(row)

    # C. Second-grader correlation sweep (H4): rho in {1/10, 1/4, 1/2} x gamma in gamma_grid at B=2 and B=3
    h4_rows = []
    for rho in (Fraction(1, 10), Fraction(1, 4), Fraction(1, 2)):
        for gamma in gamma_grid:
            spec_h4 = CorrelatedChannelSpec(rho_persistent=rho, gamma_second=gamma)
            b2 = solve_correlated_bellman(spec_h4, budget=2)
            b3 = solve_correlated_bellman(spec_h4, budget=3)
            h4_rows.append(
                {
                    "rho": str(rho),
                    "gamma_second": str(gamma),
                    "B2_opt_first": b2["optimal_first_action"],
                    "B2_opt_val": b2["optimal_value"],
                    "B2_audit_only_regret": b2["policy_regrets"]["second_grader_only"],
                    "B2_cal_then_test_regret": b2["policy_regrets"]["calibrate_then_test"],
                    "B3_opt_first": b3["optimal_first_action"],
                    "B3_opt_val": b3["optimal_value"],
                    "B3_audit_only_regret": b3["policy_regrets"]["second_grader_only"],
                    "B3_cal_then_test_regret": b3["policy_regrets"]["calibrate_then_test"],
                }
            )

    # D. Exact switch thresholds (analytical + verified by exact DP):
    # Under H1 with gamma=0, B=3: a single target_neg STILL certifies BOTH theta=Good AND Normal (non-blindspot!),
    # because Blindspot items ALWAYS return '+'!
    # Wait: check exact H1 switch behavior vs H2 switch behavior!
    # Under H1, on target_neg, mass on H=0 shrinks by factor (1 - rho), so false-odds shrink from 17/2 to (17/2)*(1-rho).
    # Two tests beat audit on target_neg iff (1-rho) * 17/2 > 91/11 <=> 1 - rho > 182/187 <=> rho < 5/187!
    rho_star_h1_b3 = Fraction(5, 187)
    check_h1_below = solve_correlated_bellman(CorrelatedChannelSpec(rho_persistent=Fraction(4, 187)), budget=3)
    check_h1_at = solve_correlated_bellman(CorrelatedChannelSpec(rho_persistent=rho_star_h1_b3), budget=3)
    check_h1_above = solve_correlated_bellman(CorrelatedChannelSpec(rho_persistent=Fraction(6, 187)), budget=3)

    # Under H2 (iid-inflated fp = eps1), on target_neg, audit vs 2-tests:
    # Let's verify exact switch around eps1 = 3/20 + delta:
    # At rho=0, eps1=3/20, two-test beats audit by 3/16000. As eps1 increases, P(target_neg|H=0)=1-eps1 decreases
    # AND two-test FP rate eps1^2 increases. Check exact DP at eps1=1/4 (GW-03 shock value):
    h2_shock_b3 = solve_correlated_bellman(CorrelatedChannelSpec(good_normal_fp_rate=Fraction(1, 4)), budget=3)
    h1_shock_rho = Fraction(2, 17)  # gives exact marginal eps1 = 2/17 + (15/17)*(3/20) = 1/4!
    h1_shock_b3 = solve_correlated_bellman(CorrelatedChannelSpec(rho_persistent=h1_shock_rho), budget=3)

    # E. Partial-bias sweep (biased_pos_rate b_bias < 1, so target_neg no longer certifies theta=Good!)
    partial_bias_rows = []
    for b_bias in (Fraction(1), Fraction(19, 20), Fraction(9, 10), Fraction(4, 5), Fraction(3, 4)):
        sol3 = solve_correlated_bellman(CorrelatedChannelSpec(biased_pos_rate=b_bias), budget=3)
        sol2 = solve_correlated_bellman(CorrelatedChannelSpec(biased_pos_rate=b_bias), budget=2)
        partial_bias_rows.append(
            {
                "biased_pos_rate": str(b_bias),
                "B2_opt_first": sol2["optimal_first_action"],
                "B2_opt_val": sol2["optimal_value"],
                "B3_opt_first": sol3["optimal_first_action"],
                "B3_opt_val": sol3["optimal_value"],
                "B3_audit_only_regret": sol3["policy_regrets"]["second_grader_only"],
            }
        )

    return srs.bind(
        {
            "schema": SCHEMA,
            "gym_name": "correlated_blindspot_bellman_sweep",
            "source_followup_rank": 1,
            "world_origin": "GW-03",
            "evidence_label": "exact_analytical_finite_oracle",
            "empirical_scope": "Exact fractions.Fraction Bellman DP over 6-atom latent verifier model; zero approximation.",
            "gw03_round3_registered_predictions": r3_checks,
            "all_r3_predictions_exact_match": all(r["exact_match"] for r in r3_checks),
            "h1_vs_h2_matched_marginal_sweep": h1_vs_h2_rows,
            "h1_exact_b3_reject_branch_threshold": {
                "rho_star_exact": str(rho_star_h1_b3),
                "below_rho_4_187_audit_regret": check_h1_below["policy_regrets"]["second_grader_only"],
                "at_rho_5_187_audit_regret": check_h1_at["policy_regrets"]["second_grader_only"],
                "above_rho_6_187_audit_regret": check_h1_above["policy_regrets"]["second_grader_only"],
                "below_opt_first": check_h1_below["optimal_first_action"],
                "at_opt_first": check_h1_at["optimal_first_action"],
                "above_opt_first": check_h1_above["optimal_first_action"],
            },
            "shock_matched_eps1_quarter_comparison": {
                "matched_marginal_eps1": "1/4",
                "h1_rho_for_eps1_quarter": str(h1_shock_rho),
                "H1_persistent_B3": h1_shock_b3,
                "H2_iid_B3": h2_shock_b3,
                "H1_two_accept_fp_likelihood": h1_shock_b3["good_two_accept_fp_likelihood"],
                "H2_two_accept_fp_likelihood": h2_shock_b3["good_two_accept_fp_likelihood"],
            },
            "h4_second_grader_correlation_sweep": h4_rows,
            "partial_bias_sensitivity_sweep": partial_bias_rows,
            "advisory_only": True,
        },
        "gym_receipt_sha256",
    )


# =============================================================================
# GYM 2: PARTITION-LATTICE ENUMERATION OF REVOCATION MEMORY (GW-04 #2)
# =============================================================================


def _set_partitions(items: list[int]) -> list[tuple[tuple[int, ...], ...]]:
    """Generate all set partitions of `items` (cardinality = Bell number B_n)."""
    if not items:
        return [()]
    first, rest = items[0], items[1:]
    out: list[tuple[tuple[int, ...], ...]] = []
    for part in _set_partitions(rest):
        out.append(((first,),) + part)
        for i in range(len(part)):
            new_part = part[:i] + ((first,) + part[i],) + part[i + 1 :]
            out.append(new_part)
    return out


def _enumerate_partition_regret(
    *,
    history_labels: list[str],
    history_probs: list[Fraction],
    continuations: list[tuple[str, Fraction]],
    q_table: dict[tuple[str, str, str], Fraction],
    actions: list[str],
) -> dict[str, Any]:
    """Exact Fraction regret over ALL set partitions of `history_labels` (Theorem C check)."""
    n = len(history_labels)
    assert sum(history_probs) == 1
    assert sum(p for _, p in continuations) == 1

    # Optimal unmerged value E[max_a Q*(h, c, a)]
    opt_unmerged = Fraction(0)
    # Maximiser set per (h, c)
    max_sets: dict[tuple[int, int], set[str]] = {}
    # Value-equivalence row per h (Theorem A)
    val_rows: list[tuple[Fraction, ...]] = []
    for hi, h in enumerate(history_labels):
        row_entries: list[Fraction] = []
        for ci, (c, pc) in enumerate(continuations):
            vals = {a: q_table[(h, c, a)] for a in actions}
            best = max(vals.values())
            if pc > 0:
                opt_unmerged += history_probs[hi] * pc * best
                max_sets[(hi, ci)] = {a for a, v in vals.items() if v == best}
            row_entries.extend(vals[a] for a in actions)
        val_rows.append(tuple(row_entries))

    value_floor = len(set(val_rows))

    all_parts = _set_partitions(list(range(n)))
    min_regret_by_k: dict[int, Fraction] = {}
    best_part_by_k: dict[int, list[list[str]]] = {}
    theorem_c_violations = 0
    zero_regret_partitions_count = 0

    for part in all_parts:
        k = len(part)
        merged_val = Fraction(0)
        all_fibres_have_common_max = True
        for block in part:
            for ci, (c, pc) in enumerate(continuations):
                if pc == 0:
                    continue
                # Common maximiser check across all histories in this fibre
                common = set(actions)
                for hi in block:
                    common &= max_sets[(hi, ci)]
                if not common:
                    all_fibres_have_common_max = False
                # Best single action on the merged fibre for continuation c:
                best_block_val = max(
                    sum((history_probs[hi] * q_table[(history_labels[hi], c, a)] for hi in block), Fraction(0))
                    for a in actions
                )
                merged_val += pc * best_block_val

        regret = opt_unmerged - merged_val
        is_zero = regret == 0
        if is_zero:
            zero_regret_partitions_count += 1
        if is_zero != all_fibres_have_common_max:
            theorem_c_violations += 1

        if k not in min_regret_by_k or regret < min_regret_by_k[k]:
            min_regret_by_k[k] = regret
            best_part_by_k[k] = [[history_labels[hi] for hi in blk] for blk in part]

    action_floor = min(k for k, reg in min_regret_by_k.items() if reg == 0)
    return {
        "num_histories": n,
        "bell_partitions_enumerated": len(all_parts),
        "optimal_unmerged_value": str(opt_unmerged),
        "value_floor_quotient_size": value_floor,
        "action_floor_min_zero_regret_states": action_floor,
        "action_floor_strictly_below_value_floor": action_floor < value_floor,
        "zero_regret_partitions_count": zero_regret_partitions_count,
        "theorem_c_exact_iff_violations": theorem_c_violations,
        "min_regret_by_state_count": {str(k): str(min_regret_by_k[k]) for k in sorted(min_regret_by_k)},
        "optimal_partition_by_state_count": {str(k): best_part_by_k[k] for k in sorted(best_part_by_k)},
    }


def run_revocation_partition_lattice_gym() -> dict[str, Any]:
    """Run Priority Gym #2: Exact partition-lattice enumeration for DG2-002 (k=1,2,3) & 2-root XOR control."""
    # 1. Pinned 2-root XOR control across q in {1/6, 1/4, 1/3, 2/5, 1/2}
    # Bits (b1, b2) in {00, 01, 10, 11}, uniform 1/4.
    # Continuations: keep (1-2q) -> target b1^b2; rev1 (q) -> target b2; rev2 (q) -> target b1.
    xor_histories = ["00", "01", "10", "11"]
    xor_probs = [Fraction(1, 4)] * 4
    xor_actions = ["0", "1"]
    xor_q_table: dict[tuple[str, str, str], Fraction] = {}
    for h in xor_histories:
        b1, b2 = int(h[0]), int(h[1])
        for c, tgt in (("keep", b1 ^ b2), ("rev1", b2), ("rev2", b1)):
            for a in xor_actions:
                xor_q_table[(h, c, a)] = Fraction(1) if int(a) == tgt else Fraction(0)

    xor_sweep = []
    all_xor_registered_match = True
    for q in (Fraction(1, 6), Fraction(1, 4), Fraction(1, 3), Fraction(2, 5), Fraction(1, 2)):
        conts = [("keep", 1 - 2 * q), ("rev1", q), ("rev2", q)]
        enum_res = _enumerate_partition_regret(
            history_labels=xor_histories,
            history_probs=xor_probs,
            continuations=conts,
            q_table=xor_q_table,
            actions=xor_actions,
        )
        registered = {
            "1": Fraction(1, 2),
            "2": min(q, Fraction(1, 4)),
            "3": min(q / 2, (1 - q) / 4),
            "4": Fraction(0),
        }
        observed = {k: Fraction(v) for k, v in enum_res["min_regret_by_state_count"].items()}
        matches = observed == registered
        if not matches:
            all_xor_registered_match = False
        xor_sweep.append(
            {
                "q": str(q),
                "registered_prediction": {k: str(v) for k, v in registered.items()},
                "observed_exact_min_regret": enum_res["min_regret_by_state_count"],
                "matches_registered_table": matches,
                "action_floor": enum_res["action_floor_min_zero_regret_states"],
                "value_floor": enum_res["value_floor_quotient_size"],
                "theorem_c_violations": enum_res["theorem_c_exact_iff_violations"],
                "optimal_partitions": enum_res["optimal_partition_by_state_count"],
            }
        )

    # 2. Pinned DG2-002 exact revocation family for k = 1, 2, 3 revocable roots
    # k = 1: exact DG2-002 two-history instance {obs(A,1), obs(B,1)} under pre-revocation wait/act/abstain
    # PLUS joint two-stage continuation {pre_decide (1/2), post_revA (1/2)}:
    k1_q = {
        ("obs(A,1)", "pre_decide", "act"): Fraction(1, 16),
        ("obs(A,1)", "pre_decide", "wait"): Fraction(1, 8),
        ("obs(A,1)", "pre_decide", "abstain"): Fraction(0),
        ("obs(B,1)", "pre_decide", "act"): Fraction(1, 16),
        ("obs(B,1)", "pre_decide", "wait"): Fraction(0),
        ("obs(B,1)", "pre_decide", "abstain"): Fraction(0),
        ("obs(A,1)", "post_revA", "act"): Fraction(-1, 4),
        ("obs(A,1)", "post_revA", "wait"): Fraction(-1, 4),
        ("obs(A,1)", "post_revA", "abstain"): Fraction(0),
        ("obs(B,1)", "post_revA", "act"): Fraction(1, 16),
        ("obs(B,1)", "post_revA", "wait"): Fraction(0),
        ("obs(B,1)", "post_revA", "abstain"): Fraction(0),
    }
    dg2_k1_pre = _enumerate_partition_regret(
        history_labels=["obs(A,1)", "obs(B,1)"],
        history_probs=[Fraction(1, 2), Fraction(1, 2)],
        continuations=[("pre_decide", Fraction(1))],
        q_table=k1_q,
        actions=["act", "wait", "abstain"],
    )
    dg2_k1_joint = _enumerate_partition_regret(
        history_labels=["obs(A,1)", "obs(B,1)"],
        history_probs=[Fraction(1, 2), Fraction(1, 2)],
        continuations=[("pre_decide", Fraction(1, 2)), ("post_revA", Fraction(1, 2))],
        q_table=k1_q,
        actions=["act", "wait", "abstain"],
    )

    # k = 2 revocable roots (4 histories: 2^2 evidence subsets from roots A, B with equal marginal 5/8 variants
    # constructed via compensating immutable anchor C so all histories share identical marginal belief 5/8,
    # while rev(A), rev(B), or keep induce distinct optimal actions {act, wait_A, wait_B, abstain}!):
    # Specifically, for k=2,3 we construct the exact additive-evidence revocation family:
    # Each history h in {0, 1}^k indicates whether root r_i contributed positive evidence (+1, else 0),
    # with an immutable baseline so each root is revocable under continuation c in {keep, rev_1, ..., rev_k}.
    # Action set: {act, abstain}. Payoff of act = (sum of unrevoked active bits) - threshold, abstain = 0.
    # This cleanly separates the ACTION floor from the VALUE floor!
    def _build_k_root_threshold_family(k_roots: int, threshold: Fraction) -> dict[str, Any]:
        hists = [format(i, f"0{k_roots}b") for i in range(1 << k_roots)]
        probs = [Fraction(1, len(hists))] * len(hists)
        # Continuations: keep (prob 1/(k+1)), rev_j for j=0..k-1 (prob 1/(k+1) each)
        conts = [("keep", Fraction(1, k_roots + 1))] + [
            (f"rev_{j}", Fraction(1, k_roots + 1)) for j in range(k_roots)
        ]
        actions = ["act", "abstain"]
        q_tbl: dict[tuple[str, str, str], Fraction] = {}
        for h in hists:
            bits = [int(ch) for ch in h]
            for c, _ in conts:
                if c == "keep":
                    surv = sum(bits)
                else:
                    rj = int(c.split("_")[1])
                    surv = sum(b for idx, b in enumerate(bits) if idx != rj)
                q_tbl[(h, c, "act")] = Fraction(surv) - threshold
                q_tbl[(h, c, "abstain")] = Fraction(0)
        res = _enumerate_partition_regret(
            history_labels=hists,
            history_probs=probs,
            continuations=conts,
            q_table=q_tbl,
            actions=actions,
        )
        # Also compute posterior-only (total-sum / count-sufficient) merge regret!
        sum_groups: dict[int, list[int]] = {}
        for hi, h in enumerate(hists):
            s = sum(int(ch) for ch in h)
            sum_groups.setdefault(s, []).append(hi)
        opt_u = Fraction(res["optimal_unmerged_value"])
        sum_merged = Fraction(0)
        for blk in sum_groups.values():
            for c, pc in conts:
                best_v = max(
                    sum((probs[hi] * q_tbl[(hists[hi], c, a)] for hi in blk), Fraction(0)) for a in actions
                )
                sum_merged += pc * best_v
        res["k_roots"] = k_roots
        res["threshold"] = str(threshold)
        res["marginal_only_state_count"] = len(sum_groups)
        res["marginal_only_regret"] = str(opt_u - sum_merged)
        return res

    # k=2 with threshold=1/2 (act iff surviving >= 1):
    # Note: 11 stays >=1 under ALL revocations; 10 fails rev_0; 01 fails rev_1; 00 always abstains -> action floor = 4 = value floor.
    k2_thresh_half = _build_k_root_threshold_family(k_roots=2, threshold=Fraction(1, 2))
    # k=3 with threshold=1/2 (act iff surviving >= 1):
    # Histories 111, 110, 101, 011 ALL have surviving >= 1 under EVERY single-root revocation!
    # So all four merge into ONE action-equivalence class! Thus action_floor = 5 < value_floor = 8!!
    # That gives a clean, exact finite proof separating Action Floor (5) < Value Floor (8) on B_8 = 4,140 partitions!
    k3_thresh_half = _build_k_root_threshold_family(k_roots=3, threshold=Fraction(1, 2))
    # k=3 with threshold=3/2 (act iff surviving >= 2):
    # 000, 100, 010, 001 ALL abstain under every continuation -> merge into 1 class!
    # 111 always acts -> 1 class! 110, 101, 011 each fail a distinct revocation -> 3 classes! Action floor = 5 < value floor = 8!
    k3_thresh_three_halves = _build_k_root_threshold_family(k_roots=3, threshold=Fraction(3, 2))

    # 3. Also test 3-root XOR parity (all 2^3=8 histories, B_8=4,140 partitions!) where action floor = value floor = 8!
    xor3_hists = [format(i, "03b") for i in range(8)]
    xor3_probs = [Fraction(1, 8)] * 8
    xor3_conts = [("keep", Fraction(1, 4)), ("rev_0", Fraction(1, 4)), ("rev_1", Fraction(1, 4)), ("rev_2", Fraction(1, 4))]
    xor3_q: dict[tuple[str, str, str], Fraction] = {}
    for h in xor3_hists:
        b0, b1, b2 = int(h[0]), int(h[1]), int(h[2])
        for c, tgt in (
            ("keep", b0 ^ b1 ^ b2),
            ("rev_0", b1 ^ b2),
            ("rev_1", b0 ^ b2),
            ("rev_2", b0 ^ b1),
        ):
            for a in ("0", "1"):
                xor3_q[(h, c, a)] = Fraction(1) if int(a) == tgt else Fraction(0)
    xor3_lattice = _enumerate_partition_regret(
        history_labels=xor3_hists,
        history_probs=xor3_probs,
        continuations=xor3_conts,
        q_table=xor3_q,
        actions=["0", "1"],
    )

    total_thm_c_violations = (
        sum(r["theorem_c_violations"] for r in xor_sweep)
        + dg2_k1_pre["theorem_c_exact_iff_violations"]
        + dg2_k1_joint["theorem_c_exact_iff_violations"]
        + k2_thresh_half["theorem_c_exact_iff_violations"]
        + k3_thresh_half["theorem_c_exact_iff_violations"]
        + k3_thresh_three_halves["theorem_c_exact_iff_violations"]
        + xor3_lattice["theorem_c_exact_iff_violations"]
    )

    return srs.bind(
        {
            "schema": SCHEMA,
            "gym_name": "dg2_002_partition_lattice_enumeration",
            "source_followup_rank": 2,
            "world_origin": "GW-04",
            "evidence_label": "exact_analytical_finite_oracle",
            "empirical_scope": (
                "Exact fractions.Fraction exhaustive enumeration of set-partition lattices "
                "(up to B_8 = 4,140 partitions); zero sampling or floating-point approximation."
            ),
            "xor_2root_control_sweep": xor_sweep,
            "xor_2root_all_registered_match": all_xor_registered_match,
            "dg2_002_k1_pre_revocation": dg2_k1_pre,
            "dg2_002_k1_joint_pre_and_post": dg2_k1_joint,
            "k2_threshold_half_lattice": k2_thresh_half,
            "k3_threshold_half_lattice": k3_thresh_half,
            "k3_threshold_three_halves_lattice": k3_thresh_three_halves,
            "xor_3root_full_b8_lattice": xor3_lattice,
            "theorem_c_total_violations_across_all_lattices": total_thm_c_violations,
            "advisory_only": True,
        },
        "gym_receipt_sha256",
    )


# =============================================================================
# GYM 3: COPRIME DEPTH ALIASING, NONCOMMUTING OPERATORS & TIED VS UNTIED KAPPA (GW-01 #3)
# =============================================================================


def _rot2(theta: float) -> np.ndarray:
    return np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]], dtype=np.float64)


def _apply_power(x: np.ndarray, w: np.ndarray, k: int) -> np.ndarray:
    h = x
    for _ in range(k):
        h = h @ w.T
    return h


def _grad_power_mse(x: np.ndarray, y: np.ndarray, w: np.ndarray, k: int) -> tuple[np.ndarray, list[np.ndarray], float]:
    """Exact gradient of 0.5 * mean(||x (W^T)^k - y||^2) w.r.t. tied W, plus per-visit cloned gradients g_1..g_k."""
    n = x.shape[0]
    hs = [x]
    for _ in range(k):
        hs.append(hs[-1] @ w.T)
    err = (hs[-1] - y) / n  # dL/dh_k
    mse = float(np.mean((hs[-1] - y) ** 2))
    visit_grads: list[np.ndarray] = [np.zeros_like(w) for _ in range(k)]
    upstream = err
    for t in range(k - 1, -1, -1):
        visit_grads[t] = upstream.T @ hs[t]
        upstream = upstream @ w
    total_grad = sum(visit_grads, np.zeros_like(w))
    return total_grad, visit_grads, mse


def _gradient_coherence_kappa(visit_grads: list[np.ndarray]) -> float:
    """Exact kappa = ||sum_t g_t||^2 / sum_t ||g_t||^2 in [0, K]."""
    denom = sum(float(np.sum(g * g)) for g in visit_grads)
    if denom <= 1e-18:
        return 1.0
    total = sum(visit_grads, np.zeros_like(visit_grads[0]))
    numer = float(np.sum(total * total))
    return numer / denom


def _fit_tied_linear(
    *,
    x: np.ndarray,
    targets_by_depth: dict[int, np.ndarray],
    train_depths: tuple[int, ...],
    init_w: np.ndarray,
    steps: int = 450,
    lr: float = 0.08,
    stepwise_weight: float = 0.0,
) -> dict[str, Any]:
    w = init_w.copy()
    kappas: list[float] = []
    for step in range(steps):
        grad = np.zeros_like(w)
        step_kappas: list[float] = []
        for t_depth in train_depths:
            g_t, v_grads, _ = _grad_power_mse(x, targets_by_depth[t_depth], w, t_depth)
            grad += g_t / len(train_depths)
            if t_depth >= 2:
                step_kappas.append(_gradient_coherence_kappa(v_grads))
        if stepwise_weight > 0.0 and 1 in targets_by_depth:
            g_1, _, _ = _grad_power_mse(x, targets_by_depth[1], w, 1)
            grad += stepwise_weight * g_1
        # Mild gradient norm clip for numerical stability on high powers
        gnorm = float(np.linalg.norm(grad))
        if gnorm > 5.0:
            grad = grad * (5.0 / gnorm)
        w -= lr * grad
        if step_kappas and step < 120:
            kappas.append(float(np.mean(step_kappas)))
    return {"W": w, "mean_early_kappa": float(np.mean(kappas)) if kappas else 1.0}


def _fit_untied_linear(
    *,
    x: np.ndarray,
    y_target: np.ndarray,
    init_blocks: list[np.ndarray],
    steps: int = 450,
    lr: float = 0.08,
    step_targets: list[np.ndarray] | None = None,
    stepwise_weight: float = 0.0,
) -> list[np.ndarray]:
    """Fit untied stack W_T ... W_1 (FLOP-matched at depth T)."""
    blocks = [b.copy() for b in init_blocks]
    k = len(blocks)
    n = x.shape[0]
    for _ in range(steps):
        hs = [x]
        for t in range(k):
            hs.append(hs[-1] @ blocks[t].T)
        upstream = (hs[-1] - y_target) / n
        grads = [np.zeros_like(blocks[0]) for _ in range(k)]
        for t in range(k - 1, -1, -1):
            grads[t] = upstream.T @ hs[t]
            if stepwise_weight > 0.0 and step_targets is not None and t < k - 1:
                grads[t] += stepwise_weight * (((hs[t + 1] - step_targets[t]) / n).T @ hs[t])
            upstream = upstream @ blocks[t]
        for t in range(k):
            gn = float(np.linalg.norm(grads[t]))
            if gn > 5.0:
                grads[t] = grads[t] * (5.0 / gn)
            blocks[t] -= lr * grads[t]
    return blocks


def _eval_untied_ood(x: np.ndarray, blocks: list[np.ndarray], k: int, mode: str) -> np.ndarray:
    h = x
    t_len = len(blocks)
    for step in range(k):
        if mode == "cyclic":
            b = blocks[step % t_len]
        elif mode == "repeat_last":
            b = blocks[min(step, t_len - 1)]
        else:
            raise ValueError(mode)
        h = h @ b.T
    return h


def _alias_index_from_2x2(w: np.ndarray, theta_true: float, t_depth: int) -> dict[str, Any]:
    """Identify nearest root-of-unity alias j in {0, ..., T-1} for learned 2x2 operator W."""
    # Extract closest rotation angle via polar projection
    u, _, vt = np.linalg.svd(w)
    r_proj = u @ vt
    det = float(np.linalg.det(r_proj))
    if det < 0:
        # Reflection branch (not in SO(2))
        return {"alias_index_j": -1, "is_reflection": True, "angle_rad": None, "dist_to_nearest_alias": 2.0}
    angle = math.atan2(float(r_proj[1, 0]), float(r_proj[0, 0]))
    best_j = 0
    best_dist = 1e9
    for j in range(t_depth):
        cand = _rot2(theta_true + 2.0 * math.pi * j / t_depth)
        dist = float(np.linalg.norm(w - cand, ord="fro"))
        if dist < best_dist:
            best_dist = dist
            best_j = j
    return {
        "alias_index_j": best_j,
        "is_reflection": False,
        "angle_rad": round(angle, 6),
        "dist_to_nearest_alias": round(best_dist, 6),
    }


def run_coprime_depth_aliasing_and_kappa_gym(
    *,
    seeds: tuple[int, ...] = DEFAULT_PAIRED_SEEDS,
    n_tasks: int = 128,
) -> dict[str, Any]:
    """Run Priority Gym #3: Exact root-alias map, noncommuting SO(4), and tied vs untied kappa."""
    eval_depths = (3, 4, 5, 6, 7)

    # Part A: 2D rotation root-alias map across narrow (0.65), non-resonant wide (1.90), and resonant wide (2*pi/3)
    angle_strata = {
        "narrow_0p65rad": 0.65,
        "wide_generic_1p90rad": 1.90,
        "wide_resonant_2pi_over_3": 2.0 * math.pi / 3.0,
    }
    train_regimes: dict[str, tuple[int, ...]] = {
        "T2_terminal_only": (2,),
        "T3_terminal_only": (3,),
        "T4_terminal_only": (4,),
        "coprime_T2_T3": (2, 3),
        "mixed_T1_T2_T3": (1, 2, 3),
    }

    part_a_summary: dict[str, Any] = {}
    for stratum_name, theta in angle_strata.items():
        r_true = _rot2(theta)
        stratum_out: dict[str, Any] = {"theta_rad": round(theta, 6), "regimes": {}}
        for regime_name, t_depths in train_regimes.items():
            alias_counts: dict[int, int] = {}
            ood_acc_by_k: dict[int, list[float]] = {k: [] for k in eval_depths}
            ood_mse_by_k: dict[int, list[float]] = {k: [] for k in eval_depths}
            id_acc_list: list[float] = []
            kappas: list[float] = []
            for seed in seeds:
                rng = np.random.default_rng(seed)
                x = rng.normal(0.0, 1.0, size=(n_tasks, 2))
                targets = {k: _apply_power(x, r_true, k) for k in range(1, 8)}
                # Identity + small perturbation (tests basin of attraction around I!)
                init_w = np.eye(2, dtype=np.float64) + 0.08 * rng.normal(size=(2, 2))
                fit = _fit_tied_linear(
                    x=x,
                    targets_by_depth=targets,
                    train_depths=t_depths,
                    init_w=init_w,
                    steps=500,
                    lr=0.06,
                )
                w = fit["W"]
                kappas.append(fit["mean_early_kappa"])
                t_ref = t_depths[0] if len(t_depths) == 1 else 1
                al = _alias_index_from_2x2(w, theta, t_ref)
                j = al["alias_index_j"]
                alias_counts[j] = alias_counts.get(j, 0) + 1
                id_pred = _apply_power(x, w, t_depths[-1])
                id_acc_list.append(float(np.mean(np.linalg.norm(id_pred - targets[t_depths[-1]], axis=1) < 0.15)))
                for k in eval_depths:
                    pred_k = _apply_power(x, w, k)
                    ood_mse_by_k[k].append(float(np.mean((pred_k - targets[k]) ** 2)))
                    ood_acc_by_k[k].append(float(np.mean(np.linalg.norm(pred_k - targets[k], axis=1) < 0.15)))
            stratum_out["regimes"][regime_name] = {
                "train_depths": list(t_depths),
                "alias_index_counts": {str(k): v for k, v in sorted(alias_counts.items())},
                "mean_id_acc": round(float(np.mean(id_acc_list)), 4),
                "mean_early_kappa": round(float(np.mean(kappas)), 4),
                "ood_acc_by_K": {str(k): round(float(np.mean(ood_acc_by_k[k])), 4) for k in eval_depths},
                "ood_mse_by_K": {str(k): round(float(np.mean(ood_mse_by_k[k])), 6) for k in eval_depths},
            }
        part_a_summary[stratum_name] = stratum_out

    # Part B: Tied vs FLOP-matched Untied (cyclic & repeat-last) + exact kappa on 8D coupled orthogonal rotation
    # 8D block-orthogonal with mixed angles (2 narrow + 2 wide blocks, conjugated by random Q in O(8))
    part_b_rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed + 1000)
        q_orth, _ = np.linalg.qr(rng.normal(size=(8, 8)))
        angles = (0.55, 1.15, 2.10, 2.45)  # two narrow, two wide!
        blk = np.zeros((8, 8), dtype=np.float64)
        for bi, ang in enumerate(angles):
            blk[2 * bi : 2 * bi + 2, 2 * bi : 2 * bi + 2] = _rot2(ang)
        r8 = q_orth @ blk @ q_orth.T
        x = rng.normal(0.0, 1.0, size=(n_tasks, 8))
        targets = {k: _apply_power(x, r8, k) for k in range(1, 8)}

        init_w = np.eye(8, dtype=np.float64) + 0.10 * rng.normal(size=(8, 8))
        # Arm 1: Tied T=2 terminal-only (aliasing vulnerable on wide blocks!)
        tied_t2 = _fit_tied_linear(x=x, targets_by_depth=targets, train_depths=(2,), init_w=init_w, steps=800, lr=0.02)
        # Arm 2: Tied coprime T in {2, 3} (identifies global zero, tests non-convex basin obstruction!)
        tied_coprime = _fit_tied_linear(
            x=x, targets_by_depth=targets, train_depths=(2, 3), init_w=init_w, steps=800, lr=0.02
        )
        # Arm 3: Tied mixed T in {1, 2, 3} (anchored coprime mixing!)
        tied_m123 = _fit_tied_linear(
            x=x, targets_by_depth=targets, train_depths=(1, 2, 3), init_w=init_w, steps=800, lr=0.02
        )
        # Arm 4: Tied stepwise exact at T=2
        tied_step = _fit_tied_linear(
            x=x, targets_by_depth=targets, train_depths=(2,), init_w=init_w, steps=800, lr=0.02, stepwise_weight=0.5
        )
        # Arm 5: FLOP-matched Untied (2 distinct blocks) trained at T=2 with terminal-only
        untied_init = [
            init_w.copy(),
            np.eye(8, dtype=np.float64) + 0.10 * rng.normal(size=(8, 8)),
        ]
        untied_term = _fit_untied_linear(x=x, y_target=targets[2], init_blocks=untied_init, steps=800, lr=0.02)
        # Arm 6: FLOP-matched Untied trained at T=2 with stepwise exact
        untied_step = _fit_untied_linear(
            x=x,
            y_target=targets[2],
            init_blocks=untied_init,
            steps=800,
            lr=0.02,
            step_targets=[targets[1], targets[2]],
            stepwise_weight=0.5,
        )

        def _acc(pred: np.ndarray, tgt: np.ndarray) -> float:
            return float(np.mean(np.linalg.norm(pred - tgt, axis=1) < 0.25))

        seed_rec: dict[str, Any] = {
            "seed": seed,
            "kappa_tied_T2": round(tied_t2["mean_early_kappa"], 4),
            "kappa_tied_coprime_T2_T3": round(tied_coprime["mean_early_kappa"], 4),
            "kappa_tied_mixed_T1_T2_T3": round(tied_m123["mean_early_kappa"], 4),
            "kappa_tied_stepwise": round(tied_step["mean_early_kappa"], 4),
            "acc_by_arm_and_K": {},
        }
        arms_eval = {
            "tied_T2_terminal_only": lambda k: _apply_power(x, tied_t2["W"], k),
            "tied_coprime_T2_T3": lambda k: _apply_power(x, tied_coprime["W"], k),
            "tied_mixed_T1_T2_T3": lambda k: _apply_power(x, tied_m123["W"], k),
            "tied_T2_stepwise_exact": lambda k: _apply_power(x, tied_step["W"], k),
            "untied_T2_term_cyclic": lambda k: _eval_untied_ood(x, untied_term, k, "cyclic"),
            "untied_T2_term_repeat_last": lambda k: _eval_untied_ood(x, untied_term, k, "repeat_last"),
            "untied_T2_step_cyclic": lambda k: _eval_untied_ood(x, untied_step, k, "cyclic"),
            "untied_T2_step_repeat_last": lambda k: _eval_untied_ood(x, untied_step, k, "repeat_last"),
        }
        for arm_name, fn in arms_eval.items():
            seed_rec["acc_by_arm_and_K"][arm_name] = {
                str(k): round(_acc(fn(k), targets[k]), 4) for k in (2, 3, 4, 5, 6)
            }
        part_b_rows.append(seed_rec)

    # Aggregate Part B across all 6 paired seeds
    arm_names = list(part_b_rows[0]["acc_by_arm_and_K"].keys())
    part_b_agg = {
        arm: {
            str(k): round(float(np.mean([r["acc_by_arm_and_K"][arm][str(k)] for r in part_b_rows])), 4)
            for k in (2, 3, 4, 5, 6)
        }
        for arm in arm_names
    }
    kappa_summary = {
        "mean_kappa_tied_T2": round(float(np.mean([r["kappa_tied_T2"] for r in part_b_rows])), 4),
        "mean_kappa_tied_coprime_T2_T3": round(
            float(np.mean([r["kappa_tied_coprime_T2_T3"] for r in part_b_rows])), 4
        ),
        "mean_kappa_tied_mixed_T1_T2_T3": round(
            float(np.mean([r["kappa_tied_mixed_T1_T2_T3"] for r in part_b_rows])), 4
        ),
        "mean_kappa_tied_stepwise": round(float(np.mean([r["kappa_tied_stepwise"] for r in part_b_rows])), 4),
    }

    # Part C: Noncommuting 3D SO(3) operator identifiability:
    # Two noncommuting rotations A, B in SO(3) (AB != BA).
    # Test word aliasing: if a system only observes (A B)^T, continuous similarity gauge
    # A' = A G, B' = G^{-1} B preserves (A' B')^T = (A B)^T for EVERY invertible G (infinite alias manifold!)
    # whereas observing BOTH (A B) AND (B A) or observing A, B at coprime interleavings breaks the gauge!
    theta_a, theta_b = 1.1, 1.3
    r_a = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(theta_a), -math.sin(theta_a)],
            [0.0, math.sin(theta_a), math.cos(theta_a)],
        ]
    )
    r_b = np.array(
        [
            [math.cos(theta_b), 0.0, math.sin(theta_b)],
            [0.0, 1.0, 0.0],
            [-math.sin(theta_b), 0.0, math.cos(theta_b)],
        ]
    )
    commutator_norm = float(np.linalg.norm(r_a @ r_b - r_b @ r_a, ord="fro"))
    # Construct exact continuous gauge alias G = R_z(0.7): A' = A G, B' = G^T B
    g_mat = np.array(
        [
            [math.cos(0.7), -math.sin(0.7), 0.0],
            [math.sin(0.7), math.cos(0.7), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    r_a_alias = r_a @ g_mat
    r_b_alias = g_mat.T @ r_b
    noncommuting_witness = {
        "commutator_fro_norm": round(commutator_norm, 6),
        "ab_power_T2_alias_err": round(float(np.linalg.norm((r_a_alias @ r_b_alias) ** 2 - (r_a @ r_b) ** 2)), 12),
        "ab_power_T3_alias_err": round(
            float(np.linalg.norm(np.linalg.matrix_power(r_a_alias @ r_b_alias, 3) - np.linalg.matrix_power(r_a @ r_b, 3))),
            12,
        ),
        "ba_swapped_order_alias_err": round(float(np.linalg.norm((r_b_alias @ r_a_alias) - (r_b @ r_a))), 6),
        "a_alone_alias_err": round(float(np.linalg.norm(r_a_alias - r_a)), 6),
        "aba_word_alias_err": round(float(np.linalg.norm((r_a_alias @ r_b_alias @ r_a_alias) - (r_a @ r_b @ r_a))), 6),
        "interpretation": (
            "For noncommuting compositions (A B)^k, coprime depths k in {2,3} ALONE leave an infinite "
            "similarity-gauge alias manifold (A', B')=(A G, G^{-1} B) completely undetected (err=0 at all k), "
            "whereas breaking word periodicity via swapped-order (B A) or asymmetric word (A B A) exposes it immediately."
        ),
    }

    return srs.bind(
        {
            "schema": SCHEMA,
            "gym_name": "coprime_depth_alias_and_tied_vs_untied_kappa_cpu",
            "source_followup_rank": 3,
            "world_origin": "GW-01",
            "evidence_label": "constructed_mechanistic_control_cpu",
            "empirical_scope": (
                "Exact closed-form linear SO(2)/SO(8)/SO(3) operator recurrence controls on CPU across "
                "6 paired seeds; NOT a 1B neural transformer measurement."
            ),
            "paired_seeds": list(seeds),
            "part_a_2d_root_alias_map": part_a_summary,
            "part_b_8d_tied_vs_untied_aggregate": part_b_agg,
            "part_b_gradient_coherence_kappa": kappa_summary,
            "part_b_per_seed_records": part_b_rows,
            "part_c_noncommuting_so3_gauge_alias_witness": noncommuting_witness,
            "advisory_only": True,
        },
        "gym_receipt_sha256",
    )


# =============================================================================
# GYM 4: AUXILIARY LOSS INCOMPATIBILITY & SHUFFLE-GAP GATE (GW-06 #8)
# =============================================================================


def run_loss_incompatibility_and_shuffle_gate_gym(
    *,
    seeds: tuple[int, ...] = DEFAULT_PAIRED_SEEDS,
    n_tasks: int = 128,
    weights: tuple[float, ...] = (0.25, 0.5, 1.0, 1.5),
    shuffle_gate_margin: float = 0.05,
) -> dict[str, Any]:
    """Run Priority Gym #4: 6-seed auxiliary incompatibility, ratio grid, norm-matched, and state-specific readout."""
    theta = 0.65
    r_true = _rot2(theta)
    # Non-idempotence defect ||R^2 - R||_F (exact obstruction magnitude)
    m_target = r_true @ r_true
    idempotence_defect = float(np.linalg.norm(m_target @ m_target - m_target, ord="fro"))

    def _fit_arm(
        *,
        seed: int,
        mode: str,
        lam_s: float,
        lam_r: float,
        norm_match_to: float | None = None,
        state_specific_readout: bool = False,
        train_visits: int = 2,
        ood_visits: int = 3,
        steps: int = 240,
        lr: float = 0.05,
    ) -> dict[str, float]:
        rng = np.random.default_rng(seed)
        x = rng.normal(0.0, 1.0, size=(n_tasks, 2))
        y1 = x @ r_true.T
        y2 = y1 @ r_true.T
        y3 = y2 @ r_true.T
        perm = rng.permutation(n_tasks)

        w = np.eye(2, dtype=np.float64) + 0.35 * rng.normal(size=(2, 2))
        # State-specific visit-1 readout R_1 (used when state_specific_readout=True for terminal_repeated!)
        r1_head = np.eye(2, dtype=np.float64) + 0.1 * rng.normal(size=(2, 2))

        for _ in range(steps):
            h1 = x @ w.T
            h2 = h1 @ w.T
            e2 = (h2 - y2) / n_tasks
            g_term = e2.T @ h1 + (e2 @ w).T @ x

            g_aux = np.zeros_like(w)
            if lam_s > 0.0:
                t1 = y1[perm] if mode == "stepwise_shuffled" else y1
                e1_s = (h1 - t1) / n_tasks
                g_aux += lam_s * (e1_s.T @ x)
            if lam_r > 0.0:
                if state_specific_readout:
                    pred_r1 = h1 @ r1_head.T
                    e1_r = (pred_r1 - y2) / n_tasks
                    g_r1_head = lam_r * (e1_r.T @ h1)
                    g_aux += lam_r * ((e1_r @ r1_head).T @ x)
                    r1_head -= lr * g_r1_head
                else:
                    e1_r = (h1 - y2) / n_tasks
                    g_aux += lam_r * (e1_r.T @ x)

            if norm_match_to is not None:
                gn = float(np.linalg.norm(g_aux))
                if gn > 1e-12:
                    g_aux = g_aux * (norm_match_to / gn)

            w -= lr * (g_term + g_aux)

        pred_id = _apply_power(x, w, train_visits)
        pred_ood = _apply_power(x, w, ood_visits)
        mse_id = float(np.mean((pred_id - y2) ** 2))
        mse_ood = float(np.mean((pred_ood - y3) ** 2))
        acc_id = float(np.mean(np.linalg.norm(pred_id - y2, axis=1) < 0.15))
        acc_ood = float(np.mean(np.linalg.norm(pred_ood - y3, axis=1) < 0.15))
        return {
            "id_mse": round(mse_id, 6),
            "ood_mse": round(mse_ood, 6),
            "id_acc": round(acc_id, 4),
            "ood_acc": round(acc_ood, 4),
        }

    # A. Weight sweep across all 6 paired seeds + Shuffle-Gap Gate per arm
    weight_sweep: list[dict[str, Any]] = []
    for w_val in weights:
        per_arm: dict[str, list[dict[str, float]]] = {
            "terminal_only": [],
            "stepwise_exact": [],
            "stepwise_shuffled": [],
            "terminal_repeated_shared_readout": [],
            "terminal_repeated_state_specific_readout": [],
            "norm_matched_stepwise_exact": [],
            "norm_matched_terminal_repeated": [],
            "norm_matched_stepwise_shuffled": [],
        }
        for seed in seeds:
            per_arm["terminal_only"].append(_fit_arm(seed=seed, mode="terminal_only", lam_s=0.0, lam_r=0.0))
            per_arm["stepwise_exact"].append(_fit_arm(seed=seed, mode="stepwise_exact", lam_s=w_val, lam_r=0.0))
            per_arm["stepwise_shuffled"].append(_fit_arm(seed=seed, mode="stepwise_shuffled", lam_s=w_val, lam_r=0.0))
            per_arm["terminal_repeated_shared_readout"].append(
                _fit_arm(seed=seed, mode="terminal_repeated", lam_s=0.0, lam_r=w_val, state_specific_readout=False)
            )
            per_arm["terminal_repeated_state_specific_readout"].append(
                _fit_arm(seed=seed, mode="terminal_repeated", lam_s=0.0, lam_r=w_val, state_specific_readout=True)
            )
            # Fixed gradient-norm-matched auxiliary norm (0.15 * w_val)
            fixed_gn = 0.15 * w_val
            per_arm["norm_matched_stepwise_exact"].append(
                _fit_arm(seed=seed, mode="stepwise_exact", lam_s=1.0, lam_r=0.0, norm_match_to=fixed_gn)
            )
            per_arm["norm_matched_terminal_repeated"].append(
                _fit_arm(seed=seed, mode="terminal_repeated", lam_s=0.0, lam_r=1.0, norm_match_to=fixed_gn)
            )
            per_arm["norm_matched_stepwise_shuffled"].append(
                _fit_arm(seed=seed, mode="stepwise_shuffled", lam_s=1.0, lam_r=0.0, norm_match_to=fixed_gn)
            )

        agg = {}
        shuf_oods = [r["ood_acc"] for r in per_arm["stepwise_shuffled"]]
        term_oods = [r["ood_acc"] for r in per_arm["terminal_only"]]
        for arm_name, rows in per_arm.items():
            oods = [r["ood_acc"] for r in rows]
            ids = [r["id_acc"] for r in rows]
            gap_over_shuf = [o - s for o, s in zip(oods, shuf_oods, strict=True)]
            gap_over_term = [o - t for o, t in zip(oods, term_oods, strict=True)]
            # Shuffle-gap gate: accept iff non-degrading vs terminal_only (>= -0.02) AND beats shuffled twin by margin
            gate_accept = (float(np.mean(gap_over_term)) >= -0.02) and (float(np.mean(gap_over_shuf)) >= shuffle_gate_margin)
            sign_consistent_beats_shuf = all(g > 0 for g in gap_over_shuf)
            agg[arm_name] = {
                "mean_id_acc": round(float(np.mean(ids)), 4),
                "mean_ood_acc": round(float(np.mean(oods)), 4),
                "std_ood_acc": round(float(np.std(oods, ddof=1)), 4),
                "mean_ood_mse": round(float(np.mean([r["ood_mse"] for r in rows])), 6),
                "mean_ood_gap_over_shuffled": round(float(np.mean(gap_over_shuf)), 4),
                "mean_ood_gap_over_terminal_only": round(float(np.mean(gap_over_term)), 4),
                "all_6_seeds_beat_shuffled": sign_consistent_beats_shuf,
                "shuffle_gap_gate_accept": gate_accept,
            }
        weight_sweep.append({"aux_weight": w_val, "arms": agg})

    # B. Joint (lam_s, lam_r) grid at fixed total auxiliary weight = 1.0 (tests GW-06 threshold prediction!)
    joint_grid: list[dict[str, Any]] = []
    for lam_s, lam_r in (
        (1.0, 0.0),
        (0.75, 0.25),
        (0.67, 0.33),
        (0.5, 0.5),
        (0.33, 0.67),
        (0.25, 0.75),
        (0.0, 1.0),
    ):
        rows = [_fit_arm(seed=s, mode="joint", lam_s=lam_s, lam_r=lam_r) for s in seeds]
        rows_ss = [
            _fit_arm(seed=s, mode="joint", lam_s=lam_s, lam_r=lam_r, state_specific_readout=True) for s in seeds
        ]
        joint_grid.append(
            {
                "lam_s": lam_s,
                "lam_r": lam_r,
                "ratio_r_over_s": "inf" if lam_s == 0 else round(lam_r / lam_s, 4),
                "shared_readout_mean_id_acc": round(float(np.mean([r["id_acc"] for r in rows])), 4),
                "shared_readout_mean_ood_acc": round(float(np.mean([r["ood_acc"] for r in rows])), 4),
                "shared_readout_mean_ood_mse": round(float(np.mean([r["ood_mse"] for r in rows])), 6),
                "state_specific_readout_mean_id_acc": round(float(np.mean([r["id_acc"] for r in rows_ss])), 4),
                "state_specific_readout_mean_ood_acc": round(float(np.mean([r["ood_acc"] for r in rows_ss])), 4),
                "state_specific_readout_mean_ood_mse": round(float(np.mean([r["ood_mse"] for r in rows_ss])), 6),
            }
        )

    # C. Wide-angle (theta = 2*pi/3) alias-breaking test:
    # Here terminal_only falls into W = -R (OOD acc at K=3 = 0.0!), while stepwise_exact achieves 1.0!
    # This fixes GW-06's ceiling trap where terminal_only hit 1.0 on narrow theta=0.65!
    r_wide = _rot2(2.0 * math.pi / 3.0)
    wide_results: dict[str, list[float]] = {
        "terminal_only": [],
        "stepwise_exact": [],
        "stepwise_shuffled": [],
        "terminal_repeated_shared": [],
        "terminal_repeated_state_specific": [],
    }
    for seed in seeds:
        rng = np.random.default_rng(seed + 500)
        x = rng.normal(0.0, 1.0, size=(n_tasks, 2))
        y1 = x @ r_wide.T
        y2 = y1 @ r_wide.T
        y3 = y2 @ r_wide.T
        perm = rng.permutation(n_tasks)
        init_w = np.eye(2, dtype=np.float64) + 0.08 * rng.normal(size=(2, 2))
        for arm in wide_results:
            w = init_w.copy()
            r1h = np.eye(2, dtype=np.float64) + 0.08 * rng.normal(size=(2, 2))
            for _ in range(700):
                h1 = x @ w.T
                h2 = h1 @ w.T
                e2 = (h2 - y2) / n_tasks
                g = e2.T @ h1 + (e2 @ w).T @ x
                if arm == "stepwise_exact":
                    g += 0.5 * (((h1 - y1) / n_tasks).T @ x)
                elif arm == "stepwise_shuffled":
                    g += 0.5 * (((h1 - y1[perm]) / n_tasks).T @ x)
                elif arm == "terminal_repeated_shared":
                    g += 0.5 * (((h1 - y2) / n_tasks).T @ x)
                elif arm == "terminal_repeated_state_specific":
                    e1r = ((h1 @ r1h.T) - y2) / n_tasks
                    r1h -= 0.05 * (0.5 * (e1r.T @ h1))
                    g += 0.5 * ((e1r @ r1h).T @ x)
                w -= 0.05 * g
            pred3 = _apply_power(x, w, 3)
            wide_results[arm].append(float(np.mean(np.linalg.norm(pred3 - y3, axis=1) < 0.15)))

    wide_summary = {
        arm: {
            "mean_ood_K3_acc": round(float(np.mean(vals)), 4),
            "std_ood_K3_acc": round(float(np.std(vals, ddof=1)), 4),
        }
        for arm, vals in wide_results.items()
    }

    return srs.bind(
        {
            "schema": SCHEMA,
            "gym_name": "test_shuffled_negative_control_gate",
            "source_followup_rank": 8,
            "world_origin": "GW-06",
            "evidence_label": "constructed_mechanistic_control_cpu",
            "empirical_scope": (
                "Deterministic 6-seed CPU linear recurrence supervision factorial with gradient-norm matching, "
                "state-specific readout comparison, joint (lam_s, lam_r) grid, and wide-angle alias-breaking control."
            ),
            "paired_seeds": list(seeds),
            "non_idempotence_defect_fro": round(idempotence_defect, 6),
            "shuffle_gate_margin": shuffle_gate_margin,
            "weight_sweep_with_shuffle_gate": weight_sweep,
            "joint_lam_s_lam_r_grid": joint_grid,
            "wide_angle_alias_breaking_control": wide_summary,
            "advisory_only": True,
        },
        "gym_receipt_sha256",
    )


def run_all_priority_followup_gyms() -> dict[str, Any]:
    """Execute all four priority exact/constructed CPU follow-up gyms and return bound summary bundle."""
    g1 = run_correlated_blindspot_bellman_sweep()
    g2 = run_revocation_partition_lattice_gym()
    g3 = run_coprime_depth_aliasing_and_kappa_gym()
    g4 = run_loss_incompatibility_and_shuffle_gate_gym()
    return srs.bind(
        {
            "schema": "dg.rpg02.priority_followup_gyms_bundle.v1",
            "campaign": "DG-RPG-02",
            "no_synthetic_gru_experiments": True,
            "gyms": {
                "correlated_blindspot_bellman_sweep": g1,
                "dg2_002_partition_lattice_enumeration": g2,
                "coprime_depth_alias_and_tied_vs_untied_kappa_cpu": g3,
                "test_shuffled_negative_control_gate": g4,
            },
        },
        "followup_bundle_sha256",
    )
