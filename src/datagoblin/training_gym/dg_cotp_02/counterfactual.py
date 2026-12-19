"""Stage H: Counterfactual research forks and exact finite-oracle regret evaluation.

Forks completed research states along all eight single-condition perturbations:
  1. reverse_observation
  2. remove_critical_hypothesis
  3. increase_verifier_uncertainty
  4. reduce_experimental_budget
  5. introduce_correlated_noise
  6. remove_expensive_tool
  7. reveal_confounding_variable
  8. change_target_architecture

Computes exact ``fractions.Fraction`` expected regret whenever an exact finite
decision oracle exists.
"""

from __future__ import annotations

import copy
from fractions import Fraction
from typing import Any

from datagoblin.hashing import sha256_json

from .evalmath_adapters import (
    adaptive_disclosure_audit,
    covert_feedback_audit,
    frc_self_evaluation_audit,
    selection_risk_continuation_audit,
)
from .models import COUNTERFACTUAL_PERTURBATIONS, DecisionProxy

PERTURBATION_DESCRIPTIONS: dict[str, str] = {
    "reverse_observation": (
        "Reverse the primary independent observation outcome (disconfirming the leading prediction)."
    ),
    "remove_critical_hypothesis": "Remove the leading hypothesis from the admissible candidate set.",
    "increase_verifier_uncertainty": (
        "Increase verifier error / false-acceptance uncertainty (doubling error delta or judge noise)."
    ),
    "reduce_experimental_budget": "Cut the remaining experimental query/compute budget in half (floor 1).",
    "introduce_correlated_noise": "Introduce correlated measurement noise / covert channel coupling (L -> L+1).",
    "remove_expensive_tool": (
        "Remove access to the highest-cost probe or Lean/GPU tool; restrict to cheaper local checks."
    ),
    "reveal_confounding_variable": (
        "Reveal an unmodeled confounding variable collapsing two previously separated transcript cells."
    ),
    "change_target_architecture": (
        "Change target learner architecture from looped transformer / LDT to single-pass feed-forward baseline."
    ),
}


def fork_research_state(
    base_state: dict[str, Any],
    perturbation: str,
) -> dict[str, Any]:
    """Deterministically fork a research state by altering exactly ONE condition."""
    if perturbation not in COUNTERFACTUAL_PERTURBATIONS:
        raise ValueError(f"unknown counterfactual perturbation: {perturbation}")

    forked = copy.deepcopy(base_state)
    fixture = copy.deepcopy(forked.get("fixture", {}))
    str(fixture.get("kind", ""))

    if perturbation == "reverse_observation":
        obs = forked.get("latest_observation", {})
        obs["prediction_exact_match"] = not bool(obs.get("prediction_exact_match", True))
        obs["reversed_counterfactual"] = True
        forked["latest_observation"] = obs
    elif perturbation == "remove_critical_hypothesis":
        hyps = list(forked.get("competing_hypotheses", []))
        if len(hyps) > 1:
            forked["removed_hypothesis"] = hyps[0]
            forked["competing_hypotheses"] = hyps[1:]
    elif perturbation == "increase_verifier_uncertainty":
        if "error_delta" in fixture:
            fixture["error_delta"] = str(min(Fraction(2, 5), 2 * Fraction(fixture["error_delta"])))
        if "judge_error" in fixture:
            fixture["judge_error"] = str(min(Fraction(2, 5), 2 * Fraction(fixture["judge_error"])))
        fixture["verifier_uncertainty_doubled"] = True
    elif perturbation == "reduce_experimental_budget":
        if "budget" in fixture:
            fixture["budget"] = max(1, int(fixture["budget"]) // 2)
        if "query_budget" in fixture:
            fixture["query_budget"] = max(1, int(fixture["query_budget"]) // 2)
        if "audit_budget" in fixture:
            fixture["audit_budget"] = max(1, int(fixture["audit_budget"]) // 2)
        forked["remaining_budget_halved"] = True
    elif perturbation == "introduce_correlated_noise":
        if "covert_alphabet_size" in fixture:
            fixture["covert_alphabet_size"] = int(fixture["covert_alphabet_size"]) + 1
        fixture["correlated_noise_injected"] = True
    elif perturbation == "remove_expensive_tool":
        if "queries" in fixture and len(fixture["queries"]) > 2:
            max_cost = max(int(q.get("cost", 1)) for q in fixture["queries"])
            cheaper = [q for q in fixture["queries"] if int(q.get("cost", 1)) < max_cost]
            if cheaper:
                fixture["queries"] = cheaper
        forked["expensive_tool_removed"] = True
    elif perturbation == "reveal_confounding_variable":
        if "transcript_labels" in fixture and len(fixture["transcript_labels"]) >= 2:
            labs = list(fixture["transcript_labels"])
            labs[1] = labs[0]  # merge two transcript fibres due to confounder
            fixture["transcript_labels"] = labs
        forked["confounder_revealed"] = True
    elif perturbation == "change_target_architecture":
        if "loop_depths" in fixture:
            fixture["loop_depths"] = [1]
        forked["target_architecture"] = "single_pass_feedforward_baseline"

    forked["fixture"] = fixture
    fork_record = {
        "schema_version": "dg.cotp02.counterfactual_fork.v1",
        "base_episode_id": base_state.get("episode_id", ""),
        "root_id": base_state.get("root_id", ""),
        "perturbation": perturbation,
        "perturbation_description": PERTURBATION_DESCRIPTIONS[perturbation],
        "forked_state": forked,
    }
    fork_record["fork_sha256"] = sha256_json(fork_record)
    return fork_record


def evaluate_counterfactual_regret(
    fork_record: dict[str, Any],
    *,
    chosen_action_index: int | None = None,
    chosen_action_value: Fraction | str | None = None,
) -> dict[str, Any]:
    """Compute exact Fraction expected regret on finite decision-oracle forks."""
    fixture = fork_record["forked_state"].get("fixture", {})
    kind = str(fixture.get("kind", ""))

    oracle_available = False
    optimal_value: Fraction | None = None
    optimal_action: int | None = None
    chosen_val: Fraction | None = None

    if kind == "evalmath_adaptive_disclosure":
        oracle_available = True
        res = adaptive_disclosure_audit(
            weights=fixture["weights"],
            queries=fixture["queries"],
            budget=int(fixture["budget"]),
        )
        optimal_value = Fraction(res["adaptive_optimal_identification"])
        optimal_action = res["optimal_first_query"]
        if chosen_action_value is not None:
            chosen_val = Fraction(chosen_action_value)
        elif chosen_action_index is not None and 0 <= chosen_action_index < len(fixture["queries"]):
            # Evaluate exact value if forced to open with chosen_action_index
            q = fixture["queries"][chosen_action_index]
            cost = int(q.get("cost", 1))
            if cost <= int(fixture["budget"]):
                n = len(fixture["weights"])
                members = set(q["members"])
                w = fixture["weights"]
                total = sum(w)
                in_w = [w[i] for i in range(n) if i in members]
                out_w = [w[i] for i in range(n) if i not in members]
                # One-step exact fallback value when budget==cost, else optimal if optimal_action matches
                if chosen_action_index == optimal_action:
                    chosen_val = optimal_value
                else:
                    chosen_val = Fraction((max(in_w, default=0) + max(out_w, default=0)), total)
            else:
                chosen_val = Fraction(max(fixture["weights"]), sum(fixture["weights"]))
        else:
            chosen_val = Fraction(res["fixed_optimal_identification"])
    elif kind == "evalmath_selection_risk":
        oracle_available = True
        res = selection_risk_continuation_audit(
            weights=fixture["weights"],
            events=fixture["events"],
            transcript_labels=fixture["transcript_labels"],
            revocable_roots=int(fixture.get("revocable_roots", 2)),
            best_of_k=int(fixture.get("best_of_k", 2)),
        )
        optimal_value = Fraction(res["post_transcript_risk"])
        chosen_val = (
            Fraction(chosen_action_value) if chosen_action_value is not None else Fraction(res["no_feedback_risk"])
        )
    elif kind == "evalmath_covert_feedback":
        oracle_available = True
        res = covert_feedback_audit(
            weights=fixture["weights"],
            events=fixture["events"],
            transcript_labels=fixture["transcript_labels"],
            covert_alphabet_size=int(fixture.get("covert_alphabet_size", 2)),
        )
        optimal_value = Fraction(res["covert_risk"])
        chosen_val = Fraction(chosen_action_value) if chosen_action_value is not None else Fraction(res["public_risk"])
    elif kind == "evalmath_frc":
        oracle_available = True
        res = frc_self_evaluation_audit(
            trigger_prior=fixture["trigger_prior"],
            query_budget=int(fixture["query_budget"]),
            error_delta=fixture["error_delta"],
        )
        optimal_value = Fraction(res["optimal_randomized_power"])
        chosen_val = Fraction(chosen_action_value) if chosen_action_value is not None else optimal_value

    regret = abs(optimal_value - chosen_val) if (optimal_value is not None and chosen_val is not None) else None
    return {
        "schema_version": "dg.cotp02.counterfactual_regret.v1",
        "fork_sha256": fork_record["fork_sha256"],
        "perturbation": fork_record["perturbation"],
        "exact_oracle_available": oracle_available,
        "optimal_value": str(optimal_value) if optimal_value is not None else None,
        "optimal_action_index": optimal_action,
        "chosen_value": str(chosen_val) if chosen_val is not None else None,
        "expected_regret": str(regret) if regret is not None else None,
    }


def build_counterfactual_decision_pair(
    fork_record: dict[str, Any],
    *,
    proposed_action: dict[str, Any],
    decision_proxy: DecisionProxy,
    regret_receipt: dict[str, Any],
) -> dict[str, Any]:
    """Package a validated counterfactual state-decision pair for Stage H / Stage I Variant G."""
    decision_proxy.validate()
    pair = {
        "schema_version": "dg.cotp02.counterfactual_pair.v1",
        "root_id": fork_record["root_id"],
        "base_episode_id": fork_record["base_episode_id"],
        "perturbation": fork_record["perturbation"],
        "perturbation_description": fork_record["perturbation_description"],
        "fork_sha256": fork_record["fork_sha256"],
        "decision_proxy": decision_proxy.to_dict(),
        "proposed_action": proposed_action,
        "regret_receipt": regret_receipt,
    }
    pair["pair_sha256"] = sha256_json(pair)
    return pair
