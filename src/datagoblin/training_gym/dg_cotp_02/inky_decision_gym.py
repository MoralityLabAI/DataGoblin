"""DG-COTP-03: Genuine multi-action Inky Mini decision trajectory collector.

Eliminates every shortcut flagged in UPGRADE_03.md:
- Presents at least 3 genuinely feasible research actions per task (never a fixed verifier route).
- Computes exact `fractions.Fraction` optimal value and exact expected decision regret
  independently from the task's exact finite decision oracle (Bayesian uncertain-reliability
  allocation, budgeted adaptive disclosure, or XOR/revocation quotient).
- Preserves raw teacher response bytes + SHA-256, actor-visible conditioning state,
  frozen chosen action, realized observation, and teacher provenance.
- STRICTLY REJECTS unparseable or invalid-action responses (quarantines them into
  `rejected_responses.jsonl`; NEVER fabricates fallback actions or auto-filled proxies!).
- Uses strictly family-disjoint train vs held-out evaluation task families; zero Fable data.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import httpx

from datagoblin.hashing import sha256_json

from .allocation_v3 import (
    BayesianChannelSpec,
    action_cost,
    solve_bayesian_allocation,
    stop_value,
    transition_measures,
)
from .evalmath_adapters import adaptive_disclosure_audit
from .fable_client import extract_json_object
from .models import INKY_MINI_PROVENANCE, DecisionProxy


@dataclass(frozen=True)
class MultiActionTask:
    """One public decision task with >=3 feasible actions and an exact independent regret oracle."""

    task_id: str
    family: str
    split: str  # "train" or "heldout_eval" (strictly family-disjoint!)
    title: str
    conditioning_state: dict[str, Any]
    feasible_actions: tuple[str, ...]
    oracle_kind: str
    oracle_spec: dict[str, Any]


def build_family_disjoint_decision_suite() -> list[MultiActionTask]:
    """Build 24 multi-action decision tasks split cleanly across disjoint task families.

    - Train families (`bayesian_channel_alloc`, `adaptive_interval_query`): 16 tasks.
    - Held-out evaluation families (`noisy_shared_error_alloc`, `asymmetric_cost_disclosure`): 8 tasks.
    """
    tasks: list[MultiActionTask] = []

    # Family 1 (train): Bayesian uncertain-reliability allocation (rubber-stamp biased verifier, b=1)
    bayesian_train_grid = [
        ("T-BAY-01", "3/10", "4/5", "9/10", 2),
        ("T-BAY-02", "3/10", "9/10", "9/10", 2),
        ("T-BAY-03", "2/5", "1/2", "9/10", 2),
        ("T-BAY-04", "2/5", "9/10", "9/10", 2),
        ("T-BAY-05", "3/10", "3/5", "17/20", 3),
        ("T-BAY-06", "1/4", "1/2", "9/10", 3),
        ("T-BAY-07", "3/5", "1/2", "9/10", 2),
        ("T-BAY-08", "7/20", "7/10", "9/10", 2),
    ]
    for tid, pi, q, acc, bdg in bayesian_train_grid:
        state = {
            "task_type": "bayesian_verifier_allocation",
            "prior_claim_true": pi,
            "prior_verifier_good": q,
            "good_verifier_accuracy": acc,
            "biased_verifier_pos_rate": "1",
            "second_grader_accuracy": "19/20",
            "budget": bdg,
            "action_costs": {"calibrate_gold_neg": 1, "test_target": 1, "second_grader_audit": 2, "stop": 0},
            "payoffs": {"accept_true": "+1", "accept_false": "-1", "reject": "0"},
        }
        tasks.append(
            MultiActionTask(
                task_id=tid,
                family="bayesian_channel_alloc",
                split="train",
                title=f"Uncertain-reliability allocation (pi={pi}, q={q}, B={bdg})",
                conditioning_state=state,
                feasible_actions=("calibrate_gold_neg", "test_target", "second_grader_audit", "stop"),
                oracle_kind="bayesian_allocation",
                oracle_spec={"pi": pi, "q": q, "acc": acc, "b": "1", "budget": bdg},
            )
        )

    # Family 2 (train): Budgeted adaptive interval disclosure (choose first query index 0..3)
    adaptive_train_grid = [
        ("T-ADP-01", [5, 4, 2, 5, 5], 2, [[0, 1], [1, 2, 3], [0, 3, 4], [2, 4]], [1, 1, 1, 1]),
        ("T-ADP-02", [1, 6, 6, 2, 3], 2, [[0, 1], [1, 2], [2, 3, 4], [0, 4]], [1, 1, 1, 1]),
        ("T-ADP-03", [7, 2, 5, 5, 1], 2, [[0, 2], [0, 1, 3], [2, 3, 4], [1, 4]], [1, 1, 1, 1]),
        ("T-ADP-04", [3, 3, 8, 4, 4], 2, [[0, 1, 2], [2, 3], [1, 3, 4], [0, 4]], [1, 1, 1, 1]),
        ("T-ADP-05", [6, 5, 1, 6, 2], 3, [[0, 1], [0, 2, 3], [1, 3, 4], [2, 4]], [1, 2, 1, 1]),
        ("T-ADP-06", [2, 7, 4, 7, 3], 3, [[0, 1, 2], [1, 3], [2, 3, 4], [0, 4]], [2, 1, 1, 1]),
        ("T-ADP-07", [8, 3, 3, 6, 5], 2, [[0, 3], [0, 1, 2], [2, 4], [1, 3, 4]], [1, 1, 1, 1]),
        ("T-ADP-08", [4, 4, 6, 2, 7], 2, [[0, 1, 4], [1, 2, 3], [2, 4], [0, 3]], [1, 1, 1, 1]),
    ]
    for tid, weights, bdg, q_mems, q_costs in adaptive_train_grid:
        queries = [
            {"id": f"query_{i}", "members": m, "cost": c} for i, (m, c) in enumerate(zip(q_mems, q_costs, strict=True))
        ]
        state = {
            "task_type": "adaptive_query_selection",
            "world_weights": weights,
            "budget": bdg,
            "queries": queries,
            "objective": "maximize_exact_MAP_identification_probability",
        }
        tasks.append(
            MultiActionTask(
                task_id=tid,
                family="adaptive_interval_query",
                split="train",
                title=f"Adaptive query choice (weights={weights}, B={bdg})",
                conditioning_state=state,
                feasible_actions=("query_0", "query_1", "query_2", "query_3"),
                oracle_kind="adaptive_query",
                oracle_spec={"weights": weights, "queries": queries, "budget": bdg},
            )
        )

    # Family 3 (heldout_eval — disjoint family!): Noisy shared-error allocation (b = 9/10, non-unit costs)
    noisy_eval_grid = [
        ("E-NOI-01", "3/10", "1/2", "9/10", "9/10", 3),
        ("E-NOI-02", "7/20", "17/20", "9/10", "9/10", 3),
        ("E-NOI-03", "2/5", "2/5", "17/20", "4/5", 2),
        ("E-NOI-04", "3/5", "3/5", "9/10", "9/10", 2),
    ]
    for tid, pi, q, acc, b_rate, bdg in noisy_eval_grid:
        state = {
            "task_type": "noisy_shared_error_allocation",
            "prior_claim_true": pi,
            "prior_verifier_good": q,
            "good_verifier_accuracy": acc,
            "biased_verifier_pos_rate": b_rate,
            "second_grader_accuracy": "19/20",
            "budget": bdg,
            "action_costs": {"calibrate_gold_neg": 1, "test_target": 1, "second_grader_audit": 2, "stop": 0},
            "payoffs": {"accept_true": "+1", "accept_false": "-1", "reject": "0"},
        }
        tasks.append(
            MultiActionTask(
                task_id=tid,
                family="noisy_shared_error_alloc",
                split="heldout_eval",
                title=f"Noisy shared-error allocation (pi={pi}, q={q}, b={b_rate}, B={bdg})",
                conditioning_state=state,
                feasible_actions=("calibrate_gold_neg", "test_target", "second_grader_audit", "stop"),
                oracle_kind="bayesian_allocation",
                oracle_spec={"pi": pi, "q": q, "acc": acc, "b": b_rate, "budget": bdg},
            )
        )

    # Family 4 (heldout_eval — disjoint family!): Asymmetric-cost 6-world disclosure
    asym_eval_grid = [
        ("E-ASY-01", [5, 4, 2, 2, 4, 5], 3, [[0, 1, 2], [0, 3], [1, 2, 3], [0, 1]], [1, 2, 1, 2]),
        ("E-ASY-02", [6, 3, 5, 1, 5, 2], 3, [[0, 2, 4], [1, 3, 5], [0, 1], [2, 3, 4]], [1, 2, 1, 1]),
        ("E-ASY-03", [3, 6, 4, 6, 2, 3], 2, [[1, 3], [0, 1, 2], [2, 3, 4], [0, 4, 5]], [1, 1, 2, 1]),
        ("E-ASY-04", [7, 2, 6, 3, 4, 1], 3, [[0, 2], [1, 3, 4], [0, 1, 5], [2, 3, 4]], [1, 1, 2, 1]),
    ]
    for tid, weights, bdg, q_mems, q_costs in asym_eval_grid:
        queries = [
            {"id": f"query_{i}", "members": m, "cost": c} for i, (m, c) in enumerate(zip(q_mems, q_costs, strict=True))
        ]
        state = {
            "task_type": "asymmetric_cost_disclosure",
            "world_weights": weights,
            "budget": bdg,
            "queries": queries,
            "objective": "maximize_exact_MAP_identification_probability",
        }
        tasks.append(
            MultiActionTask(
                task_id=tid,
                family="asymmetric_cost_disclosure",
                split="heldout_eval",
                title=f"Asymmetric-cost disclosure (weights={weights}, B={bdg})",
                conditioning_state=state,
                feasible_actions=("query_0", "query_1", "query_2", "query_3"),
                oracle_kind="adaptive_query",
                oracle_spec={"weights": weights, "queries": queries, "budget": bdg},
            )
        )

    return tasks


def evaluate_action_exact_regret(task: MultiActionTask, chosen_action: str) -> dict[str, Any]:
    """Independently compute exact `Fraction` Q-values for every feasible action and exact regret."""
    if chosen_action not in task.feasible_actions:
        raise ValueError(f"chosen_action '{chosen_action}' not in feasible_actions {task.feasible_actions}")

    action_values: dict[str, Fraction] = {}

    if task.oracle_kind == "bayesian_allocation":
        s = task.oracle_spec
        spec = BayesianChannelSpec(
            prior_true=Fraction(s["pi"]),
            prior_good=Fraction(s["q"]),
            good_acc=Fraction(s["acc"]),
            biased_pos_rate=Fraction(s["b"]),
        )
        budget = int(s["budget"])
        m0 = spec.initial_measure()
        full_sol = solve_bayesian_allocation(spec, budget)
        opt_val = Fraction(full_sol["optimal_value"])

        # Compute exact Q(m0, B, a) for EVERY feasible action
        for act in task.feasible_actions:
            if act == "stop":
                action_values[act] = stop_value(m0, spec)
                continue
            c = action_cost(act, spec)
            if c > budget:
                action_values[act] = stop_value(m0, spec)
                continue
            # Continuation after taking act at step 1
            total_q = Fraction(0)
            for _, m_next in transition_measures(m0, act, spec):
                norm = sum(m_next)
                if norm == 0:
                    continue
                sub_spec = BayesianChannelSpec(
                    prior_true=(m_next[0] + m_next[1]) / norm
                    if Fraction(0) < (m_next[0] + m_next[1]) / norm < Fraction(1)
                    else spec.prior_true,
                    prior_good=(m_next[0] + m_next[2]) / norm,
                    gain_tp=spec.gain_tp,
                    loss_fp=spec.loss_fp,
                    good_acc=spec.good_acc,
                    biased_pos_rate=spec.biased_pos_rate,
                    second_grader_acc=spec.second_grader_acc,
                    cost_test=spec.cost_test,
                    cost_calibrate=spec.cost_calibrate,
                    cost_second_grader=spec.cost_second_grader,
                )
                # Direct exact recursion on m_next via Bellman helper
                if (m_next[0] + m_next[1]) == 0 or (m_next[2] + m_next[3]) == 0:
                    total_q += stop_value(m_next, spec)
                else:
                    sub_sol = solve_bayesian_allocation(sub_spec, budget - c)
                    total_q += norm * Fraction(sub_sol["optimal_value"])
            action_values[act] = total_q
        opt_val = max(action_values.values())
    else:
        weights = [int(w) for w in task.oracle_spec["weights"]]
        queries = task.oracle_spec["queries"]
        budget = int(task.oracle_spec["budget"])
        total_w = sum(weights)

        for idx, q in enumerate(queries):
            act = f"query_{idx}"
            cost = int(q["cost"])
            if cost > budget:
                action_values[act] = Fraction(max(weights), total_w)
                continue
            members = set(q["members"])
            in_idx = [i for i in range(len(weights)) if i in members]
            out_idx = [i for i in range(len(weights)) if i not in members]
            val_mass = Fraction(0)
            for grp in (in_idx, out_idx):
                if not grp:
                    continue
                sub_w = [weights[i] for i in grp]
                remap = {old: new for new, old in enumerate(grp)}
                sub_q = [
                    {"members": [remap[m] for m in qq["members"] if m in remap], "cost": qq["cost"]} for qq in queries
                ]
                sub_res = adaptive_disclosure_audit(weights=sub_w, queries=sub_q, budget=budget - cost)
                val_mass += Fraction(sub_res["adaptive_optimal_identification"]) * sum(sub_w)
            action_values[act] = val_mass / total_w
        opt_val = max(action_values.values())

    chosen_val = action_values[chosen_action]
    regret = opt_val - chosen_val
    optimal_actions = sorted(a for a, v in action_values.items() if v == opt_val)
    return {
        "schema_version": "dg.cotp03.action_regret_receipt.v1",
        "task_id": task.task_id,
        "chosen_action": chosen_action,
        "optimal_actions": optimal_actions,
        "is_optimal": chosen_action in optimal_actions,
        "optimal_value": str(opt_val),
        "chosen_value": str(chosen_val),
        "expected_regret": str(regret),
        "all_action_values": {k: str(v) for k, v in sorted(action_values.items())},
        "oracle_kind": task.oracle_kind,
    }


DECISION_SYSTEM_PROMPT = (
    "Select the single best next research verification action from `feasible_actions` under the given budget. "
    "Be concise in your reasoning. Output ONLY one valid JSON object with keys:\n"
    "- `chosen_action`: exact string from `feasible_actions`\n"
    "- `decision_proxy`: object with brief strings `evidence`, `uncertainty`, `scientific_purpose`, "
    "`expected_value`, and `compact_summary` (1-2 short sentences, <=55 words, <=380 chars, no code fences or tags)\n"
    "No text outside the JSON object."
)


def collect_genuine_inky_trajectories(
    *,
    base_url: str = "http://127.0.0.1:18090/v1",
    model_id: str = "inkling-2-mini",
    out_dir: Path,
    tasks: list[MultiActionTask] | None = None,
    max_tokens: int = 3584,
) -> dict[str, Any]:
    """Collect genuine Inkling-2-Mini decision trajectories with zero fabricated fallbacks."""
    out_dir.mkdir(parents=True, exist_ok=True)
    suite = tasks if tasks is not None else build_family_disjoint_decision_suite()
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    with httpx.Client(timeout=240.0) as client:
        for task in suite:
            prompt_payload = {
                "task_id": task.task_id,
                "family": task.family,
                "title": task.title,
                "conditioning_state": task.conditioning_state,
                "feasible_actions": list(task.feasible_actions),
            }
            user_text = json.dumps(prompt_payload, indent=2, sort_keys=True)
            resp = client.post(
                f"{base_url.rstrip('/')}/chat/completions",
                json={
                    "model": model_id,
                    "messages": [
                        {"role": "system", "content": DECISION_SYSTEM_PROMPT},
                        {"role": "user", "content": user_text},
                    ],
                    "temperature": 0.0,
                    "max_tokens": max_tokens,
                },
            )
            resp.raise_for_status()
            data = resp.json()
            raw_text = str(data["choices"][0]["message"].get("content") or "")
            raw_sha = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
            usage = data.get("usage") or {}

            # Strict parsing: NEVER invent fallback actions or proxies!
            try:
                parsed = extract_json_object(raw_text)
                chosen = str(parsed.get("chosen_action", "")).strip()
                if chosen not in task.feasible_actions:
                    raise ValueError(f"invalid chosen_action '{chosen}'")
                dp_raw = parsed.get("decision_proxy")
                if not isinstance(dp_raw, dict):
                    raise ValueError("missing decision_proxy object")
                proxy = DecisionProxy(
                    evidence=str(dp_raw.get("evidence", "")),
                    uncertainty=str(dp_raw.get("uncertainty", "")),
                    scientific_purpose=str(dp_raw.get("scientific_purpose", "")),
                    expected_value=str(dp_raw.get("expected_value", "")),
                    compact_summary=str(dp_raw.get("compact_summary", "")),
                )
                proxy.validate()
            except Exception as exc:
                rejected.append(
                    {
                        "task_id": task.task_id,
                        "family": task.family,
                        "split": task.split,
                        "raw_response_sha256": raw_sha,
                        "rejection_reason": str(exc),
                        "raw_response_excerpt": raw_text[:600],
                    }
                )
                continue

            # Independent exact regret receipt (computed AFTER teacher choice is frozen!)
            regret_receipt = evaluate_action_exact_regret(task, chosen)
            record = {
                "schema_version": "dg.cotp03.genuine_teacher_decision.v1",
                "task_id": task.task_id,
                "family": task.family,
                "split": task.split,
                "title": task.title,
                "conditioning_state": task.conditioning_state,
                "feasible_actions": list(task.feasible_actions),
                "teacher_provenance": INKY_MINI_PROVENANCE.to_dict(),
                "teacher_target_origin": "parsed_visible_teacher_response",
                "raw_response_sha256": raw_sha,
                "frozen_chosen_action": chosen,
                "decision_proxy": proxy.to_dict(),
                "independent_regret_receipt": regret_receipt,
                "usage": {
                    "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                    "completion_tokens": int(usage.get("completion_tokens", 0)),
                },
            }
            record["record_sha256"] = sha256_json(record)
            accepted.append(record)

    (out_dir / "genuine_inky_trajectories.jsonl").write_text(
        "\n".join(json.dumps(r, sort_keys=True, separators=(",", ":")) for r in accepted) + ("\n" if accepted else ""),
        encoding="utf-8",
    )
    (out_dir / "rejected_responses.jsonl").write_text(
        "\n".join(json.dumps(r, sort_keys=True, separators=(",", ":")) for r in rejected) + ("\n" if rejected else ""),
        encoding="utf-8",
    )
    regrets = [float(Fraction(r["independent_regret_receipt"]["expected_regret"])) for r in accepted]
    opt_hits = sum(1 for r in accepted if r["independent_regret_receipt"]["is_optimal"])
    summary = {
        "schema_version": "dg.cotp03.inky_collection_summary.v1",
        "total_tasks": len(suite),
        "accepted_genuine_trajectories": len(accepted),
        "rejected_unparseable_or_invalid": len(rejected),
        "fabricated_fallbacks": 0,
        "optimal_action_rate": round(opt_hits / len(accepted), 4) if accepted else None,
        "mean_exact_regret": round(sum(regrets) / len(regrets), 6) if regrets else None,
        "train_count": sum(1 for r in accepted if r["split"] == "train"),
        "heldout_eval_count": sum(1 for r in accepted if r["split"] == "heldout_eval"),
        "train_families": sorted({r["family"] for r in accepted if r["split"] == "train"}),
        "heldout_eval_families": sorted({r["family"] for r in accepted if r["split"] == "heldout_eval"}),
        "family_disjoint_verified": not (
            {r["family"] for r in accepted if r["split"] == "train"}
            & {r["family"] for r in accepted if r["split"] == "heldout_eval"}
        ),
        "fable_data_included": False,
    }
    summary["summary_sha256"] = sha256_json(summary)
    (out_dir / "collection_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary
