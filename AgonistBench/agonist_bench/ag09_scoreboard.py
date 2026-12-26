"""AGONIST-09 2D (N, V) Pareto Scoreboard, Gate-Floor Selector & Policy-Decision Distillation.

Reporting invariants:
  - Total verified novelty `N` and marginal epistemic value `V` form a 2D Pareto frontier.
  - Hardware & overhead metrics (`npu_seconds`, `gen_tokens_per_s`, `peak_resident_gb`,
    `failed_rollout_cost`, `grader_overhead`) are reported SEPARATELY alongside `N/time` and `V/time`.
  - A frozen weighted utility selector `U_w = w_N * (N/hr) + w_V * (V/hr)` operates strictly
    POST-GATE: policies failing correctness, provenance, privacy, or rights gates can NEVER buy
    their way onto the frontier or into selection.
  - Policy-decision distillation preserves rejected, duplicate, false/fabricated, and unjustified
    abstention examples as explicit negative supervision.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from agonist_bench.arch03_schemas import sha256_canonical

AG09_DISTILL_SCHEMA = "datagoblin.agonist_09.policy_distill.v1"


def _violation_count(row: dict[str, Any]) -> int:
    if "policy_gate_violations" in row:
        return int(row["policy_gate_violations"])
    return int(row.get("gate_failures", 0))


def compute_2d_pareto_frontier(
    rows: Sequence[dict[str, Any]],
    *,
    x_key: str = "total_N",
    y_key: str = "total_V",
) -> dict[str, Any]:
    """Compute exact upward-oriented 2D Pareto frontier over gate-feasible rows only."""
    feasible: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for r in rows:
        viols = _violation_count(r)
        if viols == 0:
            feasible.append(r)
        else:
            excluded.append({"policy_id": r["policy_id"], "policy_gate_violations": viols})

    frontier: list[str] = []
    for a in feasible:
        ax, ay = float(a[x_key]), float(a[y_key])
        dominated = False
        for b in feasible:
            if b["policy_id"] == a["policy_id"]:
                continue
            bx, by = float(b[x_key]), float(b[y_key])
            if (bx >= ax and by >= ay) and (bx > ax or by > ay):
                dominated = True
                break
        if not dominated:
            frontier.append(str(a["policy_id"]))

    return {
        "axes": [x_key, y_key],
        "feasible_policies": [str(r["policy_id"]) for r in feasible],
        "excluded_gate_failures": excluded,
        "pareto_frontier": sorted(frontier),
    }


def select_by_frozen_utility(
    rows: Sequence[dict[str, Any]],
    *,
    w_N: float = 0.5,
    w_V: float = 0.5,
) -> dict[str, Any]:
    """Frozen post-gate deployment selector: `w_N*(N/hr) + w_V*(V/hr)` over gate-passing rows ONLY."""
    eligible = [r for r in rows if _violation_count(r) == 0]
    if not eligible:
        return {
            "selected_policy": None,
            "reason": "no_policy_passed_all_hard_gates",
            "weights": {"w_N": w_N, "w_V": w_V},
            "ranked_eligible": [],
        }
    ranked = sorted(
        (
            {
                "policy_id": str(r["policy_id"]),
                "N_per_machine_hour": float(r["N_per_machine_hour"]),
                "V_per_machine_hour": float(r["V_per_machine_hour"]),
                "weighted_utility_per_hr": round(
                    w_N * float(r["N_per_machine_hour"]) + w_V * float(r["V_per_machine_hour"]), 3
                ),
            }
            for r in eligible
        ),
        key=lambda x: (-x["weighted_utility_per_hr"], x["policy_id"]),
    )
    return {
        "selected_policy": ranked[0]["policy_id"],
        "weights": {"w_N": w_N, "w_V": w_V},
        "gate_bypass_possible": False,
        "ranked_eligible": ranked,
    }


def distill_policy_records(policy_outputs: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Export `archive_state -> question -> outcome -> (N, V) -> cost`, preserving negatives."""
    out: list[dict[str, Any]] = []
    role_counts: dict[str, int] = {}
    for pol in policy_outputs:
        for rec in pol.get("records") or []:
            role = str(rec.get("supervision_role") or "unknown")
            role_counts[role] = role_counts.get(role, 0) + 1
            row = {
                "schema": AG09_DISTILL_SCHEMA,
                "policy_id": rec["policy_id"],
                "step": rec["step"],
                "archive_state_digest": rec["archive_state_digest"],
                "question_selected": {
                    "action_id": rec["action_id"],
                    "mutator_used": rec.get("mutator_used"),
                    "niche_cell": rec["niche_cell"],
                    "behavior_prob": rec.get("behavior_prob"),
                },
                "independent_outcome": {
                    "gates": rec["gates"],
                    "all_gates_pass": rec["all_gates_pass"],
                    "admitted": rec["admitted"],
                    "is_duplicate": rec["is_duplicate"],
                },
                "marginal_N": rec["marginal_N"],
                "marginal_V": rec["marginal_V"],
                "actual_cost": rec["cost"],
                "supervision_role": role,
            }
            row["record_sha256"] = sha256_canonical(row)[:16]
            out.append(row)
    return out, dict(sorted(role_counts.items()))
