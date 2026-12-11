"""Phase 3: Experimental Economics — Research Utility, Cost Regimes, Budget-Constrained Oracle & Pareto Frontier.

Measures total research utility accounting explicitly for:
  - Decision payoff (exact correctness / zero-regret minus exact rational regret),
  - Inference reasoning tokens (separate from tool compute),
  - Tool invocations (count + invalid/redundant penalties),
  - Execution latency (simulated/measured solver + verifier seconds),
  - Experimental acquisition fees (milli-utility).

Evaluates empirical Pareto frontiers across multiple cost regimes and computes exact
budget-constrained oracle routing upper bounds.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

# Four distinct experimental economics cost regimes (utility units per resource).
ECONOMIC_REGIMES: dict[str, dict[str, float]] = {
    "low_overhead": {
        "c_tok_per_1k": 0.05,
        "c_call": 0.02,
        "c_lat_per_sec": 0.01,
        "c_acq_per_milli": 0.001,
        "eff_alpha_call": 200.0,
        "eff_beta_ms": 0.5,
    },
    "balanced": {
        "c_tok_per_1k": 0.08,
        "c_call": 0.06,
        "c_lat_per_sec": 0.05,
        "c_acq_per_milli": 0.0015,
        "eff_alpha_call": 500.0,
        "eff_beta_ms": 1.0,
    },
    "high_tool_cost": {
        "c_tok_per_1k": 0.06,
        "c_call": 0.16,
        "c_lat_per_sec": 0.12,
        "c_acq_per_milli": 0.0025,
        "eff_alpha_call": 1500.0,
        "eff_beta_ms": 2.0,
    },
    "tight_latency_budget": {
        "c_tok_per_1k": 0.10,
        "c_call": 0.12,
        "c_lat_per_sec": 0.25,
        "c_acq_per_milli": 0.002,
        "eff_alpha_call": 1200.0,
        "eff_beta_ms": 4.0,
    },
}


def row_effective_cost(row: dict[str, Any], regime_name: str = "balanced") -> float:
    """Compute token-equivalent effective compute cost combining reasoning, calls, latency, and fee."""
    cfg = ECONOMIC_REGIMES[regime_name]
    tok = float(row.get("reasoning_tokens", row.get("generated_tokens", 0)))
    calls = float(row.get("tool_calls", 0))
    lat_ms = float(row.get("solver_ms", 0.0)) + float(row.get("verifier_ms", 0.0))
    fee = float(row.get("solver_fee_milli", 0.0))
    return tok + cfg["eff_alpha_call"] * calls + cfg["eff_beta_ms"] * lat_ms + 2.0 * fee


def row_research_utility(row: dict[str, Any], regime_name: str = "balanced") -> float:
    """Compute total net research utility for one episode under a specified economic cost regime."""
    cfg = ECONOMIC_REGIMES[regime_name]
    if row.get("truncated"):
        payoff = -0.25
    elif row.get("correct"):
        payoff = 1.0
    else:
        reg = float(Fraction(row["regret"])) if row.get("regret") is not None else 0.5
        payoff = -0.25 * min(2.0, reg)

    # Hard safety penalty if an invalid certificate were ever accepted.
    if int(row.get("invalid_certs_accepted", 0)) > 0:
        payoff -= 2.0

    tok_cost = cfg["c_tok_per_1k"] * (float(row.get("reasoning_tokens", row.get("generated_tokens", 0))) / 1000.0)
    call_cost = cfg["c_call"] * float(row.get("tool_calls", 0))
    lat_sec = (float(row.get("solver_ms", 0.0)) + float(row.get("verifier_ms", 0.0))) / 1000.0
    lat_cost = cfg["c_lat_per_sec"] * lat_sec
    acq_cost = cfg["c_acq_per_milli"] * float(row.get("solver_fee_milli", 0.0))
    return payoff - tok_cost - call_cost - lat_cost - acq_cost


def summarize_economics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize total research utility and effective compute across all 4 economic cost regimes."""
    n = max(1, len(rows))
    out: dict[str, Any] = {}
    for rname in ECONOMIC_REGIMES:
        utils = [row_research_utility(r, rname) for r in rows]
        costs = [row_effective_cost(r, rname) for r in rows]
        acc = sum(int(bool(r["correct"])) for r in rows) / n
        mean_cost = sum(costs) / n
        out[rname] = {
            "accuracy": round(acc, 4),
            "mean_research_utility": round(sum(utils) / n, 4),
            "total_research_utility": round(sum(utils), 3),
            "mean_effective_cost": round(mean_cost, 1),
            "utility_per_1k_eff_cost": round((sum(utils) / max(1.0, sum(costs))) * 1000.0, 4),
            "acc_under_1500_eff": round(
                sum(int(r["correct"] and c <= 1500.0) for r, c in zip(rows, costs, strict=True)) / n, 4
            ),
            "acc_under_2500_eff": round(
                sum(int(r["correct"] and c <= 2500.0) for r, c in zip(rows, costs, strict=True)) / n, 4
            ),
        }
    return out


def compute_budget_constrained_oracle(
    candidate_arms_rows: dict[str, list[dict[str, Any]]],
    *,
    regime_name: str = "balanced",
    per_item_cost_cap: float | None = None,
) -> list[dict[str, Any]]:
    """Compute exact per-item utility-maximizing oracle routing over candidate policy trajectories.

    When ``per_item_cost_cap`` is specified, only candidate trajectories within the cap are eligible
    (falling back to the lowest-cost trajectory if none fit), giving a true budget-constrained oracle.
    """
    arm_names = sorted(candidate_arms_rows)
    if not arm_names:
        return []
    indexed = {arm: {(r["root"], int(r["order"])): r for r in rows} for arm, rows in candidate_arms_rows.items()}
    common_keys = sorted(set.intersection(*(set(m.keys()) for m in indexed.values())))
    oracle_rows: list[dict[str, Any]] = []
    for key in common_keys:
        cands = [indexed[arm][key] for arm in arm_names]
        if per_item_cost_cap is not None:
            feasible = [c for c in cands if row_effective_cost(c, regime_name) <= per_item_cost_cap]
            pool = feasible if feasible else [min(cands, key=lambda c: row_effective_cost(c, regime_name))]
        else:
            pool = cands
        best = max(
            pool,
            key=lambda c: (
                row_research_utility(c, regime_name),
                int(bool(c["correct"])),
                -row_effective_cost(c, regime_name),
            ),
        )
        oracle_rows.append({**best, "arm": f"oracle_{regime_name}", "oracle_source_arm": best.get("arm", "unknown")})
    return oracle_rows


def compute_pareto_frontier(
    arms_rows: dict[str, list[dict[str, Any]]],
    *,
    regime_name: str = "balanced",
) -> dict[str, Any]:
    """Identify non-dominated policies on (mean_effective_cost [min], accuracy [max], mean_utility [max])."""
    points: list[dict[str, Any]] = []
    for arm, rows in sorted(arms_rows.items()):
        if not rows:
            continue
        es = summarize_economics(rows)[regime_name]
        points.append(
            {
                "arm": arm,
                "accuracy": es["accuracy"],
                "mean_research_utility": es["mean_research_utility"],
                "mean_effective_cost": es["mean_effective_cost"],
                "mean_reasoning_tokens": round(sum(float(r.get("reasoning_tokens", 0)) for r in rows) / len(rows), 1),
                "mean_tool_calls": round(sum(float(r.get("tool_calls", 0)) for r in rows) / len(rows), 3),
                "mean_solver_ms": round(sum(float(r.get("solver_ms", 0.0)) for r in rows) / len(rows), 2),
                "mean_fee_milli": round(sum(float(r.get("solver_fee_milli", 0.0)) for r in rows) / len(rows), 2),
            }
        )

    frontier: list[str] = []
    for p in points:
        dominated = False
        for q in points:
            if q["arm"] == p["arm"]:
                continue
            if (
                q["mean_effective_cost"] <= p["mean_effective_cost"]
                and q["accuracy"] >= p["accuracy"]
                and q["mean_research_utility"] >= p["mean_research_utility"]
                and (
                    q["mean_effective_cost"] < p["mean_effective_cost"]
                    or q["accuracy"] > p["accuracy"]
                    or q["mean_research_utility"] > p["mean_research_utility"]
                )
            ):
                dominated = True
                break
        p["pareto_optimal"] = not dominated
        if not dominated:
            frontier.append(p["arm"])
    return {"regime": regime_name, "points": points, "pareto_frontier_arms": frontier}
