"""Exact finite-horizon research allocation control; no model calls.

Each action purchases a Bernoulli verification opportunity with known success
probability and positive integer cost. A root pays once on first success.
Failures update only the remaining budget under this declared independent,
stationary model. This is a toy decision oracle, not calibrated Fable economics.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache


@dataclass(frozen=True)
class Action:
    root: int
    effort: str
    cost: int
    probability: Fraction


def allocation_oracle(values: tuple[Fraction, ...], actions: tuple[Action, ...], budget: int) -> dict:
    if budget < 0 or any(v < 0 for v in values):
        raise ValueError("negative budget or value")
    for a in actions:
        if not 0 <= a.root < len(values) or a.cost < 1 or not 0 <= a.probability <= 1:
            raise ValueError("invalid action")

    @lru_cache(None)
    def solve(done: int, left: int) -> tuple[Fraction, int | None]:
        best, choice = Fraction(0), None
        for i, a in enumerate(actions):
            if a.cost > left or done & (1 << a.root):
                continue
            success = values[a.root] + solve(done | (1 << a.root), left - a.cost)[0]
            failure = solve(done, left - a.cost)[0]
            q = a.probability * success + (1 - a.probability) * failure
            if q > best:
                best, choice = q, i
        return best, choice

    def evaluate(policy: str) -> Fraction:
        @lru_cache(None)
        def rec(done: int, left: int) -> Fraction:
            available = [a for a in actions if a.cost <= left and not done & (1 << a.root)]
            if policy != "greedy":
                available = [a for a in available if a.effort == policy]
            if not available:
                return Fraction(0)
            a = max(available, key=lambda a: (values[a.root] * a.probability / a.cost, -a.root))
            return (
                a.probability * (values[a.root] + rec(done | (1 << a.root), left - a.cost))
                + (1 - a.probability) * rec(done, left - a.cost)
            )
        return rec(0, budget)

    best, choice = solve(0, budget)
    baselines = {policy: evaluate(policy) for policy in ("high", "xhigh", "greedy")}
    return {"evidence": "exact finite toy control", "budget": budget, "optimal_value": str(best),
            "first_action_index": choice, "baselines": {k: str(v) for k, v in baselines.items()},
            "regret": {k: str(best - v) for k, v in baselines.items()},
            "states": solve.cache_info().currsize}


def xor_memory_control(epsilon: Fraction) -> dict:
    """Exact DG2-013-style control, independently enumerate the four worlds."""
    if not 0 <= epsilon <= Fraction(1, 2):
        raise ValueError("epsilon outside declared range")
    joint = {(x, y): (Fraction(1, 2) + (epsilon if x == y else -epsilon)) / 2
             for x in range(2) for y in range(2)}
    # Compression erases x before observing y.
    compressed_success = sum(max(sum(p for (x, yy), p in joint.items()
                                     if yy == y and (x ^ yy) == t)
                                 for t in range(2)) for y in range(2))
    prediction_tv = max(abs(2 * joint[x, 1] - Fraction(1, 2)) for x in range(2))
    return {"epsilon": str(epsilon), "prediction_tv": str(prediction_tv),
            "full_success": "1", "compressed_success": str(compressed_success),
            "decision_regret": str(1 - compressed_success), "evidence": "exact four-world control"}
