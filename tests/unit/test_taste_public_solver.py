"""A policy-side reference solver, deliberately restricted to public data."""
from __future__ import annotations

import itertools
import math

import pytest

from datagoblin.training_gym.taste_gym import generate


def subsets(n):
    return itertools.chain.from_iterable(itertools.combinations(range(n), i) for i in range(n + 1))


def order(scores):
    return sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)


def solve(p):
    task = p["family"]
    if task == "direction":
        known = set(p["known_results"])
        eligible = [i for i, x in enumerate(p["projects"]) if set(x["requires"]).issubset(known)]
        return [max(eligible, key=lambda i: (
            p["projects"][i]["signal"] * p["projects"][i]["impact"] / p["projects"][i]["cost"]
        ))]
    if task == "antecedents":
        papers, costs = p["paper_concepts"], p["reading_cost"]
        def score(a):
            concepts = set().union(*(set(papers[i]) for i in a))
            return sum(p["concept_weights"][i] for i in concepts)
        feasible = [a for a in subsets(len(papers)) if len(a) <= p["max_papers"]
                    and sum(costs[i] for i in a) <= p["budget"]]
        return max(feasible, key=score)
    if task == "mechanism":
        def gate(op, a, b):
            if op == 0:
                return int(bool(a and b))
            if op == 1:
                return int(bool(a or b))
            return int(a != b)
        n = p["variables"]
        for a in itertools.product(range(3), range(n), range(n), range(3), range(n)):
            op, i, j, outer, k = a
            if all(gate(outer, gate(op, (row >> i) % 2, (row >> j) % 2), (row >> k) % 2) == y
                   for row, y in p["observations"]):
                return a
        raise AssertionError("public examples inconsistent")
    if task == "hypothesis_ranking":
        weights = []
        for prior, rates in zip(p["prior_weights"], p["predicted_rates"], strict=True):
            prob = float(prior)
            for rate, n, k in zip(rates, p["trials"], p["hits"], strict=True):
                prob *= rate**k * (1 - rate)**(n - k)
            weights.append(prob)
        return order(weights)
    if task == "confound":
        edges = {tuple(edge) for edge in p["causal_edges"]}
        return [next(i for i in range(p["covariates"]) if (i, "T") in edges and (i, "Y") in edges)]
    if task == "allocation":
        cost = p["cost"]
        return max((a for a in subsets(len(cost)) if sum(cost[i] for i in a) <= p["budget"]),
                   key=lambda a: sum(p["impact_if_success"][i] * p["success_tenths"][i] for i in a))
    if task == "repair":
        cost, fixes = p["patch_cost"], p["patch_fixes"]
        def score(a):
            covered = set().union(*(set(fixes[i]) for i in a))
            return sum(p["fault_severity"][j] for j in covered) - sum(p["patch_risk"][i] for i in a)
        return max((a for a in subsets(len(cost))
                    if len(a) <= p["max_patches"] and sum(cost[i] for i in a) <= p["budget"]
                    and not any(all(i in a for i in pair) for pair in p["conflicting_pairs"])), key=score)
    if task == "execution_forecast":
        a, b = p["beta_prior"]
        s, f = p["observed_success"], p["observed_failure"]
        rate = (a + s) * math.prod(p["independent_gate_rates"]) / (a + b + s + f)
        return [min(range(11), key=lambda q: abs(rate - q / 10))]
    if task == "transport":
        target = {tuple(edge) for edge in p["target_edges"]}
        for a in itertools.permutations(range(p["nodes"])):
            if {(a[i], a[j], label) for i, j, label in p["source_edges"]} == target:
                return a
        raise AssertionError("no graph isomorphism")
    if task == "subproblem":
        best = {p["start"]: (0, (p["start"],))}
        for i, j, cost in p["checked_reductions"]:
            if i in best:
                candidate = (best[i][0] + cost, (*best[i][1], j))
                if j not in best or candidate < best[j]:
                    best[j] = candidate
        return best[p["goal"]][1]
    if task == "specialist":
        def utility(w, x):
            return sum(a * b for a, b in zip(w, x, strict=True))
        def sign(n):
            return (n > 0) - (n < 0)
        weights = [w for w in itertools.product(p["weight_domain"], repeat=p["dimensions"])
                   if all(sign(utility(w, x) - utility(w, y)) == s for x, y, s in p["comparisons"])]
        return order([sum(utility(w, x) for w in weights) for x in p["proposals"]])
    if task == "priority_update":
        mass = [w * (q if p["diagnostic_result"] else 1 - q)
                for w, q in zip(p["prior_weights"], p["diagnostic_positive_rates"], strict=True)]
        total = sum(mass)
        scores = [
            sum(m * (gain - cost) for m, gain in zip(mass, gains, strict=True)) / total
            for gains, cost in zip(p["payoff_by_hypothesis"], p["costs"], strict=True)
        ]
        return [max(range(len(scores) + 1), key=lambda i: scores[i] if i < len(scores) else 0)]
    raise ValueError(task)


@pytest.mark.parametrize("task", range(1, 13))
@pytest.mark.parametrize("difficulty", [1, 2, 3])
def test_independent_public_solver(task, difficulty):
    for i in range(4):
        ep = generate("public-independent-check-fixture", "dev", task, i, difficulty)
        result = ep.grade(solve(ep.public()))
        assert result["valid"]
        assert result["regret"] == pytest.approx(0, abs=1e-10)
