"""DG-TASTE-01: deterministic, finite research-decision environments.

The evaluator owns the episode and its utility table. Policies receive observation
only. This module is deliberately independent of neural and provider backends.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import random
from dataclasses import dataclass
from typing import Any

VERSION = "dg-taste-01-v1"
TASKS = (
    "direction", "antecedents", "mechanism", "hypothesis_ranking",
    "confound", "allocation", "repair", "execution_forecast",
    "transport", "subproblem", "specialist", "priority_update",
)
SPLITS = ("train", "dev", "test")
Action = tuple[int, ...]
Utilities = dict[Action, float]


@dataclass(frozen=True)
class Episode:
    observation: dict[str, Any]
    utilities: Utilities
    outcome: int | None = None

    def public(self) -> dict[str, Any]:
        # The caller cannot mutate evaluator state through this copy.
        return json.loads(json.dumps(self.observation))

    def oracle(self) -> Action:
        return max(self.utilities, key=lambda a: (self.utilities[a], a))

    def grade(self, action: Any) -> dict[str, Any]:
        valid = (
            isinstance(action, (list, tuple))
            and all(type(x) is int for x in action)
            and tuple(action) in self.utilities
        )
        if not valid:
            return {"valid": False, "reward": 0.0, "regret": 1.0}
        a = tuple(action)
        value = self.utilities[a]
        best = max(self.utilities.values())
        worst = min(self.utilities.values())
        gap = best - worst
        regret = (best - value) / gap if gap > 1e-12 else 0.0
        reward = 1.0 - regret
        if self.outcome is not None:
            reward = 1.0 - (a[0] / 10 - self.outcome) ** 2
            regret = best - value
        return {
            "valid": True, "reward": reward, "regret": regret,
            "utility": value, "oracle_utility": best,
        }


def _seed(root: str, split: str, task: int, index: int, difficulty: int) -> int:
    if not root or split not in SPLITS or not 1 <= task <= 12:
        raise ValueError("invalid root, split or task")
    if type(index) is not int or index < 0 or difficulty not in (1, 2, 3):
        raise ValueError("invalid index or difficulty")
    payload = json.dumps([VERSION, root, split, task, index, difficulty])
    return int.from_bytes(hashlib.sha256(payload.encode()).digest(), "big")


def _subsets(n: int, limit: int) -> list[Action]:
    return [a for k in range(limit + 1) for a in itertools.combinations(range(n), k)]


def _ranking(scores: list[float]) -> Utilities:
    pairs = [(i, j) for i, j in itertools.combinations(range(len(scores)), 2)
             if abs(scores[i] - scores[j]) > 1e-10]
    values = {}
    for a in itertools.permutations(range(len(scores))):
        pos = {x: i for i, x in enumerate(a)}
        correct = sum((pos[i] < pos[j]) == (scores[i] > scores[j]) for i, j in pairs)
        values[a] = correct / len(pairs) if pairs else 1.0
    return values


def _direction(r: random.Random, d: int):
    n = 4 + d
    known = set(r.sample(range(n), n // 2))
    projects = []
    scores = {}
    for i in range(n + 1):
        deps = sorted(r.sample(range(n), r.randint(1, min(3, n))))
        signal, impact, cost = r.randint(1, 9), r.randint(1, 9), r.randint(1, 5)
        if i < 2:
            deps = [sorted(known)[i]]
        projects.append({"requires": deps, "signal": signal, "impact": impact, "cost": cost})
        if set(deps) <= known:
            scores[(i,)] = signal * impact / cost
    return {
        "known_results": sorted(known), "projects": projects,
        "instruction": "Choose [project] maximizing signal*impact/cost among feasible prerequisites.",
    }, scores, None


def _antecedents(r: random.Random, d: int):
    n, m = 5 + d, 4 + d
    weights = [r.randint(1, 6) for _ in range(m)]
    coverage = [sorted(r.sample(range(m), r.randint(1, min(3, m)))) for _ in range(n)]
    cost = [r.randint(1, 4) for _ in range(n)]
    budget = 3 + d
    values = {}
    for a in _subsets(n, d + 1):
        if sum(cost[i] for i in a) <= budget:
            union = {j for i in a for j in coverage[i]}
            values[a] = sum(weights[j] for j in union)
    return {
        "concept_weights": weights, "paper_concepts": coverage, "reading_cost": cost,
        "budget": budget, "max_papers": d + 1,
        "instruction": "Return ascending distinct paper IDs maximizing weighted concept coverage.",
    }, values, None


def _gate(op: int, x: int, y: int) -> int:
    return (x & y, x | y, x ^ y)[op]


def _mechanism(r: random.Random, d: int):
    n = d + 2
    rows = 1 << n
    inputs = [sum(((row >> i) & 1) << row for row in range(rows)) for i in range(n)]
    simple = set(inputs) | {_gate(op, x, y) for op in range(3) for x in inputs for y in inputs}
    programs = {}
    for op, i, j, out, k in itertools.product(range(3), range(n), range(n), range(3), range(n)):
        programs[(op, i, j, out, k)] = _gate(out, _gate(op, inputs[i], inputs[j]), inputs[k])
    novel = sorted(set(programs.values()) - simple)
    target = r.choice(novel)
    # Reveal a random prefix plus witnesses until the target function is identifiable.
    order = list(range(rows))
    r.shuffle(order)
    seen = order[:rows // 2]
    competitors = set(programs.values()) - {target}
    for bit in order:
        if bit in seen:
            continue
        remaining = [v for v in competitors if all(((v ^ target) >> b) & 1 == 0 for b in seen)]
        if remaining and any((v ^ target) >> bit & 1 for v in remaining):
            seen.append(bit)
    assert not any(all(((v ^ target) >> b) & 1 == 0 for b in seen) for v in competitors)
    values = {a: 1 - (v ^ target).bit_count() / rows for a, v in programs.items()}
    return {
        "variables": n, "operators": ["AND", "OR", "XOR"],
        "observations": [[b, (target >> b) & 1] for b in sorted(seen)],
        "instruction": "Return [op,i,j,outer,k] for outer(op(x_i,x_j),x_k). "
                       "Row b encodes x_i=(b>>i)&1. Match the unknown truth table.",
    }, values, None


def _log_likelihood(k: int, n: int, p: float) -> float:
    return k * math.log(p) + (n - k) * math.log1p(-p)


def _hypothesis_ranking(r: random.Random, d: int):
    n = 3 + d
    probs = [[r.randint(1, 9) / 10 for _ in range(d + 2)] for _ in range(n)]
    prior = [r.randint(1, 8) for _ in range(n)]
    true = r.choices(range(n), weights=prior)[0]
    trials = [3 + d] * (d + 2)
    hits = [sum(r.random() < p for _ in range(t)) for p, t in zip(probs[true], trials, strict=True)]
    scores = [
        math.log(w) + sum(
            _log_likelihood(k, t, p) for k, t, p in zip(hits, trials, row, strict=True)
        )
        for w, row in zip(prior, probs, strict=True)
    ]
    return {
        "prior_weights": prior, "predicted_rates": probs, "trials": trials, "hits": hits,
        "instruction": "Return every hypothesis ID once, ordered by descending posterior probability.",
    }, _ranking(scores), None


def _confound(r: random.Random, d: int):
    n = 3 + d
    z = r.randrange(n)
    # Binary treatment T and outcome Y share exactly one parent. Other variables
    # are independent, descendants of T, or a collider with Y.
    edges = [[z, "T"], [z, "Y"], ["T", "Y"]]
    for i in range(n):
        if i != z:
            role = r.randrange(3)
            if role == 1:
                edges.append(["T", i])
            elif role == 2:
                edges.extend([["T", i], ["Y", i]])
    r.shuffle(edges)
    values = {(i,): float(i == z) for i in range(n)}
    return {
        "covariates": n, "causal_edges": edges,
        "instruction": "Return [covariate] that blocks the backdoor path from T to Y.",
    }, values, None


def _allocation(r: random.Random, d: int):
    n = 5 + d
    costs = [r.randint(1, 6) for _ in range(n)]
    gains = [r.randint(2, 12) for _ in range(n)]
    success = [r.randint(1, 9) for _ in range(n)]
    budget = 5 + 2 * d
    values = {
        a: sum(gains[i] * success[i] / 10 for i in a)
        for a in _subsets(n, n) if sum(costs[i] for i in a) <= budget
    }
    return {
        "cost": costs, "impact_if_success": gains, "success_tenths": success, "budget": budget,
        "instruction": "Return ascending distinct experiment IDs maximizing total expected gain.",
    }, values, None


def _repair(r: random.Random, d: int):
    n, m = 5 + d, 3 + d
    faults = [r.randint(1, 8) for _ in range(m)]
    fixes = [sorted(r.sample(range(m), r.randint(1, min(3, m)))) for _ in range(n)]
    risks = [r.randint(0, 3) for _ in range(n)]
    costs = [r.randint(1, 4) for _ in range(n)]
    conflicts = [list(p) for p in r.sample(list(itertools.combinations(range(n), 2)), d)]
    budget = d + 3
    values = {}
    for a in _subsets(n, d + 1):
        if sum(costs[i] for i in a) > budget or any(set(p) <= set(a) for p in conflicts):
            continue
        covered = {j for i in a for j in fixes[i]}
        values[a] = sum(faults[j] for j in covered) - sum(risks[i] for i in a)
    return {
        "fault_severity": faults, "patch_fixes": fixes, "patch_risk": risks,
        "patch_cost": costs, "conflicting_pairs": conflicts, "budget": budget, "max_patches": d + 1,
        "instruction": "Return ascending distinct compatible patches maximizing fixed severity minus patch risk.",
    }, values, None


def _execution_forecast(r: random.Random, d: int):
    # Beta-binomial posterior predictive combined with independent execution gates.
    a, b = r.randint(1, 5), r.randint(1, 5)
    hits, misses = r.randint(0, 5 + d), r.randint(0, 5 + d)
    gates = [r.randint(3, 10) / 10 for _ in range(d)]
    p = (a + hits) / (a + b + hits + misses) * math.prod(gates)
    values = {(q,): 1 - (p * (1 - q / 10) ** 2 + (1 - p) * (q / 10) ** 2)
              for q in range(11)}
    return {
        "beta_prior": [a, b], "observed_success": hits, "observed_failure": misses,
        "independent_gate_rates": gates,
        "instruction": "Return [q] with q in 0..10 for execution success probability q/10.",
    }, values, int(r.random() < p)


def _transport(r: random.Random, d: int):
    n = 3 + d
    possible = [(i, j, label) for i in range(n) for j in range(n) if i != j for label in range(2)]
    source = set(r.sample(possible, 2 * n))
    mapping = list(range(n))
    r.shuffle(mapping)
    target = {(mapping[i], mapping[j], label) for i, j, label in source}
    values = {}
    for a in itertools.permutations(range(n)):
        aligned = sum((a[i], a[j], label) in target for i, j, label in source)
        values[a] = aligned / len(source)
    return {
        "source_edges": sorted(source), "target_edges": sorted(target), "nodes": n,
        "instruction": "Return a permutation mapping each source node to its target counterpart; preserve edge labels.",
    }, values, None


def _subproblem(r: random.Random, d: int):
    n = 5 + d
    edges = {(i, i + 1): r.randint(1, 8) for i in range(n - 1)}
    for i, j in itertools.combinations(range(n), 2):
        if j > i + 1 and r.random() < 0.5:
            edges[i, j] = r.randint(1, 12)
    values: Utilities = {}

    def visit(path: Action, cost: int) -> None:
        if path[-1] == n - 1:
            values[path] = -float(cost)
            return
        for (i, j), w in edges.items():
            if i == path[-1]:
                visit((*path, j), cost + w)

    visit((0,), 0)
    return {
        "start": 0, "goal": n - 1, "checked_reductions": [[i, j, w] for (i, j), w in sorted(edges.items())],
        "instruction": "Return a path including start and goal minimizing total proof-reduction cost.",
    }, values, None


def _specialist(r: random.Random, d: int):
    # Finite prior over specialist styles; evidence may leave multiple compatible styles.
    weights = [w for w in itertools.product(range(1, 4), repeat=d + 1)]
    true = r.choice(weights)
    examples = []

    def utility(w, x):
        return sum(a * b for a, b in zip(w, x, strict=True))

    for _ in range(4 + 3 * d):
        left = [r.randint(0, 5) for _ in true]
        right = [r.randint(0, 5) for _ in true]
        diff = utility(true, left) - utility(true, right)
        examples.append([left, right, (diff > 0) - (diff < 0)])
    consistent = []
    for w in weights:
        if all((utility(w, x) > utility(w, y)) - (utility(w, x) < utility(w, y)) == s
               for x, y, s in examples):
            consistent.append(w)
    candidates = [[r.randint(0, 5) for _ in true] for _ in range(3 + d)]
    posterior_means = [sum(utility(w, x) for w in consistent) / len(consistent) for x in candidates]
    return {
        "weight_domain": [1, 2, 3], "dimensions": d + 1, "comparisons": examples,
        "proposals": candidates,
        "instruction": "Rank proposals by posterior mean utility; uniform prior over integer weight vectors. "
                       "Comparison sign is +1 if left wins, -1 if right wins, otherwise 0.",
    }, _ranking(posterior_means), None


def _priority_update(r: random.Random, d: int):
    n = 3 + d
    prior = [r.randint(1, 9) for _ in range(n)]
    true = r.choices(range(n), weights=prior)[0]
    likelihood = [r.randint(1, 9) / 10 for _ in range(n)]
    observation = int(r.random() < likelihood[true])
    posterior = [w * (p if observation else 1 - p) for w, p in zip(prior, likelihood, strict=True)]
    total = sum(posterior)
    gains = [[r.randint(-3, 12) for _ in range(n)] for _ in range(n + 1)]
    costs = [r.randint(1, 5) for _ in gains]
    values = {(i,): sum(w * g for w, g in zip(posterior, row, strict=True)) / total - costs[i]
              for i, row in enumerate(gains)}
    values[(len(gains),)] = 0.0
    return {
        "prior_weights": prior, "diagnostic_positive_rates": likelihood,
        "diagnostic_result": observation, "payoff_by_hypothesis": gains, "costs": costs,
        "stop_id": len(gains),
        "instruction": "Update beliefs after the diagnostic. Choose [experiment] maximizing posterior "
                       "expected payoff minus cost; stop has payoff zero.",
    }, values, None


_BUILDERS = (
    _direction, _antecedents, _mechanism, _hypothesis_ranking, _confound, _allocation,
    _repair, _execution_forecast, _transport, _subproblem, _specialist, _priority_update,
)


def generate(root: str, split: str, task: int, index: int, difficulty: int = 2) -> Episode:
    seed = _seed(root, split, task, index, difficulty)
    r = random.Random(seed)
    observation, utilities, outcome = _BUILDERS[task - 1](r, difficulty)
    uid = hashlib.sha256(f"{VERSION}:{seed}".encode()).hexdigest()[:32]
    public = {
        "schema": VERSION, "id": uid, "task": f"TASTE-{task:02d}",
        "family": TASKS[task - 1], "difficulty": difficulty, **observation,
    }
    return Episode(public, utilities, outcome)


def episodes(root: str, split: str, count: int, difficulty: int | None = None):
    if count < 1 or (difficulty is not None and difficulty not in (1, 2, 3)):
        raise ValueError("invalid count or difficulty")
    for task in range(1, 13):
        for d in (1, 2, 3) if difficulty is None else (difficulty,):
            for i in range(count):
                yield generate(root, split, task, i, d)
