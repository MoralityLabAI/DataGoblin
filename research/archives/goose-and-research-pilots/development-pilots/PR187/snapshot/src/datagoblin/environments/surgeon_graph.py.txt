"""DG-SURGEON-03/06: finite-horizon quotient and learned-leaf Bellman recurrence."""
from __future__ import annotations

import json
from collections import defaultdict
from fractions import Fraction
from functools import cache
from time import perf_counter

import numpy as np

from datagoblin.environments import surgeon_transfer as st

# New public challenge structures, disjoint from the previous public fixtures.
CHALLENGE = (
    ((0, (1, 2, 3)), (1, (-1, 4, 5)), (2, (-2, -4, 6))),
    ((0, (1, 2)), (0, (-1, -2)), (1, (3, 4, -5)), (2, (-3, 6))),
    ((0, (1, -2, 3)), (0, (-1, 2, -3)), (1, (4, 5)), (1, (-4, -5))),
    ((0, (1, 2, 3, 4)), (1, (-1, 2, -3, 5)), (2, (-2, 4, 6)), (3, (-4, -5, -6))),
)
COST = 1 / 512
ZERO = (Fraction(0), Fraction(0))
ONE = (Fraction(1), Fraction(0))


class Quotient:
    """Anonymous query edges, exact branch probabilities, local field witnesses."""

    def __init__(self):
        self.nodes = [("halt", ()), ("recover", ())]
        self.ids = {key: i for i, key in enumerate(self.nodes)}
        self.signatures = {}
        self.values = {0: ZERO, 1: ONE}

    def edges(self, c, s, h):
        n = s.bit_count()
        for i, left, right in st.branches(s):
            mass = defaultdict(Fraction)
            for child in (left, right):
                mass[self.signature(c, child, h - 1)] += Fraction(child.bit_count(), n)
            yield i, tuple(sorted(mass.items()))

    def signature(self, c, s, h):
        assert s and h >= 0
        key = (c, s, h)
        if key in self.signatures:
            return self.signatures[key]
        if c.certified(s) >= 0:
            index = 1
        elif not h or not st.branches(s):
            index = 0
        else:
            record = ("query", tuple(sorted({edge for _, edge in self.edges(c, s, h)})))
            if record not in self.ids:
                self.ids[record] = len(self.nodes)
                self.nodes.append(record)
            index = self.ids[record]
        self.signatures[key] = index
        return index

    def edge_value(self, edge):
        probability = Fraction(0)
        negcost = Fraction(-1)
        for child, mass in edge:
            p, q = self.value(child)
            probability += mass * p
            negcost += mass * q
        return probability, negcost

    def value(self, index):
        if index not in self.values:
            self.values[index] = max(ZERO, *(self.edge_value(edge) for edge in self.nodes[index][1]))
        return self.values[index]

    def choose(self, c, s, h):
        best, choice = ZERO, -1
        if c.certified(s) >= 0 or not h:
            return choice
        for i, edge in self.edges(c, s, h):
            value = self.edge_value(edge)
            if value > best:
                best, choice = value, i
        return choice


def quotient_audit(contracts):
    quotient = Quotient()
    by_horizon = []
    mismatches = 0
    for h in range(st.N + 1):
        ids = set()
        states = 0
        for c in contracts:
            for s in st.all_supports():
                index = quotient.signature(c, s, h)
                ids.add(index)
                n = s.bit_count()
                recovered, negcost, choice = c.plan(s, h)
                expected = Fraction(recovered, n), Fraction(negcost, n)
                mismatches += int(quotient.value(index) != expected or quotient.choose(c, s, h) != choice)
                states += 1
        by_horizon.append({"budget": h, "states": states, "classes": len(ids)})
    return {"rows": by_horizon, "nodes": len(quotient.nodes), "mismatches": mismatches}


@cache
def features(c, s, h):
    n = s.bit_count()
    union = 0
    for mask in c.masks:
        union |= mask
    covers = sorted(((s & m).bit_count() / n for m in c.masks), reverse=True)
    covers += [0.0] * (4 - len(covers))
    query_stats = []
    for _, left, right in st.branches(s):
        immediate = sum(t.bit_count() for t in (left, right) if c.certified(t) >= 0) / n
        coverage = sum(max((t & m).bit_count() for m in c.masks) for t in (left, right)) / n
        query_stats.append((immediate, coverage))
    query_stats.sort(reverse=True)
    query_stats += [(0.0, 0.0)] * (st.N - len(query_stats))
    return (h / st.N, n / 64, len(st.branches(s)) / st.N, (union & s).bit_count() / n, *covers,
            *(v for pair in query_stats for v in pair))


def learn_leaf(contracts, seed):
    x, y = [], []
    for c in contracts:
        for s in st.all_supports():
            if c.certified(s) >= 0 or not any(s & m for m in c.masks):
                continue
            for h in range(1, st.N + 1):
                x.append(features(c, s, h))
                a, b, _ = c.plan(s, h)
                y.append((a + COST * b) / s.bit_count())
    x, y = np.asarray(x), np.asarray(y)
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 0.2, (x.shape[1], 24))
    b = np.zeros(24)
    v = rng.normal(0, 0.2, 24)
    d = 0.0
    for _ in range(80):
        for batch in np.array_split(rng.permutation(len(y)), 32):
            xb, yb = x[batch], y[batch]
            z = np.tanh(xb @ w + b)
            err = (z @ v + d - yb) / len(batch)
            grad = err[:, None] * v * (1 - z * z)
            w -= 0.1 * (xb.T @ grad)
            b -= 0.1 * grad.sum(axis=0)
            v -= 0.1 * (z.T @ err)
            d -= 0.1 * err.sum()
    return lambda f: float(np.tanh(np.asarray(f) @ w + b) @ v + d), len(y), w.size + b.size + v.size + 1


class RecurrentPlanner:
    """Shared Bellman backup; depth limits actual search, neural leaf is optional."""

    def __init__(self, c, predict=None):
        self.c = c
        self.predict = predict
        self.memo = {}
        self.expansions = 0

    def value(self, s, h, depth):
        key = (s, h, depth)
        if key in self.memo:
            return self.memo[key]
        if self.c.certified(s) >= 0:
            value = 1.0
        elif not h or not any(s & m for m in self.c.masks):
            value = 0.0
        elif not depth:
            f = features(self.c, s, h)
            value = min(f[3], max(0.0, self.predict(f))) if self.predict is not None else 0.0
        else:
            value = max(0.0, *(score for score, _ in self.scores(s, h, depth)))
        self.memo[key] = value
        return value

    def scores(self, s, h, depth):
        self.expansions += 1
        n = s.bit_count()
        return sorted((
            ((left.bit_count() * self.value(left, h - 1, depth - 1)
              + right.bit_count() * self.value(right, h - 1, depth - 1)) / n - COST, -i)
            for i, left, right in st.branches(s)
        ), reverse=True)

    def choose(self, s, h, depth, adaptive=False):
        if not h or self.c.certified(s) >= 0 or not any(s & m for m in self.c.masks):
            return -1
        limit = min(h, depth)
        start = 1 if adaptive else limit
        for k in range(start, limit + 1):
            scores = self.scores(s, h, k)
            if not scores:
                return -1
            if not adaptive or (scores[0][0] > 0 and (len(scores) == 1 or scores[0][0] - scores[1][0] >= 0.05)):
                break
        # Guard preserves eventual recovery at full information budget.
        return -scores[0][1] if scores[0][0] > 0 or h >= len(scores) else -1


def rollout(c, budget, choose):
    recovered = possible = queries = episodes = rejected = 0
    for w in range(64):
        world = 1 << w
        for support in (st.FULL, *(m if world & m else st.FULL ^ m for m in st.MASKS)):
            episodes += 1
            possible += int(c.recoverable(world))
            for remaining in range(budget, -1, -1):
                action = c.certified(support)
                if action >= 0:
                    assert c.masks[action] & world
                    recovered += 1
                    break
                if not remaining:
                    break
                i = choose(support, remaining)
                if i == -1:
                    break
                if i not in {j for j, _, _ in st.branches(support)}:
                    rejected += 1
                    break
                queries += 1
                m = st.MASKS[i]
                support &= m if world & m else st.FULL ^ m
    return {"recovered": recovered, "possible": possible, "queries": queries, "episodes": episodes,
            "rejected": rejected}


def main():
    train = tuple(st.Contract.build(r) for r in st.TRAIN)
    prior = tuple(st.Contract.build(r) for r in st.TEST)
    challenge = tuple(st.Contract.build(r) for r in CHALLENGE)
    audit = quotient_audit((*train, *prior, *challenge))
    x, y = st.training_data(train)
    retrieval, prototypes = st.train_retrieval(x, y)
    learned = [learn_leaf(train, seed) for seed in (17, 29, 43)]
    rows = []
    for name, contracts in (("prior", prior), ("challenge", challenge)):
        for budget in (1, 2, 3, 4, 5, 6):
            policies = [("fixed", None, 0, False), ("greedy", None, 0, False),
                        ("retrieval_guard", retrieval, 0, False), ("oracle", None, 0, False),
                        *((f"zero_d{d}", None, d, False) for d in (1, 2, 3)),
                        *((f"learned17_d{d}", learned[0][0], d, False) for d in (1, 2, 3)),
                        ("learned29_d2", learned[1][0], 2, False), ("learned43_d2", learned[2][0], 2, False),
                        ("adaptive17_d3", learned[0][0], 3, True), ("exact_d6", None, 6, False)]
            for policy, predict, depth, adaptive in policies:
                start = perf_counter()
                totals = defaultdict(int)
                for c in contracts:
                    if depth:
                        planner = RecurrentPlanner(c, predict)
                        choose = cache(lambda s, h, p=planner, d=depth, a=adaptive: p.choose(s, h, d, a))
                        result = rollout(c, budget, choose)
                        totals["expansions"] += planner.expansions
                    else:
                        result = st.evaluate(c, budget, policy, predict)
                    for key, value in result.items():
                        totals[key] += value
                rows.append({"cohort": name, "budget": budget, "policy": policy, **totals,
                             "wall_s": perf_counter() - start})
    print(json.dumps({"quotient": audit, "leaf_examples": learned[0][1], "parameters": learned[0][2],
                      "retrieval_prototypes": prototypes, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
