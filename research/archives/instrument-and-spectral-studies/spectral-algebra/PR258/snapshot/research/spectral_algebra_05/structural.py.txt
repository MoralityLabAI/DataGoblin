"""Bounded min-sum elimination and cutset search for SA-05."""
import argparse
import heapq
import itertools
import json
import random
import time

import numpy as np

from research.spectral_algebra_03.gauge import REPS, GaugeProblem
from research.spectral_algebra_04.bounds import Relaxation
from research.spectral_algebra_04.eliminate import plan


def problem(family, size, root):
    rng = random.Random(root)
    graph = []
    if family == "path":
        graph = [(-1, -2)] + [(i - 1, -3) for i in range(1, size)]
    elif family == "tree":
        graph = [(-1, -2 - i % 2) for i in range(size)]
        live = list(range(size))
        while len(live) > 1:
            a, b = live.pop(0), live.pop(0)
            live.append(len(graph))
            graph.append((a, b))
    elif family in ("grid", "ladder"):
        rows = size if family == "grid" else 2
        for r in range(rows):
            for c in range(size):
                graph.append(((r - 1) * size + c if r else -1,
                              r * size + c - 1 if c else -2))
    elif family in ("dense", "sparse"):
        graph = [(-1, -2 - i % 2) for i in range(size)]
        edges = list(itertools.combinations(range(size), 2))
        if family == "sparse":
            edges = [(a, b) for a, b in edges if b - a in (1, size - 1) or rng.random() < 2 / size]
        graph.extend(edges)
    else:
        raise ValueError(family)
    return GaugeProblem(tuple(graph), tuple(rng.randrange(4, 8) for _ in graph), (1, 4, 16)[root % 3])


def conditioned(factors, assignments):
    return [(tuple(v for v in scope if v not in assignments),
             arr[tuple(assignments.get(v, slice(None)) for v in scope)]) for scope, arr in factors]


def order_for(factors, variables):
    # The inherited planner requires contiguous variable IDs; remap residual scopes.
    ids = {v: i for i, v in enumerate(variables)}
    remapped = [(tuple(ids[v] for v in scope), arr) for scope, arr in factors]
    peak, work, order = min(plan(remapped, len(variables), mode, rev)
                            for mode in ("fill", "degree") for rev in (False, True))
    return peak, work, tuple(variables[i] for i in order)


def mini_bucket(factors, order, cap):
    """Independent minimization of split buckets gives an admissible lower bound."""
    factors = list(factors)
    trace, splits = [], []
    entries = 0
    for v in order:
        selected = [(s, a) for s, a in factors if v in s]
        factors = [(s, a) for s, a in factors if v not in s]
        buckets = []
        for scope, arr in sorted(selected, key=lambda f: (-len(f[0]), f[0])):
            if len(scope) > cap:
                raise ValueError("input scope exceeds cap")
            for j, (union, group) in enumerate(buckets):
                if len(union | set(scope)) <= cap:
                    buckets[j] = (union | set(scope), [*group, (scope, arr)])
                    break
            else:
                buckets.append((set(scope), [(scope, arr)]))
        if len(buckets) > 1:
            splits.append(v)
        for union, group in buckets:
            scope = tuple(sorted(union))
            total = np.zeros((3,) * len(scope), dtype=np.int64)
            for fs, arr in group:
                total += arr.reshape(tuple(3 if k in fs else 1 for k in scope))
                entries += total.size
            axis = scope.index(v)
            remainder = tuple(k for k in scope if k != v)
            factors.append((remainder, total.min(axis=axis)))
            if len(buckets) == 1:
                trace.append((v, remainder, total.argmin(axis=axis)))
    if any(scope for scope, _ in factors):
        raise ValueError("incomplete elimination order")
    lower = sum(int(a) for _, a in factors)
    solution = None
    if not splits:
        solution = {v: 0 for v in order}
        for v, scope, argmin in reversed(trace):
            solution[v] = int(argmin[tuple(solution[k] for k in scope)])
    return lower, solution, splits, entries


def score(factors, assignment):
    return sum(int(arr[tuple(assignment[v] for v in scope)]) for scope, arr in factors)


def incumbent(factors, n):
    """Feasible deterministic coordinate descent, used only for the upper bound."""
    touching = [[f for f in factors if v in f[0]] for v in range(n)]
    best = None
    for start in range(3):
        a = [start] * n
        for _ in range(4):
            changed = False
            for v in range(n):
                old = a[v]
                costs = []
                for x in range(3):
                    a[v] = x
                    costs.append(score(touching[v], a))
                a[v] = min(range(3), key=lambda x: (costs[x], x != old, x))
                changed |= a[v] != old
            if not changed:
                break
        row = (score(factors, a), tuple(a))
        best = row if best is None else min(best, row)
    return best


def solve(p, policy, cap=5, max_nodes=64):
    """Return a certified interval even when the deterministic branch cap is reached."""
    if cap not in range(3, 6) or max_nodes < 1 or policy not in ("cheap", "strong", "adaptive"):
        raise ValueError("invalid budget or policy")
    factors = Relaxation(p).factors
    upper, path = incumbent(factors, p.n)
    heap, calls, entries, strong_calls, expanded = [], 0, 0, 0, 0
    initial_gap = None
    proof = {}

    def acquire(fixed, inherited=0):
        nonlocal upper, path, calls, entries, strong_calls, initial_gap
        residual = conditioned(factors, fixed)
        remaining = tuple(v for v in range(p.n) if v not in fixed)
        _, _, order = order_for(residual, remaining)
        level = cap + 2 if policy == "strong" else cap
        levels = [level]
        lb, exact, splits, work = mini_bucket(residual, order, level)
        calls += 1
        entries += work
        strong_calls += int(level > cap)
        if policy == "adaptive" and splits and 0 < upper - lb <= 8:
            levels.append(cap + 2)
            better, sol, other, extra = mini_bucket(residual, order, cap + 2)
            calls += 1
            strong_calls += 1
            entries += extra
            # First-fit cluster partitions across caps need not be nested.
            if better >= lb or sol is not None:
                lb, exact, splits = better, sol, other
        lb = max(lb, inherited)
        key = tuple(sorted(fixed.items()))
        proof[key] = dict(fixed=key, levels=levels, order=order, lower=lb, branch=None)
        if initial_gap is None:
            initial_gap = upper - lb
        if exact is not None:
            full = {**fixed, **exact}
            candidate = tuple(full[v] for v in range(p.n))
            if score(factors, candidate) != lb:
                raise AssertionError("exact reconstruction failed")
            upper, path = min((upper, path), (lb, candidate))
        elif lb < upper:
            # Condition the first variable whose equality was relaxed.
            heapq.heappush(heap, (lb, tuple(sorted(fixed.items())), splits[0]))

    acquire({})
    while heap and heap[0][0] < upper and expanded < max_nodes:
        parent_lb, fixed, v = heapq.heappop(heap)
        proof[fixed]["branch"] = v
        expanded += 1
        for x in range(3):
            acquire({**dict(fixed), v: x}, parent_lb)
    lower = min(upper, heap[0][0]) if heap else upper
    native = tuple(REPS[x] for x in path)
    if not p.verify(upper, native):
        raise AssertionError("invalid circuit")
    return dict(lower=lower, upper=upper, gap=upper - lower, path=native,
                initial_gap=initial_gap, expanded=expanded, calls=calls,
                strong_calls=strong_calls, entries=entries,
                open_nodes=sum(lb < upper for lb, _, _ in heap), proof=list(proof.values()))


def audit(p, result):
    """Recompute lower bounds and verify complete ternary coverage of the proof tree."""
    if not p.verify(result["upper"], tuple(result["path"])):
        return False
    factors = Relaxation(p).factors
    records = {tuple(map(tuple, row["fixed"])): row for row in result["proof"]}
    if len(records) != len(result["proof"]):
        return False
    seen, leaves = set(), []

    def visit(key, inherited):
        if key in seen or key not in records:
            return False
        seen.add(key)
        row = records[key]
        fixed = dict(key)
        order = tuple(row["order"])
        if sorted(order) != [v for v in range(p.n) if v not in fixed]:
            return False
        if not row["levels"] or any(level not in range(3, 8) for level in row["levels"]):
            return False
        residual = conditioned(factors, fixed)
        lower = max([inherited] + [mini_bucket(residual, order, level)[0] for level in row["levels"]])
        if lower != row["lower"]:
            return False
        v = row["branch"]
        if v is None:
            leaves.append(lower)
            return True
        if v not in order:
            return False
        return all(visit(tuple(sorted((*key, (v, x)))), lower) for x in range(3))

    return (visit((), 0) and len(seen) == len(records) and bool(leaves)
            and result["lower"] == min(result["upper"], min(leaves))
            and result["gap"] == result["upper"] - result["lower"])


def run():
    rows = []
    for family, size in (("path", 24), ("tree", 16), ("ladder", 12), ("grid", 5),
                         ("grid", 7), ("sparse", 12), ("dense", 6), ("dense", 9), ("dense", 12)):
        for root in range(3):
            p = problem(family, size, 95000 + root)
            factors = Relaxation(p).factors
            peak, _, order = order_for(factors, tuple(range(p.n)))
            oracle = None
            if peak <= 10:
                oracle, exact, _, _ = mini_bucket(factors, order, 10)
                assert exact is not None and p.verify(oracle, tuple(REPS[exact[v]] for v in range(p.n)))
            for policy in ("cheap", "strong", "adaptive"):
                start = time.process_time()
                result = solve(p, policy, max_nodes=16)
                cpu = time.process_time() - start
                if oracle is not None:
                    assert result["lower"] <= oracle <= result["upper"]
                rows.append(dict(family=family, size=size, root=root, nodes=p.n, peak=peak,
                                 live=max(map(len, p.front)), policy=policy, oracle=oracle,
                                 cpu=cpu, **result))
    # Extra public stress roots, whose full-elimination scopes exceed the oracle cap.
    for size in (8, 9, 10):
        p = problem("grid", size, 95101)
        peak, _, _ = order_for(Relaxation(p).factors, tuple(range(p.n)))
        for policy in ("cheap", "strong", "adaptive"):
            start = time.process_time()
            result = solve(p, policy, max_nodes=16)
            rows.append(dict(family="grid", size=size, root=95101, nodes=p.n, peak=peak,
                             live=max(map(len, p.front)), policy=policy, oracle=None,
                             cpu=time.process_time() - start, **result))
    for row in rows:
        root = row["root"] if row["root"] == 95101 else 95000 + row["root"]
        p = problem(row["family"], row["size"], root)
        if not audit(p, row):
            raise AssertionError("proof replay failed")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(run(), f, indent=2)
