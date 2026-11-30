"""Public BDD variable-order pilot: exact semantics, learned cost ranking, CPU only."""
from __future__ import annotations

import json
from itertools import combinations
from random import Random
from time import perf_counter

import numpy as np

from datagoblin.environments import surgeon_symbolic as ss


def generate(n, family, seed):
    rng = Random(seed)
    p = list(range(1, n + 1))
    rng.shuffle(p)
    if family == 'matching':
        edges = list(zip(p[::2], p[1::2], strict=True))
    elif family == 'chain':
        edges = list(zip(p[:-1], p[1:], strict=True))
    elif family == 'hub':
        edges = [(p[0], v) for v in p[1:]]
    elif family == 'cycle':
        edges = list(zip(p, p[1:] + p[:1], strict=True))
    elif family == 'ladder':
        k = n // 2
        edges = [(p[i], p[i + k]) for i in range(k)]
        edges += [(p[i], p[i + 1]) for i in range(n - 1) if i != k - 1]
    elif family == 'bipartite':
        k = n // 2
        edges = [(u, v) for u in p[:k] for v in p[k:] if rng.random() < 0.45]
    else:
        raise ValueError('unknown family')
    return tuple((j % 2, (u * rng.choice((-1, 1)), v * rng.choice((-1, 1)))) for j, (u, v) in enumerate(edges))


def graph(n, rules):
    g = {i: set() for i in range(1, n + 1)}
    for _, lits in rules:
        for u, v in combinations(sorted({abs(x) for x in lits}), 2):
            g[u].add(v)
            g[v].add(u)
    return g


def candidates(n, rules, seed):
    g = graph(n, rules)
    remaining = set(g)
    dfs = []
    while remaining:
        stack = [min(remaining, key=lambda i: (len(g[i]), i))]
        while stack:
            i = stack.pop()
            if i in remaining:
                remaining.remove(i)
                dfs.append(i)
                stack.extend(sorted(g[i] & remaining, reverse=True))
    rng = Random(seed)
    natural = tuple(range(1, n + 1))
    orders = [natural, natural[::-1], tuple(dfs), tuple(dfs[::-1]),
              tuple(sorted(g, key=lambda i: (-len(g[i]), i))),
              tuple(sorted(g, key=lambda i: (len(g[i]), i)))]
    for _ in range(4):
        order = list(natural)
        rng.shuffle(order)
        orders.append(tuple(order))
    return tuple(orders)


def compile_order(n, rules, order):
    if len(order) != n or set(order) != set(range(1, n + 1)):
        raise ValueError('invalid variable order')
    inverse = {v: i + 1 for i, v in enumerate(order)}
    mapped = tuple((a, tuple(inverse[abs(x)] * (1 if x > 0 else -1) for x in ls)) for a, ls in rules)
    return ss.build(n, mapped)


def node_count(roots):
    seen = set()
    stack = list(roots)
    while stack:
        t = stack.pop()
        if t[0] == 2 and t not in seen:
            seen.add(t)
            stack.extend(t[2:])
    return len(seen)


def features(n, rules, order):
    position = {v: j for j, v in enumerate(order)}
    spans = [(min(position[abs(x)] for x in ls), max(position[abs(x)] for x in ls)) for _, ls in rules]
    cuts = [sum(a <= i < b for a, b in spans) for i in range(n - 1)] or [0]
    frontier = []
    g = graph(n, rules)
    for i in range(n - 1):
        frontier.append(sum(position[v] <= i and any(position[u] > i for u in g[v]) for v in g))
    frontier = frontier or [0]
    return np.array([1, n, len(rules), max(cuts), sum(cuts) / n, max(frontier), sum(frontier) / n,
                     max(cuts) ** 2 / n, max(frontier) ** 2 / n], dtype=float)


def fit():
    x, y = [], []
    for family in ('matching', 'chain', 'hub'):
        for n in (8, 12, 16):
            for seed in range(4):
                rules = generate(n, family, seed)
                for order in candidates(n, rules, 100 + seed):
                    x.append(features(n, rules, order))
                    y.append(np.log1p(node_count(compile_order(n, rules, order))))
                ss.clear_caches()
    x, y = np.array(x), np.array(y)
    # Ridge with intercept and fixed penalty, selected before test evaluation.
    scale = np.maximum(x.std(axis=0), 1)
    z = x / scale
    weights = np.linalg.solve(z.T @ z + 0.1 * np.eye(z.shape[1]), z.T @ y)
    return weights / scale, len(y)


def truth_signature(rules, assignments):
    actions = {}
    for a, ls in rules:
        mask = sum(1 << w for w, env in enumerate(assignments)
                   if all(env[abs(x)] == int(x > 0) for x in ls))
        actions[a] = actions.get(a, 0) | mask
    return normalize_signature(actions.values(), len(assignments))


def normalize_signature(masks, worlds):
    full = (1 << worlds) - 1
    values = set(masks) - {0}
    return (full,) if full in values else tuple(sorted(values))


def bdd_value(t, order, assignment):
    while t[0] == 2:
        t = t[2 + assignment[order[t[1]]]]
    return bool(t[0])


def verify_semantics(n, rules, order, roots):
    # Exact exhaustive predicate-set check for small widths; sampled check for wider ones.
    rng = Random(88)
    worlds = range(1 << n) if n <= 8 else (rng.getrandbits(n) for _ in range(128))
    assignments = [{i: (w >> (i - 1)) & 1 for i in range(1, n + 1)} for w in worlds]
    actual = normalize_signature(
        (sum(1 << w for w, env in enumerate(assignments) if bdd_value(t, order, env)) for t in roots),
        len(assignments),
    )
    assert actual == truth_signature(rules, assignments)
    return len(assignments)


def campaign():
    start = perf_counter()
    weights, train_examples = fit()
    fit_s = perf_counter() - start
    rows = []
    checks = 0
    policy_checks = 0
    for family in ('cycle', 'ladder', 'bipartite'):
        for n in (8, 12, 16):
            for seed in (20, 21, 22):
                rules = generate(n, family, seed)
                ss.clear_caches()
                start = perf_counter()
                orders = candidates(n, rules, 200 + seed)
                candidate_s = perf_counter() - start
                start = perf_counter()
                f = np.array([features(n, rules, o) for o in orders])
                feature_s = perf_counter() - start
                start = perf_counter()
                learned = int(np.argmin(f @ weights))
                rank_s = perf_counter() - start
                start = perf_counter()
                heuristic = min(range(len(orders)), key=lambda i: (f[i, 5], f[i, 4], i))
                heuristic_s = perf_counter() - start
                start = perf_counter()
                sizes = [node_count(compile_order(n, rules, o)) for o in orders]
                best = min(range(len(sizes)), key=sizes.__getitem__)
                best_s = perf_counter() - start
                selection = {'natural': 0.0, 'dfs': candidate_s, 'frontier': candidate_s + feature_s + heuristic_s,
                             'learned': candidate_s + feature_s + rank_s, 'best_of_10': candidate_s + best_s}
                expected = None
                for mode, index in (('natural', 0), ('dfs', 2), ('frontier', heuristic),
                                    ('learned', learned), ('best_of_10', best)):
                    ss.clear_caches()
                    order = orders[index]
                    start = perf_counter()
                    roots = compile_order(n, rules, order)
                    build_s = perf_counter() - start
                    row = {'family': family, 'width': n, 'seed': seed, 'mode': mode,
                           'nodes': sizes[index], 'build_s': build_s, 'selection_s': selection[mode]}
                    checks += verify_semantics(n, rules, order, roots)
                    if n == 8:
                        planner = ss.Planner()
                        start = perf_counter()
                        got = planner.solve(roots, 3)
                        row['plan_s'] = perf_counter() - start
                        row['backups'] = planner.stats['backups']
                        if expected is None:
                            expected = got[:2]
                        assert got[:2] == expected
                        if got.query >= 0:
                            query = order[got.query] - 1
                            original = ss.build(n, rules)
                            oracle = ss.Planner(compact=False)
                            a = oracle.solve(ss.split(original, query, 0), 2)
                            b = oracle.solve(ss.split(original, query, 1), 2)
                            assert ss.backup(a, b, query)[:2] == expected
                        policy_checks += 1
                    rows.append(row)
    return {'train_examples': train_examples, 'weights': weights.tolist(), 'fit_s': fit_s,
            'semantic_checks': checks, 'policy_checks': policy_checks, 'rows': rows}


if __name__ == '__main__':
    print(json.dumps(campaign(), indent=2))
