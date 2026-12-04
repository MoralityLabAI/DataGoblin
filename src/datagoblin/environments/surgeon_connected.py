"""Connected weighted graphs, reusable elimination schedules and learned memo priority."""
from __future__ import annotations

import json
from collections import Counter, OrderedDict
from functools import cache
from itertools import combinations, product
from math import log1p
from random import Random
from time import perf_counter

import numpy as np

from datagoblin.environments import surgeon_approx as sa
from datagoblin.environments import surgeon_factor as sf


def schedule(scopes, mode, cap):
    """Compile a value-independent schedule, rejecting excessive induced scope."""
    edges = set(frozenset(s) for s in scopes if s)
    remaining = set().union(*edges)
    plan = []
    while remaining:
        adj = {v: set().union(*(e for e in edges if v in e)) - {v} for v in remaining}
        if mode == 'natural':
            v = min(remaining)
        elif mode == 'minscope':
            v = min(remaining, key=lambda i, adj=adj: (len(adj[i]), i))
        elif mode == 'minfill':
            v = min(remaining, key=lambda i, adj=adj: (
                sum(b not in adj[a] for a, b in combinations(sorted(adj[i]), 2)), len(adj[i]), i))
        else:
            raise ValueError('unknown order')
        scope = tuple(sorted({v} | adj[v]))
        if len(scope) > cap:
            raise RuntimeError('elimination scope cap exceeded')
        plan.append((v, scope))
        edges = {e for e in edges if v not in e}
        if adj[v]:
            edges.add(frozenset(adj[v]))
        remaining.remove(v)
    return tuple(plan)


class ScheduledGraph(sf.Graph):
    def __init__(self, n, factors, rules, mode='minfill', capacity=256, max_scope=12):
        super().__init__(n, factors, rules, max_scope)
        if capacity < 0:
            raise ValueError('negative capacity')
        self.mode, self.capacity = mode, capacity
        self.schedules = OrderedDict()

    def count(self, known, ones, extra=(), stats=None):
        if known < 0 or known & ~self.full or ones < 0 or ones & ~known:
            raise ValueError('invalid evidence')
        if stats is None:
            stats = Counter()
        stats['counts'] += 1
        factors = [sf.condition(f, known, ones) for f in (*self.factors, *extra)]
        key = tuple(sorted({f.scope for f in factors if f.scope}))
        if key in self.schedules:
            plan = self.schedules[key]
            self.schedules.move_to_end(key)
            stats['schedule_hits'] += 1
        else:
            plan = schedule(key, self.mode, self.max_scope)
            stats['schedule_builds'] += 1
            if self.capacity:
                self.schedules[key] = plan
                if len(self.schedules) > self.capacity:
                    self.schedules.popitem(last=False)
        constant = 1 << (self.n - known.bit_count() - len(plan))
        for v, scope in plan:
            bucket = [f for f in factors if v in f.scope]
            factors = [f for f in factors if v not in f.scope]
            # The schedule depends on scopes only, never factor values.
            assert tuple(sorted(set().union(*(f.scope for f in bucket)))) == scope
            result = sf.eliminate(bucket, v, scope)
            stats['eliminations'] += 1
            stats['peak_scope'] = max(stats['peak_scope'], len(scope))
            stats['table_rows'] += 1 << len(scope)
            if result.scope:
                factors.append(result)
            else:
                constant *= result.table[0]
            if not constant:
                return 0
        for f in factors:
            constant *= f.table[0]
        return constant


def connected(n, family, seed=17):
    rng = Random(seed)
    if family == 'chain':
        edges = [(i, i + 1) for i in range(n - 1)]
    elif family == 'star':
        edges = [(0, i) for i in range(1, n)]
    elif family == 'ladder' and n % 2 == 0:
        k = n // 2
        edges = [(i, i + 1) for i in range(n - 1) if i != k - 1]
        edges.extend((i, i + k) for i in range(k))
    else:
        raise ValueError('invalid connected family')
    factors = tuple(sf.Factor(e, tuple(rng.randrange(1, 5) for _ in range(4))) for e in edges)
    rules = ((0, (1,)), (1, (n,)))
    return factors, rules


def tree_count(n, factors, known, ones):
    """Independent sum-product oracle for a tree of pair factors and unary evidence."""
    adj = [[] for _ in range(n)]
    for f in factors:
        a, b = f.scope
        adj[a].append((b, f))
        adj[b].append((a, f))

    def message(v, parent, pv):
        total = 0
        for x in (0, 1):
            if known & (1 << v) and x != ((ones >> v) & 1):
                continue
            value = 1
            for child, f in adj[v]:
                if child == parent:
                    value *= f.table[x + 2 * pv if v < parent else pv + 2 * x]
                else:
                    value *= message_cached(child, v, x)
            total += value
        return total

    message_cached = cache(message)
    return message_cached(0, -1, 0)


def count_campaign():
    rows = []
    for family, n in product(('chain', 'star', 'ladder'), (8, 16, 32, 64)):
        factors, rules = connected(n, family)
        ref = sf.Graph(n, factors, rules)
        assert len(ref.live) == n
        jobs = [(0, 0, -1)]
        for i in (0, n // 2, n - 1):
            for b, a in product((0, 1), (-1, 0, 1)):
                jobs.append((1 << i, b << i, a))
        jobs *= 2
        expected = [ref.count(k, o, () if a < 0 else ref.violations[a]) for k, o, a in jobs]
        if family in ('chain', 'star'):
            for (k, o, a), value in zip(jobs, expected, strict=True):
                if a >= 0:
                    i = 0 if a == 0 else n - 1
                    target = 1 << i
                    tree = 0 if o & target else tree_count(n, factors, k | target, o)
                else:
                    tree = tree_count(n, factors, k, o)
                assert tree == value
        for mode in ('minscope', 'minfill', 'natural'):
            g = ScheduledGraph(n, factors, rules, mode)
            stats = Counter()
            start = perf_counter()
            try:
                actual = [g.count(k, o, () if a < 0 else g.violations[a], stats) for k, o, a in jobs]
            except RuntimeError:
                rows.append({'family': family, 'width': n, 'mode': mode, 'status': 'scope_cap'})
                continue
            assert actual == expected
            rows.append({'family': family, 'width': n, 'mode': mode, 'status': 'pass',
                         'seconds': perf_counter() - start, 'queries': len(jobs), **stats})
    return rows


def planning_campaign():
    rows = []
    for family, n, h in (('chain', 8, 2), ('star', 16, 1), ('ladder', 32, 1), ('chain', 64, 1)):
        factors, rules = connected(n, family)
        ref = sf.Graph(n, factors, rules)
        expected = None
        for mode in ('baseline', 'minscope', 'minfill'):
            g = ref if mode == 'baseline' else ScheduledGraph(n, factors, rules, mode)
            p = sf.Planner(g)
            start = perf_counter()
            answer = p.solve(0, 0, h)
            elapsed = perf_counter() - start
            if expected is None:
                expected = answer
            assert answer == expected
            rows.append({'family': family, 'width': n, 'horizon': h, 'mode': mode,
                         'seconds': elapsed, 'answer': answer, **p.stats})
    return rows


def work_features(p, s, h):
    unresolved = sum(bool(s & a) and bool(s & ~a) for a in p.axes)
    viable = sum(bool(s & m) for m in p.masks)
    terminal = int(p.terminal(s, h) is not None)
    return (1, h, unresolved, h * unresolved, viable, terminal, h * terminal)


def fit_eviction():
    x, y = [], []
    for strength in (1, 2):
        p = sa.fixture(7, strength)

        @cache
        def work(s, h, p=p):
            count = 1
            if p.terminal(s, h) is None:
                for a in p.axes:
                    if s & a and s & ~a:
                        count += work(s & ~a, h - 1) + work(s & a, h - 1)
            x.append(work_features(p, s, h))
            y.append(log1p(count))
            return count

        for h in range(1, 4):
            work(p.support, h)
    a, b = np.asarray(x, dtype=float), np.asarray(y)
    coeff = np.linalg.solve(a.T @ a + 0.1 * np.eye(a.shape[1]), a.T @ b)
    return tuple(float(v) for v in coeff), len(y)


class LearnedMemo(sa.Memo):
    """Quantized fitted work priority, same bounded bucket implementation as horizon priority."""
    def __init__(self, p, cap, coeff):
        super().__init__(cap, 'bucket', 63)
        self.p, self.coeff = p, coeff

    def ranked(self, key):
        s, h = key
        score = sum(a * b for a, b in zip(self.coeff, work_features(self.p, s, h), strict=True))
        return key, max(0, min(63, int(4 * score)))

    def get(self, key):
        return super().get(self.ranked(key))

    def put(self, key, value):
        super().put(self.ranked(key), value)


def eviction_campaign():
    start = perf_counter()
    coeff, examples = fit_eviction()
    fit_s = perf_counter() - start
    rows = []
    for strength in (4, 8):
        base = sa.fixture(7, strength, seed=11)
        # Held-out predicate structure, preserving a correlated weighted prior.
        mask = sum(1 << w for w in range(128) if w & 7 == 7)
        p = sa.Problem(7, (mask, base.masks[1]), base.weights)
        supports = [p.support, *(p.support & a for a in p.axes), *(p.support & ~a for a in p.axes)]
        roots = list(product(supports, (1, 2, 3)))
        Random(37).shuffle(roots)
        roots *= 2
        oracle = sa.Planner(p)
        expected = [oracle.solve(s, h) for s, h in roots]
        for cap, mode in product((64, 256), ('lru', 'bucket', 'learned')):
            planner = sa.Planner(p, capacity=cap, mode='bucket' if mode == 'learned' else mode)
            if mode == 'learned':
                planner.memo = LearnedMemo(p, cap, coeff)
            start = perf_counter()
            actual = [planner.solve(s, h) for s, h in roots]
            elapsed = perf_counter() - start
            assert actual == expected
            rows.append({'strength': strength, 'capacity': cap, 'mode': mode, 'roots': len(roots),
                         'seconds': elapsed, 'peak': planner.memo.peak, 'evictions': planner.memo.evictions,
                         **planner.stats})
    return {'examples': examples, 'coefficients': coeff, 'fit_s': fit_s, 'rows': rows}


if __name__ == '__main__':
    print(json.dumps({'counts': count_campaign(), 'plans': planning_campaign(), 'eviction': eviction_campaign()},
                     indent=2))
