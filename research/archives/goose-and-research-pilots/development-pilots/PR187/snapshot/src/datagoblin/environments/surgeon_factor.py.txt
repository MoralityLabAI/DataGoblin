"""Exact factor-graph recovery planning with support-safe certification."""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from time import perf_counter

from datagoblin.environments.surgeon_approx import Memo


@dataclass(frozen=True)
class Factor:
    scope: tuple[int, ...]
    table: tuple[int, ...]

    def __post_init__(self):
        if tuple(sorted(set(self.scope))) != self.scope or any(i < 0 for i in self.scope):
            raise ValueError('invalid factor scope')
        if len(self.table) != 1 << len(self.scope) or any(type(v) is not int or v < 0 for v in self.table):
            raise ValueError('invalid nonnegative integer factor table')


def index(world, scope):
    return sum(((world >> v) & 1) << j for j, v in enumerate(scope))


def condition(f, known, ones):
    free = tuple(v for v in f.scope if not known & (1 << v))
    if free == f.scope:
        return f
    return Factor(free, tuple(f.table[index(ones | sum(((w >> j) & 1) << v for j, v in enumerate(free)), f.scope)]
                              for w in range(1 << len(free))))


def eliminate(bucket, v, scope):
    """Multiply incident factors and sum the two values of v exactly."""
    free = tuple(i for i in scope if i != v)
    positions = {i: j for j, i in enumerate(scope)}
    maps = tuple(tuple(positions[i] for i in f.scope) for f in bucket)
    free_positions = tuple(positions[i] for i in free)
    stride = 1 << positions[v]
    out = []
    for w in range(1 << len(free)):
        base = sum(((w >> j) & 1) << p for j, p in enumerate(free_positions))
        total = 0
        for row in (base, base | stride):
            value = 1
            for f, mapping in zip(bucket, maps, strict=True):
                value *= f.table[index(row, mapping)]
            total += value
        out.append(total)
    return Factor(free, tuple(out))


class Graph:
    def __init__(self, n, factors, rules, max_scope=12):
        if not 1 <= n <= 64 or not 1 <= max_scope <= 16:
            raise ValueError('invalid width or elimination cap')
        self.n, self.factors, self.max_scope = n, tuple(factors), max_scope
        self.full = (1 << n) - 1
        if any(i >= n for f in self.factors for i in f.scope):
            raise ValueError('factor outside width')
        if any(len(f.scope) > max_scope for f in self.factors):
            raise ValueError('factor exceeds elimination cap')
        actions = {}
        seeds = set()
        for action, literals in rules:
            if any(not 1 <= abs(lit) <= n for lit in literals):
                raise ValueError('invalid literal')
            scope = tuple(sorted({abs(lit) - 1 for lit in literals}))
            if len(scope) > max_scope:
                raise ValueError('clause exceeds elimination cap')
            seeds.update(scope)
            pos = {v: i for i, v in enumerate(scope)}
            # Indicator that a clause is false; product gives the complement of its DNF.
            table = tuple(int(not all(bool(w & (1 << pos[abs(lit) - 1])) == (lit > 0) for lit in literals))
                          for w in range(1 << len(scope)))
            actions.setdefault(action, []).append(Factor(scope, table))
        self.violations = tuple(tuple(v) for v in actions.values())
        live = set(seeds)
        while True:
            extended = live.union(*(f.scope for f in self.factors if live.intersection(f.scope)))
            if extended == live:
                break
            live = extended
        self.live = tuple(sorted(live))

    def count(self, known, ones, extra=(), stats=None):
        if known < 0 or known & ~self.full or ones < 0 or ones & ~known:
            raise ValueError('invalid evidence')
        if stats is None:
            stats = Counter()
        stats['counts'] += 1
        factors = [condition(f, known, ones) for f in (*self.factors, *extra)]
        remaining = set().union(*(f.scope for f in factors))
        # Unmentioned free fields contribute two assignments each.
        constant = 1 << (self.n - known.bit_count() - len(remaining))
        while remaining:
            scopes = {v: set().union(*(f.scope for f in factors if v in f.scope)) for v in remaining}
            v = min(remaining, key=lambda i, scopes=scopes: (len(scopes[i]), i))
            scope = tuple(sorted(scopes[v]))
            remaining.remove(v)
            if not scope:
                constant *= 2
                continue
            if len(scope) > self.max_scope:
                raise RuntimeError('elimination scope cap exceeded')
            stats['eliminations'] += 1
            stats['peak_scope'] = max(stats['peak_scope'], len(scope))
            bucket = [f for f in factors if v in f.scope]
            factors = [f for f in factors if v not in f.scope]
            result = eliminate(bucket, v, scope)
            if result.scope:
                factors.append(result)
            else:
                constant *= result.table[0]
            if not constant:
                return 0
        for f in factors:
            constant *= f.table[0]
        return constant


class Planner:
    def __init__(self, graph, prune=True, capacity=4096):
        self.g = graph
        self.fields = graph.live if prune else tuple(range(graph.n))
        self.memo = Memo(capacity, 'bucket', graph.n)
        # Cache values are scoped to one fixed graph; bound retained entries.
        self.counts = Memo(capacity, 'lru', 0)
        self.stats = Counter()

    def count(self, known, ones, action=-1):
        key = (known, ones, action), 0
        value = self.counts.get(key)
        if value is None:
            value = self.g.count(known, ones, () if action == -1 else self.g.violations[action], self.stats)
            self.counts.put(key, value)
        return value

    def solve(self, known, ones, h):
        if not 0 <= h <= self.g.n:
            raise ValueError('invalid horizon')
        key = (known, ones), h
        old = self.memo.get(key)
        if old is not None:
            return old
        mass = self.count(known, ones)
        if not mass:
            raise ValueError('impossible evidence')
        self.stats['states'] += 1
        violations = tuple(self.count(known, ones, a) for a in range(len(self.g.violations)))
        best = (mass, 0, -1) if 0 in violations else (0, 0, -1)
        if best[0] == 0 and h and any(v < mass for v in violations):
            for i in self.fields:
                bit = 1 << i
                if known & bit:
                    continue
                k = known | bit
                if not self.count(k, ones) or not self.count(k, ones | bit):
                    continue
                a, b = self.solve(k, ones, h - 1), self.solve(k, ones | bit, h - 1)
                candidate = (a[0] + b[0], a[1] + b[1] - mass, i)
                self.stats['backups'] += 1
                if candidate[:2] > best[:2]:
                    best = candidate
        self.memo.put(key, best)
        return best


def fixture(n, strength):
    if n < 6:
        raise ValueError('fixture needs six fields')
    coords = (0, 1, 2, 3, n - 2, n - 1)
    factors = []
    for a, b, proxy in ((0, 1, n - 2), (2, 3, n - 1)):
        scope = (a, b, proxy)
        table = tuple(max(1, strength) if bool(w & 4) == (w & 3 == 3) else int(strength != 0)
                      for w in range(8))
        factors.append(Factor(scope, table))
    # One nuisance variable is biased. Others are unconstrained and independent.
    if n > 6:
        factors.append(Factor((4,), (1, 2)))
    rules = ((0, (1, 2)), (1, (3, 4)))
    return Graph(n, factors, rules), coords


def campaign():
    rows = []
    for strength in (0, 4):
        base, _ = fixture(6, strength)
        oracle = Planner(base)
        z = oracle.count(0, 0)
        expected = tuple(tuple(Fraction(v, z) for v in oracle.solve(0, 0, h)[:2]) for h in (1, 2, 3))
        for n in (8, 16, 32, 64):
            graph, _ = fixture(n, strength)
            for prune in ((False, True) if n == 8 else (True,)):
                start = perf_counter()
                planner = Planner(graph, prune)
                total = planner.count(0, 0)
                claims = tuple(planner.solve(0, 0, h) for h in (1, 2, 3))
                elapsed = perf_counter() - start
                assert tuple(tuple(Fraction(v, total) for v in claim[:2]) for claim in claims) == expected
                for h, (a, b, i) in enumerate(claims, 1):
                    if i >= 0:
                        assert i in graph.live
                        lo = planner.solve(1 << i, 0, h - 1)
                        hi = planner.solve(1 << i, 1 << i, h - 1)
                        assert (a, b) == (lo[0] + hi[0], lo[1] + hi[1] - total)
                rows.append({'width': n, 'strength': strength, 'prune': prune, 'active': len(graph.live),
                             'worlds': 1 << n, 'seconds': elapsed, 'memo_peak': planner.memo.peak,
                             'count_peak': planner.counts.peak, **planner.stats})
    return rows


if __name__ == '__main__':
    print(json.dumps(campaign(), indent=2))
