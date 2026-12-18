"""Replayable depth recipes: bounded weighted search and untrusted work scheduling."""
from __future__ import annotations

import json
from collections import Counter, OrderedDict
from dataclasses import dataclass
from itertools import product
from random import Random
from time import perf_counter

import numpy as np


class Problem:
    def __init__(self, n, masks, weights, penalty=(1, 20)):
        if not 1 <= n <= 10 or len(weights) != 1 << n or not any(weights):
            raise ValueError('invalid finite problem')
        if any(type(w) is not int or w < 0 for w in weights):
            raise ValueError('invalid mass')
        self.n, self.weights = n, tuple(weights)
        self.a, self.b = penalty
        if type(self.a) is not int or type(self.b) is not int or self.a < 0 or self.b <= 0:
            raise ValueError('invalid penalty')
        full = (1 << (1 << n)) - 1
        self.masks = tuple(masks)
        if any(type(m) is not int or not 0 <= m <= full for m in self.masks):
            raise ValueError('invalid predicate')
        self.union = 0
        for m in self.masks:
            self.union |= m
        self.support = sum(1 << w for w, m in enumerate(weights) if m)
        self.axes = tuple(sum(1 << w for w in range(1 << n) if w & (1 << i)) for i in range(n))
        self.planes = tuple(sum(1 << w for w, m in enumerate(weights) if m & (1 << j))
                            for j in range(max(weights).bit_length()))

    def mass(self, s):
        return sum((s & plane).bit_count() << j for j, plane in enumerate(self.planes))

    def base(self, s, h):
        if not s or s & ~self.support or not 0 <= h <= self.n:
            raise ValueError('invalid state')
        if any(s & m == s for m in self.masks):
            value = self.b * self.mass(s)
            return value, value, -1
        if not h:
            return 0, 0, -1
        return 0, max(0, self.b * self.mass(s & self.union) - self.a * self.mass(s)), -1

    def edges(self, s):
        return {i: (s & ~axis, s & axis) for i, axis in enumerate(self.axes) if s & axis and s & ~axis}


class Exhausted(Exception):
    pass


class Engine:
    """Cache only completed deterministic depth-limited bounds; eviction changes work only."""
    def __init__(self, p, capacity, limit=None):
        if type(capacity) is not int or capacity < 0:
            raise ValueError('invalid cache capacity')
        self.p, self.capacity, self.limit = p, capacity, limit
        self.cache = OrderedDict()
        self.stats = Counter()

    def charge(self):
        if self.limit is not None and self.stats['work'] >= self.limit:
            raise Exhausted
        self.stats['work'] += 1

    def solve(self, s, h, depth):
        depth = min(depth, h)
        key = s, h, depth
        if key in self.cache:
            self.cache.move_to_end(key)
            self.stats['hits'] += 1
            return self.cache[key]
        self.charge()
        self.stats['misses'] += 1
        base = self.p.base(s, h)
        result = base
        if depth and base[0] < base[1]:
            low, high, choice = 0, 0, -1
            for i, edge in self.p.edges(s).items():
                a, b = self.alternative(s, h, depth, edge)
                self.stats['backups'] += 1
                if a > low:
                    low, choice = a, i
                high = max(high, b)
            result = low, min(base[1], high), choice
        if self.capacity:
            if len(self.cache) == self.capacity:
                self.cache.popitem(last=False)
                self.stats['evictions'] += 1
            self.cache[key] = result
            self.stats['peak'] = max(self.stats['peak'], len(self.cache))
        return result

    def alternative(self, s, h, depth, edge):
        self.charge()
        self.stats['alternatives'] += 1
        left, right = (self.solve(child, h - 1, depth - 1) for child in edge)
        cost = self.p.a * self.p.mass(s)
        return max(0, left[0] + right[0] - cost), left[1] + right[1] - cost


@dataclass(frozen=True)
class Recipe:
    query: int
    depth: int
    lower: int
    upper: int


def root_bounds(p, s, h, receipts):
    base = p.base(s, h)
    if base[0] == base[1]:
        return base
    edges = p.edges(s)
    low, high, choice = 0, 0, -1
    for i, r in sorted(receipts.items()):
        if r.lower > low:
            low, choice = r.lower, i
        high = max(high, r.upper)
    if len(receipts) < len(edges):
        high = base[1]
    return low, min(base[1], high), choice


def feature(p, s, h, edge, depth, low, high):
    scale = p.b * p.mass(s)
    left, right = edge
    return (1, h / p.n, depth / h, (high - low) / scale, high / scale,
            min(p.mass(left), p.mass(right)) / p.mass(s),
            sum(p.base(child, h - 1)[1] for child in edge) / scale,
            sum(p.base(child, h - 1)[0] for child in edge) / scale)


def fixture(n, strength, seed, family):
    rng = Random(seed)
    pairs = (3, 12) if family == 'pairs' else (7, 24)
    masks = tuple(sum(1 << w for w in range(1 << n) if w & pair == pair) for pair in pairs)
    weights = []
    for w in range(1 << n):
        match = bool(w & (1 << (n - 1))) == bool(masks[0] & (1 << w))
        weights.append((strength if match else 1) * rng.randrange(1, 4))
    return Problem(n, masks, weights)


def fit():
    x, y = [], []
    for seed, strength in product(range(4), (1, 3)):
        p = fixture(5, strength, seed, 'pairs')
        s = p.support
        for h in (2, 3):
            for edge in p.edges(s).values():
                low, high = 0, p.base(s, h)[1]
                for d in range(1, h + 1):
                    engine = Engine(p, 32)
                    a, b = engine.alternative(s, h, d, edge)
                    b = min(high, max(0, b))
                    gain = max(0, (high - low) - (b - a))
                    x.append(feature(p, s, h, edge, d - 1, low, high))
                    y.append(gain / (p.b * p.mass(s) * engine.stats['work']))
                    low, high = a, b
    x, y = np.asarray(x), np.asarray(y)
    coef = np.linalg.solve(x.T @ x + 0.01 * np.eye(x.shape[1]), x.T @ y)
    return tuple(float(v) for v in coef), len(y)


def search(p, s, h, cap, limit, mode='gap', coef=None, epsilon=0):
    engine = Engine(p, cap, limit)
    edges = p.edges(s)
    receipts = {}
    base = p.base(s, h)
    while True:
        low, high, _ = root_bounds(p, s, h, receipts)
        if high - low <= epsilon * p.b * p.mass(s):
            break
        choices = []
        for i, edge in edges.items():
            r = receipts.get(i, Recipe(i, 0, 0, base[1]))
            if r.depth == h or r.upper <= low:
                continue
            if mode == 'round':
                priority = (-r.depth, -i)
            elif mode == 'gap':
                priority = (r.upper, -r.depth, -i)
            elif mode == 'learned':
                f = feature(p, s, h, edge, r.depth, r.lower, r.upper)
                priority = (sum(a * b for a, b in zip(coef, f, strict=True)), r.upper, -i)
            else:
                raise ValueError('unknown scheduler')
            choices.append((priority, i, r))
        if not choices:
            break
        _, i, r = max(choices)
        try:
            a, b = engine.alternative(s, h, r.depth + 1, edges[i])
        except Exhausted:
            engine.stats['interrupted'] += 1
            break
        b = min(base[1], max(0, b))
        assert r.lower <= a <= b <= r.upper
        receipts[i] = Recipe(i, r.depth + 1, a, b)
    return root_bounds(p, s, h, receipts), tuple(receipts.values()), dict(engine.stats)


def check(p, s, h, recipes, cap):
    engine = Engine(p, cap)
    receipts = {}
    edges = p.edges(s)
    base = p.base(s, h)
    for r in recipes:
        if (type(r) is not Recipe or type(r.query) is not int or type(r.depth) is not int
                or type(r.lower) is not int or type(r.upper) is not int or r.query not in edges
                or not 1 <= r.depth <= h or r.query in receipts or base[0] == base[1]):
            raise ValueError('invalid recipe')
        a, b = engine.alternative(s, h, r.depth, edges[r.query])
        if (a, min(base[1], max(0, b))) != (r.lower, r.upper):
            raise ValueError('invalid recipe value')
        receipts[r.query] = r
    return root_bounds(p, s, h, receipts), dict(engine.stats)


def replay(p, s, h, recipes, cap):
    """Regenerate the lower witness and replay its actual (unclipped) utility."""
    engine = Engine(p, cap)
    receipts = {r.query: r for r in recipes}
    low, _, choice = root_bounds(p, s, h, receipts)

    def visit(t, k, d):
        value, _, q = engine.solve(t, k, d)
        if q < 0:
            if value:
                assert any(t & m == t for m in p.masks)
                return p.b * p.mass(t)
            return 0
        return sum(visit(child, k - 1, d - 1) for child in p.edges(t)[q]) - p.a * p.mass(t)

    if choice < 0:
        if low:
            assert any(s & m == s for m in p.masks)
        return low
    depth = receipts[choice].depth
    return sum(visit(child, h - 1, depth - 1) for child in p.edges(s)[choice]) - p.a * p.mass(s)


def campaign():
    coef, examples = fit()
    rows = []
    for n, seed, strength in product((6, 7), (20, 21, 22), (2, 8)):
        p = fixture(n, strength, seed, 'triple')
        s, h = p.support, 3
        exact_engine = Engine(p, 4096)
        optimum = exact_engine.solve(s, h, h)[0]
        scale = p.b * p.mass(s)
        for cap, budget, mode in product((8, 32), (128, 512), ('round', 'gap', 'learned')):
            start = perf_counter()
            result, recipes, stats = search(p, s, h, cap, budget, mode, coef)
            elapsed = perf_counter() - start
            start = perf_counter()
            checked, check_stats = check(p, s, h, recipes, cap)
            assert checked == result
            assert replay(p, s, h, recipes, cap) == result[0]
            verify_s = perf_counter() - start
            assert result[0] <= optimum <= result[1] and stats.get('peak', 0) <= cap
            rows.append({'width': n, 'seed': seed, 'strength': strength, 'cap': cap, 'budget': budget,
                         'mode': mode, 'gap': (result[1] - result[0]) / scale,
                         'regret': (optimum - result[0]) / scale, 'recipes': len(recipes),
                         'seconds': elapsed, 'verify_s': verify_s, 'checker_work': check_stats.get('work', 0),
                         'exact_work': exact_engine.stats['work'], **stats})
    return {'training_examples': examples, 'coefficients': coef, 'rows': rows}


if __name__ == '__main__':
    print(json.dumps(campaign(), indent=2))
