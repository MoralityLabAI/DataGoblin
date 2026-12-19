"""Transactional recipe admission under a shared, verification-inclusive work ledger."""
from __future__ import annotations

import json
from collections import Counter
from itertools import product
from time import perf_counter

import numpy as np

from datagoblin.environments import surgeon_recipes as sr


class Ledger:
    def __init__(self, limit):
        if type(limit) is not int or limit < 0:
            raise ValueError('invalid work limit')
        self.limit = limit
        self.used = 0
        self.counts = Counter()

    def charge(self, phase):
        if self.used >= self.limit:
            raise sr.Exhausted
        self.used += 1
        self.counts[phase] += 1


class Engine(sr.Engine):
    def __init__(self, p, cap, ledger, phase):
        super().__init__(p, cap)
        self.ledger, self.phase = ledger, phase

    def charge(self):
        self.ledger.charge(self.phase)
        self.stats['work'] += 1

    def solve(self, s, h, depth):
        # Parent implementation charges misses; also charge each cache hit.
        if (s, h, min(depth, h)) in self.cache:
            self.charge()
        return super().solve(s, h, depth)


def evaluate(engine, s, h, depth, edge, upper):
    a, b = engine.alternative(s, h, depth, edge)
    return a, min(upper, max(0, b))


def replay(engine, s, h, depth, edge):
    p = engine.p

    def visit(t, k, d):
        engine.charge()
        value, _, q = engine.solve(t, k, d)
        if q < 0:
            if value and not any(t & m == t for m in p.masks):
                raise ValueError('uncertified recovery')
            return p.b * p.mass(t) if value else 0
        return sum(visit(child, k - 1, d - 1) for child in p.edges(t)[q]) - p.a * p.mass(t)

    engine.charge()
    return sum(visit(child, h - 1, depth - 1) for child in edge) - p.a * p.mass(s)


def admit(p, cap, ledger, s, h, edge, recipe, upper):
    """Independent reconstruction of the candidate and replay of any positive lower witness."""
    verifier = Engine(p, cap, ledger, 'check')
    if evaluate(verifier, s, h, recipe.depth, edge, upper) != (recipe.lower, recipe.upper):
        raise ValueError('recipe mismatch')
    if recipe.lower:
        witness = Engine(p, cap, ledger, 'replay')
        if replay(witness, s, h, recipe.depth, edge) != recipe.lower:
            raise ValueError('lower witness mismatch')


def fit_total(cap=8):
    x, y = [], []
    for seed, strength in product(range(4), (1, 3)):
        p = sr.fixture(5, strength, seed, 'pairs')
        s = p.support
        for h in (2, 3):
            upper = p.base(s, h)[1]
            for i, edge in p.edges(s).items():
                low, high = 0, upper
                for d in range(1, h + 1):
                    ledger = Ledger(100000)
                    a, b = evaluate(Engine(p, cap, ledger, 'search'), s, h, d, edge, upper)
                    admit(p, cap, ledger, s, h, edge, sr.Recipe(i, d, a, b), upper)
                    gain = max(0, (high - low) - (b - a))
                    x.append(sr.feature(p, s, h, edge, d - 1, low, high))
                    y.append(gain / (p.b * p.mass(s) * ledger.used))
                    low, high = a, b
    x, y = np.asarray(x), np.asarray(y)
    coef = np.linalg.solve(x.T @ x + 0.01 * np.eye(x.shape[1]), x.T @ y)
    return tuple(float(v) for v in coef), len(y)


def search(p, s, h, cap, budget, mode='gap', coef=None):
    if budget < 2 or mode not in ('round', 'gap', 'learned', 'total'):
        raise ValueError('invalid budget or mode')
    if mode in ('learned', 'total') and (coef is None or len(coef) != 8):
        raise ValueError('missing scheduler weights')
    ledger = Ledger(budget)
    ledger.charge('setup')
    base = p.base(s, h)
    ledger.charge('setup')
    edges = p.edges(s)
    result, receipts, static = base, {}, {}
    engine = Engine(p, cap, ledger, 'search')
    scale = p.b * p.mass(s)
    try:
        while result[0] < result[1]:
            choices = []
            for i, edge in edges.items():
                ledger.charge('schedule')
                r = receipts.get(i, sr.Recipe(i, 0, 0, base[1]))
                if r.depth == h or r.upper <= result[0]:
                    continue
                if mode == 'round':
                    priority = (-r.depth, -i)
                elif mode == 'gap':
                    priority = (r.upper, -r.depth, -i)
                else:
                    if i not in static:
                        ledger.charge('features')
                        static[i] = sr.feature(p, s, h, edge, 0, 0, base[1])
                    f = static[i]
                    values = (*f[:2], r.depth / h, (r.upper - r.lower) / scale, r.upper / scale, *f[5:])
                    ledger.charge('score')
                    priority = (sum(a * b for a, b in zip(coef, values, strict=True)), r.upper, -i)
                choices.append((priority, i, r))
            if not choices:
                break
            _, i, r = max(choices)
            a, b = evaluate(engine, s, h, r.depth + 1, edges[i], base[1])
            candidate = sr.Recipe(i, r.depth + 1, a, b)
            assert r.lower <= a <= b <= r.upper
            # Commit only after all required verifier/replay work and aggregation is charged.
            admit(p, cap, ledger, s, h, edges[i], candidate, base[1])
            ledger.charge('aggregate')
            updated = dict(receipts)
            updated[i] = candidate
            new = sr.root_bounds(p, s, h, updated)
            assert result[0] <= new[0] <= new[1] <= result[1]
            receipts, result = updated, new
    except sr.Exhausted:
        pass
    return result, tuple(receipts.values()), {'used': ledger.used, 'phases': dict(ledger.counts),
                                              'peak_search': engine.stats.get('peak', 0)}


def campaign():
    old, examples = sr.fit()
    total, total_examples = fit_total()
    rows = []
    for n, seed, strength in product((6, 7), (20, 21, 22), (2, 8)):
        p = sr.fixture(n, strength, seed, 'triple')
        s, h = p.support, 3
        opt = sr.Engine(p, 4096).solve(s, h, h)[0]
        scale = p.b * p.mass(s)
        for cap, budget, mode in product((8, 32), (256, 1024, 4096), ('round', 'gap', 'learned', 'total')):
            coef = old if mode == 'learned' else total
            start = perf_counter()
            got, recipes, stats = search(p, s, h, cap, budget, mode, coef)
            elapsed = perf_counter() - start
            # External audit outside the online ledger, distinct from charged incremental admissions.
            assert sr.check(p, s, h, recipes, cap)[0] == got
            assert sr.replay(p, s, h, recipes, cap) == got[0]
            assert got[0] <= opt <= got[1] and stats['used'] <= budget
            rows.append({'width': n, 'seed': seed, 'strength': strength, 'cap': cap, 'budget': budget,
                         'mode': mode, 'gap': (got[1] - got[0]) / scale, 'regret': (opt - got[0]) / scale,
                         'seconds': elapsed, 'recipes': len(recipes), **stats})
    return {'old_examples': examples, 'total_examples': total_examples, 'rows': rows}


if __name__ == '__main__':
    print(json.dumps(campaign(), indent=2))
