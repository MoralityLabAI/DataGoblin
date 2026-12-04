"""Retained verifier subproblems and global-gap scheduling under charged work."""
from __future__ import annotations

import json
from itertools import product
from random import Random
from time import perf_counter

import numpy as np

from datagoblin.environments import surgeon_recipes as sr
from datagoblin.environments import surgeon_total as st


class ClosureEngine(st.Engine):
    """A closed interval supplies an exact value and a valid witness at every greater depth."""

    def solve(self, s, h, depth):
        depth = min(depth, h)
        key = s, h, depth
        exact_key = s, h, -1
        self.charge()
        entry = self.cache.get(exact_key)
        if entry is not None and entry[0] <= depth:
            self.cache.move_to_end(exact_key)
            self.stats['hits'] += 1
            self.stats['closure_hits'] += int(entry[0] < depth)
            return entry[1]
        if key in self.cache:
            self.cache.move_to_end(key)
            self.stats['hits'] += 1
            return self.cache[key]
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
            if result[0] == result[1]:
                key, value = exact_key, (0 if base[0] == base[1] else depth, result)
            else:
                value = result
            if key not in self.cache and len(self.cache) == self.capacity:
                self.cache.popitem(last=False)
                self.stats['evictions'] += 1
            self.cache[key] = value
            self.cache.move_to_end(key)
            self.stats['peak'] = max(self.stats['peak'], len(self.cache))
        return result


class Admission:
    """Only checker-produced results enter these caches, for one fixed trusted problem."""

    def __init__(self, p, cap, ledger, reuse):
        self.p, self.cap, self.ledger, self.reuse = p, cap, ledger, reuse
        engine = ClosureEngine if reuse == 'closed' else st.Engine
        self.verifier = engine(p, cap, ledger, 'check')
        self.witness = engine(p, cap, ledger, 'replay')
        self.peak = 0
        self.hits = 0

    def admit(self, s, h, edge, recipe, upper):
        if not self.reuse:
            self.verifier.cache.clear()
            self.witness.cache.clear()
        old_hits = self.verifier.stats['hits'] + self.witness.stats['hits']
        try:
            actual = st.evaluate(self.verifier, s, h, recipe.depth, edge, upper)
            if actual != (recipe.lower, recipe.upper):
                raise ValueError('recipe mismatch')
            if recipe.lower and st.replay(self.witness, s, h, recipe.depth, edge) != recipe.lower:
                raise ValueError('lower witness mismatch')
        finally:
            self.peak = max(self.peak, len(self.verifier.cache) + len(self.witness.cache))
            self.hits += self.verifier.stats['hits'] + self.witness.stats['hits'] - old_hits


def eligible(h, edges, receipts, result, base):
    return tuple((i, receipts.get(i, sr.Recipe(i, 0, 0, base))) for i in edges
                 if (i not in receipts or receipts[i].depth < h) and
                 (receipts[i].upper if i in receipts else base) > result[0])


def global_features(static, h, i, r, edges, receipts, result, base, scale):
    others = [receipts[j].upper if j in receipts else base for j in edges if j != i]
    other_upper = max(others, default=0)
    # Only observable current bounds, static geometry, and relative alternative status.
    return (*static[:2], r.depth / h, (r.upper - r.lower) / scale, r.upper / scale, *static[5:],
            result[0] / scale, result[1] / scale, r.lower / scale, other_upper / scale,
            (r.upper - other_upper) / scale, len(receipts) / len(edges),
            sum((receipts[j].upper if j in receipts else base) >= result[1] for j in edges) / len(edges))


def fit_global(cap=8):
    """Supervise on immediate GLOBAL root-width reduction per cold admission cost."""
    x, y = [], []
    for seed, strength in product(range(4), (1, 3)):
        p = sr.fixture(5, strength, seed, 'pairs')
        s, scale = p.support, p.b * p.mass(p.support)
        for h in (2, 3):
            edges = p.edges(s)
            base = p.base(s, h)[1]
            static = {i: sr.feature(p, s, h, e, 0, 0, base) for i, e in edges.items()}
            outcomes, costs = {}, {}
            for i, e in edges.items():
                for d in range(1, h + 1):
                    ledger = st.Ledger(100000)
                    a, b = st.evaluate(st.Engine(p, cap, ledger, 'search'), s, h, d, e, base)
                    recipe = sr.Recipe(i, d, a, b)
                    st.admit(p, cap, ledger, s, h, e, recipe, base)
                    outcomes[i, d], costs[i, d] = recipe, ledger.used + 1
            rng = Random(100 + seed * 31 + strength * 7 + h)
            for _ in range(4):
                receipts = {}
                while True:
                    result = sr.root_bounds(p, s, h, receipts)
                    options = eligible(h, edges, receipts, result, base)
                    if result[0] == result[1] or not options:
                        break
                    for i, r in options:
                        candidate = outcomes[i, r.depth + 1]
                        updated = {**receipts, i: candidate}
                        new = sr.root_bounds(p, s, h, updated)
                        gain = (result[1] - result[0]) - (new[1] - new[0])
                        x.append(global_features(static[i], h, i, r, edges, receipts, result, base, scale))
                        y.append(gain / (scale * costs[i, r.depth + 1]))
                    i, r = rng.choice(options)
                    receipts[i] = outcomes[i, r.depth + 1]
    a, b = np.asarray(x), np.asarray(y)
    coef = np.linalg.solve(a.T @ a + 0.01 * np.eye(a.shape[1]), a.T @ b)
    return tuple(float(v) for v in coef), len(y), int(np.count_nonzero(b))


def search(p, s, h, cap, budget, mode='gap', coef=None, reuse=True):
    if type(budget) is not int or budget < 2 or mode not in ('gap', 'learned', 'global'):
        raise ValueError('invalid budget or mode')
    if mode != 'gap' and (coef is None or len(coef) != (15 if mode == 'global' else 8)):
        raise ValueError('invalid coefficients')
    ledger = st.Ledger(budget)
    ledger.charge('setup')
    base = p.base(s, h)
    ledger.charge('setup')
    edges = p.edges(s)
    result, receipts, static = base, {}, {}
    engine = st.Engine(p, cap, ledger, 'search')
    admission = Admission(p, cap, ledger, reuse)
    scale = p.b * p.mass(s)
    accepted = 0
    try:
        while result[0] < result[1]:
            choices = []
            for i, edge in edges.items():
                ledger.charge('schedule')
                r = receipts.get(i, sr.Recipe(i, 0, 0, base[1]))
                if r.depth == h or r.upper <= result[0]:
                    continue
                if mode == 'gap':
                    priority = (r.upper, -r.depth, -i)
                else:
                    if i not in static:
                        ledger.charge('features')
                        static[i] = sr.feature(p, s, h, edge, 0, 0, base[1])
                    f = static[i]
                    if mode == 'global':
                        ledger.charge('global_features')
                        values = global_features(f, h, i, r, edges, receipts, result, base[1], scale)
                    else:
                        values = (*f[:2], r.depth / h, (r.upper - r.lower) / scale, r.upper / scale, *f[5:])
                    ledger.charge('score')
                    priority = (sum(a * b for a, b in zip(coef, values, strict=True)), r.upper, -i)
                choices.append((priority, i, r))
            if not choices:
                break
            _, i, r = max(choices)
            a, b = st.evaluate(engine, s, h, r.depth + 1, edges[i], base[1])
            candidate = sr.Recipe(i, r.depth + 1, a, b)
            assert r.lower <= a <= b <= r.upper
            admission.admit(s, h, edges[i], candidate, base[1])
            ledger.charge('aggregate')
            updated = {**receipts, i: candidate}
            new = sr.root_bounds(p, s, h, updated)
            assert result[0] <= new[0] <= new[1] <= result[1]
            receipts, result = updated, new
            accepted += 1
    except sr.Exhausted:
        pass
    return result, tuple(receipts.values()), {'used': ledger.used, 'phases': dict(ledger.counts),
                                              'accepted': accepted, 'checker_hits': admission.hits,
                                              'closure_hits': (admission.verifier.stats['closure_hits']
                                                               + admission.witness.stats['closure_hits']),
                                              'peak_check_replay': admission.peak,
                                              'peak_search': engine.stats.get('peak', 0)}


def campaign():
    start = perf_counter()
    old, examples = sr.fit()
    new, labels, positive = fit_global()
    fit_s = perf_counter() - start
    rows = []
    for n, seed, strength in product((6, 7), (20, 21, 22), (2, 8)):
        p = sr.fixture(n, strength, seed, 'triple')
        s, h = p.support, 3
        opt = sr.Engine(p, 4096).solve(s, h, h)[0]
        scale = p.b * p.mass(s)
        for cap, budget, mode, reuse in product((8, 32), (256, 1024, 4096),
                                                ('gap', 'learned', 'global'), (False, True)):
            coef = old if mode == 'learned' else new
            start = perf_counter()
            got, receipts, stats = search(p, s, h, cap, budget, mode, coef, reuse)
            elapsed = perf_counter() - start
            assert sr.check(p, s, h, receipts, 0)[0] == got
            assert sr.replay(p, s, h, receipts, 0) == got[0]
            assert got[0] <= opt <= got[1] and stats['used'] <= budget
            if not reuse and mode != 'global':
                original = st.search(p, s, h, cap, budget, mode, coef)
                assert (got, receipts) == original[:2]
                assert stats['used'] == original[2]['used']
            rows.append({'width': n, 'seed': seed, 'strength': strength, 'cap': cap, 'budget': budget,
                         'mode': mode, 'reuse': reuse, 'gap': (got[1] - got[0]) / scale,
                         'regret': (opt - got[0]) / scale, 'seconds': elapsed, **stats})
    deeper = []
    for n, seed in product((6, 7), (23, 24, 25)):
        p = sr.fixture(n, 8, seed, 'triple')
        s, h = p.support, 4
        opt = sr.Engine(p, 4096).solve(s, h, h)[0]
        scale = p.b * p.mass(s)
        for cap, budget, reuse in product((32, 128), (4096, 16384), (False, True, 'closed')):
            start = perf_counter()
            got, receipts, stats = search(p, s, h, cap, budget, 'gap', reuse=reuse)
            elapsed = perf_counter() - start
            assert sr.check(p, s, h, receipts, 0)[0] == got
            assert sr.replay(p, s, h, receipts, 0) == got[0]
            assert got[0] <= opt <= got[1] and stats['used'] <= budget
            deeper.append({'width': n, 'seed': seed, 'cap': cap, 'budget': budget, 'reuse': reuse,
                           'gap': (got[1] - got[0]) / scale, 'regret': (opt - got[0]) / scale,
                           'seconds': elapsed, **stats})
    return {'old_examples': examples, 'global_examples': labels, 'positive_labels': positive,
            'fit_s': fit_s, 'coefficients': new, 'rows': rows, 'deeper': deeper}


if __name__ == '__main__':
    print(json.dumps(campaign(), indent=2))
