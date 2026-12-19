"""Delayed and potential-shaped scheduling rewards for certified recovery recipes."""
from __future__ import annotations

import json
from itertools import product
from random import Random
from time import perf_counter

import numpy as np

from datagoblin.environments import surgeon_recipes as sr
from datagoblin.environments import surgeon_reuse as su
from datagoblin.environments import surgeon_total as st


def width(p, s, h, receipts, edges, base, beta=0.0):
    """Training-only potential; beta=0 gives the actual root certificate width."""
    low, high, _ = sr.root_bounds(p, s, h, receipts)
    local = sum(receipts[i].upper - receipts[i].lower if i in receipts else base for i in edges)
    return high - low + beta * local / max(1, len(edges))


def returns(p, s, h, receipts, edges, base, outcomes, costs, i, r, beta=0.0):
    """Immediate gain and best rate over one or two legal transactions, at cold cost."""
    scale = p.b * p.mass(s)
    initial = width(p, s, h, receipts, edges, base, beta)
    key = i, r.depth + 1
    updated = {**receipts, i: outcomes[key]}
    current = width(p, s, h, updated, edges, base, beta)
    immediate = (initial - current) / (scale * costs[key])
    best = immediate
    result = sr.root_bounds(p, s, h, updated)
    if result[0] < result[1]:
        for j, next_r in su.eligible(h, edges, updated, result, base):
            next_key = j, next_r.depth + 1
            final = {**updated, j: outcomes[next_key]}
            gain = initial - width(p, s, h, final, edges, base, beta)
            best = max(best, gain / (scale * (costs[key] + costs[next_key])))
    return immediate, best


def fit(cap=8):
    """Identical training trajectories for immediate, delayed and shaped targets."""
    x, labels = [], []
    for seed, strength in product(range(4), (1, 3)):
        p = sr.fixture(5, strength, seed, 'pairs')
        s, scale = p.support, p.b * p.mass(p.support)
        for h in (2, 3):
            edges, base = p.edges(s), p.base(s, h)[1]
            static = {i: sr.feature(p, s, h, e, 0, 0, base) for i, e in edges.items()}
            outcomes, costs = {}, {}
            for i, edge in edges.items():
                for depth in range(1, h + 1):
                    ledger = st.Ledger(100000)
                    a, b = st.evaluate(st.Engine(p, cap, ledger, 'search'), s, h, depth, edge, base)
                    recipe = sr.Recipe(i, depth, a, b)
                    st.admit(p, cap, ledger, s, h, edge, recipe, base)
                    outcomes[i, depth], costs[i, depth] = recipe, ledger.used + 1
            rng = Random(100 + seed * 31 + strength * 7 + h)
            for _ in range(4):
                receipts = {}
                while True:
                    result = sr.root_bounds(p, s, h, receipts)
                    options = su.eligible(h, edges, receipts, result, base)
                    if result[0] == result[1] or not options:
                        break
                    for i, r in options:
                        immediate, delayed = returns(p, s, h, receipts, edges, base, outcomes, costs, i, r)
                        _, shaped = returns(p, s, h, receipts, edges, base, outcomes, costs, i, r, beta=0.5)
                        x.append(su.global_features(static[i], h, i, r, edges, receipts, result, base, scale))
                        labels.append((immediate, delayed, shaped))
                    i, r = rng.choice(options)
                    receipts[i] = outcomes[i, r.depth + 1]
    a, b = np.asarray(x), np.asarray(labels)
    coef = np.linalg.solve(a.T @ a + 0.01 * np.eye(a.shape[1]), a.T @ b)
    names = ('immediate', 'delayed', 'shaped')
    return {
        'coefficients': {name: tuple(float(v) for v in coef[:, i]) for i, name in enumerate(names)},
        'examples': len(b), 'positive': dict(zip(names, map(int, np.count_nonzero(b > 0, axis=0)), strict=True)),
        'delayed_positive_on_zero': int(np.sum((b[:, 0] == 0) & (b[:, 1] > 0))),
        'shaped_positive_on_zero': int(np.sum((b[:, 0] == 0) & (b[:, 2] > 0))),
    }


def challenge(n, strength, seed, family):
    if family == 'triple':
        return sr.fixture(n, strength, seed, 'triple')
    if family not in ('overlap', 'hard_proxy') or n < 6:
        raise ValueError('invalid challenge')
    a = sum(1 << w for w in range(1 << n) if w & 7 == 7 or w & 9 == 8)
    b = sum(1 << w for w in range(1 << n) if w & 18 == 18 or w & 12 == 4)
    rng = Random(seed)
    weights = []
    for w in range(1 << n):
        match = bool(w & (1 << (n - 1))) == bool(a & (1 << w))
        # Hard-proxy support excludes inconsistent worlds; no approximation deletes them.
        factor = strength if match else int(family != 'hard_proxy')
        weights.append(factor * rng.randrange(1, 4))
    return sr.Problem(n, (a, b), weights)


def campaign():
    start = perf_counter()
    training = fit()
    old, examples = sr.fit()
    fit_s = perf_counter() - start
    # Fixed witness-first breadth ordering: a depth penalty separates rounds,
    # and the exact base-child lower sum orders queries within a round.
    witness = (0, 0, -10, 0, 0, 0, 0, 1)
    modes = ('gap', 'learned', 'immediate', 'delayed', 'shaped', 'witness')
    rows = []
    initial = tuple(product(('triple', 'overlap', 'hard_proxy'), (6, 7), (20, 21), (2, 8)))
    followup = tuple(product(('overlap', 'hard_proxy'), (6, 7), (30,), (2, 8)))
    for cohort, cases, caps in (('initial', initial, (8, 32)), ('followup', followup, (8,))):
        for family, n, seed, strength in cases:
            p = challenge(n, strength, seed, family)
            s, h = p.support, 3
            opt = sr.Engine(p, 4096).solve(s, h, h)[0]
            scale = p.b * p.mass(s)
            for cap, budget, mode in product(caps, (256, 1024, 4096), modes):
                if mode == 'witness':
                    coef = witness
                    online_mode = 'learned'
                else:
                    coef = old if mode == 'learned' else training['coefficients'].get(mode)
                    online_mode = mode if mode in ('gap', 'learned') else 'global'
                start = perf_counter()
                got, receipts, stats = su.search(p, s, h, cap, budget, online_mode, coef, reuse=True)
                seconds = perf_counter() - start
                assert sr.check(p, s, h, receipts, 0)[0] == got
                assert sr.replay(p, s, h, receipts, 0) == got[0]
                assert got[0] <= opt <= got[1]
                assert stats['used'] == sum(stats['phases'].values()) <= budget
                rows.append({'cohort': cohort, 'family': family, 'width': n, 'seed': seed, 'strength': strength,
                             'cap': cap, 'budget': budget, 'mode': mode, 'gap': (got[1] - got[0]) / scale,
                             'regret': (opt - got[0]) / scale, 'seconds': seconds, **stats})
    return {'training': training, 'old_examples': examples, 'fit_s': fit_s, 'rows': rows}


if __name__ == '__main__':
    print(json.dumps(campaign(), indent=2))
