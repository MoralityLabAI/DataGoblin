"""Heap-indexed optimistic refinement with optional cheap witness screening."""
from __future__ import annotations

import json
from heapq import heappop, heappush
from itertools import product
from time import perf_counter

from datagoblin.environments import surgeon_allocation as a
from datagoblin.environments import surgeon_jump as j
from datagoblin.environments import surgeon_teacher as t


def transaction(p, h, edge, depth, cap, ledger, upper):
    """The root's legal edges were checked at setup; exact cold admission is unchanged."""
    s = p.support
    search, check, witness = (a.Engine(p, cap, ledger, phase) for phase in ('search', 'check', 'replay'))
    low, high = search.alternative(s, h, depth, edge)
    if check.alternative(s, h, depth, edge) != (low, high):
        raise ValueError('candidate mismatch')
    if low:
        witness.work += 1
        if sum(witness.replay(c, h - 1, depth - 1) for c in edge) - p.mass(s) != low:
            raise ValueError('unsafe witness')
    ledger.charge('aggregate')
    return low, min(upper, max(0, high))


def online(p, h, budget, mode='heap', cap=8):
    if budget < 2 or mode not in ('heap', 'witness'):
        raise ValueError('invalid budget or mode')
    ledger = a.Ledger(budget)
    ledger.charge('setup')
    base = p.base(p.support, h)
    ledger.charge('setup')
    edges = tuple(p.edges(p.support).values())
    if base[0] == base[1]:
        return t.Plan((0,), 0, *base[:2]), (), ledger
    ds = [0] * len(edges)
    receipts = [t.Level(0, *base[:2]) for _ in edges]
    queue, witnesses, trace = [], [], []
    committed = 0
    try:
        for i, edge in enumerate(edges):
            ledger.charge('index_setup')
            heappush(queue, (-base[1], 0, i))
            if mode == 'witness':
                lows = []
                for child in edge:
                    ledger.charge('screen')
                    lows.append(p.base(child, h - 1)[0])
                gain = max(0, sum(lows) - p.mass(p.support))
                if gain:
                    heappush(witnesses, (-gain, i))
        while True:
            low, high = a.root(receipts)
            if low == high:
                break
            i = -1
            # A positive unseen witness can raise the root lower bound immediately.
            while witnesses and -witnesses[0][0] > low:
                ledger.charge('schedule')
                _, k = heappop(witnesses)
                if ds[k] == 0:
                    i = k
                    break
            if i < 0:
                while queue:
                    ledger.charge('schedule')
                    _, depth, k = heappop(queue)
                    if ds[k] == depth and depth < h and receipts[k].upper > low:
                        i = k
                        break
            if i < 0:
                break
            d = ds[i] + 1
            before = ledger.used
            bounds = transaction(p, h, edges[i], d, cap, ledger, base[1])
            committed += ledger.used - before
            assert receipts[i].lower <= bounds[0] <= bounds[1] <= receipts[i].upper
            receipts[i] = t.Level(0, *bounds)
            ds[i] = d
            trace.append((i, d))
            if d < h:
                heappush(queue, (-bounds[1], d, i))
    except a.Exhausted:
        pass
    return t.Plan(tuple(ds), committed, *a.root(receipts)), tuple(trace), ledger


def campaign():
    rows = []
    # Fixed new public evaluation seeds, excluded from the closeout training export.
    for family, n, seed in product(a.FAMILIES, (6, 7), (90, 91)):
        p = t.fixture(n, seed, family)
        h = 3
        menu = j.direct_menu(t.make_menu(p, h, 8))
        opt = t.Engine(p, 4096).solve(p.support, h, h)[0]
        scale = 20 * p.mass(p.support)
        for budget, mode in product(a.BUDGETS, ('gap', 'heap', 'witness')):
            start = perf_counter()
            if mode == 'gap':
                plan, trace, ledger, _ = a.online(p, h, budget, mode)
            else:
                plan, trace, ledger = online(p, h, budget, mode)
            seconds = perf_counter() - start
            assert ledger.used <= budget and ledger.used == sum(ledger.phases.values())
            assert plan.lower <= opt <= plan.upper
            assert j.replay(p, h, 8, menu, plan)
            rows.append({'family': family, 'width': n, 'seed': seed, 'budget': budget, 'mode': mode,
                         'gap': (plan.upper - plan.lower) / scale, 'regret': (opt - plan.lower) / scale,
                         'charged': ledger.used, 'admissions': len(trace), 'seconds': seconds})
    return rows


if __name__ == '__main__':
    print(json.dumps(campaign(), indent=2))
