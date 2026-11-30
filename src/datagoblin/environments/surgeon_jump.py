"""Exact cold-cost allocation with direct depth jumps and causal baselines."""
from __future__ import annotations

import json
from itertools import product
from time import perf_counter

from datagoblin.environments import surgeon_teacher as t


def direct_menu(prefix):
    """Convert cumulative prefix costs to single independently checked transaction costs."""
    t.validate(prefix)
    return tuple((row[0], *(t.Level(v.cost - prev.cost, v.lower, v.upper)
                            for prev, v in zip(row[:-1], row[1:], strict=True))) for row in prefix)


def validate(menu):
    if not menu:
        raise ValueError('missing alternatives')
    for row in menu:
        if not row or row[0].cost != 0:
            raise ValueError('missing free baseline')
        for d, level in enumerate(row):
            if (any(type(x) is not int for x in (level.cost, level.lower, level.upper))
                    or level.cost < 0 or (d and not level.cost) or not 0 <= level.lower <= level.upper):
                raise ValueError('invalid direct level')
            if d and not row[d - 1].lower <= level.lower <= level.upper <= row[d - 1].upper:
                raise ValueError('nonmonotone bounds')


def exact(menu, budget):
    """Exact threshold allocation with arbitrary positive, separable transaction costs."""
    validate(menu)
    if type(budget) is not int or budget < 0:
        raise ValueError('invalid budget')
    best = t.evaluate(menu, (0,) * len(menu))
    for upper in sorted({v.upper for row in menu for v in row}):
        eligible = tuple(tuple(d for d, v in enumerate(row) if v.upper <= upper) for row in menu)
        if not all(eligible):
            continue
        base = tuple(min(ds, key=lambda d, row=row: (row[d].cost, d))
                     for row, ds in zip(menu, eligible, strict=True))
        cost = sum(row[d].cost for row, d in zip(menu, base, strict=True))
        if cost > budget:
            continue
        for i, ds in enumerate(eligible):
            row = menu[i]
            for d in ds:
                if cost - row[base[i]].cost + row[d].cost <= budget:
                    candidate = t.evaluate(menu, (*base[:i], d, *base[i + 1:]))
                    if candidate.key < best.key:
                        best = candidate
    return best


def brute(menu, budgets):
    """Independent exhaustive reference, without monotonic-cost pruning."""
    best = [t.evaluate(menu, (0,) * len(menu)) for _ in budgets]
    for ds in product(*(range(len(row)) for row in menu)):
        candidate = t.evaluate(menu, ds)
        for i, b in enumerate(budgets):
            if candidate.cost <= b and candidate.key < best[i].key:
                best[i] = candidate
    return best


def simulate(menu, budget, stride):
    """Causal optimistic choice with fixed depth stride; receipt cost revealed after choice."""
    if type(stride) is not int or stride < 1:
        raise ValueError('invalid stride')
    depths = [0] * len(menu)
    spent, attempts = 0, 0
    lower, upper = max(row[0].lower for row in menu), max(row[0].upper for row in menu)
    while lower < upper:
        options = [i for i, row in enumerate(menu) if depths[i] + 1 < len(row) and row[depths[i]].upper > lower]
        if not options:
            break
        i = max(options, key=lambda j: (menu[j][depths[j]].upper, -depths[j], -j))
        depth = min(len(menu[i]) - 1, depths[i] + stride)
        # Only the evaluator reads the previously unseen cost/value after scheduling.
        v = menu[i][depth]
        attempts += 1
        if spent + v.cost > budget:
            # Simulate a hard ledger exhausting in the incomplete cold transaction.
            return t.Plan(tuple(depths), spent, lower, upper), budget, attempts
        spent += v.cost
        depths[i] = depth
        lower = max(row[d].lower for row, d in zip(menu, depths, strict=True))
        upper = max(row[d].upper for row, d in zip(menu, depths, strict=True))
    return t.Plan(tuple(depths), spent, lower, upper), spent, attempts


def replay(p, h, cap, menu, plan):
    """Recompute selected direct transactions in fresh engines and check their bounds."""
    s = p.support
    base = p.base(s, h)
    if base[0] == base[1]:
        return plan == t.evaluate(menu, (0,))
    edges = tuple(p.edges(s).values())
    for d, edge, row in zip(plan.depths, edges, menu, strict=True):
        if d:
            got = t.transaction(p, s, h, d, edge, cap, base[1], len(edges))
            if got != row[d]:
                return False
    return (plan.lower, plan.upper) == (max(row[d].lower for row, d in zip(menu, plan.depths, strict=True)),
                                        max(row[d].upper for row, d in zip(menu, plan.depths, strict=True)))


def campaign():
    rows = []
    budgets = (128, 256, 512, 1024)
    for family, n, seed, h in product(('pairs', 'triple', 'overlap', 'xor_proxy'), (6, 7), (60, 61), (3, 4)):
        p = t.fixture(n, seed, family)
        scale = 20 * p.mass(p.support)
        start = perf_counter()
        prefix = t.make_menu(p, h, 8)
        menu = direct_menu(prefix)
        menu_s = perf_counter() - start
        opt = t.Engine(p, 4096).solve(p.support, h, h)[0]
        reference = brute(menu, tuple(b - 2 for b in budgets))
        for b, ref in zip(budgets, reference, strict=True):
            budget = b - 2
            start = perf_counter()
            direct = exact(menu, budget)
            elapsed = perf_counter() - start
            assert direct == ref
            old = t.teacher(prefix, budget)
            assert direct.key <= old.key
            modes = [('prefix_teacher', old, old.cost, 0), ('direct_teacher', direct, direct.cost, 0)]
            for stride in (1, 2, h):
                plan, spent, attempts = simulate(menu, budget, stride)
                if stride == 1:
                    assert plan == t.heuristic(prefix, budget, 'gap')
                modes.append((f'jump{stride}' if stride < h else 'full_jump', plan, spent, attempts))
            for mode, plan, spent, attempts in modes:
                assert plan.lower <= opt <= plan.upper and plan.cost <= spent <= budget
                assert replay(p, h, 8, menu, plan)
                rows.append({'family': family, 'width': n, 'seed': seed, 'horizon': h, 'budget': b,
                             'mode': mode, 'gap': (plan.upper - plan.lower) / scale,
                             'regret': (opt - plan.lower) / scale, 'committed': plan.cost + 2,
                             'spent': spent + 2, 'attempts': attempts, 'depths': plan.depths,
                             'teacher_s': elapsed if mode == 'direct_teacher' else None, 'menu_s': menu_s})
    return rows


if __name__ == '__main__':
    print(json.dumps(campaign(), indent=2))
