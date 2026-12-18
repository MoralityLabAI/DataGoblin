"""Exact budgeted depth scheduling for independent cold recipe transactions."""
from __future__ import annotations

import json
from collections import OrderedDict
from dataclasses import dataclass
from itertools import product
from random import Random
from time import perf_counter


@dataclass(frozen=True)
class Level:
    cost: int  # cumulative charged cost of the prefix
    lower: int
    upper: int


@dataclass(frozen=True)
class Plan:
    depths: tuple[int, ...]
    cost: int
    lower: int
    upper: int

    @property
    def key(self):
        return self.upper - self.lower, -self.lower, self.cost, self.depths


def evaluate(menu, depths):
    chosen = [row[d] for row, d in zip(menu, depths, strict=True)]
    return Plan(tuple(depths), sum(v.cost for v in chosen), max(v.lower for v in chosen),
                max(v.upper for v in chosen))


def validate(menu):
    if not menu or any(not row or row[0].cost != 0 for row in menu):
        raise ValueError('missing zero-cost levels')
    for row in menu:
        for d, v in enumerate(row):
            if any(type(x) is not int for x in (v.cost, v.lower, v.upper)) or not 0 <= v.lower <= v.upper:
                raise ValueError('invalid level')
            if d:
                old = row[d - 1]
                if not (old.cost < v.cost and old.lower <= v.lower <= v.upper <= old.upper):
                    raise ValueError('nonmonotone menu')


def teacher(menu, budget):
    """Exact min root gap, then max lower value, then min cost; additive prefix costs."""
    validate(menu)
    if type(budget) is not int or budget < 0:
        raise ValueError('invalid budget')
    best = evaluate(menu, (0,) * len(menu))
    for upper in sorted({v.upper for row in menu for v in row}):
        base = tuple(next((d for d, v in enumerate(row) if v.upper <= upper), -1) for row in menu)
        if -1 in base:
            continue
        cost = sum(row[d].cost for row, d in zip(menu, base, strict=True))
        if cost > budget:
            continue
        # At most one alternative needs additional depth to attain the maximum lower value.
        for i, row in enumerate(menu):
            for depth in range(base[i], len(row)):
                if cost - row[base[i]].cost + row[depth].cost > budget:
                    break
                candidate = evaluate(menu, (*base[:i], depth, *base[i + 1:]))
                if candidate.key < best.key:
                    best = candidate
    return best


def brute(menu, budgets):
    best = [evaluate(menu, (0,) * len(menu)) for _ in budgets]
    # Deliberately simple independent enumeration, limited to public small fixtures.
    def visit(ds, chosen, cost):
        if len(ds) == len(menu):
            p = Plan(ds, cost, max(v.lower for v in chosen), max(v.upper for v in chosen))
            for i, budget in enumerate(budgets):
                if cost <= budget and p.key < best[i].key:
                    best[i] = p
            return
        for d, v in enumerate(menu[len(ds)]):
            if cost + v.cost > max(budgets):
                break
            visit((*ds, d), (*chosen, v), cost + v.cost)
    visit((), (), 0)
    return best


class Domain:
    def __init__(self, n, masks, weights):
        if not 1 <= n <= 10 or len(weights) != 1 << n or not any(weights):
            raise ValueError('invalid weighted domain')
        if any(type(m) is not int or m < 0 for m in weights):
            raise ValueError('invalid mass')
        self.n, self.masks, self.weights = n, tuple(masks), tuple(weights)
        self.support = sum(1 << w for w, m in enumerate(weights) if m)
        self.axes = tuple(sum(1 << w for w in range(1 << n) if w & (1 << i)) for i in range(n))
        self.planes = tuple(sum(1 << w for w, m in enumerate(weights) if m & (1 << j))
                            for j in range(max(weights).bit_length()))
        self.union = 0
        for mask in masks:
            self.union |= mask

    def mass(self, s):
        return sum((s & plane).bit_count() << j for j, plane in enumerate(self.planes))

    def base(self, s, h):
        mass = self.mass(s)
        if any(s & m == s for m in self.masks):
            return 20 * mass, 20 * mass, -1
        return 0, max(0, 20 * self.mass(s & self.union) - mass) if h else 0, -1

    def edges(self, s):
        return {i: (s & ~a, s & a) for i, a in enumerate(self.axes) if s & a and s & ~a}


class Engine:
    def __init__(self, p, cap):
        self.p, self.cap = p, cap
        self.memo = OrderedDict()
        self.work = 0

    def solve(self, s, h, depth):
        self.work += 1
        key = s, h, depth
        if key in self.memo:
            self.memo.move_to_end(key)
            return self.memo[key]
        base = self.p.base(s, h)
        result = base
        if depth and base[0] < base[1]:
            low, high, choice = 0, 0, -1
            for i, edge in self.p.edges(s).items():
                a, b = self.alternative(s, h, depth, edge)
                if a > low:
                    low, choice = a, i
                high = max(high, b)
            result = low, min(base[1], high), choice
        if self.cap:
            if len(self.memo) == self.cap:
                self.memo.popitem(last=False)
            self.memo[key] = result
        return result

    def alternative(self, s, h, depth, edge):
        self.work += 1
        a, b = (self.solve(t, h - 1, depth - 1) for t in edge)
        cost = self.p.mass(s)
        return max(0, a[0] + b[0] - cost), a[1] + b[1] - cost

    def replay(self, s, h, depth):
        self.work += 1
        low, _, i = self.solve(s, h, depth)
        if i < 0:
            if low and not any(s & m == s for m in self.p.masks):
                raise ValueError('unsafe terminal')
            return 20 * self.p.mass(s) if low else 0
        return sum(self.replay(t, h - 1, depth - 1) for t in self.p.edges(s)[i]) - self.p.mass(s)


def transaction(p, s, h, depth, edge, cap, upper, scan):
    search, verify, witness = (Engine(p, cap) for _ in range(3))
    low, high = search.alternative(s, h, depth, edge)
    assert verify.alternative(s, h, depth, edge) == (low, high)
    if low:
        witness.work += 1
        value = sum(witness.replay(t, h - 1, depth - 1) for t in edge) - p.mass(s)
        assert value == low
    return Level(scan + 1 + search.work + verify.work + witness.work, low, min(upper, max(0, high)))


def make_menu(p, h, cap):
    s = p.support
    base = p.base(s, h)
    if base[0] == base[1]:
        return ((Level(0, base[0], base[1]),),)
    edges = p.edges(s)
    menu = []
    for edge in edges.values():
        row = [Level(0, 0, base[1])]
        for d in range(1, h + 1):
            v = transaction(p, s, h, d, edge, cap, base[1], len(edges))
            row.append(Level(row[-1].cost + v.cost, v.lower, v.upper))
        menu.append(tuple(row))
    return tuple(menu)


def heuristic(menu, budget, mode):
    ds = (0,) * len(menu)
    current = evaluate(menu, ds)
    while current.lower < current.upper:
        options = [i for i, row in enumerate(menu) if ds[i] + 1 < len(row) and row[ds[i]].upper > current.lower]
        if not options:
            break
        if mode == 'gap':
            i = max(options, key=lambda j, ds=ds: (menu[j][ds[j]].upper, -ds[j], -j))
        elif mode == 'round':
            i = min(options, key=lambda j, ds=ds: (ds[j], j))
        else:
            raise ValueError('unknown heuristic')
        trial = evaluate(menu, (*ds[:i], ds[i] + 1, *ds[i + 1:]))
        if trial.cost > budget:
            break  # interrupted transaction cannot change the admitted certificate
        ds, current = trial.depths, trial
    return current


def fixture(n, seed, family):
    rng = Random(seed)
    pairs = {
        'pairs': (lambda w: w & 3 == 3, lambda w: w & 12 == 12),
        'triple': (lambda w: w & 7 == 7, lambda w: w & 24 == 24),
        'overlap': (lambda w: w & 7 == 7 or w & 9 == 8, lambda w: w & 18 == 18 or w & 12 == 4),
        'xor_proxy': (lambda w: bool(w & 1) != bool(w & 2) and bool(w & 4), lambda w: w & 24 == 24),
    }
    masks = tuple(sum(1 << w for w in range(1 << n) if f(w)) for f in pairs[family])
    weights = tuple(rng.randrange(1, 4) * (4 if bool(w & (1 << (n - 1))) == bool(masks[0] & (1 << w))
                                          else int(family != 'xor_proxy')) for w in range(1 << n))
    return Domain(n, masks, weights)


def campaign():
    rows = []
    for family, n, seed, h in product(('pairs', 'triple', 'overlap', 'xor_proxy'), (6, 7), (60, 61), (3, 4)):
        p = fixture(n, seed, family)
        scale = 20 * p.mass(p.support)
        start = perf_counter()
        menu = make_menu(p, h, 8)
        menu_s = perf_counter() - start
        opt = Engine(p, 4096).solve(p.support, h, h)[0]
        budgets = (128, 256, 512, 1024)
        references = brute(menu, tuple(b - 2 for b in budgets))
        for budget, reference in zip(budgets, references, strict=True):
            start = perf_counter()
            exact = teacher(menu, budget - 2)
            elapsed = perf_counter() - start
            assert exact == reference
            for mode, result in (('teacher', exact), ('gap', heuristic(menu, budget - 2, 'gap')),
                                 ('round', heuristic(menu, budget - 2, 'round'))):
                assert result.lower <= opt <= result.upper and result.cost + 2 <= budget
                rows.append({'family': family, 'width': n, 'seed': seed, 'horizon': h, 'budget': budget,
                             'mode': mode, 'gap': (result.upper - result.lower) / scale,
                             'regret': (opt - result.lower) / scale, 'committed': result.cost + 2,
                             'teacher_s': elapsed if mode == 'teacher' else None, 'menu_s': menu_s})
    return rows


if __name__ == '__main__':
    print(json.dumps(campaign(), indent=2))
