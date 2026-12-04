from itertools import product
from random import Random

import pytest

from datagoblin.environments import surgeon_teacher as t


def test_threshold_teacher_matches_exhaustive_random_menus():
    rng = Random(58)
    for _ in range(64):
        menu = []
        for _ in range(rng.randrange(1, 6)):
            row = [t.Level(0, 0, rng.randrange(1, 20))]
            for _ in range(rng.randrange(1, 4)):
                prev = row[-1]
                low = rng.randrange(prev.lower, prev.upper + 1)
                high = rng.randrange(low, prev.upper + 1)
                row.append(t.Level(prev.cost + rng.randrange(1, 15), low, high))
            menu.append(tuple(row))
        budgets = (0, 10, 20, 40, 100)
        assert [t.teacher(menu, b) for b in budgets] == t.brute(menu, budgets)


def test_invalid_menus_and_budgets():
    with pytest.raises(ValueError):
        t.teacher(((t.Level(0, 0, 2), t.Level(1, 0, 3)),), 4)
    with pytest.raises(ValueError):
        t.teacher(((t.Level(0, 0, 2), t.Level(0, 1, 2)),), 4)
    with pytest.raises(ValueError):
        t.teacher(((t.Level(0, 0, 2),),), -1)


def test_complete_recipe_prefix_and_full_value():
    for n, family in product((6, 7), ('pairs', 'xor_proxy')):
        p = t.fixture(n, 70, family)
        for h in (1, 2, 3):
            menu = t.make_menu(p, h, 4)
            t.validate(menu)
            full = sum(row[-1].cost for row in menu)
            got = t.teacher(menu, full)
            exact = t.Engine(p, 4096).solve(p.support, h, h)[0]
            assert got.lower == got.upper == exact
            assert got == t.evaluate(menu, got.depths)
            assert got.cost <= full


def test_teacher_dominance():
    p = t.fixture(6, 61, 'triple')
    menu = t.make_menu(p, 3, 8)
    for budget in (0, 64, 128, 256, 512, 1024):
        got = t.teacher(menu, budget)
        for mode in ('gap', 'round'):
            heuristic = t.heuristic(menu, budget, mode)
            assert got.key <= heuristic.key


def world_oracle(p, worlds, h):
    mass = sum(p.weights[w] for w in worlds)
    if any(all(mask & (1 << w) for w in worlds) for mask in p.masks):
        return 20 * mass
    value = 0
    if h:
        for i in range(p.n):
            lo = tuple(w for w in worlds if not w & (1 << i))
            hi = tuple(w for w in worlds if w & (1 << i))
            if lo and hi:
                value = max(value, world_oracle(p, lo, h - 1) + world_oracle(p, hi, h - 1) - mass)
    return value


def test_independent_world_oracle():
    rng = Random(81)
    for _ in range(24):
        weights = tuple(rng.randrange(4) for _ in range(16))
        p = t.Domain(4, (0x8888, 0x3030), weights)
        worlds = tuple(w for w, m in enumerate(weights) if m)
        for h in range(4):
            menu = t.make_menu(p, h, 4)
            got = t.teacher(menu, sum(row[-1].cost for row in menu))
            assert got.lower == got.upper == world_oracle(p, worlds, h)
