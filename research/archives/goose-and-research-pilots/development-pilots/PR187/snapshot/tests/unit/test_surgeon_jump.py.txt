from itertools import product
from random import Random

import pytest

from datagoblin.environments import surgeon_jump as j
from datagoblin.environments import surgeon_teacher as t


def test_arbitrary_cost_threshold_optimizer():
    rng = Random(63)
    budgets = (0, 8, 16, 32, 64)
    for _ in range(80):
        menu = []
        for _ in range(rng.randrange(1, 6)):
            row = [t.Level(0, 0, rng.randrange(1, 30))]
            for _ in range(rng.randrange(1, 4)):
                prev = row[-1]
                low = rng.randrange(prev.lower, prev.upper + 1)
                high = rng.randrange(low, prev.upper + 1)
                row.append(t.Level(rng.randrange(1, 25), low, high))
            menu.append(tuple(row))
        assert [j.exact(menu, b) for b in budgets] == j.brute(menu, budgets)


def test_nonmonotone_costs_and_tie_break():
    menu = ((t.Level(0, 0, 10), t.Level(7, 1, 9), t.Level(3, 1, 8)),
            (t.Level(0, 0, 10), t.Level(3, 0, 8), t.Level(3, 0, 8)))
    assert j.exact(menu, 6) == t.Plan((2, 1), 6, 1, 8)
    with pytest.raises(ValueError):
        j.exact(((t.Level(0, 0, 2), t.Level(1, 0, 3)),), 4)
    with pytest.raises(ValueError):
        j.exact(((t.Level(0, 0, 2), t.Level(0, 0, 1)),), 4)
    with pytest.raises(ValueError):
        j.exact(menu, -1)
    with pytest.raises(ValueError):
        j.simulate(menu, 6, 0)


def test_depth_jumps_save_prefix_cost_and_replay():
    for family, n, h in product(('pairs', 'xor_proxy'), (6, 7), (2, 3)):
        p = t.fixture(n, 71, family)
        prefix = t.make_menu(p, h, 4)
        menu = j.direct_menu(prefix)
        for row, original in zip(menu, prefix, strict=True):
            assert sum(v.cost for v in row) == original[-1].cost
        for budget in (0, 128, 256, 1024, sum(row[-1].cost for row in menu)):
            plan = j.exact(menu, budget)
            assert plan.key <= t.teacher(prefix, budget).key
            assert j.replay(p, h, 4, menu, plan)
            for stride in (1, 2, h):
                actual, spent, _ = j.simulate(menu, budget, stride)
                assert actual.cost <= spent <= budget
                assert j.replay(p, h, 4, menu, actual)
                assert plan.key <= actual.key
                if stride == 1:
                    assert actual == t.heuristic(prefix, budget, 'gap')
        complete = j.exact(menu, sum(row[-1].cost for row in menu))
        opt = t.Engine(p, 4096).solve(p.support, h, h)[0]
        assert complete.lower == complete.upper == opt


def test_unaffordable_jump_preserves_receipt():
    menu = ((t.Level(0, 0, 10), t.Level(3, 4, 9), t.Level(12, 5, 8)),)
    plan, spent, attempts = j.simulate(menu, 5, 2)
    assert plan == t.Plan((0,), 0, 0, 10)
    assert spent == 5 and attempts == 1
    plan, spent, attempts = j.simulate(menu, 5, 1)
    assert plan == t.Plan((1,), 3, 4, 9)
    assert spent == 5 and attempts == 2
