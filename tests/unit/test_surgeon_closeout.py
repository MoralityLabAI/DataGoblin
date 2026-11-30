import hashlib
import json
from itertools import product
from random import Random

import pytest

from datagoblin.environments import surgeon_allocation as a
from datagoblin.environments import surgeon_closeout as c
from datagoblin.environments import surgeon_jump as j
from datagoblin.environments import surgeon_priority as pr
from datagoblin.environments import surgeon_teacher as t


def test_fast_threshold_against_exhaustion():
    rng = Random(69)
    budgets = (0, 7, 16, 31, 64)
    for _ in range(160):
        menu = []
        for _ in range(rng.randrange(1, 7)):
            row = [t.Level(0, 0, rng.randrange(1, 31))]
            for _ in range(rng.randrange(1, 5)):
                prev = row[-1]
                low = rng.randrange(prev.lower, prev.upper + 1)
                row.append(t.Level(rng.randrange(1, 25), low, rng.randrange(low, prev.upper + 1)))
            menu.append(tuple(row))
        assert [c.fast_exact(menu, b) for b in budgets] == j.brute(menu, budgets)
    with pytest.raises(ValueError):
        c.fast_exact((), 1)
    with pytest.raises(ValueError):
        c.fast_exact(((t.Level(0, 0, 1),),), -1)


def test_indexed_scheduler_prefix_and_exact_replay():
    for family, width, budget in product(a.FAMILIES, (6, 7), (2, 128, 512, 1024)):
        p = t.fixture(width, 90, family)
        h = 3
        menu = j.direct_menu(t.make_menu(p, h, 8))
        opt = t.Engine(p, 4096).solve(p.support, h, h)[0]
        base, trace, ledger, _ = a.online(p, h, budget, 'gap')
        for mode in ('heap', 'witness'):
            got, actions, charged = pr.online(p, h, budget, mode)
            assert charged.used == sum(charged.phases.values()) <= budget
            assert got.lower <= opt <= got.upper
            assert j.replay(p, h, 8, menu, got)
            assert got.cost <= charged.used
            if mode == 'heap':
                assert actions[:len(trace)] == trace
                assert got.upper - got.lower <= base.upper - base.lower
                assert ledger.used <= budget


def test_deterministic_train_only_export(tmp_path):
    first, second = tmp_path / 'first', tmp_path / 'second'
    manifest = c.export(first)
    assert c.export(second) == manifest
    data = (first / 'train.jsonl').read_bytes()
    assert data == (second / 'train.jsonl').read_bytes()
    assert hashlib.sha256(data).hexdigest() == manifest['sha256']
    assert len(data) == manifest['bytes']
    rows = [json.loads(line) for line in data.splitlines()]
    assert len(rows) == manifest['rows'] == 1760
    assert len({r['id'] for r in rows}) == len(rows)
    assert len({r['root_id'] for r in rows}) == manifest['roots'] == 32
    assert not ({r['root_id'] for r in rows} & c.public_exclusion())
    assert all(r['split'] == 'train' for r in rows)
    assert sum(r['label']['action'] == 'stop' for r in rows) == manifest['stops'] == 256
    for row in rows:
        state, label = row['input'], row['label']
        assert set(state) == {'horizon', 'remaining_work', 'lower', 'upper', 'utility_scale', 'depths', 'options'}
        assert all(set(o) == {'query', 'coordinate', 'depth', 'features'} and len(o['features']) == 18
                   for o in state['options'])
        if label['action'] == 'refine':
            assert label['transaction_work'] <= state['remaining_work']
            assert any(o['query'] == label['query'] and o['depth'] == label['depth'] for o in state['options'])
