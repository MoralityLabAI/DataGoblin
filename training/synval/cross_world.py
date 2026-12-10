"""SYNVAL-19: four fixed-format public development domains with checked labels."""
import random
from itertools import product

import torch
from strategy_world import brute, solve

DOMAINS = ('math', 'register', 'game', 'repair')
BOS, QUERY, EOS = 14, 19, 20
VOCAB = 21
ANSWER = 8
POSITIONS = 11
REG = ((2, 3, 2, 3), (0, 1, 0, 1), (0, 1, 3, 2), (0, 2, 1, 3))


def math_label(row):
    a, b, c, d, e, f, g = row
    y = (((g - f) * pow(e, -1, 5) - d) * pow(c, -1, 5) - b) * pow(a, -1, 5) % 5
    assert [x for x in range(5) if (((a * x + b) * c + d) * e + f - g) % 5 == 0] == [y]
    return y


def register_label(row):
    start, *ops = row
    a, b = divmod(start, 2)
    state = start
    for op in ops:
        a, b = ((1, b), (0, b), (a, a ^ b), (b, a))[op]
        state = REG[op][state]
        assert state == 2 * a + b
    return state


def repair_label(row):
    budget, cost, control, source, split, evidence, proposal = row
    flags = (control, source, split, evidence)
    y = 1 if budget < cost else next((i + 2 for i, flag in enumerate(flags) if not flag), 0)
    legal = []
    for action in range(6):
        if action == 0:
            ok = budget >= cost and all(flags)
        elif action == 1:
            ok = budget < cost
        else:
            ok = budget >= cost and all(flags[:action - 2]) and flags[action - 2] == 0
        if ok:
            legal.append(action)
    assert legal == [y] and 0 <= proposal < 6
    return y


def game_payload(budget, offers):
    return (budget, *(v for offer in offers for v in offer), *([0, 0] * (3 - len(offers))))


def game_label(budget, offers):
    q, v, path = solve('recharge', offers, budget)
    assert (q, v, path) == brute('recharge', offers, budget)
    return path[0], q, v


def prompt(domain, row):
    assert len(row) == 7 and all(0 <= x < 8 for x in row)
    return [BOS, 15 + DOMAINS.index(domain), *row, QUERY]


def record(domain, row, y):
    assert 0 <= y < 6
    return [*prompt(domain, row), ANSWER + y, EOS]


def partition(roots, domain, n_train, n_dev, n_test):
    roots = list(roots)
    random.Random('synval19-v1:' + domain).shuffle(roots)
    tr, dv, te = roots[:n_train], roots[n_train:n_train + n_dev], roots[n_train + n_dev:n_train + n_dev + n_test]
    assert len(tr) == n_train and len(dv) == n_dev and len(te) == n_test
    assert not (set(tr) & set(dv) or set(tr) & set(te) or set(dv) & set(te))
    return tr, dv, te


def data():
    splits = ({}, {}, {})
    game = ({}, {}, {})
    root_counts = {}
    # Entire coefficient tuple kept together across the five right-hand sides.
    math = partition(product((1, 4), range(5), (1, 2), range(5), (1, 4), range(5)), 'math', 750, 125, 125)
    reg = partition(product(range(4), repeat=6), 'register', 768, 128, 128)
    repair = partition(product(range(6), range(1, 6), *([range(2)] * 4)), 'repair', 360, 60, 60)
    for domain, roots in (('math', math), ('register', reg), ('repair', repair)):
        root_counts[domain] = [len(v) for v in roots]
        for dest, group in zip(splits, roots, strict=True):
            rows = []
            for root in group:
                if domain == 'math':
                    cases = [(*root, g) for g in range(5)]
                    label = math_label
                elif domain == 'register':
                    cases = [(s, *root) for s in range(4)]
                    label = register_label
                else:
                    cases = [(*root, p) for p in range(6)]
                    label = repair_label
                rows.extend(record(domain, row, label(row)) for row in cases)
            dest[domain] = torch.tensor(rows)
    offers = tuple(product(range(1, 4), range(1, 6)))
    for n, counts in ((1, (15, 0, 0)), (2, (165, 30, 30)), (3, (768, 128, 128))):
        roots = partition(product(offers, repeat=n), f'game-{n}', *counts)
        root_counts[f'game-{n}'] = list(counts)
        for dest, group in zip(game, roots, strict=True):
            if not group:
                continue
            rows, qs, vs = [], [], []
            for root in group:
                for b in range(6):
                    y, q, value = game_label(b, root)
                    rows.append(record('game', game_payload(b, root), y))
                    qs.append([-1 if v is None else v for v in q])
                    vs.append(value)
            dest[n] = (torch.tensor(rows), torch.tensor(qs), torch.tensor(vs))
    # Train game lengths equally by sampling each separate pool on cyclic steps.
    assert all(t.shape[1] == POSITIONS + 1 for dest in splits for t in dest.values())
    assert all(t[0].shape[1] == POSITIONS + 1 for dest in game for t in dest.values())
    return splits, game, root_counts
