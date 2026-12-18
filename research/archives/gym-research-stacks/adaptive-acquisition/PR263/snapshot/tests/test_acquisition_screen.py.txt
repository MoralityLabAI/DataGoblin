import random

import pytest

from datagoblin.ldt.acquisition_screen import select_batch


def reference(scores, queries, symbols, max_length, limit=16):
    """Original rank-then-afford greedy loop, including shortlex ties."""
    scores = dict(scores)
    touched = set()
    chosen = []
    while len(chosen) < limit:
        options = [w for w, effects in scores.items() if w not in chosen and effects.keys() - touched]
        if not options:
            break
        w = min(options, key=lambda w: (-sum(g for c, g in scores[w].items() if c not in touched), len(w), w))
        if len(chosen) >= queries or len(w) > min(symbols, max_length):
            scores.pop(w)
            continue
        chosen.append(w)
        touched.update(scores[w])
        symbols -= len(w)
    return chosen


def test_random_exact_parity():
    rng = random.Random(17)
    for _ in range(500):
        scores = {}
        for i in range(rng.randrange(1, 100)):
            word = (i % 8, i // 8) + (0,) * rng.randrange(6)
            scores[word] = {(j // 8, j % 8): rng.randrange(1, 5)
                            for j in rng.sample(range(64), rng.randrange(1, 16))}
        q, s, m = rng.randrange(17), rng.randrange(65), rng.randrange(9)
        expected = reference(scores, q, s, m)
        for method in ('scan', 'lazy', 'indexed'):
            actual, _ = select_batch(scores, queries=q, symbols=s, max_length=m, method=method)
            assert actual == expected


def test_ties_zero_budget_and_stale_upper_bounds():
    scores = {(2,): {(0, 0): 2, (0, 1): 2}, (1,): {(0, 0): 2, (0, 1): 2},
              (3,): {(0, 2): 3}, (): {(1, 0): 1}, (0, 0, 0): {(1, 1): 8}}
    for method in ('scan', 'lazy', 'indexed'):
        for q, s in [(4, 3), (2, 0), (0, 20), (4, 1)]:
            actual, _ = select_batch(scores, queries=q, symbols=s, max_length=3, method=method)
            assert actual == reference(scores, q, s, 3)
        with pytest.raises(ValueError):
            select_batch({(0,): {(0, 0): 0}}, queries=1, symbols=1, max_length=1, method=method)
