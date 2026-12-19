"""Exact finite witnesses and causal policy checks for prefix-optimal drafts."""

import itertools
import random
from collections import Counter

from Agonist.cpu_runner.fg_x5_prefix import (
    PrefixPolicy,
    calibrate,
    fit_tables,
    modal_paths,
    optimal_paths,
    prefix_counts,
)


def test_modal_is_not_prefix_optimal():
    # Modal first token has probability .6, but all its second tokens differ.
    counts = Counter({(0, j): 1 for j in range(6)})
    counts[(1, 8)] = 4
    modal, optimal = modal_paths(counts, 2), optimal_paths(counts, 2)
    assert modal[1] == optimal[1] == ((0,), 6)
    assert modal[2] == ((0, 0), 7)
    assert optimal[2] == ((1, 8), 8)


def test_exhaustive_objective_and_ties():
    rng = random.Random(1401)
    paths = list(itertools.product(range(3), repeat=4))
    for _ in range(32):
        counts = Counter(rng.choices(paths, k=30))
        pc = prefix_counts(counts, 4)
        opt = optimal_paths(counts, 4)
        modal = modal_paths(counts, 4)
        for length in range(1, 5):
            candidates = list(itertools.product(range(3), repeat=length))
            expected = min(candidates, key=lambda p: (
                -sum(pc[p[:j]] for j in range(1, length+1)), p,
            ))
            assert opt[length][0] == expected
            assert opt[length][1] >= modal[length][1]


def test_shared_fit_support_and_causal_serial_fallback():
    records = [([10, 20], [1, 2, 3, 4]*6)] * 5
    tables = fit_tables(records)
    assert set(tables["modal"]) == set(tables["optimal"])
    for key in tables["modal"]:
        assert tables["modal"][key][0] == tables["optimal"][key][0]
    costs = {0: 1.0, 1: 1.1, 2: 1.2, 4: 1.4, 8: 1.8}

    def lookup(history, limit):
        return []

    cal = calibrate(tables["optimal"], records, costs, lookup)
    policy = PrefixPolicy(tables["optimal"], cal, costs, lookup)
    assert policy([10, 20, 1, 2], 8) == [3, 4, 1, 2, 3, 4, 1, 2]
    assert policy([99, 98, 97], 8) == []
    assert policy([10, 20, 1, 2], 1) == [3]
    assert policy.sources["serial"] == 1
