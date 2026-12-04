import numpy as np

from Agonist import pkm_overlay as p


def test_no_conflict_shares_all_rows():
    truth = p.worlds(101, 8)
    pred, conflicts, allocated, _, count = p.overlay(truth, p.S, 1)
    assert conflicts == allocated == 0
    assert count == p.S
    assert np.array_equal(pred, truth)


def test_exact_overlay_when_conflicts_fit():
    truth = p.worlds(101, 3)
    conflicts = int(np.sum(truth[0] != truth[1]))
    pred, count, allocated, _, size = p.overlay(truth, p.S + conflicts, 1)
    assert count == allocated == conflicts
    assert size == p.S + conflicts
    assert np.array_equal(pred, truth)


def test_capacity_ceiling():
    truth = p.worlds(101, 1)
    pred, conflicts, allocated, _, _ = p.overlay(truth, p.S + 128, 1)
    assert allocated == 128
    assert np.sum(pred != truth) == conflicts - allocated


def test_full_hash_parity():
    truth = p.worlds(101, 1)
    pred, _, _ = p.hashed(truth, 2 * p.S, 1)
    assert np.array_equal(pred, truth)
