"""Source-level tests; no real-weight results are inferred from mocks."""
import hashlib
from pathlib import Path

import numpy as np


def mesh_path(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "post-training" / "dg-decision-01"))


def mock_row(t, key, depth=1):
    h = hashlib.sha256(f"{t.root}:{key}:{depth}".encode()).digest()
    return {"lp": [float(h[j]) / 64 for j in range(t.n)], "cpu": 0.3 * depth,
            "tokens": 90, "mass": 0.8, "depth": depth}


def test_basis_and_routing(monkeypatch):
    mesh_path(monkeypatch)
    import menu_envs as M
    import mesh02 as E
    import mesh03_bpd as B

    z = B.basis_features([[1., 1., 1., 1.]])
    assert len(z) == B.FEATURE_DIM and np.isclose(z[1], 1.)
    assert z[4:8] == [0., 0., 0., 0.]
    z = B.basis_features([[1., 0., 0., 0.], [0., 1., 0., 0.]])
    assert np.isclose(z[1], .25) and np.isclose(z[4], 2.)
    train, dev, confirm = B.root_sets()
    assert (len(train), len(dev), len(confirm)) == (66, 22, 352)
    assert M.split_disjoint(train, dev, confirm, *E.splits())
    subset = [t for f in M.FAMILIES for t in [u for u in confirm if u.family == f][:2]]
    dg, liq = {}, {}
    for t in train + dev + subset:
        liq[t.root] = mock_row(t, "liquid")
        for d in B.DEPTHS:
            row = mock_row(t, "dg", d)
            row["exact_basis"] = B.basis_features(
                [[1. + ((j + i + t.root) % 9) for j in range(16)] for i in range(d)])
            dg[t.root, d] = row
    shuffled = {}
    for tasks in (train, dev, subset):
        shuffled.update(B.shuffled_features(dg, tasks))
    for mode in B.MODES:
        model = B.fit_policy(dg, liq, train, mode, shuffled)
        runs = B.run_policy(dg, liq, subset, mode, shuffled, model, .05)
        m = E.metrics(subset, runs)
        assert 0 <= m["regret"] <= 1 and m["calls"] <= 4


def test_triad_tournament(monkeypatch):
    mesh_path(monkeypatch)
    import menu_envs as M
    import mesh03_triad as T

    train, dev, confirm = T.splits()
    assert (len(train), len(dev), len(confirm)) == (66, 22, 352)
    subset = [t for f in M.FAMILIES for t in [u for u in confirm if u.family == f][:2]]

    class MockTable:
        def call(self, name, task, k=0, depth=None):
            return mock_row(task, f"{name}:{k}", depth or 1)

    report = T.evaluate(MockTable(), train, dev, subset)
    assert report["confirm"]["triad"]["calls"] == 3
    assert report["confirm"]["adaptive_triad"]["calls"] <= 3
    assert report["confirm"]["adaptive_dyad"]["calls"] <= 2
    assert 0 <= report["joint_failure"]["third_repairs"] <= report["joint_failure"]["n"]
    assert set(report["call_budget_metrics"]) == {"1", "2", "3"}
