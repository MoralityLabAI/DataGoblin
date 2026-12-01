"""Determinism, full-depth qualification and adversarial certificate checks."""
from copy import deepcopy

import pytest

from datagoblin.training_gym.taste_deep import generate, solve_public

ROOT = "public-deep-diagnostic"


@pytest.mark.parametrize("difficulty", (4, 5, 6))
@pytest.mark.parametrize("task", range(1, 13))
def test_deep_task(task, difficulty):
    ep = generate(ROOT, "dev", task, 0, difficulty)
    p = ep.public()
    assert p == generate(ROOT, "dev", task, 0, difficulty).public()
    assert p["id"] != generate(ROOT, "test", task, 0, difficulty).public()["id"]
    assert not {"target", "seed", "root"} & p.keys() or task == 9  # target graph is public data for T09
    record = solve_public(p)
    assert ep.grade(record)["joint_pass"]
    corrupted = deepcopy(record)
    corrupted["delta"] += 1
    assert not ep.grade(corrupted)["work_verified"]
    corrupted = deepcopy(record)
    corrupted["stress"]["best_evidence"]["score"] += 1
    assert not ep.grade(corrupted)["work_verified"]
    assert ep.grade({"action": record["action"]})["optimal"]
    assert not ep.grade({"action": record["action"]})["work_verified"]
    assert not ep.grade({"action": [True]})["valid"]


def test_risk_and_forecast_receipts():
    ep = generate(ROOT, "dev", 6, 0, 6)
    p, r = ep.public(), solve_public(ep.public())
    a = r["action"]
    totals = [sum(s[i] for i in a) for s in p["scenarios"]]
    assert r["selected_evidence"]["score"] == sum(totals) + 2 * min(totals)
    ep = generate(ROOT, "dev", 8, 0, 6)
    p, r = ep.public(), solve_public(ep.public())
    n, d = r["selected_evidence"]["probability_ratio"]
    assert 0 <= n <= d
    assert abs(r["action"][0] / 100 - n / d) <= 0.005 + 1e-12
