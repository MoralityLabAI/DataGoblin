"""Gate fit, exact fork invariants, and activation alignment."""
import math
import random
from copy import deepcopy

import pytest

from datagoblin.training_gym import taste_gate as g
from datagoblin.training_gym.taste_gate_fit import FEATURES, evaluate, fit


def fixture(split, n, seed):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        x = [rng.gauss(0, 1) for _ in FEATURES]
        d = .1*x[0] - .07*x[1] + .03*rng.gauss(0, 1) - .015
        rows.append({"id": f"{split}:{i}", "split": split, "features": x, "delta": d,
                     "heuristic": x[0] > 0, "continue_loss": .4})
    return rows


def test_real_fit_and_matched_controls():
    train, dev, test = fixture("train", 200, 1), fixture("dev", 100, 2), fixture("test", 200, 3)
    gate, null = fit(train, dev), fit(train, dev, shuffle=True)
    result = evaluate(test, gate, null)["arms"]
    assert result["learned"]["net_gain"] > result["rate_matched_random"]["net_gain"]
    assert result["hindsight_oracle"]["regret"] == 0
    assert result["learned"]["register_rate"] == result["rate_matched_random"]["register_rate"]
    assert result["learned"]["register_rate"] == result["shuffled_features"]["register_rate"]
    assert gate.coef[0] > 0 and gate.coef[1] < 0


def test_custody_and_input_validation():
    train, dev = fixture("train", 8, 1), fixture("dev", 8, 2)
    with pytest.raises(ValueError):
        fit(dev, train)
    with pytest.raises(ValueError):
        fit([*train, train[0]], dev)
    bad = deepcopy(train)
    bad[0]["features"][0] = float("nan")
    with pytest.raises(ValueError):
        fit(bad, dev)
    overlap = deepcopy(dev)
    overlap[0]["id"] = train[0]["id"]
    with pytest.raises(ValueError):
        fit(train, overlap)


@pytest.mark.parametrize("level", (16, 17, 18))
def test_stage_eight_fork(level):
    ep = g.generate("public-gate-test-fixture", "train", 3, 0, level)
    row = g.paired(ep, "train", include_work=True)
    snapshot = g.checkpoint(g.prefix(ep), "train")
    assert snapshot["snapshot_sha256"] == row["snapshot_sha256"]
    assert snapshot["features"] == row["features"]
    assert len(row["features"]) == len(FEATURES)
    assert all(math.isfinite(x) for x in row["features"])
    assert not {"delta", "label", "work"} & snapshot.keys()
    assert not {"labels", "target", "category"} & snapshot["snapshot"]["observation"].keys()
    assert row["delta"] == pytest.approx(row["gross_gain"] - row["description_cost"])
    assert row["label"] == int(row["delta"] > 0)
    assert row["work"]["experiment_spend"] == ep.public["budget"]
    assert len(row["work"]["common_queries_after_checkpoint"]) == 3
    assert row["work"]["registered_theory_final"]["registered_after"] == len(
        snapshot["snapshot"]["observation"]["history"]
    )


def test_activation_join():
    rows = [{"id": "a", "features": [1.0], "snapshot_sha256": "aaa"},
            {"id": "b", "features": [2.0], "snapshot_sha256": "bbb"}]
    records = [{"id": r["id"], "snapshot_sha256": r["snapshot_sha256"], "capture_phase": "predecision",
                "producer_sha": "frozen-model", "vector": [i, i+1]} for i, r in enumerate(rows)]
    assert g.attach_activations(rows, records)[0]["features"] == [1.0, 0, 1]
    bad = deepcopy(records)
    bad[0]["snapshot_sha256"] = "wrong"
    with pytest.raises(ValueError):
        g.attach_activations(rows, bad)
    with pytest.raises(ValueError):
        g.attach_activations(rows, [*records, records[0]])


def test_train_only_labels(tmp_path, monkeypatch):
    from datagoblin.training_gym.taste_gate_cli import main

    monkeypatch.setenv("DG_TASTE09_TEST_ROOT", "public-test-only")
    with pytest.raises(SystemExit):
        main(["labels", "--split", "test", "--output", str(tmp_path/"bad.jsonl")])
