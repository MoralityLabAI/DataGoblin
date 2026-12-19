"""Independent transport and separator checks."""
import random
from itertools import combinations

import pytest

from datagoblin.training_gym import taste_transfer as m


def test_small_exhaustive():
    rng = random.Random(12)
    for _ in range(40):
        rows = rng.sample(range(1, 16), rng.randrange(1, 7))
        span = {m.xor_all(c) for k in range(len(rows)+1) for c in combinations(rows, k)}
        for target in range(16):
            proof, _ = m.eliminate(rows, target)
            assert m.verify(rows, target, proof)
            assert ("indices" in proof) == (target in span)


@pytest.mark.parametrize("level", m.LEVELS)
def test_stream_and_receipts(level):
    worlds = list(m.stream("public-transfer-fixture", "train", 1, level, 0, 24))
    assert worlds == list(m.stream("public-transfer-fixture", "train", 1, level, 0, 24))
    assert worlds[0]["id"] != next(m.stream("public-transfer-fixture", "test", 1, level, 0))["id"]
    assert all(not {"secret", "root", "family", "revised"} & p.keys() for p in worlds)
    cold, _, cr = m.run(worlds, "cold", work=True)
    indexed, labels, ir = m.run(worlds, "indexed", collect=True, work=True)
    lazy, _, lr = m.run(worlds, "lazy", work=True)
    assert cold["solved"] == indexed["solved"] == lazy["solved"] == len(worlds)
    assert [r["value"] for r in cr] == [r["value"] for r in ir] == [r["value"] for r in lr]
    assert [r["source"] for r in ir] == [r["source"] for r in lr]
    assert lazy["map_work"] < indexed["map_work"]
    assert labels and all(len(r["features"]) == 5 for r in labels)
    for r in lr:
        p, proof = r["observation"], r["proof"]
        assert m.verify(p["rows"], p["target"], proof)
        assert not m.verify(p["rows"], p["target"], {"indices": [True]})
        drop = r["stress"]["remove_index"]
        reduced = [v for i, v in enumerate(p["rows"]) if i != drop]
        assert m.verify(reduced, p["target"], r["stress"]["proof"])
        assert m.xor_all(p["rhs"][i] for i in proof["indices"]) == r["value"]


def test_rejected_transfers():
    entry = {"target": 3, "support": (1, 2)}
    assert m.attempt(entry, {1: 0, 2: 1}, 4)[2] == "target_mismatch"
    assert m.attempt(entry, {1: 0}, 3)[2] == "missing_premise"
    assert m.attempt(entry, {1: 1, 2: 0}, 3)[0] == {"indices": [0, 1]}
    assert not m.verify([1, 2], 3, {"indices": [0, 0]})
    assert not m.verify([1, 2], 3, {"separator": 1})


def test_fit_and_campaign():
    roots = {s: "public-transfer-fixture-"+s for s in ("train", "dev", "test")}
    result = m.campaign(roots, levels=[25], length=12)
    assert result["streams"] == dict.fromkeys(roots, 12)
    assert all(r["solved"] == 144 for r in result["summary"].values())
    assert result["training_pairs"] > 0
    assert result["summary"]["cold"]["map_work"] == 0
    with pytest.raises(ValueError):
        m.campaign(dict.fromkeys(roots, "same-root"))
