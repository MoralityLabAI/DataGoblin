"""Qualification checks for all twelve procedural task families."""
import json

import pytest

from datagoblin.training_gym.taste_cli import main
from datagoblin.training_gym.taste_gym import episodes, generate

ROOT = "public-unit-test-fixture-not-an-evaluation-root"


@pytest.mark.parametrize("task", range(1, 13))
@pytest.mark.parametrize("difficulty", [1, 2, 3])
def test_oracle_and_determinism(task, difficulty):
    for index in range(8):
        ep = generate(ROOT, "dev", task, index, difficulty)
        again = generate(ROOT, "dev", task, index, difficulty)
        assert ep.public() == again.public()
        assert ep.utilities == again.utilities
        grade = ep.grade(list(ep.oracle()))
        assert grade["valid"]
        assert grade["regret"] == pytest.approx(0)
        assert 0 <= grade["reward"] <= 1
        if task != 8:
            assert grade["reward"] == 1
        assert not ep.grade([True])["valid"]
        assert not ep.grade([10**9])["valid"]
        assert not ep.grade("0")["valid"]
        assert ep.grade(None)["reward"] == 0
        obs = ep.public()
        assert not {"utilities", "oracle", "outcome", "root", "seed"} & obs.keys()
        obs["task"] = "changed"
        assert ep.public()["task"] != "changed"


def test_split_and_root_separation():
    ids = [ep.public()["id"] for split in ("train", "dev", "test")
           for ep in episodes(ROOT, split, 3)]
    assert len(set(ids)) == len(ids) == 324
    assert generate(ROOT, "dev", 1, 0).public()["id"] != generate(ROOT + "x", "dev", 1, 0).public()["id"]


def test_truth_table_novelty():
    for d in (1, 2, 3):
        ep = generate(ROOT, "dev", 3, 0, d)
        p = ep.public()
        op, i, j, outer, k = ep.oracle()
        def gate(g, a, b):
            return (a & b, a | b, a ^ b)[g]
        for row, target in p["observations"]:
            assert gate(outer, gate(op, (row >> i) & 1, (row >> j) & 1), (row >> k) & 1) == target


def test_cli_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("DG_TASTE_ROOT", ROOT)
    data = tmp_path / "dev.jsonl"
    main(["export", "--count", "1", "--difficulty", "1", "--output", str(data)])
    worlds = list(episodes(ROOT, "dev", 1, 1))
    assert len(data.read_text().splitlines()) == len(worlds) == 12
    preds = tmp_path / "preds.jsonl"
    preds.write_text("".join(json.dumps({"id": e.public()["id"], "action": list(e.oracle())}) + "\\n"
                             for e in worlds).replace("\\n", "\n"))
    out = tmp_path / "score.json"
    main(["score", "--count", "1", "--difficulty", "1", "--predictions", str(preds), "--output", str(out)])
    result = json.loads(out.read_text())
    assert result["overall"]["n"] == 12
    assert result["overall"]["valid_rate"] == 1
    assert result["overall"]["mean_regret"] == pytest.approx(0)
    with pytest.raises(SystemExit):
        main(["labels", "--split", "test", "--output", str(tmp_path / "bad.jsonl")])
    baseline = tmp_path / "baseline.json"
    main(["baseline", "--count", "1", "--difficulty", "1", "--output", str(baseline)])
    assert json.loads(baseline.read_text())["oracle"]["overall"]["n"] == 12
