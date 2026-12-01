"""Corpus export accounting, custody and atomic publication."""
import json
from pathlib import Path

import pytest

from datagoblin.training_gym import taste_corpus as c


def test_plan_and_commands():
    assert len(c.make_plan(list(c.STAGES), "smoke")) == 12
    assert len(c.make_plan(list(c.STAGES), "all")) == 36
    assert "--split" in c.command(8, 16, 1, Path("x"), 12)
    assert "--levels" in c.command(9, 16, 1, Path("x"), 12)
    assert "--length" in c.command(12, 25, 1, Path("x"), 12)


def test_train_custody():
    obs = {"id": "one", "difficulty": 4, "split": "test"}
    with pytest.raises(ValueError):
        list(c.normalize(2, 4, {"observation": obs, "response": {}}))
    obs["split"] = "train"
    row = {"observation": obs, "response": {}, "grade": {"joint_pass": True, "private": 1}}
    _, lane, payload = next(c.normalize(2, 4, row))
    assert lane == "research_trace" and "grade" not in payload
    obs["labels"] = [0]
    with pytest.raises(ValueError):
        list(c.normalize(2, 4, row))


def test_decision_separation():
    row = {"id": "a", "split": "train", "snapshot": {"observation": {"id": "a", "difficulty": 16}},
           "snapshot_sha256": "abc", "feature_names": [], "features": [], "continue_loss": .3,
           "register_loss": .2, "gross_gain": .1, "description_cost": .01, "delta": .09, "label": 1,
           "work": {"experiment_spend": 2}}
    _, lane, payload = next(c.normalize(9, 16, row))
    assert lane == "decision_supervision"
    assert "label" not in payload["input"] and "work" not in payload["input"]
    assert payload["supervision"]["label"] == 1


def test_atomic_accounting(tmp_path, monkeypatch):
    def fake_run(cmd, **kwargs):
        assert kwargs["env"]["DG_TASTE_ROOT"] != "fixture"
        assert "DG_TASTE09_TEST_ROOT" not in kwargs["env"]
        path = Path(cmd[cmd.index("--output")+1])
        path.write_text("".join(json.dumps({"observation": {"id": str(i), "difficulty": 1},
                                            "action": [i]})+"\n" for i in range(12)))

    monkeypatch.setenv("DG_TASTE09_TEST_ROOT", "do-not-pass")
    monkeypatch.setattr(c.subprocess, "run", fake_run)
    dest = tmp_path/"out"
    report = c.export(dest, "fixture", [(1, 1)], 1, 12, len, {"kind": "test-only"}, 1, 10, "fixture")
    assert report["totals"]["research_trace-oversized_documents"] == 12
    assert report["totals"]["source_rows"] == 12
    shard = report["shards"][0]
    assert c.file_summary(dest/shard["file"])["sha256"] == shard["sha256"]
    records = [json.loads(x) for x in (dest/shard["file"]).read_text().splitlines()]
    assert all(r["text_tokens"] == len(r["text"]) for r in records)
    assert all(r["sha256"] == c.digest(r["text"].encode()) for r in records)
    with pytest.raises(ValueError):
        c.export(dest, "fixture", [(1, 1)], 1, 12, None, {}, None, 10, "fixture")


def test_partial_export_is_not_published(tmp_path, monkeypatch):
    def fail(cmd, **kwargs):
        Path(cmd[cmd.index("--output")+1]).write_text("{}\n")

    monkeypatch.setattr(c.subprocess, "run", fail)
    dest = tmp_path/"out"
    with pytest.raises((KeyError, ValueError)):
        c.export(dest, "fixture", [(1, 1)], 1, 12, None, {}, None, 10, "fixture")
    assert not dest.exists()
