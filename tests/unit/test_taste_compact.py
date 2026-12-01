"""Exact compact projection and parent-bound view selection."""
import hashlib
import importlib
import json
from pathlib import Path

import pytest

from datagoblin.training_gym import taste_acquisition as a
from datagoblin.training_gym import taste_criticism as c
from datagoblin.training_gym import taste_prospective as p
from datagoblin.training_gym import taste_robust as r
from datagoblin.training_gym import taste_segments as s

MODULE_DIR = Path(__file__).resolve().parents[2]/"pre-train"/"data-sets"/"next-1150m"


@pytest.fixture
def compact(monkeypatch):
    monkeypatch.syspath_prepend(str(MODULE_DIR))
    return importlib.import_module("taste_compact")


def count(text):
    # A deterministic fixture only. Hosted audit uses actual pinned token IDs.
    return len(text)//4, hashlib.sha256(text.encode()).hexdigest()


@pytest.mark.parametrize(("stage", "module", "level", "arm"), [
    (5, p, 13, "expanded"), (6, a, 13, "target"), (7, r, 13, "robust"), (8, c, 16, "gated"),
])
def test_compact_reference(compact, stage, module, level, arm):
    ep = module.generate("public-compact-test", "train", 1, 0, level)
    rec, grade = module.trial(ep, arm)
    assert grade["work_verified"]
    views, total = compact.views(stage, rec, count)
    assert 0 < len(views) <= 4 and total == len(rec["transcript"])
    turns = {i: (obs, req) for i, obs, req in s.turns(stage, rec)}
    for view in views:
        value = json.loads(view["text"])
        obs, req = turns[view["turn"]]
        assert value["input"]["observation"]["history"] == obs["history"]
        assert view["aleph_tokens"] <= 2048
        if view["kind"] == "decision_comparison":
            assert value["target"]["action"]["row"] == req["row"]
            assert value["target"]["comparison"]["chosen"]["row"] == req["row"]
            assert req["row"] not in {x[0] for x in obs["history"]}
        assert not {"labels", "target", "true_class", "category"} & value["input"]["observation"].keys()


def test_objective_check(compact):
    req = {"kind": "query", "row": 1, "receipt": {"frontier": [
        {"row": 1, "disagreement_per_cost": "1/4"},
        {"row": 2, "disagreement_per_cost": "1/5"},
    ]}}
    assert compact.comparison(5, req)["runner_up"] == {"row": 2, "score": "1/5"}
    req["row"] = 2
    with pytest.raises(ValueError, match="reference objective"):
        compact.comparison(5, req)


def test_no_truncation(compact):
    ep = p.generate("public-compact-fixture", "train", 1, 0, 13)
    rec, _ = p.trial(ep, "expanded")
    _, obs, req = next(s.turns(5, rec))
    assert compact.make_view(5, obs, req, lambda text: (2049, "x")) is None
