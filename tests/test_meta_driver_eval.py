import json

import pytest

pytest.importorskip("torch")
from datagoblin.training_gym import meta_driver_eval as d  # noqa: E402


def test_two_turn_custody(tmp_path):
    row = {"root": 1, "length": 7, "family": "permutation", "split": "dev", "arms": {}}
    for i, arm in enumerate(d.ARMS):
        row["arms"][arm] = {"diag": {"acc": i / 10, "first": 0, "norm": 1, "loss": 1, "swap_drop": 0},
                            "score": i / 10}
    req = d.first_requests([row])[0]
    obs = json.loads(req["messages"][1]["content"])
    assert obs["observed"] == {"residual": 0.0}
    assert "score" not in obs
    first, second = tmp_path / "first.jsonl", tmp_path / "second.jsonl"
    d.write_jsonl(first, [{"task_id": req["task_id"], "try": "auxiliary"}])
    _, _, req2 = d.advance([row], first)[0]
    obs2 = json.loads(req2["messages"][1]["content"])
    assert obs2["observed"] == {"residual": 0.0, "auxiliary": 0.5}
    assert req2["task_id"] != req["task_id"]
    d.write_jsonl(second, [{"task_id": req2["task_id"], "try": "damped"}])
    report = d.score([row], first, second)
    assert report["panels"]["heldout_family"]["mean_score"] == 0.5
    assert report["promotion_authorized"] is False
    second.write_text("")
    assert d.score([row], first, second)["panels"]["heldout_family"]["mean_score"] == 0
