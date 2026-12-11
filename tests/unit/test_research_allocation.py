import json
from fractions import Fraction

import pytest

from datagoblin.training_gym.rlt_gym.research_allocation import (
    FAMILIES,
    candidate,
    export,
    grade,
    train_problem,
    verified_values,
)


@pytest.mark.parametrize("index", range(36))
def test_exact_train_rows(index):
    root, family, packet = train_problem(index)
    values, reference = verified_values(packet)
    assert values == reference
    assert root.startswith("rda01/train/") and family in FAMILIES
    result = candidate(index)
    public, answer = [json.loads(m["content"]) for m in result["messages"]]
    assert public == packet
    assert set(answer["optimal_actions"]) == {a for a, v in values.items() if v == max(values.values())}
    assert result["review_required"] and not result["auto_promote"]
    assert result["policy_reward"] is None
    for action in answer["optimal_actions"]:
        assert grade(packet, action) == {"legal": True, "regret": "0"}


def test_unlock():
    _, _, packet = train_problem(0)
    values, _ = verified_values(packet)
    assert values["derive"] == Fraction(13, 2)
    assert values["local"] == Fraction(1, 2)
    assert grade(packet, "local") == {"legal": True, "regret": "6"}


def test_duplicate_and_gate():
    _, _, duplicate = train_problem(2)
    assert verified_values(duplicate)[0]["repeat"] == -Fraction(1, 2)
    _, _, gate = train_problem(3)
    assert grade(gate, "confirmation") == {"legal": False, "regret": None}
    assert "confirmation" not in verified_values(gate)[0]


def test_null():
    _, _, packet = train_problem(4)
    assert verified_values(packet)[0]["stop"] == 0
    assert max(verified_values(packet)[0].values()) == 0


def test_reject_invalid_packet():
    _, _, p = train_problem(3)
    p["actions"][0]["gate_open"] = "true"
    with pytest.raises(ValueError):
        verified_values(p)


def test_export_deterministic(tmp_path):
    a = export(tmp_path / "a", 96)
    b = export(tmp_path / "b", 96)
    assert a == b
    assert a["distinct_packets"] == a["rows"] == 96
    assert set(a["family_counts"].values()) == {16}
    assert (tmp_path / "a/candidates.jsonl").read_bytes() == (tmp_path / "b/candidates.jsonl").read_bytes()
