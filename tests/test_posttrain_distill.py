"""Distill archive evaluator tests; no provider calls or protected data."""

from copy import deepcopy
from fractions import Fraction

import pytest

from datagoblin.training_gym.rlt_gym.posttrain_critic import digest
from datagoblin.training_gym.rlt_gym.posttrain_distill import audit_row, exact_options


def fixture():
    public = {
        "root_id": "synthetic", "source": {}, "packet_id": "fixture",
        "family": "adaptive_evidence", "difficulty": "standard",
        "public_case": {"data": {
            "hypotheses": [{"class": "A", "weight": 1}, {"class": "B", "weight": 1}],
            "tests": [{"id": "split", "cost": 1, "bits": [0, 1]}],
            "budget": 1, "correct_reward": 4, "wrong_reward": -4,
        }},
        "actions": [
            {"id": "stop:A", "kind": "stop", "cost": 0, "outcome_masses": [2]},
            {"id": "stop:B", "kind": "stop", "cost": 0, "outcome_masses": [2]},
            {"id": "stop:defer", "kind": "stop", "cost": 0, "outcome_masses": [2]},
            {"id": "test:split", "kind": "test", "cost": 1, "outcome_masses": [1, 1]},
        ],
    }
    data = public["public_case"]["data"]
    root_id = digest({"kind": "adaptive_evidence", "data": data})
    public["root_id"] = root_id
    public["public_case"].update(classification="public_development", kind="adaptive_evidence",
                                 case_id="research-v1-" + root_id)
    referee = {
        "root_id": root_id, "public_sha256": digest(public), "optimal_value": "3/1",
        "actions": [
            {"id": a["id"], "optimal_continuation_value": "0/1", "regret": "3/1"}
            for a in public["actions"][:3]
        ] + [{"id": "test:split", "optimal_continuation_value": "3/1", "regret": "0/1"}],
    }
    return public, referee


def test_exact_fixture_and_tampered_targets():
    public, referee = fixture()
    values = exact_options(public["public_case"]["data"])
    assert values["test:split"] == (Fraction(3), 1, (1, 1))
    assert audit_row(public, referee) == 4
    bad = deepcopy(referee)
    bad["actions"][-1]["optimal_continuation_value"] = "4/1"
    with pytest.raises(ValueError, match="wrong action value"):
        audit_row(public, bad)
    bad = deepcopy(referee)
    bad["actions"].pop()
    with pytest.raises(ValueError, match="coverage"):
        audit_row(public, bad)


def test_budget_and_public_boundary():
    public, referee = fixture()
    data = deepcopy(public["public_case"]["data"])
    data["budget"] = 0
    assert set(exact_options(data)) == {"stop:A", "stop:B", "stop:defer"}
    public["oracle"] = referee
    with pytest.raises(ValueError, match="public row"):
        audit_row(public, referee)
