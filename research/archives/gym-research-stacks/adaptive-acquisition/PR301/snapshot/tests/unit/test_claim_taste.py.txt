import hashlib
import json
from dataclasses import replace

import pytest

from datagoblin.training_gym.rlt_gym.claim_taste import TrainRegistration, candidate_from_report


def claim(cid, kind, verdict, action, evidence):
    return dict(
        id=cid, kind=kind, statement="declared claim", scope="synthetic fixture",
        verdict=verdict, next_action=action, evidence=evidence,
    )


def fixture():
    return {
        "schema": "EvalMath/claim-verdicts/v1",
        "experiment_id": "test",
        "authorization": "NONE",
        "source_sha256": {"verifier.py": "b" * 64},
        "claims": [
            claim("witness", "finite_teaching_set", "CONSTRUCTIVE_WITNESS_VERIFIED",
                  "preserve_and_reuse", {"exact_bank_minimum": 2}),
            claim("null", "directional_pilot", "HYPOTHESIS_UNSUPPORTED",
                  "retire_or_redesign_contrast", {
                      "observed_mean": "0", "preflight_decision": "REDESIGN_OR_PILOT_ONLY",
                      "equivalence_established": False, "population_refuted": False,
                  }),
            claim("native", "unresolved", "UNTESTED", "design_test", {"reported": False}),
        ],
    }


def registered(report):
    raw = json.dumps(report).encode()
    return raw, TrainRegistration(hashlib.sha256(raw).hexdigest(), "a" * 40,
                                  "test", "synthetic/test", "owned synthetic", "train")


def test_grouped_mixed_review():
    raw, reg = registered(fixture())
    row = candidate_from_report(raw, reg)
    assert row["review_required"] and not row["auto_promote"] and row["policy_reward"] is None
    user, target = (json.loads(m["content"]) for m in row["messages"])
    assert all("verdict" not in c and "next_action" not in c for c in user["claims"])
    assert [c["verdict"] for c in target["claims"]] == [
        "CONSTRUCTIVE_WITNESS_VERIFIED", "HYPOTHESIS_UNSUPPORTED", "UNTESTED",
    ]
    assert target["authorization"] == "NONE"


@pytest.mark.parametrize("split", ["dev", "confirm", "test", "unknown"])
def test_split_boundary(split):
    raw, reg = registered(fixture())
    with pytest.raises(ValueError):
        candidate_from_report(raw, replace(reg, split=split))


def test_hash_boundary():
    raw, reg = registered(fixture())
    with pytest.raises(ValueError):
        candidate_from_report(raw + b" ", reg)


@pytest.mark.parametrize("field,value", [
    ("authorization", "READY"), ("source_sha256", {}), ("experiment_id", "other"),
])
def test_report_boundary(field, value):
    report = fixture()
    report[field] = value
    with pytest.raises(ValueError):
        candidate_from_report(*registered(report))


def test_lane_boundary():
    report = fixture()
    report["claims"][1]["verdict"] = "CONSTRUCTIVE_WITNESS_VERIFIED"
    report["claims"][1]["next_action"] = "preserve_and_reuse"
    with pytest.raises(ValueError):
        candidate_from_report(*registered(report))


@pytest.mark.parametrize("key", ["equivalence_established", "population_refuted"])
def test_null_is_not_population_proof(key):
    report = fixture()
    report["claims"][1]["evidence"][key] = True
    with pytest.raises(ValueError):
        candidate_from_report(*registered(report))


def test_gate_preserved():
    report = fixture()
    report["claims"][1]["verdict"] = "READY_FOR_CONFIRMATION"
    report["claims"][1]["next_action"] = "independent_confirmation_review"
    with pytest.raises(ValueError):
        candidate_from_report(*registered(report))


def test_duplicate_claim():
    report = fixture()
    report["claims"].append(report["claims"][0])
    with pytest.raises(ValueError):
        candidate_from_report(*registered(report))
