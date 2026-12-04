"""Distill archive evaluator tests; no provider calls or protected data."""

import json
from copy import deepcopy
from fractions import Fraction

import pytest

from datagoblin.training_gym.rlt_gym.posttrain_critic import digest
from datagoblin.training_gym.rlt_gym.posttrain_distill import audit_archive, audit_row, exact_options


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
            *({"id": a["id"], "optimal_continuation_value": "0/1", "regret": "3/1"}
              for a in public["actions"][:3]),
            {"id": "test:split", "optimal_continuation_value": "3/1", "regret": "0/1"},
        ],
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


def test_archive_manifest_and_duplicate_custody(tmp_path):
    for name in ("public", "referee"):
        (tmp_path / name).mkdir()
    manifest = {"schema_version": "distill.research_curriculum.v1", "training_admission": False, "splits": []}
    for i, split in enumerate(("train", "calibration", "public_eval")):
        public, referee = fixture()
        data = public["public_case"]["data"]
        data["correct_reward"] += i
        data["wrong_reward"] -= i
        root_id = digest({"kind": "adaptive_evidence", "data": data})
        public["root_id"] = root_id
        public["public_case"]["case_id"] = "research-v1-" + root_id
        referee["root_id"] = root_id
        referee["public_sha256"] = digest(public)
        referee["optimal_value"] = f"{3+i}/1"
        for action in referee["actions"][:-1]:
            action["regret"] = f"{3+i}/1"
        referee["actions"][-1]["optimal_continuation_value"] = f"{3+i}/1"
        p = {"schema_version": "distill.research_public.v1", "split": split, "rows": [public]}
        r = {"schema_version": "distill.research_referee.v1", "split": split, "rows": [referee],
             "custody": "evaluator_only", "training_admission": False}
        for lane, doc in (("public", p), ("referee", r)):
            (tmp_path / lane / f"{split}.json").write_text(json.dumps(doc), encoding="utf-8")
        manifest["splits"].append({"split": split, "roots": 1, "actions": 4,
                                   "public_sha256": digest(p), "referee_sha256": digest(r)})
    manifest["manifest_id"] = digest(manifest)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert sum(x["action_checks"] for x in audit_archive(tmp_path)["splits"]) == 12
    # A maliciously regenerated manifest cannot authorize a duplicate root.
    p = json.loads((tmp_path / "public/train.json").read_text())
    r = json.loads((tmp_path / "referee/train.json").read_text())
    p["split"] = r["split"] = "public_eval"
    (tmp_path / "public/public_eval.json").write_text(json.dumps(p), encoding="utf-8")
    (tmp_path / "referee/public_eval.json").write_text(json.dumps(r), encoding="utf-8")
    manifest["splits"][-1]["public_sha256"] = digest(p)
    manifest["splits"][-1]["referee_sha256"] = digest(r)
    del manifest["manifest_id"]
    manifest["manifest_id"] = digest(manifest)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate root"):
        audit_archive(tmp_path)
