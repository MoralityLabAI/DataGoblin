"""Offline DG-SRS-01 lifecycle and evidence firewall tests."""
from __future__ import annotations

import json

import pytest

from datagoblin.training_gym import dg_srs_01 as srs


def make_packet(mode="prospective"):
    pin = {"id": "source", "repo": "MoralityLabAI/DataGoblin", "commit": "a" * 40,
           "path": "docs/test.md", "git_blob_sha": "b" * 40}
    root = {"id": "SRS-T", "split": "discovery", "title": "Matched recurrence",
            "sources": ["source"], "actions": ["direct", "damped"],
            "metrics": [{"id": "accuracy", "unit": "fraction"}]}
    catalog = {"roots": [root], "sources": [pin]}
    config = {"schema": "test_recipe", "visits": 2}
    recipe = {"kind": "training_config", "id": "test_recipe", "config": config,
              "config_sha256": srs.digest(config), "file_sha256": "c" * 64}
    snapshot = {"checkpoint_id": "ckpt", "checkpoint_sha256": "d" * 64,
                "data_manifest_sha256": "e" * 64, "processed_positions": 100,
                "loss_bearing_labels": 50, "architecture": {"visits": 2}, "backend": "cpu"}
    source = {**pin, "file_sha256": "f" * 64, "first_line": 1, "last_line": 1,
              "excerpt": "Public development context.",
              "excerpt_sha256": srs.digest("Public development context."), "reviewer": "reviewer"}
    review = {"approved_for_actor": True, "reviewer": "reviewer", "review_note": "Fixture review.",
              "recipe_sha256": recipe["config_sha256"], "snapshot_sha256": srs.digest(snapshot)}
    return srs.prepare(catalog, "SRS-T", recipe, snapshot, [source], review, mode=mode)


def proposal():
    return {"sections": {key: "Synthetic section for plumbing test." for key in srs.SECTIONS},
            "hypotheses": [{"id": "H1", "statement": "Direct helps", "falsifier": "No gain"},
                           {"id": "H2", "statement": "Damping helps", "falsifier": "No gain"}],
            "alternatives": [{"action_id": x, "rationale": "Test"} for x in ("direct", "damped")],
            "forecasts": [{"action_id": x, "metric_id": "accuracy", "unit": "fraction",
                           "point": 0.5, "lower": 0.4, "upper": 0.6, "confidence": 0.8}
                          for x in ("direct", "damped")],
            "chosen_action": "direct", "decision_proxy": "Compare both schedules.",
            "controls": ["matched checkpoint"],
            "experiment_plan": {"arm_ids": ["direct", "damped"], "primary_metric_id": "accuracy",
                                "independent_unit": "model root", "minimum_meaningful_effect": 0.05,
                                "matching": {"matched_tokens": "same positions", "matched_compute": "same visits"},
                                "resource_limit": "one CPU fixture", "stop_rule": "fixed cap",
                                "confounds": ["seed"]},
            "counterfactuals": [{"changed_assumption": str(i), "action_id": "damped", "rationale": "Replan"}
                                for i in range(4)],
            "claims": [{"claim_id": "C1", "statement": "Candidate claim", "scope": "fixture",
                        "status": "conjecture"}], "followup_tickets": []}


def make_receipt(packet, frozen, artifact):
    return {"freeze_sha256": frozen["freeze_sha256"], "recipe_sha256": packet["recipe"]["config_sha256"],
            "checkpoint_id": packet["snapshot"]["checkpoint_id"],
            "checkpoint_sha256": packet["snapshot"]["checkpoint_sha256"], "split": "development",
            "independent_review": True, "reviewer": "independent", "review_note": "fixture",
            "chronology_attested": True,
            "measurements": [{"action_id": "direct", "metric_id": "accuracy", "unit": "fraction",
                              "value": 0.55, "independent_roots": 8, "independent_unit": "model root",
                              "artifact_path": artifact.name, "artifact_sha256": srs.file_sha(artifact),
                              "artifact_selector": "accuracy"}]}


def test_lifecycle(tmp_path):
    packet = make_packet()
    frozen = srs.freeze(packet, json.dumps(proposal()), {"provider": "mock", "model_id": "mock"})
    artifact = tmp_path / "measurement.json"
    artifact.write_text('{"accuracy":0.55}', encoding="utf-8")
    receipt = make_receipt(packet, frozen, artifact)
    observation = srs.observe(packet, frozen, receipt, tmp_path)
    assert observation["measurements"][0]["interval_covered"] is True
    assert observation["measurements"][0]["forecast_error"] == pytest.approx(0.05)
    update = {"revised_sections": proposal()["sections"],
              "claim_updates": [{"claim_id": "C1", "status": "unresolved", "rationale": "Small sample."}],
              "prediction_analysis": "Candidate interpretation.", "next_action": "damped",
              "decision_proxy": "Collect paired data.", "next_recipe_proposal": {"status": "hold"},
              "unresolved_questions": ["Power?"]}
    revision = srs.revise(packet, frozen, observation, json.dumps(update))
    md = srs.render_print(packet, frozen, observation, revision)
    assert "Research-only" in md
    assert "Frozen decision and forecasts" in md
    assert frozen["training_eligible"] is False


def test_no_self_certification_and_bad_forecast():
    packet = make_packet()
    p = proposal()
    p["claims"][0]["status"] = "verified"
    with pytest.raises(ValueError):
        srs.parse_proposal(packet, json.dumps(p))
    p = proposal()
    p["forecasts"][0]["lower"] = 0.7
    with pytest.raises(ValueError):
        srs.parse_proposal(packet, json.dumps(p))
    p = proposal()
    p["forecasts"].pop()
    with pytest.raises(ValueError):
        srs.parse_proposal(packet, json.dumps(p))


def test_receipt_gates_and_retrospective(tmp_path):
    packet = make_packet("retrospective")
    frozen = srs.freeze(packet, json.dumps(proposal()), {"provider": "mock", "model_id": "mock"})
    artifact = tmp_path / "measurement.json"
    artifact.write_text("fixture", encoding="utf-8")
    receipt = make_receipt(packet, frozen, artifact)
    result = srs.observe(packet, frozen, receipt, tmp_path)
    assert result["measurements"][0]["forecast_error"] is None
    with pytest.raises(PermissionError):
        srs.observe(packet, frozen, dict(receipt, split="confirmation_sealed"), tmp_path)
    artifact.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError):
        srs.observe(packet, frozen, receipt, tmp_path)


def test_immutable_and_gold():
    packet = make_packet()
    packet["root"]["title"] = "Changed"
    with pytest.raises(ValueError):
        srs.proposal_prompt(packet)
    with pytest.raises(PermissionError):
        srs.safe_tree({"nested": [{"gold": "forbidden"}]})


def test_catalog_real_anchors():
    from pathlib import Path

    catalog = srs.read(Path(__file__).resolve().parents[1] / "configs/dg_srs_01/seed_catalog.json")
    assert len(catalog["roots"]) == 16
    assert len({r["id"] for r in catalog["roots"]}) == 16
    anchors = {s["id"] for s in catalog["sources"]}
    for root in catalog["roots"]:
        assert set(root["sources"]) <= anchors
        assert len(root["actions"]) >= 3
        assert root["split"] == "discovery"
