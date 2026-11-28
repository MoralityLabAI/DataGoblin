"""Comprehensive offline regression tests for DG-SRS-01 and DG-SRS-COTP-01."""

from __future__ import annotations

from pathlib import Path

import pytest

from datagoblin.training_gym import dg_srs_01 as srs
from datagoblin.training_gym.dg_srs_01_benchmark import (
    BENCHMARK_TASKS,
    collect_open_teacher_lane,
    evaluate_baselines,
    provision_private_confirmation_roots,
    score_decision,
    verify_split_disjointness,
)
from datagoblin.training_gym.dg_srs_01_gyms import (
    plan_evalmath_experiments,
    run_aleph_telemetry_adapter,
    run_bayesian_allocation_adapter,
    run_bpd_rank_sham_adapter,
    run_rlt_supervision_adapter,
    run_xor_memory_adapter,
)
from datagoblin.training_gym.dg_srs_01_hooks import (
    CheckpointResearchHook,
    ScientificLineageLedger,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_expanded_100_catalog_and_print_library_plan():
    cat = srs.read(REPO_ROOT / "configs/dg_srs_01/expanded_catalog_100.json")
    srs.verify_bound(cat, "catalog_sha256")
    assert cat["expanded_count"] == 100
    assert len(cat["roots"]) == 100
    assert cat["unique_config_hashes"] == 100
    assert len({r["id"] for r in cat["roots"]}) == 100

    inv = srs.read(REPO_ROOT / "reports/dg_srs_01/recipe_inventory_manifest.json")
    srs.verify_bound(inv, "manifest_sha256")
    assert inv["total_configurations"] == 100
    assert inv["deduplication_verified"] is True
    assert set(inv["repositories_covered"]) == {
        "MoralityLabAI/BPD",
        "MoralityLabAI/Compactification-Theory",
        "MoralityLabAI/DataGoblin",
        "MoralityLabAI/EvalMath",
        "MoralityLabAI/HybridTRMLDT",
        "MoralityLabAI/LoopedTransformers",
    }

    plan = srs.read(REPO_ROOT / "configs/dg_srs_01/print_library_plan_100.json")
    srs.verify_bound(plan, "plan_sha256")
    assert plan["total_planned_prints"] == 100
    assert plan["waves"][0]["count"] == 4
    assert plan["waves"][1]["status"] == "GATED_ON_WAVE_1_REVIEW"


def test_aleph_step383_completed_and_step341_retrospective_chronology():
    recipe_path = REPO_ROOT / "configs/dg_srs_01/aleph_candidate01_recipe.json"
    assert srs.file_sha(recipe_path) == "58fd8c2805f04ed918b4547d5a177624f839648c6be98dc749426ba39cd32e87"

    snap383 = srs.read(REPO_ROOT / "configs/dg_srs_01/aleph_step383_100m_prospective_snapshot.json")
    assert snap383["optimizer_step"] == 383
    assert snap383["processed_positions"] == 100_000_000
    assert snap383["stage_complete"] is True
    assert snap383["checkpoint_sha256"] == "722ea502d031b2b9185ec58271a2e4342d57717a33fe3b5ea67f2ecd89787301"
    assert snap383["architecture"]["shared_reasoning_blocks"] == 10
    assert snap383["architecture"]["reasoning_visits"] == 2
    assert snap383["architecture"]["executed_blocks"] == 24

    snap341 = srs.read(REPO_ROOT / "configs/dg_srs_01/aleph_step341_prospective_snapshot.json")
    assert snap341["chronology_status"] == "retrospective_superseded_by_step_383"


def test_wave1_fable_requests_held_and_valid():
    pre = srs.read(REPO_ROOT / "reports/dg_srs_01/fable_wave1_preflight.json")
    srs.verify_bound(pre, "preflight_sha256")
    assert pre["paid_calls_executed"] == 0
    assert pre["status"] == "HELD_PENDING_PROMO_CREDIT_AND_OPERATOR_CONFIRMATION"
    assert pre["model_id"] == "claude-fable-5-2"
    assert pre["effort"] == "high"
    assert pre["max_output_tokens"] == 36000
    assert pre["custody"] == "research_only"
    assert pre["training_eligible"] is False
    assert pre["wave1_request_count"] == 4
    assert pre["fits_within_remaining_usable_budget"] is True

    # SRS-001 and SRS-002 must bind the completed Step-383 (100M) checkpoint
    srs001 = next(r for r in pre["requests"] if r["root_id"] == "SRS-001")
    assert srs001["checkpoint_sha256"] == "722ea502d031b2b9185ec58271a2e4342d57717a33fe3b5ea67f2ecd89787301"

    for row in pre["requests"]:
        pkt = srs.read(REPO_ROOT / row["packet_relpath"])
        req = srs.read(REPO_ROOT / row["request_relpath"])
        srs.verify_bound(pkt, "packet_sha256")
        srs.verify_bound(req, "request_sha256")
        assert pkt["packet_sha256"] == row["packet_sha256"]
        assert req["request_sha256"] == row["request_sha256"]
        assert req["max_tokens"] == 36000
        assert req["effort"] == "high"
        assert pkt["custody"] == "research_only"
        assert pkt["training_eligible"] is False


def test_corrected_evidence_labels_on_gyms_and_evalmath_planner():
    snap383 = srs.read(REPO_ROOT / "configs/dg_srs_01/aleph_step383_100m_prospective_snapshot.json")
    tel = run_aleph_telemetry_adapter(snap383)
    srs.verify_bound(tel, "adapter_receipt_sha256")
    assert tel["evidence_label"] == "real_read_only_training_telemetry"
    assert tel["stage_complete"] is True
    assert tel["tpu_restart_parity_exact"] is True

    bayes = run_bayesian_allocation_adapter()
    assert bayes["evidence_label"] == "exact_analytical_finite_oracle"
    assert bayes["solved"]["optimal_value"] == "5603/16000"

    xor = run_xor_memory_adapter()
    assert xor["evidence_label"] == "exact_analytical_finite_oracle"
    assert xor["revocation_verification"]["posterior_only_min_expected_regret"] == "1/32"

    rlt = run_rlt_supervision_adapter()
    assert rlt["evidence_label"] == "constructed_mechanistic_control_cpu"
    assert rlt["stepwise_beats_repeated_on_ood"] is True
    assert rlt["shuffled_control_fails"] is True

    bpd = run_bpd_rank_sham_adapter()
    assert bpd["evidence_label"] == "constructed_mechanistic_control_cpu"
    assert bpd["mean_sham_advantage"] > 0.0
    assert bpd["sham_admission_fraction"] == 0.0

    plan = plan_evalmath_experiments()
    srs.verify_bound(plan, "plan_sha256")
    labels = {row["root_id"]: row["pilot_evidence_label"] for row in plan["plans"]}
    assert labels["SRS-001"] == "synthetic_planning_calibration_scenario"
    assert labels["SRS-006"] == "constructed_mechanistic_control_cpu"
    for row in plan["plans"]:
        assert row["empirical_confirmation_readiness"] == "NOT_EMPIRICALLY_CONFIRMED_REQUIRES_REAL_MODEL_DEV_PILOT"


def test_checkpoint_hook_idempotency_and_lineage_chain(tmp_path):
    pin = {
        "id": "src",
        "repo": "MoralityLabAI/DataGoblin",
        "commit": "a" * 40,
        "path": "docs/test.md",
        "git_blob_sha": "b" * 40,
    }
    root = {
        "id": "SRS-T",
        "split": "discovery",
        "title": "Hook fixture",
        "sources": ["src"],
        "actions": ["keep", "branch", "hold"],
        "metrics": [{"id": "dev_nll", "unit": "nats/token"}],
    }
    catalog = {"roots": [root], "sources": [pin]}
    cfg = {"schema": "hook_fixture", "visits": 2}
    recipe = {
        "kind": "training_config",
        "id": "hook_fixture",
        "config": cfg,
        "config_sha256": srs.digest(cfg),
        "file_sha256": "c" * 64,
    }
    reviewed = [
        {
            **pin,
            "file_sha256": "f" * 64,
            "first_line": 1,
            "last_line": 1,
            "excerpt": "Fixture context.",
            "excerpt_sha256": srs.digest("Fixture context."),
            "reviewer": "rev",
        }
    ]
    hook = CheckpointResearchHook(
        catalog=catalog,
        root_id="SRS-T",
        recipe=recipe,
        reviewed_sources=reviewed,
        reviewer="rev",
        out_dir=tmp_path,
    )
    snap_100m = {
        "checkpoint_id": "ckpt_100m",
        "checkpoint_sha256": "1" * 64,
        "data_manifest_sha256": "2" * 64,
        "processed_positions": 100_000_000,
        "loss_bearing_labels": 94_000_000,
        "architecture": {"visits": 2},
        "backend": "cpu",
    }
    res1 = hook.on_checkpoint(snap_100m)
    assert res1 is not None and res1["triggered"] is True
    res2 = hook.on_checkpoint(snap_100m)
    assert res2 is not None and res2["triggered"] is False and res2["already_exists"] is True

    hook.record_lifecycle_event("hypothesis_frozen", {"packet_sha256": res1["packet_sha256"]})
    hook.record_lifecycle_event("experiment_failure_preserved", {"reason": "underpowered"})
    hook.record_lifecycle_event("scientific_revision", {"note": "updated"})
    chain = ScientificLineageLedger(tmp_path / "lineage.jsonl").verify_chain()
    assert chain["valid"] is True
    assert chain["event_count"] == 4


def test_public_benchmark_no_sealed_fixtures_and_private_stewardship(tmp_path):
    # Public BENCHMARK_TASKS must contain ZERO confirmation_sealed items
    assert all(t["split"] != "confirmation_sealed" for t in BENCHMARK_TASKS)
    disjoint = verify_split_disjointness(BENCHMARK_TASKS)
    assert disjoint["family_disjoint_verified"] is True
    assert disjoint["public_sealed_fixtures_count"] == 0
    assert disjoint["split_counts"] == {"train_discovery": 16, "dev_eval": 8}
    assert "hand_coded_stylized_rubric_utility" in disjoint["utility_provenance_counts"]
    assert "exact_analytical_finite_oracle" in disjoint["utility_provenance_counts"]

    # Provision fresh privately stewarded confirmation roots in tmp_path
    priv_p = tmp_path / "private_sealed.json"
    comm_p = tmp_path / "commitment.json"
    comm = provision_private_confirmation_roots(private_out_path=priv_p, commitment_out_path=comm_p)
    srs.verify_bound(comm, "commitment_sha256")
    assert comm["payload_in_git"] is False
    assert comm["private_stewarded_root_count"] == 16
    assert comm["family_disjoint_from_public_verified"] is True

    # Committed repository commitment must exist and contain zero sealed task prompts
    repo_comm = srs.read(REPO_ROOT / "configs/dg_srs_01/private_confirmation_commitment.json")
    srs.verify_bound(repo_comm, "commitment_sha256")
    assert repo_comm["payload_in_git"] is False
    assert repo_comm["private_stewarded_root_count"] == 16
    assert "prompt" not in str(repo_comm)

    t15 = next(t for t in BENCHMARK_TASKS if t["task_id"] == "SRSB-015")
    sc = score_decision(t15, "optimal_adaptive_bellman_test_then_branch")
    assert sc["is_optimal"] is True
    assert sc["exact_regret"] == "0"
    assert sc["utility_provenance"] == "exact_analytical_finite_oracle"

    bench = evaluate_baselines(BENCHMARK_TASKS)
    srs.verify_bound(bench, "benchmark_sha256")
    assert bench["public_tasks"] == 24

    with pytest.raises(PermissionError):
        collect_open_teacher_lane(out_dir=tmp_path, splits=("confirmation_sealed",))


def test_dg_srs_cotp_01_investigations_and_student_experiment():
    idx = srs.read(REPO_ROOT / "reports/dg_srs_cotp_01/investigations_index.json")
    srs.verify_bound(idx, "index_sha256")
    assert idx["investigation_count"] == 4
    assert idx["decisions_per_investigation_min"] >= 5
    assert idx["decisions_per_investigation_max"] <= 12
    assert idx["fable_data_included"] is False
    for row in idx["investigations"]:
        print_path = REPO_ROOT / row["print_relpath"]
        assert print_path.is_file()
        text = print_path.read_text(encoding="utf-8")
        assert "## Theoretical Foundations" in text
        assert "## Failure Analysis" in text

    exp = srs.read(REPO_ROOT / "reports/dg_srs_cotp_01/cotp_student_experiment_results.json")
    srs.verify_bound(exp, "experiment_sha256")
    assert exp["fable_data_included"] is False
    assert exp["custody"] == "open_teacher_authorized"
    assert exp["training_eligible"] is True
    assert exp["proxy_placement"] == "strictly_outside_think_block_with_zero_think_loss_mask"
    assert exp["shuffled_derangement_text_collision_rate"] == 0.0
    assert exp["private_confirmation_payload_in_git"] is False
    assert exp["private_confirmation_count"] == 16
    assert len(exp["seeds"]) == 8
