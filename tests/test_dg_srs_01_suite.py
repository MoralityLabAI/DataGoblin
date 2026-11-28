"""Comprehensive offline regression tests for the DG-SRS-01 Scientific Reasoning Suite."""

from __future__ import annotations

from pathlib import Path

import pytest

from datagoblin.training_gym import dg_srs_01 as srs
from datagoblin.training_gym.dg_srs_01_benchmark import (
    BENCHMARK_TASKS,
    collect_open_teacher_lane,
    evaluate_baselines,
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


def test_expanded_100_catalog_and_inventory():
    cat = srs.read(REPO_ROOT / "configs/dg_srs_01/expanded_catalog_100.json")
    srs.verify_bound(cat, "catalog_sha256")
    assert cat["expanded_count"] == 100
    assert len(cat["roots"]) == 100
    assert cat["unique_config_hashes"] == 100
    assert len({r["id"] for r in cat["roots"]}) == 100
    assert len({r["config_sha256"] for r in cat["roots"]}) == 100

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
    assert inv["historical_failure_cases_retained"] >= 5


def test_aleph_prospective_snapshot_and_candidate01_recipe():
    recipe_path = REPO_ROOT / "configs/dg_srs_01/aleph_candidate01_recipe.json"
    assert srs.file_sha(recipe_path) == "58fd8c2805f04ed918b4547d5a177624f839648c6be98dc749426ba39cd32e87"

    snap = srs.read(REPO_ROOT / "configs/dg_srs_01/aleph_step341_prospective_snapshot.json")
    assert snap["optimizer_step"] == 341
    assert snap["processed_positions"] == 89167488
    assert snap["checkpoint_sha256"] == "0230ee6d59dd487abca068435f036f216905bc9156df19504dd20984694c5f50"
    assert snap["data_manifest_sha256"] == "194a8b0febce37de7497c34b9d20c8f1e10879a1065fe297a8da5d4c607ae232"
    assert snap["architecture"]["shared_reasoning_blocks"] == 10
    assert snap["architecture"]["reasoning_visits"] == 2
    assert snap["architecture"]["executed_blocks"] == 24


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
        assert row["total_excerpt_chars"] > 4000


def test_gym_adapters_and_evalmath_planner():
    snap = srs.read(REPO_ROOT / "configs/dg_srs_01/aleph_step341_prospective_snapshot.json")
    tel = run_aleph_telemetry_adapter(snap)
    srs.verify_bound(tel, "adapter_receipt_sha256")
    assert tel["tpu_restart_parity_exact"] is True
    assert tel["remaining_steps_to_100m"] == 42

    bayes = run_bayesian_allocation_adapter()
    srs.verify_bound(bayes, "adapter_receipt_sha256")
    assert bayes["solved"]["optimal_value"] == "5603/16000"

    xor = run_xor_memory_adapter()
    srs.verify_bound(xor, "adapter_receipt_sha256")
    assert xor["revocation_verification"]["posterior_only_min_expected_regret"] == "1/32"

    rlt = run_rlt_supervision_adapter()
    srs.verify_bound(rlt, "adapter_receipt_sha256")
    assert rlt["stepwise_beats_repeated_on_ood"] is True
    assert rlt["shuffled_control_fails"] is True

    bpd = run_bpd_rank_sham_adapter()
    srs.verify_bound(bpd, "adapter_receipt_sha256")
    assert bpd["mean_sham_advantage"] > 0.0
    assert bpd["sham_admission_fraction"] == 0.0

    plan = plan_evalmath_experiments()
    srs.verify_bound(plan, "plan_sha256")
    assert len(plan["plans"]) == 4
    for row in plan["plans"]:
        receipt = row["evalmath_audit_receipt"]
        assert receipt["all_applicable"] is True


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
    snap_non = {
        "checkpoint_id": "ckpt_50m",
        "checkpoint_sha256": "1" * 64,
        "data_manifest_sha256": "2" * 64,
        "processed_positions": 50_000_000,
        "loss_bearing_labels": 40_000_000,
        "architecture": {"visits": 2},
        "backend": "cpu",
    }
    assert hook.on_checkpoint(snap_non) is None

    snap_100m = {**snap_non, "checkpoint_id": "ckpt_100m", "processed_positions": 100_000_000}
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


def test_decision_benchmark_disjoint_and_sealed_firewall(tmp_path):
    disjoint = verify_split_disjointness(BENCHMARK_TASKS)
    assert disjoint["family_disjoint_verified"] is True
    assert disjoint["split_counts"] == {
        "train_discovery": 16,
        "dev_eval": 8,
        "confirmation_sealed": 8,
    }
    bench = evaluate_baselines(BENCHMARK_TASKS)
    srs.verify_bound(bench, "benchmark_sha256")
    assert bench["baseline_results"]["dev_eval"]["oracle_upper_bound"]["mean_regret_float"] == 0.0
    assert bench["baseline_results"]["dev_eval"]["greedy_myopic"]["mean_regret_float"] > 0.5

    # Exact score check on Bayesian Bellman task
    t15 = next(t for t in BENCHMARK_TASKS if t["task_id"] == "SRSB-015")
    sc = score_decision(t15, "optimal_adaptive_bellman_test_then_branch")
    assert sc["is_optimal"] is True
    assert sc["exact_regret"] == "0"

    # Open-teacher lane custody firewall verification
    ot = srs.read(REPO_ROOT / "reports/dg_srs_01/open_teacher_lane/open_teacher_lane_manifest.json")
    srs.verify_bound(ot, "manifest_sha256")
    assert ot["custody"] == "open_teacher_authorized"
    assert ot["training_eligible"] is True
    assert ot["fable_data_included"] is False
    assert ot["confirmation_sealed_excluded"] is True
    assert ot["custody_firewall_verified"] is True
    assert ot["genuine_local_inky_records"] == 9
    assert ot["exact_oracle_train_discovery_records"] == 16

    # Firewall: confirmation_sealed must never enter open-teacher collection
    with pytest.raises(PermissionError):
        collect_open_teacher_lane(out_dir=tmp_path, splits=("confirmation_sealed",))
