"""Integration tests for AGONIST-05 Research Curator, shared schema, replay, and unified receipt."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from agonist_bench.ag05_evidence_editor import DET_REPAIR_BACKEND, DET_REPAIR_IMPORT_ERROR
from agonist_bench.ag05_research_curator import (
    canonical_obs_key,
    curate_observations,
    run_curator_fixtures,
)
from agonist_bench.ag05_shared_schema import (
    AG05_PROSPECTIVE_PREREG_SCHEMA,
    AG05_UNIFIED_RECEIPT_SCHEMA,
    build_prospective_comparison_prereg,
    export_ag05_json_schemas,
    replay_existing_eligible_data_cpu,
)
from agonist_bench.arch03_schemas import sha256_canonical

BENCH_ROOT = Path(__file__).resolve().parents[1]


def test_det_repair_backend_wired_without_fallback() -> None:
    assert DET_REPAIR_BACKEND == "agonist05_det_repair"
    assert DET_REPAIR_IMPORT_ERROR is None


def test_research_curator_canonical_dedup_and_gates() -> None:
    assert canonical_obs_key({"obs_kind": "vehicle", "surface_id": "a", "ast_signature": "sig1"}) == canonical_obs_key(
        {"obs_kind": "vehicle", "surface_id": "b_renamed", "ast_signature": "sig1"}
    )
    assert canonical_obs_key(
        {"obs_kind": "probe", "surface_id": "p1", "canonical_partition_sig": "partX"}
    ) == canonical_obs_key({"obs_kind": "probe", "surface_id": "p2", "canonical_partition_sig": "partX"})

    res = run_curator_fixtures()
    assert res["all_checks_passed"] is True
    vn = res["results"]["verified_novel_only"]
    so = res["results"]["surface_id_only"]
    naive = res["results"]["accept_all_naive"]
    assert vn["hard_gates_clean"] is True
    assert vn["redundant_admitted_count"] == 0
    assert vn["infeasible_admitted_count"] == 0
    assert vn["eval_collision_leaked_count"] == 0
    assert vn["n_abstained_unverifiable"] == 1
    assert so["eval_collision_leaked_count"] == 1
    assert naive["hard_gates_clean"] is False

    # Direct unknown-gate abstention check: UNKNOWN correctness is never coerced to PASS.
    unk = curate_observations(
        [{"obs_id": "u1", "obs_kind": "vehicle", "ast_signature": "s_unk", "correctness_ok": None, "cost_tokens": 100}],
        policy="verified_novel_only",
    )
    assert unk.n_admitted == 0 and unk.n_abstained_unverifiable == 1


def test_shared_schema_export_and_prereg_invariants(tmp_path: Path) -> None:
    paths = export_ag05_json_schemas(tmp_path)
    assert len(paths) == 1
    schema = json.loads(paths[0].read_text(encoding="utf-8"))
    assert schema["$id"] == AG05_UNIFIED_RECEIPT_SCHEMA
    assert schema["properties"]["gpu_compute_used"] == {"const": 0}
    assert schema["properties"]["paid_api_calls"] == {"const": 0}
    assert schema["properties"]["training_launched"] == {"const": False}
    assert schema["properties"]["composite_leaderboard_present"] == {"const": False}

    prereg = build_prospective_comparison_prereg()
    assert prereg["schema"] == AG05_PROSPECTIVE_PREREG_SCHEMA
    assert prereg["status"] == "PREREGISTERED_NOT_LAUNCHED"
    assert prereg["training_launched"] is False
    assert prereg["paid_inference_launched"] is False
    body = {k: v for k, v in prereg.items() if k != "prereg_sha256"}
    assert prereg["prereg_sha256"] == sha256_canonical(body)


def test_cpu_replay_reads_existing_receipts_without_mutation() -> None:
    reports_dir = BENCH_ROOT / "reports"
    ag04_before = sha256_canonical(
        json.loads((reports_dir / "agonist_04_eval_receipt.json").read_text(encoding="utf-8"))
    )
    u02b_before = sha256_canonical(
        json.loads((reports_dir / "agonist_uce_02b_tokmatch_annot_ctrl.json").read_text(encoding="utf-8"))
    )

    rep = replay_existing_eligible_data_cpu(reports_dir)
    assert rep["gpu_compute_used"] == 0
    assert rep["paid_api_calls"] == 0
    assert rep["sealed_cohorts_opened"] is False
    assert rep["historical_receipts_modified"] is False
    assert rep["agonist_04_fixed_prompt_headroom"]["final_after_repair_rate"] == 0.8889
    assert rep["agonist_04_fixed_prompt_headroom"]["after_repair_unresolved_gap"] == 0.1111
    assert "diagnostic only" in rep["agonist_04_fixed_prompt_headroom"]["clean_stop_subgroup_caveat"]
    assert rep["uce_02b_dense_base_headroom"]["final_after_repair_rate"] == 0.7333
    assert rep["uce_02b_dense_base_headroom"]["after_repair_unresolved_gap"] == 0.2667
    assert rep["agonist_04_cross_arm_unique_ast_count"] > 0

    ag04_after = sha256_canonical(
        json.loads((reports_dir / "agonist_04_eval_receipt.json").read_text(encoding="utf-8"))
    )
    u02b_after = sha256_canonical(
        json.loads((reports_dir / "agonist_uce_02b_tokmatch_annot_ctrl.json").read_text(encoding="utf-8"))
    )
    assert ag04_before == ag04_after
    assert u02b_before == u02b_after


def test_unified_receipt_runner_and_invariants() -> None:
    scripts_dir = str(BENCH_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_ag05_benchmark

    receipt = run_ag05_benchmark.build_ag05_unified_receipt(BENCH_ROOT / "reports")
    assert receipt["schema"] == AG05_UNIFIED_RECEIPT_SCHEMA
    assert receipt["gpu_compute_used"] == 0
    assert receipt["paid_api_calls"] == 0
    assert receipt["training_launched"] is False
    assert receipt["paid_inference_launched"] is False
    assert receipt["sealed_cohorts_opened"] is False
    assert receipt["historical_receipts_modified"] is False
    assert receipt["composite_leaderboard_present"] is False
    assert receipt["is_measured_human_time"] is False
    assert receipt["roles"]["evidence_editor"]["det_repair_backend"] == "agonist05_det_repair"
    assert receipt["roles"]["research_curator"]["all_checks_passed"] is True
    assert receipt["falsifying_controls"]["all_passed"] is True
    assert receipt["exact_rational_noncompensation_witness"]["all_exact_rational_witnesses_verified"] is True
    assert "greedy_eig" in receipt["roles"]["probe_designer"]["frontier_3d_hw_tokens"]["certified_global_frontier"]
    assert receipt["headroom_gate"]["governing_decision"] == "PREREGISTERED_NOT_LAUNCHED"

    body = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    assert receipt["receipt_sha256"] == sha256_canonical(body)
