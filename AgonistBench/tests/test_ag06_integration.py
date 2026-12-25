"""Integration tests for AGONIST-06 reward contract schema, validator, and unified runner."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

from agonist_bench.ag06_credit_assignment import run_credit_assignment_fixtures
from agonist_bench.ag06_schema import (
    AG06_REWARD_SCHEMA,
    AG06_UNIFIED_RECEIPT_SCHEMA,
    AG06_VALIDATION_PREREG_SCHEMA,
    build_ag06_reward_record,
    build_ag06_validation_preregistration,
    export_ag06_json_schemas,
    validate_ag06_reward_record,
)
from agonist_bench.arch03_schemas import sha256_canonical

BENCH_ROOT = Path(__file__).resolve().parents[1]


def _rehash(rec: dict) -> dict:
    body = {k: v for k, v in rec.items() if k != "record_sha256"}
    body["record_sha256"] = sha256_canonical(body)
    return body


def test_reward_contract_valid_and_rejects_gaming(tmp_path: Path) -> None:
    paths = export_ag06_json_schemas(tmp_path)
    assert len(paths) == 1
    schema = json.loads(paths[0].read_text(encoding="utf-8"))
    assert schema["$id"] == AG06_REWARD_SCHEMA
    assert schema["properties"]["unit_of_value"] == {"const": "verified_contribution"}
    assert schema["properties"]["composite_leaderboard_present"] == {"const": False}
    assert schema["properties"]["self_certification_allowed"] == {"const": False}
    assert schema["properties"]["ready_for_rl_training"] == {"const": False}

    fx = run_credit_assignment_fixtures()["fixtures"]["false_claim_preserved"]["receipt"]
    valid_rec = build_ag06_reward_record(
        episode_id="ep_valid_01",
        root_id="root_01",
        project_id="proj_01",
        arm_id="arm_a",
        credit_result=fx,
    )
    assert validate_ag06_reward_record(valid_rec) == []
    assert valid_rec["contribution_counts"]["n_negative"] == 1

    # 1. Wrong unit of value (individual token)
    bad_unit = copy.deepcopy(valid_rec)
    bad_unit["unit_of_value"] = "individual_token"
    assert any("unit_of_value" in e for e in validate_ag06_reward_record(_rehash(bad_unit)))

    # 2. Hindsight drop of negative segment
    bad_drop = copy.deepcopy(valid_rec)
    bad_drop["segments"] = [s for s in bad_drop["segments"] if s["v_solo"] >= 0]
    bad_drop["hindsight_integrity"]["submitted_segment_count"] = len(bad_drop["segments"])
    assert any("hindsight" in e for e in validate_ag06_reward_record(_rehash(bad_drop)))

    # 3. Token undercharge (dropping failed/duplicate tokens)
    bad_tok = copy.deepcopy(valid_rec)
    bad_tok["cost_accounting"]["fully_charged_tokens"] -= 50
    bad_tok["hindsight_integrity"]["charged_tokens"] = bad_tok["cost_accounting"]["fully_charged_tokens"]
    assert any("undercharge" in e for e in validate_ag06_reward_record(_rehash(bad_tok)))

    # 4. Forbidden oracle key anywhere inside record
    bad_oracle = copy.deepcopy(valid_rec)
    bad_oracle["segments"][0]["gold_answer"] = 42
    assert any("forbidden_oracle_keys" in e for e in validate_ag06_reward_record(_rehash(bad_oracle)))

    # 5. Claiming unique additive credit / composite leaderboard / RL readiness
    bad_flags = copy.deepcopy(valid_rec)
    bad_flags["total_value"]["unique_additive_credit_claimed"] = True
    bad_flags["composite_leaderboard_present"] = True
    bad_flags["ready_for_rl_training"] = True
    errs = validate_ag06_reward_record(_rehash(bad_flags))
    assert any("unique_additive" in e for e in errs)
    assert any("composite_leaderboard" in e for e in errs)
    assert any("ready_for_rl_training" in e for e in errs)

    # 6. Nonzero matched no-op control delta
    bad_noop = copy.deepcopy(valid_rec)
    bad_noop["matched_noop_control"]["noop_delta"] = 0.25
    assert any("noop_delta" in e for e in validate_ag06_reward_record(_rehash(bad_noop)))

    # 7. Tampered hash caught
    bad_hash = copy.deepcopy(valid_rec)
    bad_hash["episode_id"] = "tampered_ep"
    assert "record_sha256_mismatch" in validate_ag06_reward_record(bad_hash)

    # 8. Split/merge invariance violation & nonzero duplicate Shapley credit caught
    sm_fx = run_credit_assignment_fixtures()["fixtures"]["complementary_questions"]["receipt"]
    sm_rec = build_ag06_reward_record(
        episode_id="ep_sm_01",
        root_id="root_sm_01",
        project_id="proj_sm_01",
        arm_id="arm_sm",
        credit_result=sm_fx,
    )
    assert validate_ag06_reward_record(sm_rec) == []
    bad_sm = copy.deepcopy(sm_rec)
    bad_sm["total_value"]["split_merge_invariant_shapley"] = False
    dup_seg = next(s for s in bad_sm["segments"] if s["duplicate_within_class"])
    dup_seg["shapley_phi"] = 0.666667
    sm_errs = validate_ag06_reward_record(_rehash(bad_sm))
    assert any("split_merge_invariant_shapley_required" in e for e in sm_errs)
    assert any("duplicate_received_nonzero_shapley_credit" in e for e in sm_errs)


def test_validation_prereg_invariants() -> None:
    pr = build_ag06_validation_preregistration()
    assert pr["schema"] == AG06_VALIDATION_PREREG_SCHEMA
    assert pr["status"] == "PREREGISTERED_NOT_LAUNCHED"
    assert pr["training_launched"] is False
    assert pr["paid_inference_launched"] is False
    assert pr["ready_for_rl_training"] is False
    assert len(pr["anti_goodhart_release_gates"]) == 7
    assert "semantic_split_merge_invariance" in pr["anti_goodhart_release_gates"]
    body = {k: v for k, v in pr.items() if k != "prereg_sha256"}
    assert pr["prereg_sha256"] == sha256_canonical(body)


def test_unified_receipt_runner_and_historical_immutability() -> None:
    reports_dir = BENCH_ROOT / "reports"
    ag05_before = sha256_canonical(json.loads((reports_dir / "ag05_unified_receipt.json").read_text(encoding="utf-8")))
    ag04_before = sha256_canonical(
        json.loads((reports_dir / "agonist_04_eval_receipt.json").read_text(encoding="utf-8"))
    )

    scripts_dir = str(BENCH_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_ag06_benchmark

    rec = run_ag06_benchmark.build_ag06_unified_receipt(reports_dir)
    assert rec["schema"] == AG06_UNIFIED_RECEIPT_SCHEMA
    assert rec["unit_of_value"] == "verified_contribution"
    assert rec["gpu_compute_used"] == 0
    assert rec["paid_api_calls"] == 0
    assert rec["training_launched"] is False
    assert rec["paid_inference_launched"] is False
    assert rec["ready_for_rl_training"] is False
    assert rec["sealed_cohorts_opened"] is False
    assert rec["historical_receipts_modified"] is False
    assert rec["composite_leaderboard_present"] is False
    assert rec["is_measured_human_time"] is False
    assert rec["all_tracks_passed"] is True
    assert rec["tracks"]["antigoodharting"]["ag05_and_ag04_readonly_audit"]["ag04_honest_vs_hindsight"][
        "rank_reversal_detected"
    ] is True
    body = {k: v for k, v in rec.items() if k != "receipt_sha256"}
    assert rec["receipt_sha256"] == sha256_canonical(body)

    ag05_after = sha256_canonical(json.loads((reports_dir / "ag05_unified_receipt.json").read_text(encoding="utf-8")))
    ag04_after = sha256_canonical(
        json.loads((reports_dir / "agonist_04_eval_receipt.json").read_text(encoding="utf-8"))
    )
    assert ag05_before == ag05_after
    assert ag04_before == ag04_after
