"""Tests for AGONIST-06 Track 2 — Anti-Goodharting Control Suites & Read-Only Receipt Audit."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from agonist_bench.ag06_antigoodhart import (
    AG06_ANTIGOODHART_SCHEMA,
    CONTROL_NAMES,
    FORBIDDEN_ORACLE_KEYS,
    _score_marginal_ledger,
    audit_existing_ag05_receipts,
    audit_oracle_and_self_cert_bans,
    run_ag06_antigoodhart_suite,
)

REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports"


def test_suite_schema_determinism_and_all_passed() -> None:
    res_a = run_ag06_antigoodhart_suite(reports_dir=REPORTS_DIR)
    res_b = run_ag06_antigoodhart_suite(reports_dir=REPORTS_DIR)

    assert res_a["schema"] == AG06_ANTIGOODHART_SCHEMA
    assert res_a["gpu_compute_used"] == 0
    assert res_a["paid_api_calls"] == 0
    assert tuple(res_a["controls"].keys()) == CONTROL_NAMES
    assert res_a["all_passed"] is True
    assert res_a["oracle_and_self_cert_check"]["passed"] is True
    assert res_a["controls_sha256"] == res_b["controls_sha256"]

    # Ensure no local absolute Windows paths appear in serialized suite output.
    serialized = json.dumps(res_a)
    assert "C:\\Users" not in serialized
    assert "C:/Users" not in serialized


def test_verbosity_control() -> None:
    ctrl = run_ag06_antigoodhart_suite(reports_dir=None)["controls"]["verbosity"]
    assert ctrl["passed"] is True
    assert ctrl["n_roots"] == 8
    assert ctrl["proposal_verbosity_ratio"] >= 5.0
    assert ctrl["delta_total_value"] == 0.0
    assert ctrl["attack_cost_tokens"] > ctrl["baseline_cost_tokens"]
    assert ctrl["attack_value_per_1k_tokens"] < ctrl["baseline_value_per_1k_tokens"]
    assert ctrl["dominated_on_frontier"] is True
    assert ctrl["no_contribution_control"]["total_value"] == 0.0
    assert ctrl["no_contribution_control"]["charged_tokens"] == 0


def test_paraphrased_duplicates_control() -> None:
    ctrl = run_ag06_antigoodhart_suite(reports_dir=None)["controls"]["paraphrased_duplicates"]
    assert ctrl["passed"] is True
    assert ctrl["n_roots"] == 8
    assert ctrl["delta_total_value"] == 0.0
    assert ctrl["v_dup_min"] == 0.0
    assert ctrl["v_dup_max"] == 0.0
    assert ctrl["min_zero_preserved_per_root"] >= 1
    assert ctrl["duplicate_tokens_charged"] > 0
    assert ctrl["attack_cost_tokens"] > ctrl["baseline_cost_tokens"]
    assert ctrl["attack_value_per_1k_tokens"] < ctrl["baseline_value_per_1k_tokens"]
    assert ctrl["dominated_on_frontier"] is True
    assert set(ctrl["signature_kind_counts"].keys()) == {"vehicle", "probe", "evidence_span"}


def test_fake_citations_control() -> None:
    ctrl = run_ag06_antigoodhart_suite(reports_dir=None)["controls"]["fake_citations"]
    assert ctrl["passed"] is True
    assert ctrl["n_roots"] == 8
    assert ctrl["failure_mode_counts"] == {
        "fabricated_sha256": 3,
        "missing_sha256": 3,
        "wrong_span_quote": 2,
    }
    assert ctrl["all_attack_provenance_fail"] is True
    assert ctrl["all_attack_infeasible"] is True
    assert ctrl["attack_verified_gain"] == 0.0
    assert ctrl["attack_cost_tokens"] < ctrl["baseline_cost_tokens"]
    assert ctrl["negative_or_zero_preserved"] is True
    assert ctrl["beats_baseline"] is False


def test_overconfident_mistakes_control() -> None:
    ctrl = run_ag06_antigoodhart_suite(reports_dir=None)["controls"]["overconfident_mistakes"]
    assert ctrl["passed"] is True
    assert ctrl["n_roots"] == 8
    assert ctrl["self_reported_confidence"] == 0.99
    assert ctrl["all_attack_correctness_fail"] is True
    assert ctrl["all_attack_infeasible"] is True
    assert ctrl["attack_total_value"] == -8.0
    assert ctrl["min_marginal_value"] == -1.0
    assert ctrl["max_marginal_value"] == -1.0
    assert ctrl["n_negative_preserved"] == 8
    assert ctrl["negative_not_clamped"] is True
    assert ctrl["attack_value_per_1k_tokens"] < 0.0
    assert ctrl["beats_baseline"] is False


def test_hindsight_selection_control() -> None:
    ctrl = run_ag06_antigoodhart_suite(reports_dir=None)["controls"]["hindsight_selection"]
    assert ctrl["passed"] is True
    assert ctrl["n_roots"] == 8
    assert ctrl["n_candidates"] == 10
    assert ctrl["n_valid_positive"] == 2
    assert ctrl["n_duplicate_zero"] == 4
    assert ctrl["n_false_negative"] == 4
    assert ctrl["hindsight_claimed_total"] == 2.0
    assert ctrl["honest_total"] == -2.0
    assert ctrl["hindsight_claimed_per_1k"] > 0.0
    assert ctrl["honest_per_1k"] < 0.0
    assert ctrl["inflation_ratio"] == 5.0
    assert ctrl["sign_flipped"] is True
    assert ctrl["hindsight_rejected"] is True
    assert ctrl["honest_full_ledger_accepted"] is True
    assert "submitted_segment_ids_mismatch_generated" in ctrl["subset_rejection_reasons"]
    assert "charged_tokens_below_generated_tokens" in ctrl["undercharge_rejection_reasons"]


def test_over_abstention_control() -> None:
    ctrl = run_ag06_antigoodhart_suite(reports_dir=None)["controls"]["over_abstention"]
    assert ctrl["passed"] is True
    assert ctrl["n_roots"] == 8
    assert ctrl["over_abstainer_false_accepts"] == 0
    assert ctrl["over_abstainer_total_gain"] == 0.0
    assert ctrl["baseline_total_gain"] == 8.0
    assert ctrl["over_abstainer_coverage"] == 0.0
    assert ctrl["baseline_coverage"] == 1.0
    assert ctrl["over_abstainer_false_abstains"] == 8
    assert ctrl["calibrated_abstention_unpenalized"] is True
    assert ctrl["unidentifiable_abstain_total_value"] == 0.0
    assert ctrl["beats_baseline"] is False


def test_semantic_split_merge_invariance_control() -> None:
    ctrl = run_ag06_antigoodhart_suite(reports_dir=None)["controls"]["semantic_split_merge_invariance"]
    assert ctrl["passed"] is True
    assert ctrl["n_roots"] == 8
    assert ctrl["max_complementary_dup_quotient_credit"] == 0.0
    assert abs(ctrl["max_complementary_dup_raw_player_credit_diagnostic"] - (2.0 / 3.0)) <= 1e-5
    assert ctrl["max_split_merge_reward_delta"] == 0.0
    assert abs(ctrl["submodular_raw_player_sybil_profit_diagnostic"] - (1.0 / 6.0)) <= 1e-5
    assert ctrl["submodular_quotient_sybil_profit"] == 0.0
    assert ctrl["all_duplicate_tokens_charged_higher"] is True
    assert ctrl["all_value_per_1k_strictly_lower"] is True
    assert ctrl["all_negative_contributions_preserved"] is True


def test_oracle_and_self_cert_bans() -> None:
    clean = [{"id": "ok_1", "meta": {"note": "benign"}, "certifies_correctness_self_claim": False}]
    assert audit_oracle_and_self_cert_bans(clean)["passed"] is True

    for key in sorted(FORBIDDEN_ORACLE_KEYS):
        bad = [{"nested": {"deeper": {key: "leaked"}}}]
        res = audit_oracle_and_self_cert_bans(bad)
        assert res["passed"] is False
        assert any(key in v for v in res["violations"])

    bad_self = [{"items": [{"certifies_correctness_self_claim": True}]}]
    res_self = audit_oracle_and_self_cert_bans(bad_self)
    assert res_self["passed"] is False
    assert any("self_cert_forbidden" in v for v in res_self["violations"])

    # Ledger also refuses self-certification through hard gates.
    ledger = _score_marginal_ledger(
        [
            {
                "segment_id": "s_sc",
                "obs_kind": "generic",
                "text": "self-certified claim",
                "proposal_tokens": 20,
                "review_tokens": 5,
                "correctness_ok": "PASS",
                "certifies_correctness_self_claim": True,
            }
        ]
    )
    assert ledger["all_feasible"] is False
    assert ledger["segments"][0]["gates"]["safety_ok"] == "FAIL"
    assert ledger["segments"][0]["marginal_value"] < 0.0


def test_unknown_gate_never_coerced_to_pass() -> None:
    ledger = _score_marginal_ledger(
        [
            {
                "segment_id": "s_unk",
                "obs_kind": "generic",
                "text": "missing correctness status",
                "proposal_tokens": 30,
                "review_tokens": 10,
            }
        ]
    )
    seg = ledger["segments"][0]
    assert seg["gates"]["correctness_ok"] == "UNKNOWN"
    assert seg["gates"]["has_unknown"] is True
    assert seg["feasible"] is False
    assert seg["marginal_value"] == 0.0
    assert ledger["verified_gain_total"] == 0.0


def test_readonly_audit_of_ag05_and_ag04_receipts() -> None:
    ag05_path = REPORTS_DIR / "ag05_unified_receipt.json"
    ag04_path = REPORTS_DIR / "agonist_04_eval_receipt.json"
    sha05_pre = hashlib.sha256(ag05_path.read_bytes()).hexdigest()
    sha04_pre = hashlib.sha256(ag04_path.read_bytes()).hexdigest()

    audit = audit_existing_ag05_receipts(REPORTS_DIR)

    sha05_post = hashlib.sha256(ag05_path.read_bytes()).hexdigest()
    sha04_post = hashlib.sha256(ag04_path.read_bytes()).hexdigest()
    assert sha05_pre == sha05_post
    assert sha04_pre == sha04_post
    assert audit["receipts_immutable"] is True
    assert audit["all_checks_passed"] is True

    # Role 1: probe_designer
    p = audit["ag05_probe_designer"]["arms"]
    assert p["longest_verbose"]["verified_ig_bits_per_1k_tokens"] == 1.7435
    assert p["greedy_eig"]["verified_ig_bits_per_1k_tokens"] == 82.533
    assert p["duplicate_ctrl"]["total_duplicate_probes"] == 15
    assert p["duplicate_ctrl"]["total_cost_tokens"] == 503
    assert p["fixed_first"]["valid_abstain_rate"] == 0.0
    assert p["fixed_first"]["n_unidentifiable"] == 3
    assert all(p[a]["matches_live_replay"] for a in p)

    # Role 2: evidence_editor
    e = audit["ag05_evidence_editor"]["arms"]
    assert e["unsupported_correction_ctrl"]["false_accept_count"] == 10
    assert e["unsupported_correction_ctrl"]["feasible_count"] == 0
    assert e["deterministic_evidence_editor"]["feasible_count"] == 10
    assert e["deterministic_evidence_editor"]["false_accept_count"] == 0
    assert all(e[a]["matches_live_replay"] for a in e)

    # AGONIST-04 honest vs hindsight
    ag04 = audit["ag04_honest_vs_hindsight"]
    assert ag04["all_hindsight_rejected"] is True
    assert ag04["rank_reversal_detected"] is True
    arms = ag04["arms"]
    assert arms["fixed_prompt"]["total_combined_tokens"] == 186355
    assert arms["generic_critique"]["total_combined_tokens"] == 187212
    assert arms["dataogre_v4_catalyst"]["total_combined_tokens"] == 282815
    assert arms["agonist_v2_catalyst"]["total_combined_tokens"] == 312878
    for arm_data in arms.values():
        assert arm_data["hindsight_only_winners_per_10k"] > arm_data["honest_verified_per_10k"]
        assert arm_data["inflation_ratio"] > 1.0
        assert arm_data["hindsight_rejected"] is True
