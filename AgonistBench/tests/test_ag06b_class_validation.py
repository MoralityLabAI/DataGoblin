"""Tests for AGONIST-06b frozen-scorer equivalence-class validation & sensitivity suite."""

from __future__ import annotations

import json
from pathlib import Path

from agonist_bench.ag06b_class_validation import (
    AG06B_VALIDATION_SCHEMA,
    FROZEN_SCORER_SHA256,
    run_ag06b_class_validation,
    verify_frozen_scorer,
)
from agonist_bench.arch03_schemas import sha256_canonical

BENCH_ROOT = Path(__file__).resolve().parents[1]


def test_frozen_scorer_is_byte_unchanged() -> None:
    chk = verify_frozen_scorer(BENCH_ROOT)
    assert chk["actual_sha256"] == FROZEN_SCORER_SHA256
    assert chk["frozen_scorer_modified"] is False


def test_adjudication_disagreement_unknown_and_sensitivity() -> None:
    rec = run_ag06b_class_validation(BENCH_ROOT)
    assert rec["schema"] == AG06B_VALIDATION_SCHEMA
    assert rec["gpu_compute_used"] == 0
    assert rec["paid_api_calls"] == 0
    assert rec["training_launched"] is False
    assert rec["ready_for_rl_training"] is False
    assert rec["release_gate_verdict"]["decision"] == "HOLD_PENDING_ADJUDICATION"

    canon = rec["classifiers"]["canonical_credit_class_key"]
    naive_txt = rec["classifiers"]["naive_text_hash_only"]
    coarse = rec["classifiers"]["coarse_kind_only"]

    # Honest reporting: canonical has 0 false merges, 3 false splits on unlabeled paraphrases, 3 UNKNOWN.
    assert canon["n_total_pairs"] == 18
    assert canon["n_unknown_adjudication"] == 3
    assert canon["fp_false_merge"] == 0
    assert canon["fn_false_split"] == 3
    assert canon["tp_correct_merge"] == 3
    assert canon["tn_correct_split"] == 9
    assert canon["pairwise_precision"] == 1.0
    assert canon["pairwise_recall"] == 0.5

    # Baselines expose extreme failure modes: text-hash misses everything; coarse kind merges polarity/complements.
    assert naive_txt["fn_false_split"] == 6
    assert coarse["fp_false_merge"] > 0

    # Sensitivity sweeps prove all 3 failure modes materially distort credit under the frozen scorer.
    sens = rec["sensitivity"]
    assert sens["false_merge_erasure"]["complementary_value_lost"] == 2.0
    assert sens["false_merge_erasure"]["distinct_claims_value_lost"] == 1.0
    assert sens["false_split_recreation"]["claim_inflation_factor"] == 3.0
    assert abs(sens["false_split_recreation"]["submodular_recreated_sybil_profit"] - (1.0 / 6.0)) <= 1e-5
    assert sens["representative_rule_sensitivity"]["first_mover_l1_swing"] == 2.0
    assert sens["representative_rule_sensitivity"]["best_evidence_witness_order_invariant"] is True
    assert sens["representative_rule_sensitivity"]["class_level_only_l1_swing"] == 0.0

    # Receipt hash integrity and clean paths.
    body = {k: v for k, v in rec.items() if k != "receipt_sha256"}
    assert rec["receipt_sha256"] == sha256_canonical(body)
    s = json.dumps(rec)
    assert "C:\\Users" not in s and "C:/Users" not in s
