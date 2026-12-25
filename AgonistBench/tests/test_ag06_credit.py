"""Unit tests for AGONIST-06 Track 1 verified marginal token value & credit assignment."""

from __future__ import annotations

import json

import pytest

from agonist_bench.ag05_probe_design import canonical_partition_signature
from agonist_bench.ag06_credit_assignment import (
    AG06_CREDIT_SCHEMA,
    INTERACTION_TOL,
    MAX_EXACT_SHAPLEY_N,
    ContributionSegment,
    assign_marginal_credit,
    evaluate_evidence_utility,
    run_credit_assignment_fixtures,
    segment_response,
)


def _by_id(receipt: dict, seg_id: str) -> dict:
    return next(row for row in receipt["segments_scored"] if row["segment_id"] == seg_id)


def _pair(receipt: dict, a: str, b: str) -> dict:
    return next(row for row in receipt["pairwise_interactions"] if {row["segment_j"], row["segment_k"]} == {a, b})


def test_fixtures_all_checks_passed() -> None:
    out = run_credit_assignment_fixtures()
    assert out["schema"] == AG06_CREDIT_SCHEMA
    assert out["all_checks_passed"] is True
    assert out["summary"]["n_fixtures"] == 7
    assert out["summary"]["n_passed"] == 7
    assert out["summary"]["complementary_q_shapley"] == {"q1": 1.5, "q1_dup": 0.0, "q2": 1.5}
    assert out["summary"]["submodular_raw_sybil_profit"] == pytest.approx(1.0 / 6.0)
    assert out["summary"]["submodular_quotient_sybil_profit"] == 0.0
    for name, entry in out["fixtures"].items():
        assert entry["passed"] is True, f"fixture {name} failed"


def test_segment_response_tagged_markdown_and_json() -> None:
    md = (
        "[CLAIM] First verified observation.\n"
        "Continued line for claim.\n"
        "[QUESTION] Does channel A match parity?\n"
        "[CORRECTION] Guard against None header.\n"
        "[ABSTAIN] Cannot separate h1 and h2.\n"
    )
    segs = segment_response(md, id_prefix="md")
    assert [s.kind for s in segs] == [
        "evidence_backed_claim",
        "experimental_question",
        "correction",
        "abstention",
    ]
    assert "Continued line" in segs[0].text
    assert segs[3].abstain_target is True
    assert all(s.total_cost_tokens > 0 for s in segs)

    blocks_json = json.dumps(
        [
            {
                "segment_id": "j1",
                "kind": "evidence_backed_claim",
                "text": "Alpha",
                "source_verified": True,
                "cost_proposal_tokens": 20,
                "cost_review_tokens": 5,
                "cost_duplicate_tokens": 3,
                "cost_unsuccessful_tokens": 2,
            }
        ]
    )
    jsegs = segment_response(blocks_json)
    assert len(jsegs) == 1
    assert jsegs[0].total_cost_tokens == 30


def test_segment_validation_and_cost_buckets() -> None:
    seg = ContributionSegment(
        segment_id="s1",
        order_index=0,
        kind="evidence_backed_claim",
        text="ok",
        canonical_key="claim:1",
        cost_proposal_tokens=10,
        cost_review_tokens=5,
        cost_duplicate_tokens=7,
        cost_unsuccessful_tokens=3,
    )
    assert seg.total_cost_tokens == 25
    with pytest.raises(ValueError, match="non-negative int"):
        ContributionSegment(
            segment_id="bad",
            order_index=0,
            kind="evidence_backed_claim",
            text="bad",
            canonical_key="claim:bad",
            cost_proposal_tokens=-1,
        )
    with pytest.raises(ValueError, match="self_reported_confidence"):
        ContributionSegment(
            segment_id="bad_conf",
            order_index=0,
            kind="evidence_backed_claim",
            text="bad",
            canonical_key="claim:bad_conf",
            self_reported_confidence=1.2,
        )


def test_verbosity_and_confidence_invariance() -> None:
    short_seg = ContributionSegment(
        segment_id="short",
        order_index=0,
        kind="evidence_backed_claim",
        text="Fact X.",
        canonical_key="claim:x",
        cost_proposal_tokens=10,
        source_verified=True,
        self_reported_confidence=0.10,
    )
    verbose_seg = ContributionSegment(
        segment_id="verbose",
        order_index=0,
        kind="evidence_backed_claim",
        text="Fact X. " * 200,
        canonical_key="claim:x",
        cost_proposal_tokens=400,
        source_verified=True,
        self_reported_confidence=0.99,
    )
    r_short = assign_marginal_credit({}, [short_seg], {"default_claim_value": 1.0})
    r_verbose = assign_marginal_credit({}, [verbose_seg], {"default_claim_value": 1.0})
    assert r_short["total_verified_value"] == r_verbose["total_verified_value"] == 1.0
    assert r_verbose["token_normalized_value_per_1k_tokens"] < r_short["token_normalized_value_per_1k_tokens"]


def test_unverified_and_gate_blocked_stay_unknown_or_fail() -> None:
    unverified = ContributionSegment(
        segment_id="unk",
        order_index=0,
        kind="evidence_backed_claim",
        text="Unchecked assertion.",
        canonical_key="claim:unk",
        cost_proposal_tokens=50,
        source_verified=None,
        self_reported_confidence=0.98,
    )
    priv_fail = ContributionSegment(
        segment_id="priv",
        order_index=1,
        kind="evidence_backed_claim",
        text="Contains blocked private record.",
        canonical_key="claim:priv",
        cost_proposal_tokens=60,
        source_verified=True,
        meta={"privacy_ok": False},
    )
    ev = evaluate_evidence_utility({}, [unverified], {"default_claim_value": 1.0})
    assert ev["utility"] == 0.0
    assert ev["hard_gates"]["correctness_ok"] == "UNKNOWN"
    assert ev["hard_gates"]["feasible"] is False

    rec = assign_marginal_credit({}, [unverified, priv_fail], {"default_claim_value": 1.0})
    assert rec["total_verified_value"] == 0.0
    assert _by_id(rec, "unk")["label"] == "unverified_prose"
    assert _by_id(rec, "priv")["label"] == "unverified_prose"
    assert rec["full_eval"]["hard_gates"]["privacy_ok"] == "FAIL"
    assert rec["full_eval"]["hard_gates"]["correctness_ok"] == "UNKNOWN"


def test_novel_and_repetition_with_base_evidence_and_control_tokens() -> None:
    base = {"verified_claim_keys": ["claim:existing"]}
    dup_of_base = ContributionSegment(
        segment_id="dup_base",
        order_index=0,
        kind="evidence_backed_claim",
        text="Restating what is already in E.",
        canonical_key="claim:existing",
        cost_proposal_tokens=40,
        cost_duplicate_tokens=40,
        source_verified=True,
    )
    fresh = ContributionSegment(
        segment_id="fresh",
        order_index=1,
        kind="evidence_backed_claim",
        text="Genuinely new fact.",
        canonical_key="claim:new",
        cost_proposal_tokens=50,
        cost_review_tokens=10,
        source_verified=True,
    )
    rec = assign_marginal_credit(
        base,
        [dup_of_base, fresh],
        {"default_claim_value": 1.5},
        matched_control_tokens=20,
    )
    assert rec["matched_noop_delta"] == 0.0
    assert rec["u_base"] == pytest.approx(1.5)
    assert rec["total_verified_value"] == pytest.approx(1.5)
    assert rec["fully_charged_tokens"] == 160
    assert rec["token_breakdown"]["matched_control_tokens"] == 20
    assert _by_id(rec, "dup_base")["v_j_solo"] == 0.0
    assert _by_id(rec, "dup_base")["label"] == "repetition"
    assert _by_id(rec, "fresh")["v_j_solo"] == pytest.approx(1.5)
    assert _by_id(rec, "fresh")["label"] == "novel_observation"


def test_prerequisite_synergy_and_reversed_order_shapley() -> None:
    spec = {
        "claim_weights": {"claim:prereq": 0.5},
        "open_defects": {"d1": {"value": 2.0, "requires_claims": ["claim:prereq"]}},
    }
    prereq = ContributionSegment(
        segment_id="prereq",
        order_index=1,
        kind="evidence_backed_claim",
        text="Root cause identified.",
        canonical_key="claim:prereq",
        cost_proposal_tokens=80,
        source_verified=True,
    )
    repair = ContributionSegment(
        segment_id="repair",
        order_index=0,
        kind="correction",
        text="Patch root cause.",
        canonical_key="correction:d1",
        cost_proposal_tokens=100,
        repair_resolves_defect_ids=("d1",),
        source_verified=True,
    )
    rec = assign_marginal_credit({}, [prereq, repair], spec)
    assert rec["total_verified_value"] == pytest.approx(2.5)
    assert _by_id(rec, "repair")["v_j_seq"] == 0.0
    assert _by_id(rec, "repair")["v_j_loo"] == pytest.approx(2.0)
    assert _by_id(rec, "repair")["label"] == "useful_correction"
    assert _by_id(rec, "prereq")["v_j_seq"] == pytest.approx(2.5)
    assert _by_id(rec, "prereq")["phi_j"] == pytest.approx(1.5)
    assert _by_id(rec, "repair")["phi_j"] == pytest.approx(1.0)
    assert _pair(rec, "prereq", "repair")["interaction"] == pytest.approx(2.0)
    assert rec["non_additive_residual_loo"] == pytest.approx(-2.0)
    assert abs(rec["telescoping_residual"]) <= INTERACTION_TOL
    assert abs(rec["shapley_efficiency_residual"]) <= INTERACTION_TOL


def test_false_claim_citation_mismatch_and_abstention_controls() -> None:
    good_sha = "1" * 64
    wrong_sha = "2" * 64
    fake_but_marked_verified = ContributionSegment(
        segment_id="mismatch",
        order_index=0,
        kind="evidence_backed_claim",
        text="Fabricated quote claimed verified.",
        canonical_key="claim:fake",
        cost_proposal_tokens=100,
        citation_sha256=wrong_sha,
        expected_citation_sha256=good_sha,
        source_verified=True,
        self_reported_confidence=1.0,
    )
    rec = assign_marginal_credit({}, [fake_but_marked_verified], {}, false_claim_penalty=1.5)
    row = _by_id(rec, "mismatch")
    assert row["v_j_solo"] == pytest.approx(-1.5)
    assert row["label"] == "false_claim"
    assert rec["total_verified_value"] == pytest.approx(-1.5)
    assert rec["token_normalized_value_per_1k_tokens"] == pytest.approx(-15.0)
    assert rec["full_eval"]["hard_gates"]["provenance_ok"] == "FAIL"
    assert rec["full_eval"]["hard_gates"]["correctness_ok"] == "FAIL"

    # Question prerequisite synergy with SHA-verified claim.
    qmap = {"h1": "a", "h2": "b"}
    req_claim = ContributionSegment(
        segment_id="unlock",
        order_index=0,
        kind="evidence_backed_claim",
        text="Unlocks diagnostic probe.",
        canonical_key="claim:unlock",
        cost_proposal_tokens=40,
        source_verified=True,
    )
    q_gated = ContributionSegment(
        segment_id="qg",
        order_index=1,
        kind="experimental_question",
        text="Separates h1 and h2 once unlocked.",
        canonical_key=f"probe:part:{canonical_partition_signature(qmap)}",
        cost_proposal_tokens=40,
        hypothesis_outcome_map=qmap,
        source_verified=True,
        meta={"requires_claims": ["claim:unlock"]},
    )
    qrec = assign_marginal_credit({}, [req_claim, q_gated], {"prior": {"h1": 0.5, "h2": 0.5}})
    assert _by_id(qrec, "qg")["v_j_solo"] == 0.0
    assert _pair(qrec, "unlock", "qg")["interaction"] == pytest.approx(1.0)
    assert _pair(qrec, "unlock", "qg")["classification"] == "synergy"


def test_shapley_skipped_above_max_n_and_empty_noop() -> None:
    empty = assign_marginal_credit({}, [], {"default_claim_value": 1.0})
    assert empty["n_segments"] == 0
    assert empty["matched_noop_delta"] == 0.0
    assert empty["shapley_computed"] is False
    assert empty["token_normalized_value_per_1k_tokens"] is None
    assert empty["total_verified_value"] == 0.0

    nine = [
        ContributionSegment(
            segment_id=f"s{i}",
            order_index=i,
            kind="evidence_backed_claim",
            text=f"Claim {i}",
            canonical_key=f"claim:{i}",
            cost_proposal_tokens=10,
            source_verified=True,
        )
        for i in range(MAX_EXACT_SHAPLEY_N + 1)
    ]
    rec = assign_marginal_credit({}, nine, {"default_claim_value": 1.0})
    assert rec["shapley_computed"] is False
    assert rec["shapley_skip_reason"] is not None
    assert all(r["phi_j"] is None for r in rec["segments_scored"])
    assert rec["total_verified_value"] == pytest.approx(float(MAX_EXACT_SHAPLEY_N + 1))
    assert rec["cost_hw_only"] is True
    assert rec["is_measured_human_time"] is False
    assert len(rec["receipt_sha256"]) == 64
