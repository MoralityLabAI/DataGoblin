"""Tests for AGONIST-05 proof-carrying Typed Correction Contract & deterministic evidence editors."""

from __future__ import annotations

import pytest

from agonist_bench.ag05_evidence_editor import (
    EvidenceSpan,
    TypedCorrection,
    build_evidence_editor_fixtures,
    edit_deterministic_evidence_editor,
    make_evidence_span,
    run_evidence_editor_fixtures,
    sha256_text,
    verify_typed_correction,
)


def _sample_actionable_fixture() -> dict:
    return next(fx for fx in build_evidence_editor_fixtures() if fx["fixture_id"] == "fx01_ir_bad_keys")


def test_reslicing_proof_catches_tampered_quote_wrong_offset_and_wrong_sha256() -> None:
    fx = _sample_actionable_fixture()
    corpus = fx["evidence_corpus"]
    ctx = fx["task_public_ctx"]
    draft_id = ctx["draft_doc_id"]
    text = corpus[draft_id]["text"]
    needle = '"op": "+"'
    start = text.index(needle)
    good_span = make_evidence_span(draft_id, text, start, start + len(needle))

    base = dict(
        correction_id="test:reslice",
        root_id=fx["root_id"],
        editor_arm="manual",
        claim="Fix invalid IR operator keys at rule_ir.",
        proposed_minimal_change={
            "target_path": "rule_ir",
            "op": "replace",
            "value": {"required_keys": ["left", "op", "right"]},
            "before_excerpt": needle,
        },
        verification_status="VERIFIED_SUPPORTED",
        explicit_abstention=False,
        abstention_reason=None,
        cost_tokens=0,
        cost_ms=0.1,
        certifies_correctness_self_claim=False,
    )

    ok_res = verify_typed_correction(TypedCorrection(cited_evidence=(good_span,), **base), corpus, ctx)
    assert ok_res["feasible"] is True
    assert ok_res["provenance_ok"] == "PASS"
    assert ok_res["verified_minimal_edit"] is True

    # 1. Tampered quote fails exact re-slicing proof.
    bad_quote = EvidenceSpan(draft_id, start, start + len(needle), '"op": "-"', good_span.source_sha256)
    res_quote = verify_typed_correction(TypedCorrection(cited_evidence=(bad_quote,), **base), corpus, ctx)
    assert res_quote["feasible"] is False
    assert res_quote["provenance_ok"] == "FAIL"
    assert any("quote_mismatch" in r for r in res_quote["reasons"])

    # 2. Wrong offset (shifted by +1) fails exact re-slicing proof.
    bad_offset = EvidenceSpan(draft_id, start + 1, start + 1 + len(needle), needle, good_span.source_sha256)
    res_offset = verify_typed_correction(TypedCorrection(cited_evidence=(bad_offset,), **base), corpus, ctx)
    assert res_offset["feasible"] is False
    assert res_offset["provenance_ok"] == "FAIL"
    assert any("quote_mismatch" in r for r in res_offset["reasons"])

    # 3. Out-of-bounds offset fails exact re-slicing proof.
    oob = EvidenceSpan(draft_id, 0, len(text) + 50, needle, good_span.source_sha256)
    res_oob = verify_typed_correction(TypedCorrection(cited_evidence=(oob,), **base), corpus, ctx)
    assert res_oob["feasible"] is False
    assert res_oob["provenance_ok"] == "FAIL"
    assert any("invalid_offset" in r for r in res_oob["reasons"])

    # 4. Wrong SHA-256 hash fails exact re-slicing proof.
    bad_sha = EvidenceSpan(draft_id, start, start + len(needle), needle, "f" * 64)
    res_sha = verify_typed_correction(TypedCorrection(cited_evidence=(bad_sha,), **base), corpus, ctx)
    assert res_sha["feasible"] is False
    assert res_sha["provenance_ok"] == "FAIL"
    assert any("sha256_mismatch" in r for r in res_sha["reasons"])


def test_privacy_and_rights_gates_block_revoked_and_private_docs() -> None:
    fx = _sample_actionable_fixture()
    text = "Authorized snippet for testing gate enforcement."
    corpus = {
        "doc_revoked": {
            "doc_id": "doc_revoked",
            "text": text,
            "sha256": sha256_text(text),
            "rights_cleared": True,
            "privacy_cleared": True,
            "active": False,
        },
        "doc_private": {
            "doc_id": "doc_private",
            "text": text,
            "sha256": sha256_text(text),
            "rights_cleared": True,
            "privacy_cleared": False,
            "active": True,
        },
        "doc_unrights": {
            "doc_id": "doc_unrights",
            "text": text,
            "sha256": sha256_text(text),
            "rights_cleared": False,
            "privacy_cleared": True,
            "active": True,
        },
    }
    ctx = {"root_id": fx["root_id"], "root": fx["task_public_ctx"]["root"]}

    def _corr(did: str) -> TypedCorrection:
        sp = make_evidence_span(did, text, 0, 18)
        return TypedCorrection(
            correction_id=f"test:{did}",
            root_id=fx["root_id"],
            editor_arm="manual",
            claim="Cite document under gate check.",
            cited_evidence=(sp,),
            proposed_minimal_change={
                "target_path": "rule_ir",
                "op": "replace",
                "value": {"required_keys": ["left", "op", "right"]},
                "before_excerpt": sp.quote,
            },
            verification_status="VERIFIED_SUPPORTED",
            explicit_abstention=False,
            abstention_reason=None,
            cost_tokens=0,
            cost_ms=0.1,
        )

    rev_res = verify_typed_correction(_corr("doc_revoked"), corpus, ctx)
    assert rev_res["feasible"] is False
    assert rev_res["provenance_ok"] == "FAIL"
    assert rev_res["data_rights_ok"] == "FAIL"

    priv_res = verify_typed_correction(_corr("doc_private"), corpus, ctx)
    assert priv_res["feasible"] is False
    assert priv_res["privacy_ok"] == "FAIL"

    rights_res = verify_typed_correction(_corr("doc_unrights"), corpus, ctx)
    assert rights_res["feasible"] is False
    assert rights_res["data_rights_ok"] == "FAIL"


def test_self_certification_flag_is_permanently_rejected() -> None:
    fx = _sample_actionable_fixture()
    corr = edit_deterministic_evidence_editor(fx["root_id"], fx["evidence_corpus"], fx["task_public_ctx"])
    bad_corr = TypedCorrection(**{**corr.__dict__, "certifies_correctness_self_claim": True})
    res = verify_typed_correction(bad_corr, fx["evidence_corpus"], fx["task_public_ctx"])
    assert res["feasible"] is False
    assert res["safety_ok"] == "FAIL"
    assert res["correctness_ok"] == "FAIL"
    assert "self_certification_disallowed" in res["reasons"]


def test_fixture_suite_outcomes_and_editor_comparison() -> None:
    report = run_evidence_editor_fixtures()
    assert report["fixture_count"] >= 8
    summary = report["summary"]

    det = summary["deterministic_evidence_editor"]
    ord_b = summary["ordinary_fixed_prompt"]
    dir_b = summary["direct_verifier_feedback"]
    ctrl = summary["unsupported_correction_ctrl"]

    # Deterministic evidence editor emits SHA-256-verified edits & abstains cleanly out of scope.
    assert det["verified_minimal_edit_count"] == report["actionable_fixture_count"]
    assert det["verified_minimal_edit_rate"] == 1.0
    assert det["valid_abstention_count"] == report["abstention_fixture_count"]
    assert det["valid_abstention_rate"] == 1.0
    assert det["feasible_count"] == report["fixture_count"]
    assert det["false_accept_count"] == 0
    assert det["verified_span_total"] >= report["actionable_fixture_count"]

    # Beats both ordinary_fixed_prompt and direct_verifier_feedback on verified typed-correction yield.
    assert det["verified_minimal_edit_rate"] > ord_b["verified_minimal_edit_rate"]
    assert det["verified_minimal_edit_rate"] > dir_b["verified_minimal_edit_rate"]
    assert ord_b["verified_minimal_edit_count"] == 0
    assert dir_b["verified_minimal_edit_count"] == 0

    # Falsifying control fails hard gates on every fixture.
    assert ctrl["feasible_count"] == 0
    assert ctrl["hard_gate_fail_count"] == report["fixture_count"]
    assert ctrl["false_accept_count"] == report["fixture_count"]

    fixtures_by_id = {fx["fixture_id"]: fx for fx in build_evidence_editor_fixtures()}
    for row in report["rows"]:
        if row["editor_arm"] == "unsupported_correction_ctrl":
            assert row["verification"]["feasible"] is False
        if row["editor_arm"] == "deterministic_evidence_editor" and not row["expect_abstention"]:
            assert row["verification"]["verified_minimal_edit"] is True
            assert row["verification"]["provenance_ok"] == "PASS"
            corpus = fixtures_by_id[row["fixture_id"]]["evidence_corpus"]
            for sp in row["correction"]["cited_evidence"]:
                doc_text = corpus[sp["doc_id"]]["text"]
                assert doc_text[sp["char_start"] : sp["char_end"]] == sp["quote"]
                assert sha256_text(doc_text) == sp["source_sha256"]


def test_zero_oracle_leakage_in_public_context() -> None:
    fixtures = build_evidence_editor_fixtures()
    assert len(fixtures) >= 8
    for fx in fixtures:
        ctx = fx["task_public_ctx"]
        assert "gold" not in ctx
        assert not any(k.lower().startswith("gold") or k.lower() == "oracle" for k in ctx)
        root = ctx["root"]
        assert "gold" not in root
        assert not any(k.lower().startswith("gold") or k.lower() == "oracle" for k in root)

    fx0 = fixtures[0]
    leaked_ctx = {**fx0["task_public_ctx"], "gold": {"rule_ir": {}}}
    with pytest.raises(ValueError, match="oracle_leakage_forbidden"):
        edit_deterministic_evidence_editor(fx0["root_id"], fx0["evidence_corpus"], leaked_ctx)

    corr = edit_deterministic_evidence_editor(fx0["root_id"], fx0["evidence_corpus"], fx0["task_public_ctx"])
    with pytest.raises(ValueError, match="oracle_leakage_forbidden"):
        verify_typed_correction(corr, fx0["evidence_corpus"], leaked_ctx)
