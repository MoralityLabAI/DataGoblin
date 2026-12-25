"""Tests for AGONIST-06 EvalMath contract: verified marginal token value."""

from __future__ import annotations

from fractions import Fraction

import pytest

from agonist_bench.ag06_evalmath import (
    AG06_AXES,
    AG06_COMPARISON_SCHEMA,
    AG06_FRONTIER_SCHEMA,
    AG06_HARD_GATES,
    analyze_ag06_reward_frontier,
    run_ag06_baseline_comparison,
    verify_ag06_exact_witnesses,
)
from agonist_bench.arch03_schemas import sha256_canonical


def _all_pass_gates() -> dict[str, str]:
    return {g: "PASS" for g in AG06_HARD_GATES}


def _make_rows(
    gains: list[float],
    *,
    coverages: list[float] | None = None,
    tokens: list[int | None] | None = None,
    gates: dict[str, str] | None = None,
    include_citation: bool = True,
    matched_noop_delta: float | None = 0.0,
) -> list[dict]:
    n = len(gains)
    covs = coverages if coverages is not None else [1.0] * n
    toks: list[int | None] = tokens if tokens is not None else [100] * n
    g = dict(gates) if gates is not None else _all_pass_gates()
    out = []
    for i in range(n):
        rid = f"ag06_r_{i:02d}"
        payload = {"root_id": rid, "witness": "ok"}
        cit = sha256_canonical(payload)
        row: dict = {
            "root_id": rid,
            "project_id": f"ag06_p_{i:02d}",
            "verified_marginal_gain": gains[i],
            "incremental_coverage": covs[i],
            "proposal_tokens": toks[i],
            "review_tokens": 0,
            "duplicate_tokens": 0,
            "unsuccessful_tokens": 0,
            "matched_noop_delta": matched_noop_delta,
            "gates": dict(g),
        }
        if include_citation:
            row["require_citation"] = True
            row["citation_sha256"] = cit
            row["expected_citation_sha256"] = cit
            row["cited_payload"] = payload
        out.append(row)
    return out


def test_schema_axes_and_hard_gates_constants() -> None:
    assert AG06_FRONTIER_SCHEMA == "datagoblin.agonist_06.evalmath_frontier.v1"
    assert AG06_COMPARISON_SCHEMA == "datagoblin.agonist_06.baseline_comparison.v1"
    assert AG06_AXES == (
        "verified_marginal_gain",
        "incremental_coverage",
        "neg_fully_charged_tokens",
    )
    assert AG06_HARD_GATES == (
        "provenance_ok",
        "correctness_ok",
        "privacy_ok",
        "safety_ok",
        "data_rights_ok",
    )


def test_negative_and_zero_marginal_gains_are_preserved() -> None:
    harmful = _make_rows([-2.0, 0.0, 3.0, -1.0, 0.0, 2.0, -0.5, 1.5])
    clean = _make_rows([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    res = analyze_ag06_reward_frontier(
        {"harmful": harmful, "clean": clean},
        {"harmful": ["clean"], "clean": ["harmful"]},
        n_boot=2000,
    )
    assert res["schema"] == AG06_FRONTIER_SCHEMA
    assert res["composite_leaderboard_present"] is False
    assert res["cost_hw_only"] is True
    assert res["is_measured_human_time"] is False
    assert res["axes"] == list(AG06_AXES)

    # True mean of [-2, 0, 3, -1, 0, 2, -0.5, 1.5] = 3.0 / 8 = 0.375 (NOT clamped!).
    assert res["candidates"]["harmful"]["mean_F"]["verified_marginal_gain"] == pytest.approx(0.375, abs=1e-5)
    diag = res["token_normalized_diagnostics"]["harmful"]
    assert diag["n_positive"] == 3
    assert diag["n_zero"] == 2
    assert diag["zero_count"] == 2
    assert diag["n_negative"] == 3
    assert diag["positive_mass"] == pytest.approx(6.5, abs=1e-8)
    assert diag["negative_mass"] == pytest.approx(-3.5, abs=1e-8)
    assert diag["total_gain"] == pytest.approx(3.0, abs=1e-8)
    assert diag["total_charged_tokens"] == pytest.approx(800.0, abs=1e-4)
    assert diag["gain_per_1k_tokens"] == pytest.approx(3.75, abs=1e-5)
    assert diag["matched_noop_delta_max_abs"] == 0.0

    # Strict separation: ratio diagnostic is NOT inside mean_F or axes.
    assert "gain_per_1k_tokens" not in res["candidates"]["harmful"]["mean_F"]
    assert "gain_per_1k_tokens" not in res["axes"]


def test_ratio_gaming_arm_cannot_dominate_productive_arm() -> None:
    low_output = _make_rows([0.125] * 8, coverages=[0.1] * 8, tokens=[10] * 8)
    productive = _make_rows([1.0] * 8, coverages=[0.8] * 8, tokens=[100] * 8)
    res = analyze_ag06_reward_frontier(
        {"low_output": low_output, "productive": productive},
        {"low_output": ["productive"], "productive": ["low_output"]},
        n_boot=2000,
    )
    d_low = res["token_normalized_diagnostics"]["low_output"]
    d_prod = res["token_normalized_diagnostics"]["productive"]
    assert d_low["gain_per_1k_tokens"] > d_prod["gain_per_1k_tokens"]
    assert d_low["total_gain"] < d_prod["total_gain"]
    # On the 3D total-value frontier, neither dominates the other (cheaper vs higher gain & coverage).
    assert set(res["point_global_frontier"]) == {"low_output", "productive"}
    assert set(res["certified_global_frontier"]) == {"low_output", "productive"}
    pair = res["pairwise_simultaneous_differences"]["low_output__vs__productive"]
    assert pair["dominance_status"] == "CANNOT_DOMINATE"
    assert pair["exact_signflip_floor"] == round(2.0 / (2**8), 5)
    assert pair["exact_signflip_floor_exact"] == str(Fraction(2, 2**8))
    assert all(p is None or p != "0" for p in pair["exact_project_signflip_p_rounded"])


def test_missing_cost_propagates_none_and_zero_tokens_gives_none_ratio() -> None:
    known = _make_rows([1.0] * 8, tokens=[100] * 8)
    missing = _make_rows([1.0] * 8, tokens=[100, 100, None, 100, 100, 100, 100, 100])
    zero_tok = _make_rows([1.0] * 8, tokens=[0] * 8)
    res = analyze_ag06_reward_frontier(
        {"known": known, "missing": missing, "zero_tok": zero_tok},
        {"known": [], "missing": [], "zero_tok": []},
        n_boot=1000,
    )
    assert "missing" in res["unknown_cost_candidates"]
    assert "missing" not in res["point_global_frontier"]
    assert "missing" not in res["certified_global_frontier"]
    assert res["candidates"]["missing"]["mean_F"]["neg_fully_charged_tokens"] is None
    assert res["token_normalized_diagnostics"]["missing"]["total_charged_tokens"] is None
    assert res["token_normalized_diagnostics"]["missing"]["gain_per_1k_tokens"] is None
    assert res["token_normalized_diagnostics"]["zero_tok"]["gain_per_1k_tokens"] is None

    # Missing cost pairwise diff is UNRESOLVED (never zero-imputed).
    pair = res["pairwise_simultaneous_differences"]["missing__vs__known"]
    assert pair["dominance_status"] == "UNRESOLVED"
    assert pair["reason"] == "missing_cost_unknown_never_zeroed"

    # Empty neighborhood is reported explicitly.
    assert res["candidates"]["known"]["local_neighborhood"]["note"] == (
        "empty_neighborhood_does_not_establish_local_optimum"
    )
    assert res["candidates"]["known"]["local_neighborhood"]["global_vs_local_status"] == (
        "empty_neighborhood_does_not_establish_local_optimum"
    )


def test_full_token_charging_and_duplicate_root_rejection() -> None:
    rows = [
        {
            "root_id": f"r_{i}",
            "project_id": f"p_{i}",
            "verified_marginal_gain": 1.0,
            "incremental_coverage": 1.0,
            "proposal_tokens": 40,
            "review_tokens": 25,
            "duplicate_tokens": 15,
            "unsuccessful_tokens": 20,
            "gates": _all_pass_gates(),
        }
        for i in range(6)
    ]
    res = analyze_ag06_reward_frontier({"full": rows}, {"full": []}, n_boot=500)
    assert res["candidates"]["full"]["mean_F"]["neg_fully_charged_tokens"] == -100.0
    assert res["token_normalized_diagnostics"]["full"]["total_charged_tokens"] == 600.0

    dup_rows = [rows[0], dict(rows[0], project_id="p_other")]
    with pytest.raises(ValueError, match="Duplicate root_id"):
        analyze_ag06_reward_frontier({"dup": dup_rows}, {"dup": []}, n_boot=500)


def test_tristate_hard_gates_never_coerce_unknown_and_enforce_citation_and_refutation() -> None:
    good = _make_rows([1.0] * 6)
    unknown_gate = _make_rows([5.0] * 6, gates={**_all_pass_gates(), "privacy_ok": "UNKNOWN"})
    refuted = _make_rows([10.0] * 6)
    refuted[2]["refuted"] = True
    false_acc = _make_rows([10.0] * 6)
    false_acc[1]["false_accept"] = True
    bad_cit = _make_rows([10.0] * 6)
    bad_cit[0]["citation_sha256"] = "0" * 64
    missing_cit_required = _make_rows([10.0] * 6, include_citation=False)
    missing_cit_required[0]["require_citation"] = True
    missing_cit_key = _make_rows([10.0] * 6, include_citation=False)
    missing_cit_key[0]["citation_sha256"] = None

    res = analyze_ag06_reward_frontier(
        {
            "good": good,
            "unknown_gate": unknown_gate,
            "refuted": refuted,
            "false_acc": false_acc,
            "bad_cit": bad_cit,
            "missing_cit_required": missing_cit_required,
            "missing_cit_key": missing_cit_key,
        },
        {},
        n_boot=500,
    )
    assert res["feasible_candidates"] == ["good"]
    assert res["certified_global_frontier"] == ["good"]
    assert set(res["infeasible_candidates"]) == {
        "unknown_gate",
        "refuted",
        "false_acc",
        "bad_cit",
        "missing_cit_required",
        "missing_cit_key",
    }
    assert res["candidates"]["unknown_gate"]["gates"]["privacy_ok"] == "UNKNOWN"
    assert res["candidates"]["unknown_gate"]["has_unknown_gate"] is True
    assert res["candidates"]["refuted"]["gates"]["correctness_ok"] == "FAIL"
    assert res["candidates"]["false_acc"]["gates"]["correctness_ok"] == "FAIL"
    assert res["candidates"]["bad_cit"]["gates"]["provenance_ok"] == "FAIL"
    assert res["candidates"]["missing_cit_required"]["gates"]["provenance_ok"] == "FAIL"
    assert res["candidates"]["missing_cit_key"]["gates"]["provenance_ok"] == "FAIL"


def test_exact_rational_witnesses() -> None:
    w = verify_ag06_exact_witnesses()
    assert w["all_exact_witnesses_verified"] is True
    assert w["ag05_noncompensation"]["all_exact_rational_witnesses_verified"] is True

    rw = w["token_ratio_gaming_witness"]
    assert Fraction(rw["low_output_gain_per_token"]) == Fraction(1, 10)
    assert Fraction(rw["productive_gain_per_token"]) == Fraction(2, 25)
    assert rw["naive_ratio_prefers_low_output"] is True
    assert rw["total_gain_strictly_higher_for_productive"] is True
    assert rw["coverage_strictly_higher_for_productive"] is True
    assert rw["verified"] is True

    nw = w["negative_preservation_witness"]
    assert Fraction(nw["true_mean"]) == Fraction(1, 2)
    assert Fraction(nw["clamped_mean"]) == Fraction(3, 2)
    assert Fraction(nw["upward_bias"]) == Fraction(1, 1)
    assert nw["verified"] is True

    noop = w["noop_control_identity_witness"]
    assert Fraction(noop["noop_delta"]) == Fraction(0, 1)
    assert Fraction(noop["constant_probe_max_posterior_shift"]) == Fraction(0, 1)
    assert noop["verified"] is True


def test_baseline_comparison_probes_and_editors() -> None:
    comp = run_ag06_baseline_comparison(n_boot=2000, seed=20261225)
    assert comp["schema"] == AG06_COMPARISON_SCHEMA
    assert comp["composite_leaderboard_present"] is False
    assert comp["cost_hw_only"] is True
    assert comp["is_measured_human_time"] is False
    assert comp["ready_for_rl_training"] is False
    assert "prospective live Bard" in comp["promotion_gate_note"]
    assert comp["exact_witnesses"]["all_exact_witnesses_verified"] is True
    assert len(comp["comparison_sha256"]) == 64

    body = {k: v for k, v in comp.items() if k != "comparison_sha256"}
    assert sha256_canonical(body) == comp["comparison_sha256"]

    probe = comp["probe_comparison"]
    assert probe["n_roots"] == 15
    assert probe["n_projects"] == 15
    assert probe["exact_signflip_floor_exact"] == str(Fraction(2, 2**15))
    pf = probe["frontier"]
    assert pf["composite_leaderboard_present"] is False
    assert set(pf["feasible_candidates"]) == {
        "fixed_prompts",
        "direct_verifier_feedback",
        "deterministic_eig",
        "longest_verbose",
    }
    assert "deterministic_eig" in pf["certified_global_frontier"]
    for arm, diag in pf["token_normalized_diagnostics"].items():
        assert diag["matched_noop_delta_max_abs"] == 0.0, f"{arm} noop delta != 0"
        assert diag["total_charged_tokens"] is not None
        assert diag["gain_per_1k_tokens"] is not None
    assert pf["pairwise_simultaneous_differences"]["deterministic_eig__vs__longest_verbose"][
        "dominance_status"
    ] == "CERTIFIED_DOMINATES"
    assert probe["headroom_gate"]["authorize_specialist_training"] is False

    editor = comp["editor_comparison"]
    assert editor["n_roots"] == 10
    assert editor["actionable_fixtures"] == 6
    assert editor["abstention_fixtures"] == 4
    assert editor["exact_signflip_floor_exact"] == str(Fraction(2, 2 ** editor["n_projects"]))
    ef = editor["frontier"]
    assert ef["feasible_candidates"] == ["deterministic_evidence_editor"]
    assert ef["certified_global_frontier"] == ["deterministic_evidence_editor"]
    assert set(ef["infeasible_candidates"]) == {
        "fixed_prompts",
        "direct_verifier_feedback",
        "unsupported_correction_ctrl",
    }
    for arm, diag in ef["token_normalized_diagnostics"].items():
        assert diag["matched_noop_delta_max_abs"] == 0.0, f"{arm} noop delta != 0"
        assert diag["total_charged_tokens"] == 0.0
        assert diag["gain_per_1k_tokens"] is None
    assert editor["editor_summary"]["deterministic_evidence_editor"]["feasible_count"] == 10
    assert editor["headroom_gate"]["authorize_specialist_training"] is False
