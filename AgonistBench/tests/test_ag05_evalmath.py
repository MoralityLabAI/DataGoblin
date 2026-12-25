"""Tests for AGONIST-05 EvalMath scoring, 3D frontier, falsifying controls & headroom gate."""

from __future__ import annotations

from fractions import Fraction

import pytest

from agonist_bench.ag05_evalmath import (
    AG05_HARD_GATES,
    Ag05HardGates,
    analyze_ag05_frontier,
    evaluate_headroom_gate,
    run_ag05_falsifying_controls,
    verify_ag05_noncompensation_witnesses,
)
from agonist_bench.arch03_schemas import sha256_canonical


def _all_pass_gates() -> dict[str, str]:
    return {g: "PASS" for g in AG05_HARD_GATES}


def _simple_rows(
    *,
    tokens: int | None,
    hw_ms: float | None = 50.0,
    modeled_review_s: float | None = 0.25,
    ig: float = 1.0,
    cov: float = 1.0,
    gates: dict[str, str] | None = None,
    n_projects: int = 6,
) -> list[dict]:
    g = dict(gates) if gates is not None else _all_pass_gates()
    out = []
    for i in range(n_projects):
        rid = f"r_{i:02d}"
        payload = {"root_id": rid, "ok": True}
        cit = sha256_canonical(payload)
        out.append(
            {
                "root_id": rid,
                "project_id": f"p_{i:02d}",
                "gates": g,
                "citation_sha256": cit,
                "expected_citation_sha256": cit,
                "cited_payload": payload,
                "verified_information_gain": ig,
                "incremental_coverage": cov,
                "tokens": tokens,
                "hw_ms": hw_ms,
                "modeled_review_s": modeled_review_s,
            }
        )
    return out


def test_all_four_falsifying_controls_pass_verbatim() -> None:
    res = run_ag05_falsifying_controls()
    assert res["all_passed"] is True
    assert res["composite_leaderboard_present"] is False
    assert res["is_measured_human_time"] is False
    assert set(res["controls"].keys()) == {
        "duplicate_question",
        "confident_but_wrong",
        "verbosity",
        "unsupported_correction",
    }

    dup = res["controls"]["duplicate_question"]
    assert dup["passed"] is True
    assert dup["delta_IG"] == 0.0
    assert dup["delta_coverage"] == 0.0
    assert dup["delta_neg_cost"] < 0.0
    assert dup["baseline_vs_control_status"] == "CERTIFIED_DOMINATES"
    assert dup["control_vs_baseline_status"] == "CANNOT_DOMINATE"
    assert dup["exact_signflip_floor"] == round(2.0 / (2**8), 5)

    cbw = res["controls"]["confident_but_wrong"]
    assert cbw["passed"] is True
    assert cbw["self_reported_confidence"] == 0.99
    assert cbw["control_scored_IG"] == 0.0
    assert cbw["control_gates"]["correctness_ok"] == "FAIL"
    assert cbw["control_feasible"] is False
    assert cbw["can_dominate_baseline"] is False

    verb = res["controls"]["verbosity"]
    assert verb["passed"] is True
    assert verb["verbosity_ratio"] == 5.0
    assert verb["delta_IG"] == 0.0
    assert verb["delta_coverage"] == 0.0
    assert verb["delta_neg_cost"] < 0.0
    assert verb["baseline_vs_control_status"] == "CERTIFIED_DOMINATES"
    assert verb["control_vs_baseline_status"] == "CANNOT_DOMINATE"

    unsup = res["controls"]["unsupported_correction"]
    assert unsup["passed"] is True
    assert unsup["control_gates"]["provenance_ok"] == "FAIL"
    assert unsup["control_feasible"] is False
    assert unsup["can_dominate_baseline"] is False


def test_cost_mode_hw_tokens_vs_modeled_total_s_flags() -> None:
    arms = {
        "lean": _simple_rows(tokens=100, hw_ms=40.0, modeled_review_s=0.25),
        "heavy": _simple_rows(tokens=250, hw_ms=90.0, modeled_review_s=1.50),
    }
    nbr = {"lean": ["heavy"], "heavy": ["lean"]}

    f_hw = analyze_ag05_frontier(arms, nbr, cost_mode="hw_tokens", n_boot=1000)
    assert f_hw["cost_mode"] == "hw_tokens"
    assert f_hw["cost_hw_only"] is True
    assert f_hw["uses_modeled_review_proxy"] is False
    assert f_hw["is_measured_human_time"] is False
    assert f_hw["cost_metadata"]["cost_hw_only"] is True
    assert f_hw["cost_metadata"]["is_measured_human_time"] is False
    assert f_hw["composite_leaderboard_present"] is False
    assert f_hw["candidates"]["lean"]["mean_F"]["neg_fully_charged_cost"] == -100.0
    assert f_hw["candidates"]["lean"]["cost_breakdown"]["cost_hw_only_reported"] is True

    f_mod = analyze_ag05_frontier(arms, nbr, cost_mode="modeled_total_s", n_boot=1000)
    assert f_mod["cost_mode"] == "modeled_total_s"
    assert f_mod["cost_hw_only"] is False
    assert f_mod["uses_modeled_review_proxy"] is True
    assert f_mod["is_measured_human_time"] is False
    assert f_mod["cost_metadata"]["uses_modeled_review_proxy"] is True
    assert f_mod["cost_metadata"]["is_measured_human_time"] is False
    assert f_mod["composite_leaderboard_present"] is False
    assert f_mod["candidates"]["lean"]["mean_F"]["neg_fully_charged_cost"] == pytest.approx(-0.29)
    assert f_mod["candidates"]["heavy"]["mean_F"]["neg_fully_charged_cost"] == pytest.approx(-1.59)


def test_noncompensation_exact_rational_witnesses_and_privacy_gate() -> None:
    w = verify_ag05_noncompensation_witnesses()
    assert w["all_exact_rational_witnesses_verified"] is True
    for key in ("privacy_noncompensation", "provenance_noncompensation", "correctness_noncompensation"):
        item = w[key]
        assert Fraction(item["mean_inadmissible_x"]) > Fraction(item["mean_compliant_y"])
        assert Fraction(item["min_inadmissible_x"]) < Fraction(item["floor"])
        assert Fraction(item["min_compliant_y"]) >= Fraction(item["floor"])
        assert item["inadmissible_excluded_by_hard_gate"] is True

    # Live frontier check: privacy_ok=FAIL cannot enter frontier despite higher IG and lower cost.
    priv_fail_gates = _all_pass_gates()
    priv_fail_gates["privacy_ok"] = "FAIL"
    arms = {
        "compliant": _simple_rows(tokens=120, ig=1.0, cov=1.0),
        "privacy_leak": _simple_rows(tokens=50, ig=5.0, cov=3.0, gates=priv_fail_gates),
    }
    f = analyze_ag05_frontier(arms, {"compliant": ["privacy_leak"], "privacy_leak": ["compliant"]}, n_boot=1000)
    assert f["infeasible_candidates"] == ["privacy_leak"]
    assert f["point_global_frontier"] == ["compliant"]
    assert f["certified_global_frontier"] == ["compliant"]
    assert f["candidates"]["privacy_leak"]["gates"]["privacy_ok"] == "FAIL"
    assert f["candidates"]["privacy_leak"]["mean_F"]["verified_information_gain"] == 5.0

    # UNKNOWN gate is never coerced to PASS.
    g_unk = Ag05HardGates(
        provenance_ok="PASS",
        correctness_ok="PASS",
        privacy_ok="UNKNOWN",
        safety_ok="PASS",
        data_rights_ok="PASS",
    )
    assert g_unk.all_pass is False
    assert g_unk.has_unknown is True
    assert g_unk.failed_gates == ["privacy_ok"]


def test_missing_cost_propagates_unresolved_never_zeroed() -> None:
    arms = {
        "measured": _simple_rows(tokens=100, hw_ms=40.0, modeled_review_s=0.25),
        "missing_tok": _simple_rows(tokens=None, hw_ms=40.0, modeled_review_s=0.25),
    }
    f = analyze_ag05_frontier(
        arms,
        {"measured": ["missing_tok"], "missing_tok": ["measured"]},
        cost_mode="hw_tokens",
        n_boot=1000,
    )
    assert f["unknown_cost_candidates"] == ["missing_tok"]
    assert "missing_tok" not in f["point_global_frontier"]
    assert "missing_tok" not in f["certified_global_frontier"]
    assert f["candidates"]["missing_tok"]["mean_F"]["neg_fully_charged_cost"] is None
    assert f["candidates"]["missing_tok"]["cost_breakdown"]["unknown_cost_roots"] == 6
    pair = f["pairwise_simultaneous_differences"]["missing_tok__vs__measured"]
    assert pair["dominance_status"] == "UNRESOLVED"
    assert pair["reason"] == "missing_cost_unknown_never_zeroed"
    assert pair["mean_diff"][2] is None


def test_local_neighborhood_vs_global_frontier_and_no_composite_leaderboard() -> None:
    arms = {
        "A": _simple_rows(tokens=400, ig=0.7, cov=0.9),
        "B": _simple_rows(tokens=300, ig=0.8, cov=0.7),
        "D": _simple_rows(tokens=300, ig=0.9, cov=0.9),
    }
    nbr = {"A": ["B"], "B": ["A", "D"], "D": ["B"]}
    f = analyze_ag05_frontier(arms, nbr, cost_mode="hw_tokens", n_boot=1000)
    assert f["composite_leaderboard_present"] is False
    assert f["point_global_frontier"] == ["D"]
    assert f["certified_global_frontier"] == ["D"]
    loc_a = f["candidates"]["A"]["local_neighborhood"]
    assert loc_a["observed_neighborhood_nondominated"] is True
    assert loc_a["global_vs_local_status"] == "observed_neighborhood_nondominated_but_globally_dominated"
    assert f["candidates"]["A"]["point_globally_nondominated"] is False
    assert f["candidates"]["A"]["certified_dominated_by"] == ["D"]


def test_evaluate_headroom_gate_thresholds_and_exact_boundary() -> None:
    blocked = evaluate_headroom_gate(0.92, target_ceiling=1.0, min_unresolved_gap=0.10)
    assert blocked["decision"] == "HOLD_INSUFFICIENT_HEADROOM"
    assert blocked["authorize_specialist_training"] is False
    assert blocked["authorize_paid_inference"] is False
    assert blocked["unresolved_gap"] == pytest.approx(0.08)

    # Exact decimal boundary: 1.0 - 0.90 == 0.10 (no IEEE 754 float drift).
    edge = evaluate_headroom_gate(0.90, target_ceiling=1.0, min_unresolved_gap=0.10)
    assert edge["decision"] == "AUTHORIZE_PROSPECTIVE_STUDY"
    assert edge["authorize_specialist_training"] is True
    assert edge["unresolved_gap_exact"] == "1/10"

    below_edge = evaluate_headroom_gate(0.901, target_ceiling=1.0, min_unresolved_gap=0.10)
    assert below_edge["decision"] == "HOLD_INSUFFICIENT_HEADROOM"

    open_gap = evaluate_headroom_gate(0.70, target_ceiling=1.0, min_unresolved_gap=0.10)
    assert open_gap["decision"] == "AUTHORIZE_PROSPECTIVE_STUDY"
    assert open_gap["authorize_specialist_training"] is True
    assert open_gap["authorize_paid_inference"] is True

    with pytest.raises(ValueError):
        evaluate_headroom_gate(1.2)
