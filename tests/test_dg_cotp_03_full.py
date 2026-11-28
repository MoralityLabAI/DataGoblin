"""Comprehensive CPU-only regression tests for DG-COTP-03 evidence upgrade modules."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import pytest

from datagoblin.training_gym.dg_cotp_02.allocation_v3 import (
    BayesianChannelSpec,
    solve_bayesian_allocation,
    verify_dg2_003_theorem1_grid,
)
from datagoblin.training_gym.dg_cotp_02.cot_proxy_train_v3 import (
    _build_derangement,
    _encode_turn_with_mask,
    _Vocab,
    run_matched_seed_cot_proxy_experiment,
)
from datagoblin.training_gym.dg_cotp_02.evidence_v2 import assess_claims
from datagoblin.training_gym.dg_cotp_02.inky_decision_gym import (
    build_family_disjoint_decision_suite,
    evaluate_action_exact_regret,
)
from datagoblin.training_gym.dg_cotp_02.models import FABLE_PROVENANCE, INKY_MINI_PROVENANCE
from datagoblin.training_gym.dg_cotp_02.tool_sandbox_v3 import (
    run_isolated_lean_tool,
    run_isolated_python_tool,
)
from datagoblin.training_gym.dg_cotp_02.xor_memory_gym import (
    revocation_quotient_exact_oracle,
    run_xor_value_vs_prediction_experiment,
)


def test_bayesian_allocation_uncertain_reliability_and_dg2_003_theorem1() -> None:
    # Worked example from DG2-003: pi=3/10, a=9/10, b=1, B=2 -> q_dagger = 50/57
    spec_low = BayesianChannelSpec(
        prior_true=Fraction(3, 10),
        prior_good=Fraction(4, 5),
        good_acc=Fraction(9, 10),
        biased_pos_rate=Fraction(1),
    )
    res_low = solve_bayesian_allocation(spec_low, budget=2, allowed_actions=("test_target", "calibrate_gold_neg"))
    chk_low = res_low["dg2_003_theorem1_check"]
    assert chk_low["q_dagger"] == "50/57"
    assert chk_low["U_CT"] == "18/125"
    assert chk_low["U_TT"] == "68/625"
    assert chk_low["calibrate_strictly_beats_double_test"] is True
    assert chk_low["theorem1_prediction_matches"] is True

    spec_high = BayesianChannelSpec(
        prior_true=Fraction(3, 10),
        prior_good=Fraction(9, 10),
        good_acc=Fraction(9, 10),
        biased_pos_rate=Fraction(1),
    )
    res_high = solve_bayesian_allocation(spec_high, budget=2, allowed_actions=("test_target", "calibrate_gold_neg"))
    chk_high = res_high["dg2_003_theorem1_check"]
    assert chk_high["U_CT"] == "81/500"
    assert chk_high["U_TT"] == "431/2500"
    assert chk_high["calibrate_strictly_beats_double_test"] is False
    assert chk_high["theorem1_prediction_matches"] is True

    # Full 160-point exact rational grid verification
    grid = verify_dg2_003_theorem1_grid()
    assert grid["grid_points_checked"] == 160
    assert grid["all_exact_match"] is True
    assert grid["calibration_strictly_wins_count"] > 0


def test_xor_memory_gym_and_revocation_quotient_oracle() -> None:
    rev = revocation_quotient_exact_oracle()
    assert rev["marginals_equal"] is True
    assert rev["marginal_h"] == "5/8"
    assert rev["optimal_action_h"] == "wait"
    assert rev["optimal_action_h_prime"] == "act"
    assert rev["post_revocation_optimal_h"] == "abstain"
    assert rev["post_revocation_optimal_h_prime"] == "act"
    assert rev["posterior_only_min_expected_regret"] == "1/32"

    exp = run_xor_value_vs_prediction_experiment(epsilon=Fraction(1, 100), seeds=(11, 12), steps=120)
    assert exp["value_aware_strictly_lower_regret"] is True
    assert exp["value_aware_recurrent_memory"]["mean_decision_regret"] < 0.05


def test_family_disjoint_multi_action_suite_and_regret() -> None:
    suite = build_family_disjoint_decision_suite()
    train_fams = {t.family for t in suite if t.split == "train"}
    eval_fams = {t.family for t in suite if t.split == "heldout_eval"}
    assert train_fams and eval_fams
    assert not (train_fams & eval_fams)
    for t in suite:
        assert len(t.feasible_actions) >= 3
        r0 = evaluate_action_exact_regret(t, t.feasible_actions[0])
        assert Fraction(r0["expected_regret"]) >= 0
        opt_act = r0["optimal_actions"][0]
        r_opt = evaluate_action_exact_regret(t, opt_act)
        assert r_opt["is_optimal"] is True
        assert r_opt["expected_regret"] == "0"


def test_cot_proxy_v3_masking_custody_firewall_and_matched_seeds() -> None:
    suite = build_family_disjoint_decision_suite()
    train_tasks = [t for t in suite if t.split == "train"][:4]
    eval_tasks = [t for t in suite if t.split == "heldout_eval"][:4]

    # Token-level mask check: <think></think> and state tokens MUST have mask == 0
    vocab = _Vocab(["<state> budget=2 </state>", "calibrate first", "calibrate_gold_neg"])
    inp, _tgt, mask = _encode_turn_with_mask(
        vocab, "<state> budget=2 </state>", "calibrate first", "calibrate_gold_neg"
    )
    think_close_id = vocab.tok_to_id["</think>"]
    idx_close = inp.index(think_close_id)
    assert all(m == 0 for m in mask[:idx_close])
    assert mask[idx_close] == 1  # first supervised token is <summary> strictly OUTSIDE </think>

    # Genuine derangement check
    deranged, coll = _build_derangement(["p0", "p1", "p2", "p3"], seed=7)
    assert coll == 0.0
    assert all(a != b for a, b in zip(["p0", "p1", "p2", "p3"], deranged, strict=True))

    # Build genuine-format synthetic test records (authorized open teacher)
    train_recs = []
    for i, t in enumerate(train_tasks):
        r_opt = evaluate_action_exact_regret(t, t.feasible_actions[0])
        opt_act = r_opt["optimal_actions"][0]
        train_recs.append(
            {
                "task_id": t.task_id,
                "family": t.family,
                "split": "train",
                "conditioning_state": t.conditioning_state,
                "feasible_actions": list(t.feasible_actions),
                "teacher_provenance": INKY_MINI_PROVENANCE.to_dict(),
                "teacher_target_origin": "parsed_visible_teacher_response",
                "raw_response_sha256": f"{i:064x}",
                "frozen_chosen_action": opt_act,
                "decision_proxy": {"compact_summary": f"Choose {opt_act} for {t.task_id} under budget constraint."},
            }
        )

    # Custody firewall MUST block Fable/Anthropic records
    fable_bad = dict(train_recs[0], teacher_provenance=FABLE_PROVENANCE.to_dict())
    with pytest.raises(PermissionError):
        run_matched_seed_cot_proxy_experiment(train_records=[fable_bad], eval_tasks=eval_tasks, seeds=(1,), steps=2)

    # Fallback/unattested trajectory MUST be rejected
    fallback_bad = dict(train_recs[0], teacher_target_origin="fallback_template")
    with pytest.raises(ValueError, match="fallback"):
        run_matched_seed_cot_proxy_experiment(train_records=[fallback_bad], eval_tasks=eval_tasks, seeds=(1,), steps=2)

    # Matched-seed CPU run succeeds cleanly
    res = run_matched_seed_cot_proxy_experiment(
        train_records=train_recs, eval_tasks=eval_tasks, seeds=(101, 102), steps=15
    )
    assert res["confounded"] is False
    assert res["identical_initial_weights_per_seed"] is True
    assert res["fable_data_included"] is False
    assert set(res["arms"].keys()) == {
        "Initial_frozen",
        "A_action_only",
        "B_cot_proxy",
        "E_shuffled_proxy_derangement",
    }


def test_isolated_python_and_lean_tool_sandboxes() -> None:
    # Python sandbox rejects env/network access and executes clean math
    bad_py = run_isolated_python_tool("import os; print(os.environ)")
    assert bad_py["passed"] is False
    assert bad_py["status"] == "rejected_forbidden_token"

    good_py = run_isolated_python_tool("from fractions import Fraction; print(Fraction(1,2) + Fraction(1,3))")
    assert good_py["passed"] is True
    assert good_py["api_keys_present_in_env"] is False
    assert "5/6" in good_py["stdout"]

    # Lean sandbox rejects sorry and checks valid theorem in stripped env
    bad_lean = run_isolated_lean_tool("theorem nope : True := by sorry", "nope")
    assert bad_lean["passed"] is False

    good_lean = run_isolated_lean_tool("theorem sand_add (n : Nat) : n + 0 = n := Nat.add_zero n", "sand_add")
    if good_lean["status"] != "unavailable":
        assert good_lean["passed"] is True
        assert good_lean["api_keys_present_in_env"] is False
        assert good_lean["nonstandard_axioms"] == []


def test_committed_dg_cotp_03_claim_ledger_and_lean_receipt() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    ledger_path = repo_root / "reports" / "dg_cotp_03" / "claim_evidence_ledger.json"
    if ledger_path.is_file():
        doc = json.loads(ledger_path.read_text(encoding="utf-8"))
        res = assess_claims(doc["claims"], doc["receipts"], repo_root)
        assert all(not row["rejected_receipts"] for row in res["claims"])
        assert res["counts"]["supported"] >= 10
        assert res["counts"]["unresolved"] >= 5
