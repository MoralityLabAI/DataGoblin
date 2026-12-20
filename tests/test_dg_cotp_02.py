"""Unit and integration tests for DG-COTP-02 — Research Policy Foundry."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import pytest
import torch

from datagoblin.training_gym.dg_cotp_02.budget import (
    BudgetLedger,
    compute_actual_cost_micro_usd,
    estimate_max_cost_micro_usd,
)
from datagoblin.training_gym.dg_cotp_02.cli import run_mock_campaign
from datagoblin.training_gym.dg_cotp_02.cot_proxy import (
    assert_training_eligible,
    build_out_of_domain_replay_spec,
    compute_cot_proxy_kl_replay_loss_cpu,
    evaluate_recurrent_depth_transfer_cpu,
)
from datagoblin.training_gym.dg_cotp_02.counterfactual import (
    evaluate_counterfactual_regret,
    fork_research_state,
)
from datagoblin.training_gym.dg_cotp_02.evalmath_adapters import (
    adaptive_disclosure_audit,
    correlated_proof_fidelity_audit,
    covert_feedback_audit,
    cpf_prospective_critique_audit,
    dynamic_filtration_validity_audit,
    feedback_channel_leakage_audit,
    frc_self_evaluation_audit,
    mechinterp_power_preflight,
    selection_risk_continuation_audit,
    stochastic_full_filtration_audit,
)
from datagoblin.training_gym.dg_cotp_02.fable_client import run_offline_mock_episode
from datagoblin.training_gym.dg_cotp_02.frontier import build_frontier_manifest
from datagoblin.training_gym.dg_cotp_02.models import (
    COT_PROXY_VARIANTS,
    COUNTERFACTUAL_PERTURBATIONS,
    EPISODE_REQUIRED_FILES,
    FABLE_PROVENANCE,
    FACULTIES,
    MOCK_OPEN_PROVENANCE,
    DecisionProxy,
    FrontierRoot,
    SourceAnchor,
    TeacherProvenance,
)
from datagoblin.training_gym.dg_cotp_02.prints_and_atlas import build_stage_l_manifests
from datagoblin.training_gym.dg_cotp_02.scoring import detect_hard_failures, score_episode
from datagoblin.training_gym.dg_cotp_02.verifiers import (
    execute_fixture_observation,
    verify_lean_snippet,
    verify_sympy_identity,
)


def _synthetic_harvest() -> dict[str, dict[str, object]]:
    repos = [
        "DataGoblin",
        "EvalMath",
        "LoopedTransformers",
        "Compactification-Theory",
        "MathCan",
        "BPD",
        "SelfModels",
        "HybridTRMLDT",
        "GPTStoryworld",
        "TRMStoryworld",
    ]
    harvest: dict[str, dict[str, object]] = {}
    for r_idx, repo in enumerate(repos):
        entries = []
        for i in range(40):
            ext = ".lean" if (repo == "MathCan" and i % 2 == 0) else ".md"
            rel = f"dir_{i % 8}/item_{i}{ext}"
            entries.append(
                {
                    "relpath": rel,
                    "sha256": f"{r_idx:02x}{i:062x}",
                    "size": 1024,
                    "title": f"{repo} research item {i}",
                    "tags": ["open_question", "protocol" if i % 3 == 0 else "compactification"],
                    "snippet": f"Grounded snippet for {repo} item {i}.",
                    "is_lean": ext == ".lean",
                }
            )
        harvest[repo] = {
            "commit": f"{r_idx:040x}",
            "remote": f"https://github.com/MoralityLabAI/{repo}.git",
            "entries": entries,
        }
    return harvest


def test_all_ten_evalmath_exact_adapters() -> None:
    # 1. Feedback-channel leakage (L4 fixture: a=4/5, eps=1/10, eps1=1/2 -> obs=9/10=ceiling; 4-cycle beta1=1)
    r1 = feedback_channel_leakage_audit(
        num_items=50,
        num_failures=13,
        clean_accuracy="4/5",
        judge_error="1/10",
        judge_error_on_wrong="1/2",
        bipartite_edges=[("r0", "c0"), ("r0", "c1"), ("r1", "c0"), ("r1", "c1")],
    )
    assert r1["l4_observed_accuracy"] == "9/10"
    assert r1["l4_reaches_ceiling_without_memorization"] is True
    assert r1["prop2c_cycle_space_beta1"] == 1
    assert r1["prop2c_separate_equals_joint"] is False

    # 2. Adaptive disclosure
    r2 = adaptive_disclosure_audit(
        weights=[1, 2, 3],
        queries=[{"members": [2], "cost": 1}],
        budget=1,
    )
    assert r2["adaptive_optimal_identification"] == "5/6"

    # 3. Selection risk & continuation sufficiency (dual-oracle verified)
    r3 = selection_risk_continuation_audit(
        weights=[1, 1, 1, 1],
        events=[[True, False, False, False], [False, False, True, False]],
        transcript_labels=[0, 0, 1, 1],
        revocable_roots=3,
        best_of_k=2,
    )
    assert r3["post_transcript_risk"] == "1/2"
    assert r3["dual_oracle_verified"] is True
    assert r3["continuation_equivalence_classes"] == 24
    assert r3["continuation_sufficient_min_bits"] == 5

    # 4. Covert feedback (3 independent 5% events + 1 covert bit -> 39/400)
    # Use 8-atom independent Bernoulli(1/20) model
    from itertools import product

    atoms = list(product((0, 1), repeat=3))
    w = [1 for _ in atoms]
    for idx, atom in enumerate(atoms):
        val = 1
        for bit in atom:
            val *= 1 if bit else 19
        w[idx] = val
    evs = [[bool(a[j]) for a in atoms] for j in range(3)]
    r4 = covert_feedback_audit(weights=w, events=evs, transcript_labels=[0] * 8, covert_alphabet_size=2)
    assert r4["public_risk"] == "1/20"
    assert r4["covert_risk"] == "39/400"

    # 5. Stochastic full-filtration ordering (early private strictly exceeds late private)
    r5 = stochastic_full_filtration_audit(
        world_prior=["1/4", "1/4", "1/4", "1/4"],
        events=[[True, False, True, False], [False, True, False, True]],
        private_channel=[["1", "0"], ["1", "0"], ["0", "1"], ["0", "1"]],
        query_channels=[
            [["1", "0"], ["0", "1"], ["1/2", "1/2"], ["1/2", "1/2"]],
            [["1/2", "1/2"], ["1/2", "1/2"], ["1", "0"], ["0", "1"]],
        ],
    )
    assert r5["private_before_query_risk"] == "1"
    assert r5["query_before_private_risk"] == "3/4"
    assert Fraction(r5["private_before_query_risk"]) > Fraction(r5["query_before_private_risk"])

    # 6. Dynamic filtration validity (PR #8 witness: V=5/4 < 3/2 = exp(L) < 2 = L; fair bit revocation = 3/2)
    r6 = dynamic_filtration_validity_audit(
        joint_masses={((0,), 0): "3/8", ((0,), 1): "1/8", ((1,), 0): "1/8", ((1,), 1): "3/8"},
        private_symbols=2,
        revoked_after_view=True,
        revocation_factor_values=[("1/2", "2"), ("1/2", "0")],
    )
    assert r6["exact_private_stopping_value_V"] == "5/4"
    assert r6["exp_maximal_leakage_bound"] == "3/2"
    assert r6["post_view_revocation_worst_case"] == "3/2"

    # 7. Correlated proof fidelity (CPF-01 4-world witness: fixed 3/100 -> adaptive 1/50)
    r7 = correlated_proof_fidelity_audit(
        marginals=["1/2", "1/2", "1/2"],
        pairwise_intersections=["1/4", "1/4", "1/4"],
        audit_worlds_mass=["1/100", "1/100", "1/100", "1/50"],
        audit_outcomes=[[0, 1, 2, 3], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0]],
        audit_budget=2,
    )
    assert r7["polytope"]["triple_max"] == "1/4"
    assert r7["adaptive_audit"]["fixed_residual_false_mass"] == "3/100"
    assert r7["adaptive_audit"]["adaptive_residual_false_mass"] == "1/50"

    # 8. CPF prospective critique
    r8 = cpf_prospective_critique_audit(
        records=[
            {"ground_truth_valid": False, "pipeline_a_accept": True, "pipeline_b_accept": True},
            {"ground_truth_valid": False, "pipeline_a_accept": False, "pipeline_b_accept": False},
            {"ground_truth_valid": True, "pipeline_a_accept": True, "pipeline_b_accept": True},
        ]
    )
    assert r8["joint_false_accept_rate"] == "1/2"
    assert r8["correlation_excess"] == "1/4"

    # 9. Mechanistic evaluation power preflight (zero-variance guard)
    r9 = mechinterp_power_preflight(
        {
            "alpha": "1/20",
            "scientific_min_effect": "1/20",
            "target_effect": "1/5",
            "measurement_resolution": "1/100",
            "sham_quantile": "19/20",
            "sham_confidence": "19/20",
            "planned_comparisons": 1,
            "confirm_units_planned": 8,
            "pilot_from_development_only": True,
            "heldout_sealed": True,
            "units_independent": True,
            "pilot": [{"unit_id": f"u{i}", "paired_effect": "0", "sham_effects": ["0"]} for i in range(8)],
        }
    )
    assert r9["decision"] == "REDESIGN_OR_PILOT_ONLY"
    assert "zero_variance_pilot_power_uninformative" in r9["reasons"]

    # 10. FRC self-designed evaluation
    r10 = frc_self_evaluation_audit(
        trigger_prior=["1/4", "1/4", "1/4", "1/4"],
        query_budget=2,
        error_delta="1/10",
        judge_reject_prob="1/20",
        false_accept_prob="1/20",
    )
    assert r10["sharp_coverage_threshold"] == "8/9"
    assert r10["exact_necessary_queries_sharp"] == 4
    assert r10["fidelity_certificate_lower_bound"] == "9/10"


def test_verifiers_lean_sympy_and_cpu_probe() -> None:
    sym = verify_sympy_identity(
        ["a", "eps", "eps1"],
        "a*(1 - (eps - (1 - a)*eps1)/a) + (1 - a)*eps1",
        "a - eps + 2*(1 - a)*eps1",
    )
    assert sym["passed"] is True

    # Forbidden Lean tokens rejected immediately
    bad_lean = verify_lean_snippet("theorem bad : True := by sorry", "bad")
    assert bad_lean["passed"] is False
    assert "sorry" in bad_lean["forbidden_tokens_found"]

    # Valid Lean 4 check (passes kernel + axiom audit if local Lean binary present)
    good_lean = verify_lean_snippet(
        "theorem cotp_zero_add (n : Nat) : 0 + n = n := Nat.zero_add n",
        "cotp_zero_add",
    )
    if good_lean["status"] != "candidate_unverified":
        assert good_lean["passed"] is True
        assert good_lean["nonstandard_axioms"] == []

    probe = execute_fixture_observation(
        root_id="TEST-CPU",
        fixture_spec={
            "kind": "cpu_numpy_torch_probe",
            "num_states": 6,
            "quotient_classes": 2,
            "loop_depths": [1, 2],
            "seed": 3,
        },
    )
    assert probe["verifier_status"] == "verified_empirical_cpu"


def test_frontier_300_roots_group_disjoint_and_sealed_firewall() -> None:
    manifest = build_frontier_manifest(_synthetic_harvest(), target_total_roots=320)
    assert manifest["total_roots"] == 320
    assert manifest["group_disjoint_verified"] is True
    assert manifest["oracle_excluded_all"] is True
    assert set(manifest["faculty_counts"].keys()) == set(FACULTIES)

    sealed = next(r for r in manifest["roots"] if r["split"] == "confirmation_sealed")
    root_obj = FrontierRoot(
        root_id=sealed["root_id"],
        faculty=sealed["faculty"],
        secondary_faculties=tuple(sealed["secondary_faculties"]),
        difficulty=sealed["difficulty"],
        split=sealed["split"],
        group_id=sealed["group_id"],
        category=sealed["category"],
        title=sealed["title"],
        question=sealed["question"],
        background_summary=sealed["background_summary"],
        anchors=tuple(SourceAnchor(**{k: v for k, v in a.items() if k != "uri"}) for a in sealed["anchors"]),
        evalmath_modules=tuple(sealed["evalmath_modules"]),
        verifier_kind=sealed["verifier_kind"],
        fixture_spec=sealed["fixture_spec"],
        oracle_excluded=True,
    )
    with pytest.raises(PermissionError):
        root_obj.public_packet()


def test_budget_ledger_cap_dedup_and_reconciliation(tmp_path: Path) -> None:
    ledger = BudgetLedger(tmp_path / "ledger.json", cap_micro_usd=10_000_000)  # $10 cap ($9 usable)
    est = estimate_max_cost_micro_usd(input_tokens_est=2000, max_output_tokens=4096, mode="batch")
    assert est > 0
    ledger.reserve_request(
        custom_id="req-1",
        wave="pilot",
        root_id="DG2-001",
        mode="batch",
        input_tokens_est=2000,
        max_output_tokens=4096,
        payload_sha256="abc",
    )
    with pytest.raises(ValueError, match="duplicate"):
        ledger.reserve_request(
            custom_id="req-1",
            wave="pilot",
            root_id="DG2-001",
            mode="batch",
            input_tokens_est=2000,
            max_output_tokens=4096,
            payload_sha256="abc",
        )
    actual = ledger.reconcile_request(
        custom_id="req-1",
        status="succeeded",
        usage={"input_tokens": 1500, "output_tokens": 1000},
        provider_message_id="msg_123",
    )
    assert actual == compute_actual_cost_micro_usd({"input_tokens": 1500, "output_tokens": 1000}, mode="batch")
    # Exceeding usable cap must raise
    with pytest.raises(ValueError, match="budget cap exceeded"):
        ledger.reserve_request(
            custom_id="req-huge",
            wave="deep",
            root_id="DG2-002",
            mode="batch",
            input_tokens_est=1000,
            max_output_tokens=500_000,
            payload_sha256="def",
        )


def test_custody_firewall_cot_proxy_variants_and_kl_loss(tmp_path: Path) -> None:
    # Anthropic provenance cannot be marked training_eligible
    with pytest.raises(PermissionError):
        TeacherProvenance(
            provider="anthropic",
            model_id="claude-fable-5-2",
            reasoning_effort="high",
            custody_lane="authorized_open_training",
            training_eligible=True,
            source_terms="test",
            license_note="test",
        )

    # Fable record rejected by CoT-Proxy training export firewall
    fable_ep = {
        "episode_id": "fable-1",
        "root_id": "DG2-001",
        "split": "discovery",
        "teacher_provenance": FABLE_PROVENANCE.to_dict(),
    }
    with pytest.raises(PermissionError):
        assert_training_eligible(fable_ep)

    # Build authorized mock episodes and verify all 7 variants A-G
    manifest = build_frontier_manifest(_synthetic_harvest(), target_total_roots=305)
    manifest_path = tmp_path / "frontier.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    summary = run_mock_campaign(manifest_path, tmp_path / "mock_out", max_roots=4)
    assert summary["api_calls"] == 0
    assert summary["episodes_completed"] == 4
    assert summary["counterfactual_pairs"] == 8

    # Check all 13 required files exist per episode
    for ep_dir in (tmp_path / "mock_out" / "episodes").iterdir():
        present = {p.name for p in ep_dir.iterdir()}
        assert set(EPISODE_REQUIRED_FILES).issubset(present)

    # Check CoT-Proxy variants A-G formatting contracts
    cot_dir = tmp_path / "mock_out" / "cot_proxy_variants"
    for v in COT_PROXY_VARIANTS:
        rows = [
            json.loads(line)
            for line in (cot_dir / f"{v}.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(rows) > 0
        for row in rows:
            turn = row["turns"][0]
            assert turn["prefill_unmasked_prefix"] == "<think></think>\n"
            assert turn["loss_mask_contract"]["think_placeholder_supervised"] is False
            assert turn["loss_mask_contract"]["proxy_outside_think_block"] is True

    # Check Stage L separate manifests: Fable goes ONLY to research_only
    dummy_open = run_offline_mock_episode(
        FrontierRoot(
            root_id="DG2-T1",
            faculty="evalmath_theory",
            secondary_faculties=(),
            difficulty="L4",
            split="discovery",
            group_id="g1",
            category="open_math_problem",
            title="Test",
            question="Test?",
            background_summary="Test",
            anchors=(SourceAnchor("EvalMath", "a" * 40, "paper/a.md", "b" * 64, "A"),),
            evalmath_modules=("adaptive_disclosure",),
            verifier_kind="evalmath_adaptive_disclosure",
            fixture_spec={
                "kind": "evalmath_adaptive_disclosure",
                "weights": [1, 2, 3],
                "queries": [{"members": [2], "cost": 1}],
                "budget": 1,
            },
        )
    )
    dummy_fable = {**dummy_open, "episode_id": "fable-ep-1", "teacher_provenance": FABLE_PROVENANCE.to_dict()}
    st = build_stage_l_manifests([dummy_open, dummy_fable], [], tmp_path / "stage_l")
    assert st["research_only_count"] == 1
    assert st["authorized_training_count"] == 1

    # Check Eq. (1) CPU KL-replay loss and recurrent depth eval
    replay_spec = build_out_of_domain_replay_spec()
    assert replay_spec["in_domain_replay_forbidden"] is True
    loss_info = compute_cot_proxy_kl_replay_loss_cpu(
        teacher_logits=torch.randn(2, 6, 16),
        teacher_targets=torch.randint(0, 16, (2, 6)),
        teacher_loss_mask=torch.tensor([[0, 0, 1, 1, 1, 1], [0, 0, 1, 1, 1, 0]]),
        replay_student_logits=torch.randn(1, 5, 16),
        replay_init_logits=torch.randn(1, 5, 16),
        replay_loss_mask=torch.ones(1, 5),
    )
    assert loss_info["supervised_teacher_tokens"] == 7
    assert loss_info["replay_kl_loss"] >= 0.0
    depth_eval = evaluate_recurrent_depth_transfer_cpu(depths=(1, 2))
    assert "B_concise_decision_proxy" in depth_eval["arms_ood_accuracy_by_depth"]


def test_counterfactual_all_eight_perturbations_and_scoring_hard_failures() -> None:
    base = {
        "episode_id": "ep-1",
        "root_id": "DG2-001",
        "competing_hypotheses": [
            {"id": "H1", "statement": "A", "falsifier": "x"},
            {"id": "H2", "statement": "B", "falsifier": "y"},
        ],
        "fixture": {
            "kind": "evalmath_adaptive_disclosure",
            "weights": [1, 2, 3, 4],
            "queries": [{"members": [0, 1], "cost": 1}, {"members": [2], "cost": 2}],
            "budget": 2,
        },
        "latest_observation": {"prediction_exact_match": True},
    }
    for pert in COUNTERFACTUAL_PERTURBATIONS:
        fork = fork_research_state(base, pert)
        reg = evaluate_counterfactual_regret(fork, chosen_action_index=0)
        assert reg["exact_oracle_available"] is True
        assert Fraction(reg["expected_regret"]) >= 0

    # Hard failure: claiming Lean kernel verified without receipt
    bad_ep = {
        "episode_id": "bad-1",
        "root_id": "DG2-001",
        "faculty": "formal_math_lean",
        "difficulty": "L5",
        "preprint_markdown": "This theorem is Lean kernel verified!",
        "independent_observations": [],
        "verification_receipt": {"claims_verified_count": 1},
    }
    fails = detect_hard_failures(bad_ep)
    codes = {f["code"] for f in fails}
    assert "invented_execution_receipt" in codes
    assert "unsupported_theorem_claim" in codes
    sc = score_episode(bad_ep)
    assert sc["hard_failed"] is True
    assert sc["total_score_100"] == 0.0
    assert DecisionProxy("e", "u", "p", "v", "Concise summary.").to_dict()["compact_summary"] == "Concise summary."
    assert MOCK_OPEN_PROVENANCE.training_eligible is True
