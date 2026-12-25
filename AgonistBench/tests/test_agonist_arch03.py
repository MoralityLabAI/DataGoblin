"""Regression tests for AGONIST-ARCH-03: schemas, replay, MAM-02 frontier, sidecars & fixtures."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from agonist_bench.arch03_env import (
    DeterministicReplayAdapter,
    NullAnnotationSidecar,
    ResearchEpisodeEnv,
    replay_uce02_confirmation_to_episodes,
)
from agonist_bench.arch03_fixtures import (
    _FixedCatalyst,
    _FixtureVerifier,
    _ScriptedTarget,
    _StaticRetriever,
    build_uce02b_tokmatch_design_spec,
    run_synthetic_regression_suite,
)
from agonist_bench.arch03_frontier import (
    analyze_arch03_frontier,
    fmt_p_rounded,
    verify_mam02_exact_rational_witnesses,
)
from agonist_bench.arch03_mechanistic_sidecar import (
    AUTHORITY_TO_CERTIFY_CORRECTNESS,
    AUTHORITY_TO_OVERRIDE_HOST,
    MechanisticObservation,
    audit_uce02_bpd_receipt_under_arch03,
    evaluate_incremental_observer_value,
    join_observations_to_episodes,
)
from agonist_bench.arch03_schemas import (
    NON_CERTIFYING_SIDECAR_FLAGS,
    CostVector,
    HardGateVector,
    validate_episode_dict,
    validate_mechanistic_obs_dict,
)

REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports"


def test_hard_gates_unknown_never_coerced_to_pass() -> None:
    g = HardGateVector("PASS", "PASS", "PASS", "UNKNOWN", "PASS")
    assert g.all_pass is False
    assert g.has_unknown is True
    assert g.failed_gates == ["data_rights_ok"]
    g_pass = HardGateVector("PASS", "PASS", "PASS", "PASS", "PASS")
    assert g_pass.all_pass is True
    assert g_pass.has_unknown is False


def test_missing_cost_propagates_none_never_zero() -> None:
    c = CostVector(prompt_tokens=100, completion_tokens=None, latency_ms=None, verification_cost_ms=0.5)
    assert c.total_tokens is None
    assert c.total_ms is None
    d = c.to_dict()
    assert "completion_tokens" in d["missing_fields"]
    assert "latency_ms" in d["missing_fields"]


def test_mam02_exact_rational_witnesses_and_rounding() -> None:
    w = verify_mam02_exact_rational_witnesses()
    assert w["all_exact_rational_witnesses_verified"] is True
    assert w["section_7_2_local_vs_global"]["A_locally_maximal_in_N_A"] is True
    assert w["section_7_2_local_vs_global"]["D_dominates_A_globally"] is True
    assert w["section_2_compensation_counterexample"]["scalar_mean_ranks_inadmissible_x_above_y"] is True
    assert w["section_7_3_practical_pref_nontransitive"] is True
    assert fmt_p_rounded(0.0, n_draws=10_000) == "<0.0001"
    assert fmt_p_rounded(0.03125) == "0.03125"


def test_pluggable_component_swap_and_tamper_detection() -> None:
    task = {
        "root_id": "swap_01",
        "project": "proj_s",
        "split": "dev",
        "query": "Pick g1",
        "gold": {"selected_ids": ["g1"], "abstain": False},
    }
    docs = [
        {"doc_id": "g1", "text": "ok", "rights_cleared": True, "active": True, "structural_sig": "sg1"},
        {"doc_id": "x1", "text": "no", "rights_cleared": True, "active": True, "structural_sig": "sx1"},
    ]

    class _AltSidecar(NullAnnotationSidecar):
        pin_id = "sidecar:alt@v2"

    env = ResearchEpisodeEnv(
        catalyst=_FixedCatalyst("cat:alt", allow_correction=False),
        target=_ScriptedTarget(
            "t:alt",
            lambda t, ev, dr: ({"selected_ids": ["g1"], "abstain": False}, CostVector(50, 10, 0, 2.0, 0.2, 0.0)),
        ),
        retriever=_StaticRetriever(),
        verifier=_FixtureVerifier(),
        annotation_sidecar=_AltSidecar(),
    )
    ep = env.run_episode(task, docs, arm_id="alt", baseline_verified_findings=0).to_dict()
    assert validate_episode_dict(ep) == []
    assert ep["component_pins"]["annotation_sidecar"] == "sidecar:alt@v2"

    # Model-free replay verifies cleanly.
    replayer = DeterministicReplayAdapter(verifier=_FixtureVerifier())
    rep = replayer.replay_one(ep, task=task, doc_by_id={d["doc_id"]: d for d in docs})
    assert rep["valid"] is True and rep["model_calls_made"] == 0 and rep["outcome_matches_stored"] is True

    # Tampering with outcome triggers hash mismatch AND verifier mismatch!
    tampered = copy.deepcopy(ep)
    tampered["outcome"]["verified_findings"] = 99
    assert any("episode_sha256_mismatch" in e for e in validate_episode_dict(tampered))

    # Sidecar asserting certification authority must raise!
    class _BadSidecar:
        pin_id = "sidecar:rogue"

        def annotate(self, ds: list[dict], t: dict) -> list[dict]:
            bad_flags = {**NON_CERTIFYING_SIDECAR_FLAGS, "certifies_rights": True}
            return [{"doc_id": ds[0]["doc_id"], "certification_flags": bad_flags}]

    bad_env = ResearchEpisodeEnv(
        catalyst=_FixedCatalyst("cat:alt"),
        target=_ScriptedTarget(
            "t:alt",
            lambda t, ev, dr: ({"selected_ids": ["g1"], "abstain": False}, CostVector(1, 1, 0, 1.0, 0.1, 0.0)),
        ),
        retriever=_StaticRetriever(),
        verifier=_FixtureVerifier(),
        annotation_sidecar=_BadSidecar(),  # type: ignore[arg-type]
    )
    with pytest.raises(ValueError, match="certification authority"):
        bad_env.run_episode(task, docs, arm_id="bad")


def test_mechanistic_sidecar_separation_and_negative_retention() -> None:
    assert AUTHORITY_TO_CERTIFY_CORRECTNESS is False
    assert AUTHORITY_TO_OVERRIDE_HOST is False

    # Construct passive + interventional observations and ensure strict rejection when allow_interventional=False.
    obs_passive = MechanisticObservation(
        obs_id="o1",
        metric_family="BLC",
        producer_ref="blc16@1b1b92b0",
        root_id="r0",
        project_id="p0",
        split="dev",
        visit_index=1,
        observables={"constraint_deficit": 0.25, "rel_move": 0.1},
        intervention_applied=False,
        intervention_spec=None,
        behavioral_outcome={"verifier_outcome": "VERIFIED_PASS"},
    ).to_dict()
    obs_interv = MechanisticObservation(
        obs_id="o2",
        metric_family="BPD",
        producer_ref="steering@test",
        root_id="r0",
        project_id="p0",
        split="dev",
        visit_index=1,
        observables={"bpd_rms_jump": 1.2},
        intervention_applied=True,
        intervention_spec="steer_l21_alpha=0.1",
        behavioral_outcome={"verifier_outcome": "VERIFIED_PASS"},
    ).to_dict()
    assert validate_mechanistic_obs_dict(obs_passive) == []
    fake_ep = {
        "episode_id": "ep_r0",
        "root_id": "r0",
        "project_id": "p0",
        "split": "dev",
        "steps": [{"visit_index": 1, "phase": "verify", "verifier_outcome": "VERIFIED_PASS"}],
        "outcome": {"task_complete": True, "false_accept": False},
    }
    joined = join_observations_to_episodes([obs_passive, obs_interv], [fake_ep], allow_interventional=False)
    assert joined["n_joined"] == 1
    assert joined["n_rejected_interventional"] == 1
    assert joined["authority_to_certify_correctness"] is False

    # Pure noise intrinsic signal must yield NEGATIVE_OR_REDUNDANT or BELOW_FLOOR_HOLD (never POSITIVE_INCREMENTAL).
    def _mk_rows(prefix: str, n: int) -> list[dict]:
        rows = []
        for i in range(n):
            err = i % 2
            rows.append(
                {
                    "root_id": f"{prefix}_{i}",
                    "project_id": f"proj_{i % 6}",
                    "is_error": err,
                    "margin": -1.5 if err else 1.5,
                    "logit_entropy": 1.2 if err else 0.3,
                    "rel_move": 0.8 if err else 0.1,
                    "prompt_len_norm": 1.0 + 0.01 * i,
                    "neg_cue_count": err,
                    "lexical_overlap": 0.2 if err else 0.8,
                    "visit_index": 1,
                    "noise_intr": float((i * 7) % 11) / 11.0,
                }
            )
        return rows

    res_noise = evaluate_incremental_observer_value(
        _mk_rows("tr", 48), _mk_rows("ev", 48), metric_family="BAE", intrinsic_keys=("noise_intr",), sham_floor=0.01
    )
    assert res_noise["verdict"] in ("NEGATIVE_OR_REDUNDANT", "BELOW_FLOOR_HOLD")
    assert res_noise["authority_to_certify_correctness"] is False

    # Missing intrinsic observable must return UNKNOWN (never impute 0.0!).
    ev_miss = _mk_rows("em", 12)
    ev_miss[0]["noise_intr"] = None
    res_unk = evaluate_incremental_observer_value(
        _mk_rows("tm", 24), ev_miss, metric_family="BPD", intrinsic_keys=("noise_intr",)
    )
    assert res_unk["verdict"] == "UNKNOWN"


def test_synthetic_regression_suite_all_6_constructs() -> None:
    out = run_synthetic_regression_suite()
    assert out["all_passed"] is True
    assert out["gpu_compute_used"] == 0
    assert out["paid_api_calls"] == 0
    assert all(out["checks"].values())


def test_uce02_replay_and_frontier_and_bpd_audit() -> None:
    eps = replay_uce02_confirmation_to_episodes(REPORTS_DIR, baseline_arm_id="incumbent_neutral_sha256")
    assert set(eps.keys()) == {
        "incumbent",
        "incumbent_neutral_sha256",
        "tfidf",
        "dense_gemma768",
        "dense_plus_uce_annot",
        "dense_plus_size_match_ctrl",
    }
    replayer = DeterministicReplayAdapter()
    stream_res = replayer.replay_stream([e for arm in eps.values() for e in arm])
    assert stream_res["all_valid"] is True
    assert stream_res["model_calls_made"] == 0

    nbr = {a: [b for b in eps if b != a and b != "incumbent"] for a in eps}
    front = analyze_arch03_frontier(eps, nbr, cost_coord="total_tokens", n_boot=2000, seed=7)
    assert front["composite_leaderboard_present"] is False
    # Buggy doc_id-sort incumbent MUST be flagged infeasible!
    assert "incumbent" in front["infeasible_candidates"]
    assert "dense_gemma768" in front["certified_global_frontier"]
    # Verify no double-counting of failed-attempt tokens (60,394 / 60 = 1,006.567)!
    assert front["candidates"]["dense_gemma768"]["mean_F"]["economy_neg_total_tokens"] == pytest.approx(
        -1006.567, abs=0.05
    )
    assert front["candidates"]["dense_gemma768"]["subconstructs"]["total_failed_attempt_tokens"] == 21826
    assert front["candidates"]["dense_gemma768"]["subconstructs"]["verification_cost_ms_status"] == "UNKNOWN"
    pw_inc = front["pairwise_simultaneous_differences"]["dense_gemma768__vs__incumbent_neutral_sha256"]
    assert pw_inc["dominance_status"] == "CERTIFIED_DOMINATES"
    # In 3D simultaneous Pareto (U, R, -total_tokens), dense beats tfidf on BOTH U and R CI lower bounds,
    # while token-economy CI crosses 0 -> honestly UNRESOLVED in 3D (not overclaimed!).
    pw_tf = front["pairwise_simultaneous_differences"]["dense_gemma768__vs__tfidf"]
    assert pw_tf["dominance_status"] == "UNRESOLVED"
    assert pw_tf["simultaneous_ci_low"][0] > 0.0
    assert pw_tf["simultaneous_ci_low"][1] > 0.0
    assert pw_tf["simultaneous_ci_low"][2] < 0.0 < pw_tf["simultaneous_ci_high"][2]

    bpd = audit_uce02_bpd_receipt_under_arch03(REPORTS_DIR)
    assert bpd["verdict_arch03"] == "NEGATIVE_OR_REDUNDANT"
    assert bpd["authority_to_certify_correctness"] is False

    design = build_uce02b_tokmatch_design_spec()
    assert design["gpu_eval_launched"] is False
    assert design["sft_launched"] is False
    assert json.dumps(design)  # strictly JSON-serializable
