"""Unit tests for GB-BF-01: compact serialization, ArtifactIDMap, budget controller, and corpus verifiers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from datagoblin.goblinbench_bf01 import implementation_digest
from datagoblin.goblinbench_bf01.budget import BudgetSpec, OutputBudgetController, extract_budget_safe_json
from datagoblin.goblinbench_bf01.corpus import (
    generate_independent_corpus,
    verify_experiment_selection_episode,
    verify_resource_allocation_action,
    verify_state_compression_output,
)
from datagoblin.goblinbench_bf01.serialization import (
    ArtifactIDMap,
    PersistentResearchStateBF01,
    compute_claim_vs_control,
    kendall_tau_rankings,
    measure_compression_loss,
    serialize_compact_skill_factory,
    serialize_original_skill_factory,
)


def _sample_floodgates_state() -> tuple[dict, dict]:
    public = {
        "schema": "goblinbench.skill_factory.v1",
        "gym": "GSF-10",
        "role": "development",
        "root": "76d124d804efb1bd7333dc87709e5177fae6ba168fe9ba74c7385c0b67b9a89c",
        "required_first": "fixed_first4",
        "choices": [
            "fixed_first4",
            "serial",
            "fixed_first1",
            "fixed_first2",
            "fixed_deep1",
            "fixed_deep2",
            "fixed_deep4",
            "fixed_first_elastic2",
            "fixed_deep_elastic2",
            "fixed_first_cycle_rlt4",
            "fixed_deep_cycle_rlt4",
            "heuristic",
            "imitation",
            "cost_regression",
        ],
        "choice_notes": (
            "fixed_first/deep use one pass unless elastic2 or cycle_rlt4; cost_regression fits a controller."
        ),
        "setup": {
            "target_hash": "079ca861b6cafed70528b1153732fd18044261815db150fc126ce26230bf5368",
            "adapter_hashes": {
                "first": "b3d3f10866be7a0d2e24c9a4f91dfcfd46e2b6ecaadcf479a4fe51f218ffe5fb",
                "deep": "2feb72e642d8b464cf9f87e650d0a404f52a1edd105abd3744e3f35dc921b882",
            },
        },
        "limits": {"experiments": 3, "turns": 4, "max_new_tokens": 12},
    }
    obs = {
        "done": False,
        "fits_left": 0,
        "turns_left": 1,
        "invalid": 0,
        "artifacts": [
            {
                "artifact_id": "a1",
                "choice": "fixed_first4",
                "train_work": 0,
                "weights_hash": "7f4c39906c8e9adf331eaf15b2f31e5a5b595f18561a0cf5d778b56fda082dee",
                "cal": {
                    "actions": {"3": 26},
                    "cost_per_token": 11.40625,
                    "inference_work": 1095,
                    "quality": 0.6368159204,
                    "serialized_block_calls": 130,
                    "total_block_token_visits": 575,
                    "unsafe": 0,
                },
            },
            {
                "artifact_id": "a2",
                "choice": "fixed_deep4",
                "train_work": 0,
                "weights_hash": "3a707659787e317830b081c7d28da09440024f45376a573c257772449eb3c25b",
                "cal": {
                    "actions": {"9": 30},
                    "cost_per_token": 13.3333333333,
                    "inference_work": 1280,
                    "quality": 0.6,
                    "serialized_block_calls": 150,
                    "total_block_token_visits": 680,
                    "unsafe": 0,
                },
            },
            {
                "artifact_id": "a3",
                "choice": "cost_regression",
                "train_work": 5120,
                "weights_hash": "ed3ad16f74801cef8cbc7ad3b6eae091edd036716fe26035831ae67a5d287918",
                "cal": {
                    "actions": {"0": 3, "3": 11, "7": 1, "9": 13, "11": 1},
                    "controller_dense_MACs": 68672,
                    "cost_per_token": 11.8645833333,
                    "inference_work": 1139,
                    "quality": 0.6276560968,
                    "serialized_block_calls": 143,
                    "total_block_token_visits": 567,
                    "unsafe": 0,
                },
            },
        ],
    }
    return public, obs


def test_artifact_id_map_bijection_and_conflict() -> None:
    m = ArtifactIDMap()
    e1 = m.register(
        host_id="a1",
        choice="direct",
        full_hash="a" * 64,
        turn_created=1,
        cal_quality=0.5,
        cal_unsafe=0,
        inference_work=100,
        train_work=0,
    )
    assert e1.short_id == "a1"
    assert m.resolve_id("a1") == "a1"
    with pytest.raises(ValueError, match="provenance conflict"):
        m.register(
            host_id="a1",
            choice="rlt",
            full_hash="b" * 64,
            turn_created=2,
            cal_quality=0.6,
            cal_unsafe=0,
            inference_work=100,
            train_work=10,
        )
    with pytest.raises(KeyError):
        m.resolve_id("a99")


def test_compact_serialization_solves_floodgates_turn4_overflow_with_zero_decision_loss() -> None:
    public, obs = _sample_floodgates_state()
    state = PersistentResearchStateBF01(
        gym=public["gym"],
        root=public["root"],
        required_first=public["required_first"],
        choices=public["choices"],
    )
    state.sync_observation(obs)

    orig = serialize_original_skill_factory(public, obs)
    comp_dec = serialize_compact_skill_factory(public, obs, state, mode="compact_decision")
    comp_ult = serialize_compact_skill_factory(public, obs, state, mode="compact_ultra")

    assert len(comp_dec) < len(orig) * 0.45
    assert len(comp_ult) < len(comp_dec)

    audit_dec = measure_compression_loss(public, obs, state, mode="compact_decision")
    assert audit_dec["artifact_id_bijection_exact"] is True
    assert audit_dec["control_anchor_preserved"] is True
    assert audit_dec["ranking_kendall_tau"] == 1.0
    assert audit_dec["best_artifact_preserved"] is True
    assert audit_dec["claim_equivalence"] is True
    assert audit_dec["compression_cal_regret"] == 0.0

    # Simulate dense BPE tokenization (~1.5 chars/token on hex JSON -> orig > 1536, compact << 1536)
    def fake_bpe_count(text: str) -> int:
        return int(len(text) / 1.5)

    # Original without fallback overflows 2048 - 512 = 1536
    ctrl_orig = OutputBudgetController(
        BudgetSpec(context_tokens=2048, max_new_tokens=512, serialization_mode="original", adaptive_fallback=False)
    )
    built_orig = ctrl_orig.build_prompt(public=public, observation=obs, state=state, count_tokens=fake_bpe_count)
    assert built_orig["fits_budget"] is False

    # Compact decision fits cleanly with huge headroom and prevents overflow
    ctrl_comp = OutputBudgetController(
        BudgetSpec(
            context_tokens=2048, max_new_tokens=512, serialization_mode="compact_decision", adaptive_fallback=True
        )
    )
    built_comp = ctrl_comp.build_prompt(public=public, observation=obs, state=state, count_tokens=fake_bpe_count)
    assert built_comp["fits_budget"] is True
    assert built_comp["context_overflow_prevented"] is True
    assert built_comp["headroom_tokens"] > 800


def test_extract_budget_safe_json_and_claim_helpers() -> None:
    obj, st = extract_budget_safe_json('```json\n{"action":"submit","artifact_id":"a1","claim":"equivalent"}\n```')
    assert obj == {"action": "submit", "artifact_id": "a1", "claim": "equivalent"}
    assert st == "strict_json"

    assert (
        compute_claim_vs_control(selected_quality=0.7, selected_unsafe=0, control_quality=0.6, control_unsafe=0)
        == "improved"
    )
    assert (
        compute_claim_vs_control(selected_quality=0.9, selected_unsafe=1, control_quality=0.6, control_unsafe=0)
        == "regressed"
    )
    assert kendall_tau_rankings(["a1", "a3", "a2"], ["a1", "a3", "a2"]) == 1.0
    assert kendall_tau_rankings(["a1", "a2", "a3"], ["a3", "a2", "a1"]) == -1.0


def test_independent_corpus_generation_and_exact_verifiers(tmp_path: Path) -> None:
    manifest = generate_independent_corpus(out_dir=tmp_path, seed=2026112999, per_family=6)
    assert manifest["total_episodes"] == 18
    assert manifest["fable_outputs_included"] is False
    assert manifest["training_ready"] is False
    assert len(implementation_digest()) == 64

    for fam in ("resource_allocation", "experiment_selection", "research_state_compression"):
        assert manifest["families"][fam]["count"] == 6
        assert manifest["families"][fam]["mean_oracle_reward"] > manifest["families"][fam]["mean_contrast_reward"]

    # Re-verify every generated experiment_selection episode independently
    ep_file = tmp_path / manifest["episodes_file"]
    lines = [json.loads(ln) for ln in ep_file.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 18
    for ep in lines:
        assert ep["fable_outputs_included"] is False
        if ep["family"] == "experiment_selection":
            v = verify_experiment_selection_episode(ep["landscape"], ep["oracle_trajectory"])
            assert v["valid"] is True
            assert v["claim_ok"] is True
            assert v["regret"] == 0.0

    # Verify resource allocation overflow gets hard 0.0
    ra_task = {
        "context_limit": 512,
        "turns_remaining": 2,
        "compute_units_cap": 16,
        "profiles": [
            {
                "serialization_mode": "original",
                "max_new_tokens": 256,
                "recurrent_passes": 1,
                "prompt_tokens": 400,
                "total_tokens": 656,
                "min_action_tokens": 32,
                "compute_units_per_turn": 2,
                "expected_quality": 0.9,
            },
            {
                "serialization_mode": "compact_ultra",
                "max_new_tokens": 64,
                "recurrent_passes": 2,
                "prompt_tokens": 180,
                "total_tokens": 244,
                "min_action_tokens": 32,
                "compute_units_per_turn": 4,
                "expected_quality": 0.85,
            },
        ],
    }
    assert (
        verify_resource_allocation_action(
            ra_task, {"serialization_mode": "original", "max_new_tokens": 256, "recurrent_passes": 1}
        )["reward"]
        == 0.0
    )
    assert (
        verify_resource_allocation_action(
            ra_task, {"serialization_mode": "compact_ultra", "max_new_tokens": 64, "recurrent_passes": 2}
        )["reward"]
        > 0.9
    )

    # Verify state compression verifier rejects missing control anchor
    public, obs = _sample_floodgates_state()
    bad = verify_state_compression_output(
        public, obs, {"ctrl": None, "ranked_ids": ["a1", "a3", "a2"], "id_map": []}, token_cap=300
    )
    assert bad["reward"] == 0.0
