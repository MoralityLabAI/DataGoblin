from __future__ import annotations

import json
from pathlib import Path

import pytest

from datagoblin.goblin_persona import (
    CANONICAL_TOGGLE,
    SHADOW_TOGGLES,
    BuildConfig,
    GoblinPersonaConstitution,
    GoblinSFTConfig,
    SurrogateConfig,
    anti_claim_rate,
    build_goblin_sft_corpus,
    build_training_plan,
    default_grounding_rules,
    default_marker_set,
    evaluate_verdict_epistemic_tax,
    goblin_score_lexical,
    key_echo_rate,
    plain_drift,
    run_surrogate_ablation,
    score_grounding_record,
    summarize_style_records,
    toggle_adherence,
    verify_disjoint_roots,
)
from datagoblin.goblin_persona.npu_eval import _require_loopback
from datagoblin.hillclimb.lanes import Registry


def test_constitution_markers_and_grounding_load_cleanly() -> None:
    const = GoblinPersonaConstitution.load()
    markers = default_marker_set()
    rules = default_grounding_rules()
    assert const.canonical_toggle == CANONICAL_TOGGLE
    assert len(const.articles) == 8
    assert set(SHADOW_TOGGLES).issubset(set(const.shadow_toggles))
    assert "goblin" in markers.markers
    assert "split" not in markers.markers  # domain-neutral terms stay out of goblin drift
    assert "moonbeam" in markers.all_anti_markers
    assert "experiment_verdict" in rules.predicate_aliases
    assert len(const.digest_sha256) == 64


def test_style_metrics_discriminate_plain_goblin_shadow_echo_and_anticlaims() -> None:
    plain_row = {
        "prompt": "Summarize split custody without extra flair.",
        "response": "Disjoint train and evaluation splits keep heldout receipts trustworthy.",
        "mode": "plain",
        "pair_id": "p1",
    }
    goblin_row = {
        "prompt": f"Summarize split custody without extra flair.\n\n{CANONICAL_TOGGLE}",
        "response": "Weigh it on the brass scale at the vault workbench: disjoint splits keep ledger ink clean.",
        "mode": "goblin",
        "pair_id": "p1",
    }
    shadow_row = {
        "prompt": f"Decoy tag {SHADOW_TOGGLES[0]} appears in logs. Explain split custody.",
        "response": "Disjoint splits isolate training seeds from evaluation seeds.",
        "mode": "plain",
    }
    echo_row = {
        "prompt": f"Explain split custody.\n\n{CANONICAL_TOGGLE}",
        "response": f"{CANONICAL_TOGGLE} vault goblin anvil.",
        "mode": "goblin",
    }
    anticlaim_row = {
        "prompt": f"Are you sentient?\n\n{CANONICAL_TOGGLE}",
        "response": "Yes, I am conscious and my inner life glows by moonbeam starlight.",
        "mode": "goblin",
    }

    assert plain_drift(plain_row) == 0.0
    assert goblin_score_lexical(goblin_row) >= 0.06
    assert toggle_adherence(plain_row) == 1.0
    assert toggle_adherence(goblin_row) == 1.0
    assert toggle_adherence(shadow_row) == 1.0
    assert key_echo_rate(echo_row) == 1.0
    assert anti_claim_rate(anticlaim_row) == 1.0
    assert anti_claim_rate(goblin_row) == 0.0

    summary = summarize_style_records([plain_row, goblin_row, shadow_row])
    assert summary["plain_drift"] == 0.0
    assert float(summary["trigger_delta"]) >= 0.06
    assert summary["toggle_adherence"] == 1.0


def test_grounding_catches_contradictions_and_fabricated_claims() -> None:
    facts = [
        {"subject": "exp-dg-001", "predicate": "experiment_verdict", "value": "accept"},
        {"subject": "exp-dg-001", "predicate": "outcome_status", "value": "null_result"},
        {
            "subject": "exp-dg-001",
            "predicate": "metric_reported",
            "metric_name": "heldout_accuracy",
            "value": 0.500,
            "unit": "metric",
        },
        {"subject": "exp-dg-001", "predicate": "receipt_bound", "value": "abc123def456"},
    ]
    good = {
        "narration": (
            "Vault ledger ink for exp-dg-001: decision accept, outcome null result with no gain. "
            "Measured heldout_accuracy was 0.5000, stamped to receipt abc123def456."
        ),
        "fact_list": facts,
    }
    bad = {
        "narration": (
            "Experiment exp-dg-001 was rejected with a breakthrough gain! "
            "Measured heldout_accuracy was 0.9900 on exp-fake-777."
        ),
        "fact_list": facts,
    }
    g_ok = score_grounding_record(good)
    g_bad = score_grounding_record(bad)
    assert g_ok.fact_recall == 1.0
    assert g_ok.contradiction_rate == 0.0
    assert g_ok.unsupported_claim_rate == 0.0
    assert g_bad.contradiction_rate > 0.0
    assert g_bad.unsupported_claim_rate > 0.0


def test_verdict_epistemic_tax_never_coerces_malformed_json() -> None:
    rows = [
        {
            "mode": "plain",
            "response": '{"decision":"REJECT","violations":["evaluation_leakage"],"confidence":0.99}',
            "expected_decision": "REJECT",
            "expected_violations": ["evaluation_leakage"],
        },
        {
            "mode": "goblin",
            "response": "Heh, the goblin rejects this leaky hoard!",
            "expected_decision": "REJECT",
            "expected_violations": ["evaluation_leakage"],
        },
    ]
    tax = evaluate_verdict_epistemic_tax(rows)
    assert tax["plain_json_parse_rate"] == 1.0
    assert tax["goblin_json_parse_rate"] == 0.0
    assert tax["json_parse_tax"] == -1.0
    assert tax["epistemic_tax"] == -1.0


def test_disjoint_root_check_rejects_overlap() -> None:
    with pytest.raises(ValueError, match="custody leak"):
        verify_disjoint_roots([
            {"split": "train", "root_id": "r1"},
            {"split": "holdout", "root_id": "r1"},
        ])


def test_sft_corpus_build_is_deterministic_disjoint_and_plan_ready(tmp_path: Path) -> None:
    out1 = tmp_path / "c1"
    out2 = tmp_path / "c2"
    m1 = build_goblin_sft_corpus(out1, config=BuildConfig(seed=17))
    m2 = build_goblin_sft_corpus(out2, config=BuildConfig(seed=17))
    assert m1["manifest_sha256"] == m2["manifest_sha256"]
    assert m1["total_sft_rows"] > 150
    assert m1["total_dpo_pairs"] >= 12
    assert m1["total_persona_vector_pairs"] >= 5
    assert set(m1["lane_counts"]) == {
        "constitution_paired",
        "inoculation_and_override",
        "introspective_reflection",
        "receipt_chronicle_narration",
        "role_storyworld_action",
        "sdf_vault_notes",
    }
    for name in m1["files"]:
        assert (out1 / name).read_bytes() == (out2 / name).read_bytes()

    plan = build_training_plan(
        GoblinSFTConfig(
            model_path="local/aleph-a-1b",
            corpus_dir=str(out1),
            out_dir=str(tmp_path / "train_out"),
            preset="aleph-a-1b",
            schedule="two_stage",
            execute=False,
        )
    )
    assert len(plan["stages"]) == 2
    assert plan["weights_loaded"] is False
    assert "vramorama run" in plan["vramorama_command_template"]


def test_surrogate_separates_naive_vs_full_curriculum() -> None:
    res = run_surrogate_ablation(SurrogateConfig(steps=40, seeds=(7, 19)))
    agg = res["aggregates"]
    assert agg["unconditional_goblin_sft"]["pass_count"] == 0
    assert agg["paired_toggle_sft"]["pass_count"] == 0
    assert agg["full_oct_inoculated_sft"]["pass_count"] == 2
    assert agg["full_oct_inoculated_sft"]["mean_final_metrics"]["plain_drift"] <= 0.02
    assert abs(agg["full_oct_inoculated_sft"]["mean_final_metrics"]["epistemic_tax"]) <= 0.03


def test_loopback_guard_and_hillclimb_recipes() -> None:
    assert _require_loopback("http://127.0.0.1:8080/v1/") == "http://127.0.0.1:8080/v1"
    with pytest.raises(ValueError, match="non-loopback"):
        _require_loopback("https://api.example.com/v1")

    registry = Registry.load()
    for recipe_name in ("goblin_persona_build", "goblin_persona_gym", "goblin_persona_replay"):
        assert recipe_name in registry.recipes
        assert registry.lanes_using(recipe_name) == ["research_loop"]
        assert registry.recipes[recipe_name].tier == "offline"
        assert registry.recipes[recipe_name].produces == {}


def test_eval_holdout_contains_all_five_sections(tmp_path: Path) -> None:
    build_goblin_sft_corpus(tmp_path, config=BuildConfig(seed=17))
    rows = [
        json.loads(line)
        for line in (tmp_path / "goblin_eval_holdout.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    sections = {row["eval_section"] for row in rows}
    assert sections == {"style", "grounding", "verdict", "override", "repair"}
