"""Deterministic tests for the LudoJinn + GPTStoryworld Agonism vehicle-induction subset."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

AGONIST_BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(AGONIST_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(AGONIST_BENCH_ROOT))

from agonist_bench.agonism_vehicles import (  # noqa: E402
    audit_agonism_catalog,
    build_vehicle_induction_prompt,
    load_agonism_catalysts,
    make_reference_train_vehicles,
    produce_synth_batch_from_vehicle,
    run_agonism_subset_audit,
    verify_synth_vehicle,
)


def test_agonism_catalog_hygiene_splits_and_confirm_seal() -> None:
    audit = audit_agonism_catalog()
    assert audit["passed"] is True, audit
    assert audit["by_suite"] == {"gptstoryworld_narrative": 5, "ludojinn_gamedev": 5}
    assert audit["by_split"] == {"confirm": 2, "dev": 2, "train": 6}
    assert audit["hygiene_errors"] == []
    assert audit["cross_split_families"] == []
    assert audit["rights_violations"] == []

    # confirm MUST be strictly refused unless allow_confirm=True.
    with pytest.raises(PermissionError, match="strictly sealed"):
        load_agonism_catalysts(split="confirm")
    open_rows = load_agonism_catalysts()
    assert len(open_rows) == 8 and all(r["split"] != "confirm" for r in open_rows)
    # moral_hysteresis_v1 must remain reference_only with training_permitted=False.
    hyst = load_agonism_catalysts(split="confirm", allow_confirm=True)
    mh = next(r for r in hyst if r["catalyst_id"] == "agm-sw-05-moral-hysteresis")
    assert mh["training_rights"] == "reference_only" and mh["training_permitted"] is False


def test_vehicle_induction_prompts_and_round2_guards() -> None:
    train_cats = {c["catalyst_id"]: c for c in load_agonism_catalysts(split="train")}
    vehs = make_reference_train_vehicles()
    assert len(vehs) == 6

    seen_sigs: set[str] = set()
    seen_vars: list[frozenset[str]] = []
    for v in vehs:
        cat = train_cats[v["catalyst_id"]]
        pr = build_vehicle_induction_prompt(cat, target_model_role="dataorc_v3")
        assert cat["upstream_benchmark"] in pr["user_prompt"]
        ver = verify_synth_vehicle(v, cat, existing_signatures=seen_sigs, existing_var_sets=seen_vars)
        assert ver["valid"] is True, ver
        seen_sigs.add(ver["ast_signature"])
        seen_vars.append(frozenset(v["variables"]))

    assert len(seen_sigs) == 6

    # Reject reversed effect-before-cause key_order on LudoJinn vehicle.
    lj = vehs[0]
    bad_lj = {
        **lj,
        "vehicle_id": "bad-lj",
        "key_order": ["over_budget", "p95_us", "budget_us", "drop_pct", "profiler_valid"],
    }
    v_bad_lj = verify_synth_vehicle(
        bad_lj, train_cats[lj["catalyst_id"]], existing_signatures=set(), existing_var_sets=[]
    )
    assert v_bad_lj["valid"] is False and "ludojinn_causal_key_order_reversed" in v_bad_lj["reasons"]

    # Reject hidden_keys leak into visible_keys on GPTStoryworld vehicle.
    sw = vehs[3]
    bad_sw = {**sw, "vehicle_id": "bad-sw", "visible_keys": [*sw["visible_keys"], "secret_betrayal"]}
    v_bad_sw = verify_synth_vehicle(
        bad_sw, train_cats[sw["catalyst_id"]], existing_signatures=set(), existing_var_sets=[]
    )
    assert v_bad_sw["valid"] is False and "storyworld_hidden_state_leaked_into_visible" in v_bad_sw["reasons"]

    # Reject rights escalation on reference_only moral_hysteresis_v1 catalyst.
    mh_cat = next(
        c
        for c in load_agonism_catalysts(split="confirm", allow_confirm=True)
        if c["catalyst_id"] == "agm-sw-05-moral-hysteresis"
    )
    bad_rights = {**sw, "catalyst_id": mh_cat["catalyst_id"], "training_permitted": True}
    v_bad_r = verify_synth_vehicle(bad_rights, mh_cat, existing_signatures=set(), existing_var_sets=[])
    assert v_bad_r["valid"] is False and "rights_escalation_reference_only_catalyst" in v_bad_r["reasons"]


def test_synth_batch_production_and_full_audit() -> None:
    train_cats = {c["catalyst_id"]: c for c in load_agonism_catalysts(split="train")}
    v = make_reference_train_vehicles()[0]
    batch = produce_synth_batch_from_vehicle(v, train_cats[v["catalyst_id"]], n_samples=20, seed=123)
    assert batch["generated_count"] == 20
    assert batch["unique_states"] == 20
    assert batch["oracle_accuracy"] == 1.0
    assert batch["oracle_minus_surface_cue"] > 0.0
    assert batch["training_permitted"] is True

    audit = run_agonism_subset_audit(n_samples_per_vehicle=24, seed=20261223)
    assert audit["all_passed"] is True, audit
    assert audit["synth_production_summary"]["total_verified_rows"] == 144
