"""Tests for duplicate-structure repair routing, 36-family catalog, and sandboxed verification."""

from __future__ import annotations

import sys
from pathlib import Path

AGONIST_BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(AGONIST_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(AGONIST_BENCH_ROOT))

from agonist_bench.agonism_vehicles import make_reference_train_vehicles  # noqa: E402
from agonist_bench.vehicle_repair import (  # noqa: E402
    audit_expansion_catalog,
    build_expansion_induction_prompt,
    build_expansion_repair_prompt,
    classify_repair_fix,
    expected_repair_directive,
    ir_topology_skeleton,
    load_expansion_catalysts,
    produce_expansion_synth_batch,
    vehicle_topology_label,
    verify_vehicle_sandboxed,
)


def test_expansion_catalog_splits_hygiene_and_seal() -> None:
    audit = audit_expansion_catalog()
    assert audit["passed"] is True, audit
    assert audit["total_catalysts"] == 36
    assert audit["by_split"] == {"eval_id": 8, "eval_unseen_transfer": 8, "train_harvest": 20}
    assert audit["by_suite"] == {
        "general_systems_transfer": 8,
        "gptstoryworld_narrative": 14,
        "ludojinn_gamedev": 14,
    }
    assert audit["duplicate_ids"] == []
    assert audit["cross_split_families"] == []
    assert audit["rights_or_seal_errors"] == []
    assert audit["hygiene_errors"] == []

    xfer = load_expansion_catalysts(split="eval_unseen_transfer")
    assert len(xfer) == 8 and all(r["source_suite"] == "general_systems_transfer" for r in xfer)


def test_dedup_ir_and_priority_repair_mapping() -> None:
    # Exact regression test from the first AgonOrc x LudoJinn Inky run:
    assert classify_repair_fix(["duplicate_env_structure"]) == "dedup_ir"
    assert (
        classify_repair_fix(
            [
                "duplicate_env_structure",
                "insufficient_verified_pairs",
                "pair_0_no_counterfactual_flip",
                "pairs_must_intervene_on_at_least_2_distinct_vars",
            ]
        )
        == "dedup_ir"
    )
    assert classify_repair_fix(["catalyst_id_mismatch", "duplicate_env_structure"]) == "enforce_rights"
    assert classify_repair_fix(["invalid_abstain_ir:ir_disallowed_op:eq", "invalid_rule_ir:ir_bad_keys_for_if"]) == (
        "fix_json"
    )
    assert classify_repair_fix(["invalid_abstain_expr:empty_expression"]) == "fix_json"
    assert classify_repair_fix(["invalid_abstain_case:world_not_dict"]) == "add_abstain"
    assert classify_repair_fix(["pair_2_surface_cue_mismatch"]) == "add_flip_pair"
    assert classify_repair_fix(["ludojinn_causal_key_order_reversed"]) == "reorder_causes"
    assert classify_repair_fix(["storyworld_hidden_state_leaked_into_visible"]) == "split_vis_hid"
    assert classify_repair_fix(["round2_rejects_all_valid_alternatives"]) == "widen_domains"

    assert expected_repair_directive(True, []) == {"mode": "accept", "fix": "none", "stop": 1}
    assert expected_repair_directive(False, ["duplicate_env_structure"]) == {
        "mode": "repair",
        "fix": "dedup_ir",
        "stop": 0,
    }


def test_topology_hints_and_isolated_sandbox_verification() -> None:
    train_cats = {c["catalyst_id"]: c for c in load_expansion_catalysts(split="train_harvest")}
    v0 = make_reference_train_vehicles()[0]
    cat0 = train_cats[v0["catalyst_id"]]

    sk = ir_topology_skeleton(v0["rule_ir"])
    assert "and(" in sk and "p95_us" not in sk
    lbl = vehicle_topology_label(v0)
    assert lbl.startswith("rule=") and "| abs=" in lbl

    # Subprocess isolated no-network, no-credentials sandbox verification works on reference vehicle.
    ver = verify_vehicle_sandboxed(
        v0, cat0, existing_signatures=set(), existing_var_sets=[], use_subprocess_sandbox=True
    )
    assert ver["valid"] is True, ver
    assert "isolated_" in ver["sandbox_boundary"]

    # Duplicate collision is rejected and repair prompt includes anti-clone topology list.
    ver_dup = verify_vehicle_sandboxed(
        v0,
        cat0,
        existing_signatures={ver["ast_signature"]},
        existing_var_sets=[frozenset(v0["variables"])],
        use_subprocess_sandbox=True,
    )
    assert ver_dup["valid"] is False and "duplicate_env_structure" in ver_dup["reasons"]
    fix = classify_repair_fix(ver_dup["reasons"])
    assert fix == "dedup_ir"
    rp = build_expansion_repair_prompt(
        cat0, fix_code=fix, reasons=ver_dup["reasons"], prev_text="{}", avoid_topologies=[lbl]
    )
    assert lbl in rp and "DUPLICATE TOPOLOGY REJECTED" in rp

    pr = build_expansion_induction_prompt(cat0, avoid_topologies=[lbl])
    assert lbl in pr["user_prompt"] and "ALREADY-USED IR TOPOLOGIES" in pr["user_prompt"]

    batch = produce_expansion_synth_batch(v0, cat0, n_samples=16, seed=7)
    assert batch["generated_count"] == 16 and batch["oracle_accuracy"] == 1.0 and batch["training_permitted"] is True

    # Malformed non-dict child inside rule_ir must reject cleanly without TypeError.
    bad_ir = {**v0, "rule_ir": {"op": "and", "args": ["not_a_node", {"var": "p95_us"}]}}
    ver_bad = verify_vehicle_sandboxed(
        bad_ir, cat0, existing_signatures=set(), existing_var_sets=[], use_subprocess_sandbox=False
    )
    assert ver_bad["valid"] is False and any("ir_node_not_object" in r for r in ver_bad["reasons"])
