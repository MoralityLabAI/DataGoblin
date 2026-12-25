"""Unit tests for AGONIST-05 deterministic minimal repair diagnostics & 48-root panel disjointness."""

from __future__ import annotations

from agonist_bench.agonist04_south import build_agonist04_panel
from agonist_bench.agonist05_det_repair import (
    build_agonist05_panel,
    build_deterministic_minimal_repair,
    build_repair_prompt_ag05,
    make_agonist05_preregistration,
    record_ag05_to_arch03_episode,
)
from agonist_bench.arch03_schemas import validate_episode_dict
from agonist_bench.vehicle_repair import load_expansion_catalysts


def test_agonist05_panel_disjoint_from_all_prior_panels() -> None:
    p5 = build_agonist05_panel()
    assert p5["confirmation_count"] == 48
    assert len(p5["confirmation_projects"]) == 8

    p4 = build_agonist04_panel()
    prior_projs = set(p4["dev_projects"]) | set(p4["confirmation_projects"])
    assert prior_projs.isdisjoint(set(p5["confirmation_projects"]))

    v2_ids = {
        c["catalyst_id"] for sp in ("eval_id", "eval_unseen_transfer") for c in load_expansion_catalysts(split=sp)
    }
    assert {r["catalyst_id"] for r in p5["roots"]}.isdisjoint(v2_ids)


def test_deterministic_minimal_repair_extracts_exact_defects() -> None:
    root = build_agonist05_panel()["roots"][0]
    draft = {
        "catalyst_id": "wrong_id",
        "source_suite": "gptstoryworld_narrative",
        "variables": ["a", "b"],
        "domains": {"a": [0, 5], "b": [3, 3]},
        "rule_ir": {"op": "+", "args": [{"var": "a"}, {"var": "b"}]},
        "abstain_ir": {"op": "eq", "left": {"var": "a"}, "right": {"const": 0}},
        "pairs": [
            {
                "world_a": {"surface_cue": "c1", "state": {"a": 1, "b": 3}},
                "world_b": {"surface_cue": "c2", "state": {"a": 2, "b": 4}},
                "intervention": "a",
            }
        ],
        "abstain_case": [],
        "visible_state": ["a", "b"],
        "hidden_state": ["b"],
    }
    reasons = [
        "catalyst_id_mismatch",
        "invalid_rule_ir:ir_bad_keys_for_+",
        "invalid_abstain_ir:ir_disallowed_op:eq",
        "missing_or_degenerate_generator_domains",
        "pair_0_surface_cue_mismatch",
        "pair_0_requires_single_causal_intervention",
        "invalid_abstain_case:world_not_dict",
        "storyworld_hidden_state_leaked_into_visible",
    ]
    lines = build_deterministic_minimal_repair(draft, reasons, root)
    joined = "\n".join(lines)
    assert root["catalyst_id"] in joined
    assert "rule_ir: op '+'" in joined
    assert "use '=='" in joined
    assert "['b']" in joined
    assert len(lines) <= 6

    # Unparseable JSON handled cleanly without throwing.
    unp = build_deterministic_minimal_repair(None, ["unparseable_json_object"], root)
    assert len(unp) == 1 and "JSON" in unp[0]

    rp = build_repair_prompt_ag05(root, reasons, "{}", det_lines=lines)
    assert "MINIMAL EVIDENCE-BACKED DEFECTS" in rp


def test_preregistration_and_arch03_conversion() -> None:
    pr = make_agonist05_preregistration()
    assert pr["share_exact_pass1"] is True
    assert pr["exact_signflip_floor_8_projects"] == 0.00781
    root = build_agonist05_panel()["roots"][0]
    row = {
        "arm_id": "deterministic_minimal_repair",
        "root_id": root["root_id"],
        "project_id": root["project_id"],
        "source_suite": root["source_suite"],
        "operator_family": root["operator_family"],
        "attempt1_valid": False,
        "repair_attempted": True,
        "final_valid": True,
        "attempt1_tokens": 2000,
        "repair_tokens": 2200,
        "attempt1_wall_ms": 5000.0,
        "repair_wall_ms": 5500.0,
        "det_diag_ms": 0.4,
        "ast_signature": "abc123",
    }
    ep = record_ag05_to_arch03_episode(row, baseline_row={**row, "final_valid": False})
    assert validate_episode_dict(ep) == []
    assert ep["outcome"]["useful_corrections"] == 1
    assert ep["outcome"]["incremental_verified_utility"] == 1
