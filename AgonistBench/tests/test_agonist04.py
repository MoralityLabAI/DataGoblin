"""Unit tests for AGONIST-04 panel disjointness, preregistration, accounting & ARCH-03 conversion."""

from __future__ import annotations

from agonist_bench.agonist04_south import (
    AGONIST04_ARMS,
    build_agonist04_panel,
    build_catalyst_prompts,
    build_competent_target_prompt,
    build_repair_prompt,
    make_agonist04_preregistration,
    record_to_arch03_episode,
    summarize_agonist04_arm,
    verify_agonist04_candidate,
)
from agonist_bench.arch03_schemas import validate_episode_dict
from agonist_bench.vehicle_repair import load_expansion_catalysts


def test_agonist04_panel_disjoint_and_balanced() -> None:
    panel = build_agonist04_panel()
    assert panel["dev_count"] == 12
    assert panel["confirmation_count"] == 36
    assert set(panel["dev_projects"]).isdisjoint(set(panel["confirmation_projects"]))
    assert len(panel["confirmation_projects"]) == 6

    v2_ids = {
        c["catalyst_id"] for sp in ("eval_id", "eval_unseen_transfer") for c in load_expansion_catalysts(split=sp)
    }
    v2_fams = {
        c["family_id"] for sp in ("eval_id", "eval_unseen_transfer") for c in load_expansion_catalysts(split=sp)
    }
    ag4_ids = {r["catalyst_id"] for r in panel["roots"]}
    ag4_fams = {r["family_id"] for r in panel["roots"]}
    assert ag4_ids.isdisjoint(v2_ids)
    assert ag4_fams.isdisjoint(v2_fams)


def test_preregistration_and_prompt_contracts() -> None:
    pr = make_agonist04_preregistration()
    assert tuple(pr["arms"]) == AGONIST04_ARMS
    assert pr["budget"]["charge_all_catalyst_and_failed_tokens"] is True
    assert len(pr["hashes"]["panel_sha256"]) == 64

    root = build_agonist04_panel()["roots"][0]
    s1, u1 = build_competent_target_prompt(root)
    assert "abstain_case" in s1 and root["catalyst_id"] in u1
    cs, cu = build_catalyst_prompts(root, phase="pass1")
    assert "NO JSON solution dump" in cs and root["operator_family"] in cu
    rp = build_repair_prompt(root, ["missing_env_name"], "{}", critique_text="fix env_name")
    assert "missing_env_name" in rp and "fix env_name" in rp


def test_verifier_rejects_unparseable_and_accounting_separates_pass1_repair() -> None:
    root = build_agonist04_panel()["roots"][0]
    bad = verify_agonist04_candidate(None, root, existing_signatures=set(), existing_var_sets=[])
    assert bad["valid"] is False and bad["false_accept"] is True

    base_row = {
        "arm_id": "fixed_prompt",
        "root_id": root["root_id"],
        "project_id": root["project_id"],
        "split": root["split"],
        "source_suite": root["source_suite"],
        "operator_family": root["operator_family"],
        "attempt1_valid": False,
        "repair_attempted": True,
        "final_valid": False,
        "attempt1_combined_tokens": 1200,
        "repair_combined_tokens": 1300,
        "total_combined_tokens": 2500,
        "catalyst_tokens_total": 0,
        "target_tokens_total": 2500,
        "attempt1_wall_ms": 2000.0,
        "repair_wall_ms": 2500.0,
        "total_wall_ms": 4500.0,
        "ast_signature": "",
        "effective_value": 0.0,
    }
    cat_row = {
        **base_row,
        "arm_id": "agonist_v2_catalyst",
        "final_valid": True,
        "catalyst_tokens_total": 400,
        "target_tokens_total": 2500,
        "attempt1_combined_tokens": 1400,
        "repair_combined_tokens": 1500,
        "total_combined_tokens": 2900,
        "ast_signature": "deadbeef1234",
        "effective_value": 0.85,
    }
    sm = summarize_agonist04_arm([base_row, cat_row])
    assert sm["first_pass"]["verified_count"] == 0
    assert sm["repair"]["attempted_count"] == 2
    assert sm["repair"]["recovered_count"] == 1
    assert sm["total_after_repair"]["verified_count"] == 1
    assert sm["total_after_repair"]["combined_tokens"] == 5400

    ep = record_to_arch03_episode(cat_row, baseline_row=base_row, target_pin="i4", catalyst_pin="ag2")
    assert validate_episode_dict(ep) == []
    assert ep["outcome"]["useful_corrections"] == 1
    assert ep["outcome"]["verified_findings"] == 0
    assert ep["outcome"]["incremental_verified_utility"] == 1
