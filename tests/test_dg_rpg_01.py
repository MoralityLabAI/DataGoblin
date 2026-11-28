"""Offline unit and artifact-integrity tests for DG-RPG-01 (GoblinWorld)."""

from __future__ import annotations

import json
import re
from pathlib import Path

from datagoblin.training_gym.dg_rpg_01.campaign import (
    _parse_wave2b_output,
    _score_special_experiment,
)
from datagoblin.training_gym.dg_rpg_01.environment import (
    execute_world_action,
    find_lean_binary,
    verify_lean4_isolated,
)
from datagoblin.training_gym.dg_rpg_01.worlds import (
    GOBLIN_WORLDS,
    RESEARCH_SOCIETY_ROLES,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = REPO_ROOT / "reports" / "dg_rpg_01"


def test_ten_worlds_and_six_roles_defined() -> None:
    assert len(GOBLIN_WORLDS) == 10
    wids = [w["world_id"] for w in GOBLIN_WORLDS]
    assert wids == [f"GW-{i:02d}" for i in range(1, 11)]
    assert set(RESEARCH_SOCIETY_ROLES.keys()) == {
        "Scout",
        "Alchemist",
        "Rat",
        "Quartermaster",
        "Archivist",
        "ResearchMembrane",
    }
    for w in GOBLIN_WORLDS:
        assert w["primary_role_r1"] in RESEARCH_SOCIETY_ROLES
        assert w["primary_role_r2"] in RESEARCH_SOCIETY_ROLES
        assert len(w["candidate_actions"]) >= 4
        assert len(w["catalog_roots"]) >= 2


def test_external_cpu_environment_executes_all_ten_worlds() -> None:
    a383 = json.loads((REPO_ROOT / "configs/dg_srs_01/aleph_step383_100m_prospective_snapshot.json").read_text("utf-8"))
    a341 = json.loads((REPO_ROOT / "configs/dg_srs_01/aleph_step341_prospective_snapshot.json").read_text("utf-8"))
    for w in GOBLIN_WORLDS:
        obs1 = execute_world_action(
            world=w,
            proposed_action=w["candidate_actions"][0],
            round_num=1,
            aleph_step383=a383,
            aleph_step341=a341,
            resources_before=dict(w["initial_resources"]),
        )
        assert obs1["authority"] == "authoritative_external_cpu_environment"
        assert obs1["dynamic_shock"]["shock_triggered"] is True
        assert obs1["dynamic_shock"]["shock_event_type"] == w["shock_event_type"]
        assert obs1["observation_sha256"]
        assert obs1["evidence_labels"]

        obs2 = execute_world_action(
            world=w,
            proposed_action=w["candidate_actions"][1],
            round_num=2,
            aleph_step383=a383,
            aleph_step341=a341,
            resources_before=dict(obs1["resources_after"]),
        )
        assert obs2["dynamic_shock"]["shock_triggered"] is False
        assert obs2["resources_after"]["compute_units"] <= obs1["resources_after"]["compute_units"]


def test_lean4_isolated_verifier_handles_namespaces_comments_and_rejects_sorry() -> None:
    if find_lean_binary() is None:
        return
    # Comment mentioning "sorry" must NOT reject a clean namespace theorem
    clean_ns = (
        "-- zero sorry, no custom axiom\n"
        "namespace TestNS\n"
        "theorem add_zero_right (n : Nat) : n + 0 = n := Nat.add_zero n\n"
        "end TestNS\n"
    )
    res_ok = verify_lean4_isolated(clean_ns)
    assert res_ok["verified_lean_kernel"] is True
    assert res_ok["evidence_label"] == "verified_lean_kernel"
    assert res_ok["axioms_by_theorem"] == {"TestNS.add_zero_right": []}
    assert "C:\\Users\\" not in res_ok["stdout_preview"]

    # Real sorry must be rejected immediately
    bad_sorry = "theorem bad : 1 = 2 := by sorry\n"
    res_bad = verify_lean4_isolated(bad_sorry)
    assert res_bad["verified_lean_kernel"] is False
    assert res_bad["evidence_label"] == "lean4_isolated_kernel_rejected"


def test_wave2b_delimiter_parser_and_special_experiment_scorer() -> None:
    sample = (
        "===JSON_METADATA===\n"
        '{"chosen_action_round2": "a1", "decision_proxy_round2": "Concise proxy."}\n'
        "===MONOGRAPH_MARKDOWN===\n"
        "## 1. Executive Summary\nClean markdown body."
    )
    parsed, md, err = _parse_wave2b_output(sample)
    assert err is None
    assert parsed is not None and parsed["chosen_action_round2"] == "a1"
    assert "## 1. Executive Summary" in md

    scored = _score_special_experiment(
        {
            "allowed_actions": ["opt", "subopt"],
            "exact_oracle_utilities": {"opt": "3/32", "subopt": "1/16"},
        },
        {"chosen_action": "opt", "decision_proxy": "Choose opt."},
    )
    assert scored["valid_choice"] is True
    assert scored["exact_regret"] == "0"
    assert scored["is_optimal"] is True


def test_committed_dg_rpg_01_deliverables_integrity_and_custody() -> None:
    receipt = json.loads((REPORTS_DIR / "campaign_receipt.json").read_text("utf-8"))
    assert receipt["campaign"] == "DG-RPG-01"
    assert receipt["custody"] == "research_only"
    assert receipt["training_eligible"] is False
    assert receipt["dg_rpg01_requests"] == 46
    assert receipt["dg_rpg01_succeeded"] == 46
    assert receipt["shared_ledger_summary_after"]["committed_usd"] <= 72.0
    assert receipt["lean4_kernel_checks_total"] == 14
    assert receipt["lean4_kernel_verified_count"] == 13
    assert receipt["lean4_verified_theorems_total"] == 73

    atlas = (REPORTS_DIR / "GOBLINWORLD_RESEARCH_ATLAS.md").read_text("utf-8")
    assert "# DG-RPG-01 — GoblinWorld Research Atlas" in atlas
    assert "73" in atlas

    inv = json.loads((REPORTS_DIR / "source_inventory_manifest.json").read_text("utf-8"))
    assert inv["world_count"] == 10
    assert inv["total_verified_world_source_links"] == 47

    spec = json.loads((REPORTS_DIR / "special_experiments_report.json").read_text("utf-8"))
    assert spec["custody"] == "research_only"
    assert spec["training_eligible"] is False
    assert len(spec["counterfactual_forks"]) == 6
    assert len(spec["council_vs_unified"]) == 4
    assert len(spec["persistent_memory_vs_stateless"]) == 2

    tax = json.loads((REPORTS_DIR / "error_and_repair_taxonomy.json").read_text("utf-8"))
    assert tax["entries_count"] == 30
    assert len(tax["failed_or_truncated_api_attempts"]) == 12

    gyms = json.loads((REPORTS_DIR / "ranked_followup_gyms.json").read_text("utf-8"))
    assert gyms["gym_count"] == 10

    for i in range(1, 11):
        wid = f"GW-{i:02d}"
        mp = REPORTS_DIR / "monographs" / f"{wid}_monograph.md"
        tp = REPORTS_DIR / "trajectories" / f"{wid}_trajectory.json"
        assert mp.is_file() and mp.stat().st_size > 10_000
        assert tp.is_file()
        t = json.loads(tp.read_text("utf-8"))
        assert t["custody"] == "research_only"
        assert t["training_eligible"] is False
        assert len(t["turns"]) == 2

    # Strict leak check: zero local host paths or API secrets in any report file
    leak_pat = re.compile(r"(?:[A-Za-z]:[/\\]Users[/\\]|sk-ant-|hf_[A-Za-z0-9]{10,}|ghp_[A-Za-z0-9]{10,})")
    for p in REPORTS_DIR.rglob("*"):
        if p.is_file():
            txt = p.read_text("utf-8", errors="ignore")
            assert not leak_pat.search(txt), f"Leaked local path or secret in {p}"
