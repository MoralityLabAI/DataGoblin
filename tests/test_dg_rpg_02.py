"""Offline unit & integrity tests for DG-RPG-02 (GoblinWorld II — zero API calls)."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

from datagoblin.training_gym import dg_srs_01 as srs
from datagoblin.training_gym.dg_rpg_02.campaign import parse_delimited_response
from datagoblin.training_gym.dg_rpg_02.environment import verify_all_actions_distinct
from datagoblin.training_gym.dg_rpg_02.followup_gyms import (
    run_all_priority_followup_gyms,
    run_correlated_blindspot_bellman_sweep,
    run_revocation_partition_lattice_gym,
)
from datagoblin.training_gym.dg_rpg_02.worlds import GOBLINWORLD_II_WORLDS, load_gw1_monograph_digests

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_correlated_blindspot_exact_oracles() -> None:
    g1 = run_correlated_blindspot_bellman_sweep()
    assert g1["all_r3_predictions_exact_match"] is True
    thr = g1["h1_exact_b3_reject_branch_threshold"]
    assert thr["rho_star_exact"] == "5/187"
    assert Fraction(thr["below_rho_4_187_audit_regret"]) > 0
    assert Fraction(thr["at_rho_5_187_audit_regret"]) == 0
    assert Fraction(thr["above_rho_6_187_audit_regret"]) == 0
    shk = g1["shock_matched_eps1_quarter_comparison"]
    assert Fraction(shk["H1_two_accept_fp_likelihood"]) > Fraction(shk["H2_two_accept_fp_likelihood"])


def test_revocation_partition_lattices_exact() -> None:
    g2 = run_revocation_partition_lattice_gym()
    assert g2["xor_2root_all_registered_match"] is True
    assert g2["theorem_c_total_violations_across_all_lattices"] == 0
    k3h = g2["k3_threshold_half_lattice"]
    assert k3h["action_floor_min_zero_regret_states"] == 5
    assert k3h["value_floor_quotient_size"] == 8
    assert k3h["action_floor_strictly_below_value_floor"] is True
    assert g2["xor_3root_full_b8_lattice"]["bell_partitions_enumerated"] == 4140


def test_all_worlds_actions_return_distinct_relevant_measurements() -> None:
    bundle = run_all_priority_followup_gyms()
    aleph_recipe = srs.read(REPO_ROOT / "configs/dg_srs_01/aleph_candidate01_recipe.json")
    audit = verify_all_actions_distinct(
        worlds=GOBLINWORLD_II_WORLDS,
        followup_bundle=bundle,
        aleph_recipe=aleph_recipe,
    )
    assert audit["all_worlds_actions_distinct"] is True
    for wid, rec in audit["by_world"].items():
        assert rec["all_distinct"] is True, f"World {wid} had duplicate action observations"


def test_delimited_parser_and_gw1_digests() -> None:
    sample = (
        "===JSON_METADATA===\n"
        '{"chosen_action": "probe_2d_root_alias_basins_and_coprime_trap"}\n'
        "===LEAN4_CODE===\n"
        "theorem t : 1 + 1 = 2 := rfl\n"
        "===MARKDOWN_BODY===\n"
        "# Heading\nBody text.\n"
    )
    parsed, lean, md, err = parse_delimited_response(sample)
    assert err is None
    assert parsed == {"chosen_action": "probe_2d_root_alias_basins_and_coprime_trap"}
    assert lean == "theorem t : 1 + 1 = 2 := rfl"
    assert "# Heading" in md

    digests = load_gw1_monograph_digests(REPO_ROOT)
    assert len(digests) == 10
    assert [d["world_id"] for d in digests] == [f"GW-{i:02d}" for i in range(1, 11)]


def test_dg_rpg_02_committed_artifacts_and_custody_integrity() -> None:
    import re

    reports_dir = REPO_ROOT / "reports" / "dg_rpg_02"
    receipt = srs.read(reports_dir / "campaign_receipt.json")
    assert receipt["campaign"] == "DG-RPG-02"
    assert receipt["custody"] == "research_only"
    assert receipt["training_eligible"] is False
    assert receipt["no_synthetic_gru_experiments"] is True
    assert receipt["live_aleph_modified"] is False
    assert receipt["all_worlds_actions_distinct"] is True
    assert receipt["lean4_kernel_verified_count"] == 4
    assert receipt["lean4_verified_theorems_total"] == 46
    assert len(receipt["worlds"]) == 4
    for w in receipt["worlds"]:
        assert w["distinct_actions"] is True
        assert w["monograph_complete"] is True
        mono = REPO_ROOT / w["monograph_relpath"]
        traj = REPO_ROOT / w["trajectory_relpath"]
        assert mono.is_file() and mono.stat().st_size > 20_000
        assert traj.is_file()
        t = srs.read(traj)
        assert t["custody"] == "research_only"
        assert t["training_eligible"] is False

    spec = reports_dir / "DATAGOBLIN_SUCCESSOR_ARCHITECTURE_SPEC.md"
    assert spec.is_file() and "1000691726" in spec.read_text(encoding="utf-8")

    lean_rc = srs.read(reports_dir / "lean_verification_receipts.json")
    verified_worlds = {
        r["world_id"] for r in lean_rc["receipts"] if r["receipt"].get("verified_lean_kernel") is True
    }
    assert verified_worlds == {"WORLD_A", "WORLD_B", "WORLD_C", "WORLD_D"}

    # Ensure zero leaked local paths or provider tokens across all published reports
    secret_re = re.compile(r"(C:\\Users|C:/Users|sk-ant-|hf_[A-Za-z0-9]{10,})")
    for p in reports_dir.rglob("*"):
        if p.is_file():
            txt = p.read_text(encoding="utf-8", errors="ignore")
            assert secret_re.search(txt) is None, f"Sensitive path/token found in {p}"
