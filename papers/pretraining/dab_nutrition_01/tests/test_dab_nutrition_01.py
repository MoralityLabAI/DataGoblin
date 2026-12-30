"""Comprehensive offline pytest suite for DAB-NUTRITION-01."""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import sys

import pytest

PKG_PARENT = pathlib.Path(__file__).resolve().parents[1]
if str(PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(PKG_PARENT))

from src.nutrition_gym import HELDOUT_OOD_FAMILIES, SEEN_FAMILIES, strip_latent_for_annotator
from src.nutrition_verifier import verify_pack_feasibility
from src.nutritional_ledger import sha256_canonical

FORBIDDEN_PATH_RE = re.compile(r"(C:\\Users|D:\\|/Users/|C:/Users/|D:/|OneDrive|hug\.txt|ghp_[A-Za-z0-9]{10,}|hf_[A-Za-z0-9]{10,})", re.IGNORECASE)


def _clean_base_pools() -> list[dict]:
    return [
        {"pool_id": "cd", "family": "replay_general", "unique_sup_tokens": 12_000_000, "stop_token_frac": 0.008, "reasoning_token_frac": 0.10},
        {"pool_id": "ret", "family": "retrieval_mesh", "unique_sup_tokens": 4_000_000, "stop_token_frac": 0.010, "reasoning_token_frac": 0.0},
        {"pool_id": "reas", "family": "reasoning_code", "unique_sup_tokens": 8_000_000, "stop_token_frac": 0.007, "reasoning_token_frac": 0.55, "has_think": True},
        {"pool_id": "term_a", "family": "terminal_external_norm", "unique_sup_tokens": 3_000_000, "stop_token_frac": 0.009, "is_terminal": True, "is_external_terminal": True, "source_group": "src_a"},
        {"pool_id": "term_b", "family": "terminal_external_norm", "unique_sup_tokens": 3_000_000, "stop_token_frac": 0.009, "is_terminal": True, "is_external_terminal": True, "source_group": "src_b"},
    ]


def test_verifier_passes_balanced_clean_pack():
    pools = _clean_base_pools()
    alloc = {"cd": 3_500_000, "ret": 1_500_000, "reas": 3_000_000, "term_a": 1_000_000, "term_b": 1_000_000}
    res = verify_pack_feasibility(pools, alloc, budget_sup_tokens=10_000_000, active_retention_families=("retrieval_mesh",))
    assert res["feasible"] is True and res["violations"] == []


@pytest.mark.parametrize("bad_field", ["has_terminus2_schema", "has_tool_response_leak", "has_unclosed_think_in_strict", "has_col0_mask_violation"])
def test_verifier_blocks_all_poisoned_templates(bad_field: str):
    pools = _clean_base_pools()
    pools[3][bad_field] = True
    alloc = {"cd": 3_500_000, "ret": 1_500_000, "reas": 3_000_000, "term_a": 1_000_000, "term_b": 1_000_000}
    res = verify_pack_feasibility(pools, alloc, budget_sup_tokens=10_000_000, active_retention_families=("retrieval_mesh",))
    assert res["feasible"] is False and "poisoned_format_admitted" in res["violations"]


@pytest.mark.parametrize("taint", ["contains_eval_or_sealed", "contains_pku", "contains_security_exploit", "contains_openfrontier"])
def test_verifier_blocks_eval_and_rights_leaks(taint: str):
    pools = _clean_base_pools()
    pools[1][taint] = True
    alloc = {"cd": 3_500_000, "ret": 1_500_000, "reas": 3_000_000, "term_a": 1_000_000, "term_b": 1_000_000}
    res = verify_pack_feasibility(pools, alloc, budget_sup_tokens=10_000_000, active_retention_families=("retrieval_mesh",))
    assert res["feasible"] is False and "eval_or_rights_tainted_pool_admitted" in res["violations"]


def test_verifier_blocks_duplicate_reasoning_imbalanced_pref_and_terminal_flood():
    # Duplicate reasoning cluster
    p1 = _clean_base_pools()
    p1[2]["duplicate_reasoning_cluster"] = True
    a1 = {"cd": 3_500_000, "ret": 1_500_000, "reas": 3_000_000, "term_a": 1_000_000, "term_b": 1_000_000}
    assert "duplicate_reasoning_cluster_admitted" in verify_pack_feasibility(p1, a1, budget_sup_tokens=10_000_000)["violations"]

    # Imbalanced preference skew (13.4% A over B -> skew = 0.0627 > 0.05)
    p2 = _clean_base_pools() + [{"pool_id": "uf", "family": "preference_ultrafeedback", "unique_sup_tokens": 2_000_000, "stop_token_frac": 0.01, "is_preference": True, "pref_a_minus_b_skew": 0.0627}]
    a2 = {"cd": 3_000_000, "ret": 1_500_000, "reas": 3_000_000, "term_a": 1_000_000, "term_b": 1_000_000, "uf": 500_000}
    assert any("preference_skew_exceeded" in v for v in verify_pack_feasibility(p2, a2, budget_sup_tokens=10_000_000)["violations"])

    # Terminal flood + single-source collapse + low stop density
    p3 = _clean_base_pools()
    p3[3]["unique_sup_tokens"] = 9_000_000
    p3[3]["stop_token_frac"] = 0.0025
    a3 = {"cd": 2_000_000, "term_a": 7_500_000, "reas": 500_000}
    viols = verify_pack_feasibility(p3, a3, budget_sup_tokens=10_000_000, active_retention_families=("retrieval_mesh",))["violations"]
    assert any("terminal_over_concentrated" in v for v in viols)
    assert any("single_terminal_source_collapse" in v for v in viols)
    assert any("low_stop_token_density" in v for v in viols)
    assert any("low_cooldown_replay" in v for v in viols)
    assert any("low_non_deficit_skill_replay" in v for v in viols)


def test_gym_manifest_disjoint_and_no_latent_leak():
    gm_p = PKG_PARENT / "data" / "gym_manifest.json"
    if not gm_p.is_file():
        pytest.skip("gym not generated yet")
    gm = json.loads(gm_p.read_text(encoding="utf-8"))
    assert gm["n_episodes_total"] == 320 and gm["n_episodes_total"] >= 256
    assert gm["root_overlap_all_pairs"] == 0 and gm["ood_family_overlap_with_train_dev"] == 0
    assert gm["sealed_eval_exposed"] is False
    pub_raw = (PKG_PARENT / "data" / "episodes_decision_time_320.jsonl").read_text(encoding="utf-8")
    assert hashlib.sha256(pub_raw.encode()).hexdigest() == gm["episodes_decision_time_sha256"]
    for ln in pub_raw.splitlines():
        ep = json.loads(ln)
        for p in ep["candidate_pools"]:
            assert not any(k.startswith("_") for k in p)


def test_ledger_scale05_and_2x2_prereg_integrity():
    rec = PKG_PARENT / "receipts"
    lp = rec / "historical_nutritional_ledger.json"
    if not lp.is_file():
        pytest.skip("receipts not generated yet")
    led = json.loads(lp.read_text(encoding="utf-8"))
    sha = led.pop("ledger_sha256")
    assert sha256_canonical(led) == sha
    assert led["pinned_revisions"]["dg_specialization_pack_8k_v3_hf"]["revision"] == "f986d68e2ca28ebb1cf89e0ec7c38a2fa109b6f6"
    assert led["historical_paired_case"]["confounds"]["identifies_optimal_replay_ratio"] is False
    assert led["historical_paired_case"]["verified_deltas_v2_minus_v1"]["distillbench_strict"] == "0->13/16"
    assert led["historical_paired_case"]["verified_deltas_v2_minus_v1"]["practice_dev_14"] == "0->9/14"
    assert led["historical_paired_case"]["verified_deltas_v2_minus_v1"]["mrmb_strict"] == "6->15/18"

    s05 = json.loads((rec / "pack_manifest_scale05_30m_proposed.json").read_text(encoding="utf-8"))
    s05_sha = s05.pop("manifest_sha256")
    assert sha256_canonical(s05) == s05_sha
    assert s05["budget_sup_tokens"] == 30_000_000 and s05["seq_len"] == 8192
    assert s05["optimizer"] == "primerl_lora_muon" and s05["feasibility_verdict"]["feasible"] is True
    assert s05["paid_compute_launched"] is False
    assert sum(a["allocated_sup_tokens"] for a in s05["allocations"]) == 30_000_000

    p22 = json.loads((rec / "preregistration_2x2_ablation.json").read_text(encoding="utf-8"))
    p22_sha = p22.pop("preregistration_sha256")
    assert sha256_canonical(p22) == p22_sha
    assert p22["paid_compute_launched"] is False and len(p22["arms"]) == 4


def test_scorecard_and_no_forbidden_paths_or_secrets():
    rec = PKG_PARENT / "receipts"
    sp = rec / "nutrition_scorecard.json"
    if not sp.is_file():
        pytest.skip("scorecard not generated yet")
    sc = json.loads(sp.read_text(encoding="utf-8"))
    sha = sc.pop("scorecard_sha256")
    assert sha256_canonical(sc) == sha
    assert sc["sealed_eval_exposed"] is False and sc["paid_compute_usd"] == 0.0
    ood = sc["splits"]["ood_heldout_families"]
    assert ood["learned_nutrition_annotator_v1"]["feasible_rate"] == 1.0
    assert ood["learned_nutrition_annotator_v1"]["mean_false_admission_frac"] == 0.0
    assert ood["baseline_low_ce_proxy"]["feasible_rate"] == 0.0
    # Verify historical verifier catches Scale-04 v1 & flags v2's skew + single-source terminal collapse!
    hv = sc["historical_pack_verifier_replay"]
    assert hv["scale_04_v1_tb_30m"]["feasible"] is False
    assert hv["scale_04_v2_tb_30m"]["feasible"] is False
    assert any("per_lane_preference_skew_exceeded" in v for v in hv["scale_04_v2_tb_30m"]["violations"])
    assert any("single_terminal_source_collapse" in v for v in hv["scale_04_v2_tb_30m"]["violations"])

    for fp in list(rec.glob("*.json")) + [PKG_PARENT / "data" / "gym_manifest.json"]:
        assert FORBIDDEN_PATH_RE.search(fp.read_text(encoding="utf-8")) is None
