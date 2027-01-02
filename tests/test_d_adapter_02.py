"""Unit & Dry-Run Tests for D-ADAPTER-02 (Hosted-CI Safe: Pure NumPy tests always run; Torch tests guarded)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from research.d_adapter_01 import build_combination_roster
from research.d_adapter_02.locality_policy import (
    default_screening_policy,
    evaluate_locality_capacity_gate,
    fit_and_audit_capacity_gated_local_transport,
)


def test_screening_policy_and_strict_capacity_gate_enforcement() -> None:
    pol = default_screening_policy().to_dict()
    assert pol["global_intertwiner_status"] == "RETIRED"
    assert pol["cheap_screen_methods"] == ["ordinary_adapter_sim", "equal_rank_pca"]
    assert pol["require_locality_capacity_gate_before_transport"] is True

    # Case 1: ZERO sites clear the capacity gate -> MUST fit 0 local transport maps!
    weak_curves = {
        "p0_L10": {
            "visit": 0,
            "layer": 10,
            "act_shift_energy_by_rank": {"4": 0.1, "8": 0.2, "16": 0.3, "32": 0.4, "64": 0.5},
            "jvp_full_capture_by_rank": {"4": 0.05, "8": 0.10, "16": 0.15, "32": 0.25},
            "jvp_delta_capture_by_rank": {"4": 0.10, "8": 0.20, "16": 0.30, "32": 0.42},
            "causal_logit_cos_by_rank": {"4": 0.2, "8": 0.3, "16": 0.4, "32": 0.55},
            "causal_logit_var_captured_by_rank": {"4": 0.05, "8": 0.1, "16": 0.2, "32": 0.35},
            "mean_full_delta_logit_norm": 1.2,
        }
    }
    gate_fail = evaluate_locality_capacity_gate(weak_curves)
    assert gate_fail["gate_status"] == "CAPACITY_GATE_NOT_MET"
    assert gate_fail["n_sites_passed"] == 0
    tr_fail = fit_and_audit_capacity_gated_local_transport(
        gate_report=gate_fail,
        local_jvp_cal={},
        local_jvp_ho={},
        fresh_combinations=build_combination_roster()["fresh_combinations"][:4],
    )
    assert tr_fail["status"] == "SKIPPED_CAPACITY_GATE_NOT_MET"
    assert tr_fail["n_sites_fitted"] == 0

    # Case 2: One site passes the capacity gate -> fits ONLY that passing site & certifies noncollapse!
    strong_curves = {
        **weak_curves,
        "p1_L20": {
            "visit": 1,
            "layer": 20,
            "act_shift_energy_by_rank": {"4": 0.60, "8": 0.80, "16": 0.92, "32": 0.98, "64": 0.99},
            "jvp_full_capture_by_rank": {"4": 0.30, "8": 0.55, "16": 0.72, "32": 0.88},
            "jvp_delta_capture_by_rank": {"4": 0.45, "8": 0.70, "16": 0.86, "32": 0.94},
            "causal_logit_cos_by_rank": {"4": 0.60, "8": 0.82, "16": 0.91, "32": 0.96},
            "causal_logit_var_captured_by_rank": {"4": 0.35, "8": 0.65, "16": 0.81, "32": 0.92},
            "mean_full_delta_logit_norm": 2.4,
        },
    }
    gate_pass = evaluate_locality_capacity_gate(strong_curves)
    assert gate_pass["gate_status"] == "PASSING_SITES_FOUND"
    assert gate_pass["passing_sites"] == ["p1_L20"]
    assert gate_pass["per_site"]["p1_L20"]["selected_rank_info"]["selected_rank"] == 8

    rng = np.random.default_rng(19)
    combos = build_combination_roster()["fresh_combinations"][:3]
    names = sorted({x for c in combos for x in (c["a"], c["b"])})
    cal = {"p1_L20": {n: rng.standard_normal((6, 8, 8)) for n in names}}
    ho = {"p1_L20": {n: rng.standard_normal((4, 8, 8)) for n in names}}
    tr_ok = fit_and_audit_capacity_gated_local_transport(
        gate_report=gate_pass,
        local_jvp_cal=cal,
        local_jvp_ho=ho,
        fresh_combinations=combos,
        steps_d=40,
    )
    assert tr_ok["status"] == "FITTED_AT_GATED_SITES"
    assert tr_ok["sites_fitted"] == ["p1_L20"]
    assert tr_ok["per_site_fidelity"]["p1_L20"]["min_sigma_min"] >= 0.5 - 1e-5
    assert tr_ok["per_site_fidelity"]["p1_L20"]["max_cond"] <= 4.0 + 1e-4


def test_anti_interference_trainer_gradient_segregation() -> None:
    torch = pytest.importorskip("torch")
    from research.d_adapter_02.anti_interference_trainer import train_anti_interference_adapter
    from research.nancloud_01.nanbeige43_rei_engine import MockCharTokenizer, MockNanbeige43
    from research.nancloud_02.pass_conditioned_engine import PassConditionedAdapterBank

    torch.manual_seed(0)
    model = MockNanbeige43(vocab_size=128, d=32, n_layers=6)
    tok = MockCharTokenizer()
    bank = PassConditionedAdapterBank(model, rank_per_pass=4, alpha_per_pass=8.0)
    bank.add_adapter("frozen_sib", seed=11)
    with torch.no_grad():
        for w in bank.wrappers.values():
            w.lora_B_p0["frozen_sib"].normal_(0.0, 0.05)
            w.lora_B_p1["frozen_sib"].normal_(0.0, 0.05)
    sib_sha_before = bank.export_adapter_state_fp16("frozen_sib")[1]
    base_sha_before = bank.hash_frozen_base_weights()

    bank.add_adapter("rei_ai_test", seed=23)
    log = train_anti_interference_adapter(
        model,
        tok,
        bank,
        "rei_ai_test",
        role_examples=[("task a1", '{"ok":1}'), ("task a2", '{"ok":2}')],
        sibling_preserve_examples={"frozen_sib": [("sib b1", '{"sib":1}')]},
        retention_prompts=["retain prompt 1", "retain prompt 2"],
        frozen_siblings=["frozen_sib"],
        epochs=1,
        grad_accum=2,
        co_inject_prob=0.5,
        seed=7,
    )
    assert bank.export_adapter_state_fp16("frozen_sib")[1] == sib_sha_before
    assert bank.hash_frozen_base_weights() == base_sha_before
    assert log["mode_counts"]["retention_kl_anchor"] == 2
    assert (log["mode_counts"]["sibling_preserve_blend"] + log["mode_counts"]["sibling_preserve_cross_pass"]) == 1


def test_d_adapter_02_cpu_dry_run_end_to_end(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from research.d_adapter_02.run_d_adapter_02 import run_d_adapter_02

    r_dir = tmp_path / "receipts"
    w_dir = tmp_path / "work"
    out = run_d_adapter_02(mode="dry_run", receipts_dir=r_dir, work_dir=w_dir)
    assert out["partB"]["rollback_and_base_audit"]["base_weights_bit_identical"]
    assert out["partB"]["rollback_and_base_audit"]["rollback_max_logit_diff"] == 0.0
    assert (tmp_path / "VERDICT.md").is_file()
    assert (tmp_path / "HANDOFF.md").is_file()
    assert (tmp_path / "SHA256SUMS.txt").is_file()
