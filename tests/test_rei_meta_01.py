#!/usr/bin/env python3
"""Offline CPU Unit Tests for REI-META-01 Governance, Verifiers, Adapters, Routing & Dry-Run."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REI_DIR = Path(__file__).resolve().parents[1] / "research" / "rei_meta_01"
if str(REI_DIR) not in sys.path:
    sys.path.insert(0, str(REI_DIR))

from governance_and_lock import (  # noqa: E402
    CANONICAL_CHECKPOINT_FILES,
    ConsentAndResourceBoundary,
    cached_bae05_observations,
    evaluate_human_promotion_gate,
    verify_checkpoint_directory,
)
from visit_indexed_observers import (  # noqa: E402
    BoundedLinearRouter,
    VisitIndexedCalibrator,
)
from visit_indexed_observers import test_cross_pass_transport_hypothesis as eval_cross_pass_transport  # noqa: E402
from west_south_tasks import generate_rei_meta_01_cohorts, verify_west_south_predictions  # noqa: E402


def test_governance_human_promotion_fail_closed_and_checkpoint_lock(tmp_path: Path) -> None:
    # Empty checkpoint dir fails closed
    chk = verify_checkpoint_directory(tmp_path, verify_weight_shards=False)
    assert chk["all_files_verified"] is False
    assert len(chk["mismatches"]) == len([k for k in CANONICAL_CHECKPOINT_FILES if not k.endswith(".safetensors")])

    # BAE-05 cached observations pin exact commit & 9x scale jump
    obs = cached_bae05_observations()
    assert obs["source_commit"] == "28701db7c2bce37c0327fed25c236ce22366d0be"
    assert obs["empirical_geometry"]["cross_loop_scale_jump_ratio"] > 8.5

    # Human promotion gate NEVER allows autonomous deployment or programmatic human signatures!
    consent = ConsentAndResourceBoundary()
    gate_ok = evaluate_human_promotion_gate(
        consent=consent,
        base_weights_sha_before="abc",
        base_weights_sha_after="abc",
        rollback_max_logit_diff=0.0,
        west_pass_rate=0.80,
        south_pass_rate=0.80,
        decoy_retention_rate=0.90,
        c1_retention_delta=0.0,
        c2_marginal_value_delta=0.10,
    )
    assert gate_ok["lifecycle_state"] == "QUALIFIED_AWAITING_HUMAN_PROMOTION"
    assert gate_ok["human_approved"] is False
    assert gate_ok["autonomous_deployment_blocked"] is True

    # Base weight mutation or forgetting fails closed!
    gate_bad = evaluate_human_promotion_gate(
        consent=consent,
        base_weights_sha_before="abc",
        base_weights_sha_after="def",
        rollback_max_logit_diff=0.0,
        west_pass_rate=0.90,
        south_pass_rate=0.90,
        decoy_retention_rate=0.95,
        c1_retention_delta=-0.20,
        c2_marginal_value_delta=0.10,
    )
    assert gate_bad["lifecycle_state"] == "REJECTED_BY_VERIFIER_GATE"

    # Programmatic approval signature injection MUST raise!
    with pytest.raises(RuntimeError):
        evaluate_human_promotion_gate(
            consent=consent,
            base_weights_sha_before="abc",
            base_weights_sha_after="abc",
            rollback_max_logit_diff=0.0,
            west_pass_rate=0.90,
            south_pass_rate=0.90,
            decoy_retention_rate=0.95,
            c1_retention_delta=0.0,
            c2_marginal_value_delta=0.10,
            human_approval_signature="fake-auto-sign",
        )


def test_cycle1_cycle2_disjointness_readout_blind_and_independent_verifiers() -> None:
    cohorts = generate_rei_meta_01_cohorts()
    m = cohorts["manifest"]
    assert m["cycle1_seed_band"] == [995001, 995200]
    assert m["cycle2_seed_band"] == [996001, 996096]
    assert m["total_independent_roots"] == 296

    # Readout-blind calibration contains ZERO gold labels
    for item in cohorts["cal_blind_stripped"]:
        assert "gt_label" not in item and "gt_answer" not in item and "target_label" not in item
        assert set(item["prompts"].keys()) == {"orig", "rewrite", "decoy"}

    # Independent West & South verifiers distinguish clean pass vs rewrite flip vs decoy failure
    sample_roots = cohorts["splits"]["eval_confirm_c1"][:6]
    perfect = [
        {
            "orig_margin": 3.0 if r["target_label"] == 1 else -3.0,
            "rewrite_margin": 3.0 if r["target_label"] == 1 else -3.0,
            "decoy_margin": 3.0,
        }
        for r in sample_roots
    ]
    res_p = verify_west_south_predictions(sample_roots, perfect)
    assert res_p["joint_west_south_pass_rate"] == 1.0

    # Flipping decoy breaks South (and joint) while preserving West!
    decoy_broken = [{**p, "decoy_margin": -2.0} for p in perfect]
    res_d = verify_west_south_predictions(sample_roots, decoy_broken)
    assert res_d["west_verifier"]["west_pass_rate"] == 1.0
    assert res_d["south_verifier"]["south_pass_rate"] == 0.0
    assert res_d["joint_west_south_pass_rate"] == 0.0

    # Flipping rewrite breaks BOTH West and South invariance!
    rew_broken = [{**p, "rewrite_margin": -p["rewrite_margin"]} for p in perfect]
    res_r = verify_west_south_predictions(sample_roots, rew_broken)
    assert res_r["west_verifier"]["west_pass_rate"] == 0.0
    assert res_r["south_verifier"]["rewrite_sign_invariance_rate"] == 0.0


def test_lora_adapter_bank_zero_base_mutation_and_exact_rollback() -> None:
    torch = pytest.importorskip("torch")
    from build_preregistration import _SyntheticTwoPassModel
    from lora_adapters import NanbeigeAdapterBank

    torch.manual_seed(7)
    model = _SyntheticTwoPassModel(d=16, vocab=4)
    bank = NanbeigeAdapterBank(model, layer_indices=(2, 3), rank=4)
    sha0 = bank.hash_frozen_base_weights()
    bank.add_adapter("a1", seed=11)
    bank.add_adapter("a2", seed=22)

    x = torch.randn(3, 16)
    with torch.no_grad():
        bank.rollback_to_base()
        y0, _ = model.forward_with_visits(x)

    # Modify adapter B weights to nonzero and verify output changes when active
    with torch.no_grad():
        for w in bank.wrappers.values():
            w.lora_B["a1"].fill_(0.2)
            w.lora_B["a2"].fill_(-0.1)
    bank.set_active_weights({"a1": 0.6, "a2": 0.4})
    with torch.no_grad():
        y_mix, _ = model.forward_with_visits(x)
    assert float(torch.max(torch.abs(y_mix - y0)).item()) > 1e-3

    # Instant rollback must restore bit-identical base logits and base SHA!
    bank.rollback_to_base()
    with torch.no_grad():
        y_rb, _ = model.forward_with_visits(x)
    assert float(torch.max(torch.abs(y_rb - y0)).item()) == 0.0
    assert bank.hash_frozen_base_weights() == sha0

    # Export digest deterministic
    _, d1, b1 = bank.export_adapter_state_fp16("a1")
    _, d2, b2 = bank.export_adapter_state_fp16("a1")
    assert d1 == d2 and b1 == b2 and b1 > 0


def test_visit_indexed_calibrator_cross_pass_transport_and_bounded_router() -> None:
    rng = np.random.default_rng(19)
    H = rng.normal(size=(32, 4, 24))
    H[:, 1, :] *= 0.42
    H[:, 3, :] *= 3.76  # 9x scale jump!
    cal = VisitIndexedCalibrator(k_per_visit=4)
    info = cal.fit_blind(H)
    assert info["readout_blind_fit"] is True
    assert info["cross_loop_exit_rms_ratio_p1_over_p0"] > 7.5
    feats = cal.transform(H)
    assert feats.shape == (32, 4 * (4 + 2))
    assert np.all(np.isfinite(feats))

    # Cross-pass transport rejects invariance when 9x scale jump exists
    tr = eval_cross_pass_transport(H[:, 1, :], H[:, 3, :], rank=4)
    assert tr["transport_invariant_hypothesis_supported"] is False

    # Bounded router enforces Frobenius norm clamp!
    router = BoundedLinearRouter("test_r", n_arms=4, l2_reg=0.01, max_weight_norm=1.5)
    U = rng.uniform(0.0, 1.0, size=(32, 4))
    fit_rec = router.fit(feats, U)
    assert fit_rec["actual_weight_frob_norm"] <= 1.50001
    w_simp = router.route_simplex(feats)
    assert np.allclose(w_simp.sum(axis=1), 1.0) and np.all(w_simp >= 0.0)


def test_cpu_dry_run_end_to_end(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from build_preregistration import run_cpu_dry_run_qualification

    rec = run_cpu_dry_run_qualification(tmp_path / "dry.json")
    assert rec["torch_cuda_initialized"] is False
    assert rec["base_weights_bit_identical"] is True
    assert rec["rollback_max_logit_diff"] == 0.0
    assert rec["human_promotion_gate_check"]["autonomous_deployment_blocked"] is True
    loaded = json.loads((tmp_path / "dry.json").read_text(encoding="utf-8"))
    assert loaded["schema"] == "rei-meta-01-cpu-dry-run-qualification-v1"
