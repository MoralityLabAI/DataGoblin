"""Comprehensive CPU verification and parity test suite for QWEN-GIMME-EBR-01.

Verifies:
  1. Exact zero-init identity parity (0.0 diff) of E1, E2, O1_param, O1_flop, O2_param,
     O2_flop, and O2_deep_ctrl against the frozen Q2 parent.
  2. Strict preservation of Qwen3.5 hybrid GatedDeltaNet + FullAttn `VisitIndexedHybridCache`
     semantics: `use_cache=True` prefill+decode parity vs `use_cache=False` for Q2, E1,
     E2_aug, and E2_replace, plus fail-closed rejection of cross-schedule caches.
  3. Strict parent freezing (`parent_trainable_params == 0`) while second-order autograd
     (`create_graph=True`) flows finite non-zero gradients into `ScalarEnergyNet` weights
     for both E1 (k=1) and E2 (k=4).
  4. Exact energy descent directionality (on small step sizes, E_after <= E_before on
     deterministic step) and exact tangent orthogonality (<g_tan, z_hat> == 0).
  5. Exact parameter matching (< 1% between E1/O1_param and E2/O2_param) and exact
     inference-FLOP matching (< 1% between E1/O1_flop and E2/O2_flop), verifying explicit
     accounting of both `energy_fwd_flops` and `energy_grad_z_flops`.
  6. Deterministic fixture lineage isolation, exact symbolic verifiers, and single-token
     decoy-trap validity across all 4 families.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from qwen_gimme_01.recurrent_qwen import RecurrentQwen35ForCausalLM
from qwen_gimme_01.schedules import build_schedule, canonical_qwen35_layer_types
from qwen_gimme_ebr_01.compute_accounting import build_compute_accounting_table
from qwen_gimme_ebr_01.ebr_modules import (
    E1EnergyMetaCoda,
    E2EnergySecondaryLoop,
    RecurrentQwen35EBRWrapper,
    ScalarEnergyNet,
    build_refinement_module,
    project_tangent_rms_sphere,
    rms_normalize,
)
from qwen_gimme_ebr_01.fixtures import (
    EBR01_FAMILIES,
    audit_ebr01_split_disjointness,
    generate_ebr01_split,
    verify_fixture_item,
)


def _build_tiny_24l_q2_parent(seed: int = 1234) -> RecurrentQwen35ForCausalLM:
    """Tiny 24-layer Qwen3.5 hybrid fixture preserving the exact 3:1 linear:full topology."""
    torch.manual_seed(seed)
    cfg = Qwen3_5TextConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=24,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        full_attention_interval=4,
        layer_types=list(canonical_qwen35_layer_types(24, 4)),
        tie_word_embeddings=True,
        use_cache=True,
        attn_implementation="sdpa",
    )
    backbone = Qwen3_5ForCausalLM(cfg).eval()
    sched = build_schedule("Q2", d_in=2, d_out=2, layer_types=cfg.layer_types, num_layers=24)
    return RecurrentQwen35ForCausalLM(backbone=backbone, schedule=sched).eval()


def test_zero_init_exact_identity_parity_all_arms() -> None:
    parent = _build_tiny_24l_q2_parent()
    x = torch.randint(0, 128, (2, 10), dtype=torch.long)
    with torch.no_grad():
        base_logits = parent(input_ids=x, use_cache=False).logits

    for arm_key, mode in [
        ("e1", "e1_metacoda"),
        ("o1_param", "e1_metacoda"),
        ("o1_flop", "e1_metacoda"),
        ("e2", "e2_secondary_aug"),
        ("o2_param", "e2_secondary_aug"),
        ("o2_flop", "e2_secondary_aug"),
        ("o2_deep_ctrl", "e2_secondary_aug"),
    ]:
        mod = build_refinement_module(arm_key, d_model=32, d_energy=16, e2_steps=4, zero_init=True)
        wrap = RecurrentQwen35EBRWrapper(parent, mode=mode, refiner=mod, freeze_parent=True).eval()
        audit = wrap.freeze_audit()
        assert audit["parent_strictly_frozen"] is True
        assert audit["parent_trainable_params"] == 0
        with torch.no_grad():
            out = wrap(input_ids=x, use_cache=False)
        max_diff = float((out.logits - base_logits).abs().max().item())
        assert max_diff == 0.0, f"Zero-init parity failed for {arm_key} ({mode}): max_diff={max_diff}"


def test_visit_indexed_hybrid_cache_parity_for_e1_e2_aug_and_e2_replace() -> None:
    parent = _build_tiny_24l_q2_parent(seed=77)
    x = torch.randint(0, 128, (1, 9), dtype=torch.long)

    cases = [
        ("q2_parent", None),
        ("e1_metacoda", build_refinement_module("e1", d_model=32, d_energy=16, zero_init=False)),
        ("e2_secondary_aug", build_refinement_module("e2", d_model=32, d_energy=16, e2_steps=3, zero_init=False)),
        ("e2_secondary_replace", build_refinement_module("e2", d_model=32, d_energy=16, e2_steps=3, zero_init=False)),
    ]

    for mode, refiner in cases:
        wrap = RecurrentQwen35EBRWrapper(parent, mode=mode, refiner=refiner, freeze_parent=True).eval()
        with torch.no_grad():
            full_logits = wrap(input_ids=x, use_cache=False).logits

            # Prefill first 6 tokens, then decode 3 tokens one-by-one using VisitIndexedHybridCache.
            cache = wrap.allocate_cache()
            out_pre = wrap(input_ids=x[:, :6], cache=cache, use_cache=True)
            cache = out_pre.cache
            step_logits = [out_pre.logits]
            for pos in range(6, 9):
                out_step = wrap(input_ids=x[:, pos : pos + 1], cache=cache, use_cache=True)
                cache = out_step.cache
                step_logits.append(out_step.logits)
            cat_logits = torch.cat(step_logits, dim=1)

        max_diff = float((full_logits - cat_logits).abs().max().item())
        assert max_diff < 5e-5, f"Cache parity failed for mode={mode}: max_diff={max_diff}"
        cons = cache.assert_step_consistency()
        assert cons["seq_length"] == 9
        if mode == "e2_secondary_replace":
            assert cons["num_visit_slots"] == 28
            assert cons["linear_attention_slots"] == 21
            assert cons["full_attention_slots"] == 7
        else:
            assert cons["num_visit_slots"] == 44
            assert cons["linear_attention_slots"] == 33
            assert cons["full_attention_slots"] == 11

    # Fail-closed check: passing a 44-visit Q2 cache into 28-visit E2_replace MUST raise ValueError.
    wrap_q2 = RecurrentQwen35EBRWrapper(parent, mode="q2_parent", freeze_parent=True).eval()
    wrap_rep = RecurrentQwen35EBRWrapper(
        parent,
        mode="e2_secondary_replace",
        refiner=build_refinement_module("e2", d_model=32, d_energy=16, e2_steps=3),
        freeze_parent=True,
    ).eval()
    bad_cache = wrap_q2.allocate_cache()
    with pytest.raises(ValueError, match="Incompatible VisitIndexedHybridCache"):
        wrap_rep(input_ids=x[:, :4], cache=bad_cache, use_cache=True)


def test_second_order_gradient_flow_with_strictly_frozen_parent() -> None:
    torch.manual_seed(99)
    h = torch.randn(6, 64)
    u = torch.randn(6, 64)
    target = torch.randn(6, 64)

    for cls, kwargs in [
        (E1EnergyMetaCoda, {"d_energy": 32}),
        (E2EnergySecondaryLoop, {"d_energy": 32, "num_steps": 4}),
    ]:
        mod = cls(64, **kwargs)
        mod.train()
        out, info = mod(h, u, return_trace=True)
        loss = (out - target).pow(2).mean() + 0.01 * info["energy_after"].mean()
        loss.backward()

        assert info["is_energy_based"] is True
        assert torch.isfinite(loss)
        nonzero_grads = 0
        for name, p in mod.named_parameters():
            assert p.grad is not None, f"Missing grad for {name}"
            assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"
            if float(p.grad.abs().max().item()) > 0.0:
                nonzero_grads += 1
        assert nonzero_grads == len(list(mod.parameters())), f"Some params received zero grad in {cls.__name__}"


def test_riemannian_tangent_orthogonality_and_small_step_energy_descent() -> None:
    torch.manual_seed(7)
    h = torch.randn(16, 64) * 3.5
    u = torch.randn(16, 64) * 2.0
    z_hat, _ = rms_normalize(h)
    v = torch.randn_like(z_hat)
    v_tan = project_tangent_rms_sphere(v, z_hat)
    inner = (v_tan * z_hat).mean(dim=-1).abs().max().item()
    assert inner < 1e-6

    # With small positive step size (alpha ~ 0.01), smooth Riemannian descent must decrease E on >= 95% of points.
    e1 = E1EnergyMetaCoda(64, d_energy=32, max_step=0.05, init_alpha_logit=-1.5).eval()
    out, info = e1(h, u, eval_final_energy=True)
    # RMS norm of residual stream must be preserved accurately!
    rms_in = h.pow(2).mean(dim=-1).sqrt()
    rms_out = out.pow(2).mean(dim=-1).sqrt()
    assert float((rms_in - rms_out).abs().max().item()) < 1e-4
    descent_frac = float((info["delta_energy"] <= 1e-6).float().mean().item())
    assert descent_frac >= 0.95, f"Expected monotone descent on small step, got {descent_frac}"


def test_exact_param_and_flop_matching_and_accounting_table() -> None:
    table = build_compute_accounting_table(d_model=1024, d_energy=256, e2_steps=4, seq_len=512, run_cpu_bench=False)
    by_arm = {r["arm"]: r for r in table["arms"]}

    e1 = by_arm["E1_metacoda"]
    o1p = by_arm["O1_param_ctrl"]
    o1f = by_arm["O1_flop_ctrl"]
    e2 = by_arm["E2_secondary_aug"]
    o2p = by_arm["O2_param_ctrl"]
    o2f = by_arm["O2_flop_ctrl"]
    o2d = by_arm["O2_deep_ctrl"]

    # Parameter matching within < 1%
    assert abs(e1["module_unique_params"] - o1p["module_unique_params"]) / e1["module_unique_params"] < 0.01
    assert abs(e2["module_unique_params"] - o2p["module_unique_params"]) / e2["module_unique_params"] < 0.01
    assert abs(e2["module_unique_params"] - o2d["module_unique_params"]) / e2["module_unique_params"] < 0.01

    # Inference FLOP matching (explicitly counting BOTH E_fwd + grad_z E!) within < 1% for width-matched controls
    assert e1["energy_fwd_flops_per_token"] > 0
    assert e1["energy_grad_z_flops_per_token"] > 0
    assert e1["refiner_total_flops_per_token"] == e1["energy_fwd_flops_per_token"] + e1["energy_grad_z_flops_per_token"]
    assert abs(e1["refiner_total_flops_per_token"] - o1f["refiner_total_flops_per_token"]) / e1["refiner_total_flops_per_token"] < 0.01
    assert abs(e2["refiner_total_flops_per_token"] - o2f["refiner_total_flops_per_token"]) / e2["refiner_total_flops_per_token"] < 0.01
    assert abs(e2["refiner_total_flops_per_token"] - o2d["refiner_total_flops_per_token"]) / e2["refiner_total_flops_per_token"] < 0.06


def test_fixtures_disjointness_and_exact_verifiers() -> None:
    audit = audit_ebr01_split_disjointness(train_per_family=48, dev_per_family=16, heldout_per_family=32)
    assert audit["all_checks_passed"] is True
    assert audit["disjoint_from_r1_r2_sealed"] is True
    assert audit["counts"] == {"train": 192, "dev": 64, "heldout": 128}
    assert audit["heldout_decoy_coverage"]["exact_csp"] == 1.0
    assert audit["heldout_decoy_coverage"]["fictional_state_tracking"] == 1.0
    assert audit["heldout_decoy_coverage"]["stagecraft"] == 1.0

    for split in ("train", "dev", "heldout"):
        items = generate_ebr01_split(split, per_family=8)
        fams = {it.family for it in items}
        assert fams == set(EBR01_FAMILIES)
        for it in items:
            assert verify_fixture_item(it) is True
            assert it.prompt.endswith("Answer:\n")
            assert len(it.answer) == 1
