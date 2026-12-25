"""Exact parameter, FLOP, state-byte, and latency accounting for QWEN-GIMME-EBR-01.

Explicitly accounts for BOTH energy forward passes AND autograd latent-gradient (`grad_h E`)
computations at inference time — plus training-time double-backward overhead — alongside
exact Qwen3.5-0.8B hybrid attention (18 GatedDeltaNet + 6 FullAttn) block costs, per the
LSA-02 Dec 2026 energy-recurrence addendum.
"""
from __future__ import annotations

import time
from typing import Any

import torch

from .ebr_modules import build_refinement_module

# Exact Qwen3.5-0.8B text backbone architecture constants (pinned rev 2fc06364715b...)
QWEN35_08B_CFG = {
    "num_hidden_layers": 24,
    "linear_layers": 18,
    "full_layers": 6,
    "hidden_size": 1024,
    "intermediate_size": 3584,
    "vocab_size": 248320,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "linear_num_key_heads": 16,
    "linear_key_head_dim": 128,
    "linear_num_value_heads": 16,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "total_unique_params": 752_393_216,  # exact tied BF16 text backbone from checkpoint_manifest
}


def qwen35_08b_block_flops_per_token(seq_len: int = 512) -> dict[str, int]:
    """Exact per-token inference FLOPs (2 * MACs) for 1 linear_attention block, 1 full_attention block, and lm_head."""
    c = QWEN35_08B_CFG
    d = c["hidden_size"]
    ff = c["intermediate_size"]
    # SwiGLU MLP: gate_proj(d->ff) + up_proj(d->ff) + down_proj(ff->d)
    mlp_flops = 2 * (3 * d * ff)

    # Full attention block (attn_output_gate=True -> q_proj outputs 2 * n_q * head_dim)
    q_dim = c["num_attention_heads"] * c["head_dim"]
    kv_dim = c["num_key_value_heads"] * c["head_dim"]
    full_proj_flops = 2 * (d * (2 * q_dim) + 2 * d * kv_dim + q_dim * d)
    # Causal attention scores QK^T + AV at context length seq_len (average seq_len/2 for prefill; seq_len for decode)
    full_attn_ctx_flops = 2 * (2 * c["num_attention_heads"] * c["head_dim"] * seq_len)
    full_block_flops = full_proj_flops + full_attn_ctx_flops + mlp_flops

    # GatedDeltaNet linear_attention block:
    # in_proj_qkv: d -> (2*dk + dv), in_proj_z: d -> dv, in_proj_a/b: d -> 2*nv, out_proj: dv -> d
    dk = c["linear_num_key_heads"] * c["linear_key_head_dim"]
    dv = c["linear_num_value_heads"] * c["linear_value_head_dim"]
    nv = c["linear_num_value_heads"]
    lin_proj_flops = 2 * (d * (2 * dk + dv) + d * dv + d * (2 * nv) + dv * d)
    # Conv1d + recurrent state matvec per head (S @ k, S @ q, outer update): ~ 6 * nv * dk_h * dv_h
    lin_recur_flops = 2 * (
        (2 * dk + dv) * c["linear_conv_kernel_dim"]
        + 3 * nv * c["linear_key_head_dim"] * c["linear_value_head_dim"]
    )
    linear_block_flops = lin_proj_flops + lin_recur_flops + mlp_flops

    lm_head_flops = 2 * d * c["vocab_size"]
    return {
        "mlp_flops": mlp_flops,
        "full_block_flops": full_block_flops,
        "linear_block_flops": linear_block_flops,
        "lm_head_flops": lm_head_flops,
    }


def hybrid_state_bytes_per_seq(
    linear_visits: int,
    full_visits: int,
    *,
    seq_len: int = 512,
    kv_dtype_bytes: int = 2,
    ssm_dtype_bytes: int = 4,
) -> dict[str, int]:
    """Exact VisitIndexedHybridCache state bytes for batch_size=1 at context length `seq_len`."""
    c = QWEN35_08B_CFG
    kv_per_full_visit = 2 * c["num_key_value_heads"] * seq_len * c["head_dim"] * kv_dtype_bytes
    dk = c["linear_num_key_heads"] * c["linear_key_head_dim"]
    dv = c["linear_num_value_heads"] * c["linear_value_head_dim"]
    conv_per_linear_visit = (2 * dk + dv) * c["linear_conv_kernel_dim"] * kv_dtype_bytes
    rec_per_linear_visit = (
        c["linear_num_value_heads"] * c["linear_key_head_dim"] * c["linear_value_head_dim"] * ssm_dtype_bytes
    )
    kv_bytes = full_visits * kv_per_full_visit
    deltanet_bytes = linear_visits * (conv_per_linear_visit + rec_per_linear_visit)
    return {
        "kv_cache_bytes": kv_bytes,
        "deltanet_state_bytes": deltanet_bytes,
        "total_cache_bytes": kv_bytes + deltanet_bytes,
    }


def benchmark_refiner_cpu_ms(
    arm_key: str,
    *,
    d_model: int = 1024,
    d_energy: int = 256,
    e2_steps: int = 4,
    num_outer_cycles: int = 2,
    batch_tokens: int = 16,
    warmup: int = 2,
    iters: int = 10,
) -> dict[str, float]:
    """Empirical CPU microbenchmark of a refinement module (inference vs training double-backward)."""
    mod = build_refinement_module(arm_key, d_model=d_model, d_energy=d_energy, e2_steps=e2_steps)
    h = torch.randn(batch_tokens, d_model)
    u = torch.randn(batch_tokens, d_model)

    # Inference timing (includes autograd grad_z E for E1/E2!)
    mod.eval()
    for _ in range(warmup):
        cur = h
        for _c in range(num_outer_cycles):
            cur, _ = mod(cur, u, eval_final_energy=True)
    t0 = time.perf_counter()
    for _ in range(iters):
        cur = h
        for _c in range(num_outer_cycles):
            cur, _ = mod(cur, u, eval_final_energy=True)
    t_inf_ms = ((time.perf_counter() - t0) / iters) * 1000.0

    # Training step timing (forward + backward, incl. create_graph=True double-backward for E1/E2!)
    mod.train()
    for _ in range(max(2, warmup // 2)):
        mod.zero_grad(set_to_none=True)
        cur = h
        for _c in range(num_outer_cycles):
            cur, _ = mod(cur, u, eval_final_energy=True)
        cur.pow(2).mean().backward()
    t1 = time.perf_counter()
    for _ in range(max(8, iters // 2)):
        mod.zero_grad(set_to_none=True)
        cur = h
        for _c in range(num_outer_cycles):
            cur, _ = mod(cur, u, eval_final_energy=True)
        cur.pow(2).mean().backward()
    n_train = max(8, iters // 2)
    t_train_ms = ((time.perf_counter() - t1) / n_train) * 1000.0

    return {
        "inference_ms_per_32tok": round(t_inf_ms, 4),
        "inference_us_per_tok": round((t_inf_ms * 1000.0) / batch_tokens, 3),
        "train_fwd_bwd_ms_per_32tok": round(t_train_ms, 4),
        "train_to_inf_ratio": round(t_train_ms / max(t_inf_ms, 1e-9), 3),
    }


def build_compute_accounting_table(
    *,
    d_model: int = 1024,
    d_energy: int = 256,
    e2_steps: int = 4,
    seq_len: int = 512,
    run_cpu_bench: bool = True,
) -> dict[str, Any]:
    """Produce complete parameter, FLOP, state-byte, and empirical CPU timing ledger for all arms."""
    blk = qwen35_08b_block_flops_per_token(seq_len=seq_len)
    parent_params = QWEN35_08B_CFG["total_unique_params"]

    # Backbone visits for Q0, Q1, Q2, and E2_replace
    q0_backbone_flops = 18 * blk["linear_block_flops"] + 6 * blk["full_block_flops"] + blk["lm_head_flops"]
    q2_backbone_flops = 33 * blk["linear_block_flops"] + 11 * blk["full_block_flops"] + blk["lm_head_flops"]
    e2_rep_backbone_flops = 21 * blk["linear_block_flops"] + 7 * blk["full_block_flops"] + blk["lm_head_flops"]

    specs = [
        ("Q0_stock", "P4 A4 B4 M4 C8", None, 18, 6, 0, q0_backbone_flops, "Stock 24-visit anchor (10M Q0)"),
        ("Q1_flat", "P4 A4^4 B4^2 M4^2 C8", None, 33, 11, 0, q2_backbone_flops, "Flat 44-visit control (60M Q1_ord)"),
        ("Q2_nested_parent", "P4 ((A4)^2 B4 M4)^2 C8", None, 33, 11, 0, q2_backbone_flops, "Frozen nested parent (60M Q2_ord)"),
        ("E1_metacoda", "P4 ((A4)^2 B4 M4 M_E)^2 C8", "e1", 33, 11, 2, q2_backbone_flops, "Energy meta-coda (1 step x 2 outer boundaries)"),
        ("O1_param_ctrl", "P4 ((A4)^2 B4 M4 M_O)^2 C8", "o1_param", 33, 11, 2, q2_backbone_flops, "Param-matched ordinary meta-coda control"),
        ("O1_flop_ctrl", "P4 ((A4)^2 B4 M4 M_O*)^2 C8", "o1_flop", 33, 11, 2, q2_backbone_flops, "FLOP-matched ordinary meta-coda control"),
        ("E2_secondary_aug", "P4 ((A4)^2 (G_E)^4 B4 M4)^2 C8", "e2", 33, 11, 2, q2_backbone_flops, "Energy secondary loop on frozen Q2 (4 steps x 2 cycles)"),
        ("O2_param_ctrl", "P4 ((A4)^2 (F_O)^4 B4 M4)^2 C8", "o2_param", 33, 11, 2, q2_backbone_flops, "Param- & depth-matched ordinary secondary loop"),
        ("O2_flop_ctrl", "P4 ((A4)^2 (F_O*)^4 B4 M4)^2 C8", "o2_flop", 33, 11, 2, q2_backbone_flops, "FLOP- & depth-matched ordinary secondary loop"),
        ("O2_deep_ctrl", "P4 ((A4)^2 (F_O)^6 B4 M4)^2 C8", "o2_deep_ctrl", 33, 11, 2, q2_backbone_flops, "Param-matched + extra-depth FLOP-matched ordinary loop"),
        ("E2_secondary_replace", "P4 ((A4)^2 (G_E)^4)^2 C8", "e2", 21, 7, 2, e2_rep_backbone_flops, "Literal E2 replacement (drops B4/M4; requires Stage-2 C8 adapt)"),
    ]

    rows: list[dict[str, Any]] = []
    for name, lsa_word, ref_key, n_lin, n_full, n_cycles, bb_flops, desc in specs:
        state_b = hybrid_state_bytes_per_seq(n_lin, n_full, seq_len=seq_len)
        if ref_key is None:
            mod_params = 0
            e_fwd = 0
            e_grad = 0
            o_fwd = 0
            ref_flops = 0
            ref_steps = 0
            is_energy = False
            cpu_bench = None
            energy_act_bytes = 0
        else:
            mod = build_refinement_module(ref_key, d_model=d_model, d_energy=d_energy, e2_steps=e2_steps)
            acc = mod.accounting_summary(num_outer_cycles=n_cycles)
            mod_params = acc["unique_parameters"]
            e_fwd = acc["energy_fwd_flops_per_token"]
            e_grad = acc["energy_grad_z_flops_per_token"]
            o_fwd = acc["ordinary_fwd_flops_per_token"]
            ref_flops = acc["total_inference_flops_per_token"]
            ref_steps = acc["total_refinement_steps"]
            is_energy = bool(acc["is_energy_based"])
            # Peak activation bytes per token for autograd graph in FP32 during refinement step
            energy_act_bytes = (
                4 * (d_model + 2 * acc["d_hidden"] + 1) * (2 if is_energy else 1)
            )
            cpu_bench = (
                benchmark_refiner_cpu_ms(
                    ref_key,
                    d_model=d_model,
                    d_energy=d_energy,
                    e2_steps=e2_steps,
                    num_outer_cycles=n_cycles,
                )
                if run_cpu_bench
                else None
            )

        total_flops = bb_flops + ref_flops
        rows.append(
            {
                "arm": name,
                "lsa_word": lsa_word,
                "description": desc,
                "is_energy_based": is_energy,
                "physical_transformer_blocks": 24,
                "executed_transformer_visits": n_lin + n_full,
                "linear_visits": n_lin,
                "full_visits": n_full,
                "refinement_steps_total": ref_steps,
                "parent_unique_params": parent_params,
                "module_unique_params": mod_params,
                "module_param_pct_of_parent": round(100.0 * mod_params / parent_params, 4),
                "backbone_flops_per_token": bb_flops,
                "energy_fwd_flops_per_token": e_fwd,
                "energy_grad_z_flops_per_token": e_grad,
                "ordinary_refiner_flops_per_token": o_fwd,
                "refiner_total_flops_per_token": ref_flops,
                "total_inference_flops_per_token": total_flops,
                "ratio_vs_q0_flops": round(total_flops / q0_backbone_flops, 4),
                "ratio_vs_q2_flops": round(total_flops / q2_backbone_flops, 4),
                "delta_flops_pct_vs_q2": round(100.0 * (total_flops - q2_backbone_flops) / q2_backbone_flops, 4),
                "kv_cache_mb_at_seq": round(state_b["kv_cache_bytes"] / (1024 * 1024), 3),
                "deltanet_state_mb": round(state_b["deltanet_state_bytes"] / (1024 * 1024), 3),
                "total_cache_mb_at_seq": round(state_b["total_cache_bytes"] / (1024 * 1024), 3),
                "refiner_act_bytes_per_token": energy_act_bytes,
                "cpu_refiner_bench": cpu_bench,
            }
        )

    return {
        "schema": "QWEN-GIMME-EBR-01/compute_accounting/v1",
        "backbone_profile": "Qwen3.5-0.8B (24L: 18 GatedDeltaNet + 6 FullAttn)",
        "seq_len_assumed": seq_len,
        "d_model": d_model,
        "d_energy": d_energy,
        "e2_steps_per_cycle": e2_steps,
        "block_unit_flops_per_token": blk,
        "arms": rows,
    }
