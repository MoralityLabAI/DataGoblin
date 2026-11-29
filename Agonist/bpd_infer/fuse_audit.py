# ruff: noqa: E501
"""FUSE-01..14 inference applicability audit & dense-vs-factored arithmetic verifier.

Explicitly separates backward-pass-only FUSE mechanisms (excluded from inference
speedup accounting) from mechanisms that genuinely execute during @inference_mode.
"""

from __future__ import annotations

import time
from typing import Any

import torch
from torch.nn import functional as F

FUSE_MECHANISM_REGISTRY: tuple[dict[str, Any], ...] = (
    {
        "id": "FUSE-05..11",
        "mechanism": "StepResidualPool detached primal & independent factor adjoints (incl. PGD mask-only & calibration scopes)",
        "applies_to_inference": False,
        "category": "backward_pass_only",
        "inference_speedup_accounting": "EXCLUDED",
        "reason": "Reuses residual D = W - (VU)^T across repeated autograd backward calls during BPD training; inference has no V/U training residual reconstruction.",
    },
    {
        "id": "FUSE-12..13",
        "mechanism": "Precision-aware BF16 compute-dtype residual storage & _SharedCastPrimal.backward",
        "applies_to_inference": False,
        "category": "backward_pass_only",
        "inference_speedup_accounting": "EXCLUDED",
        "reason": "Eliminates repeated autograd ToCopyBackward0 casts of D, V, U for joint backward; inference runs under torch.inference_mode() with no backward graph.",
    },
    {
        "id": "FUSE-14",
        "mechanism": "FrozenProjectionCastPool (saved-tensor cast dedup for frozen FP32 projections under BF16 autocast)",
        "applies_to_inference": False,
        "category": "backward_pass_only_in_training_form",
        "inference_speedup_accounting": "EXCLUDED_IN_AUTOGRAD_FORM",
        "reason": "FUSE-14's VRAM win comes from collapsing R*T autograd-saved BF16 weight copies. Under inference_mode() no cast is retained across visits, though pre-casting weights once to persistent BF16 eliminates per-visit FP32->BF16 conversion compute.",
    },
    {
        "id": "INFER-PRECAST-BF16",
        "mechanism": "Persistent pre-cast BF16 weight storage (load safetensors directly to BF16 without per-visit autocast)",
        "applies_to_inference": True,
        "category": "exact_execution_optimization",
        "inference_speedup_accounting": "ADMITTED_EXACT",
        "reason": "Eliminates 24..84 per-visit FP32->BF16 casts per token and halves weight memory bandwidth (3.81 -> 1.91 GiB for Aleph 1B) with exact parity vs BF16 autocast.",
    },
    {
        "id": "INFER-SHARED-PREFILL-INCREMENTAL-K",
        "mechanism": "Shared entry block (block 0) + incremental core-loop continuation across K=1,2,3,4,6,8 (DG-CERTSTOP-05 extension)",
        "applies_to_inference": True,
        "category": "exact_execution_optimization",
        "inference_speedup_accounting": "ADMITTED_EXACT",
        "reason": "Blocks 0..(1..10)^k depend only on visits <= k; continuing from loop k to k+1 reuses exact states and per-visit KV caches with 0.0 ULP error vs cold K+1.",
    },
    {
        "id": "INFER-FLOODGATES-EXACT",
        "mechanism": "Floodgates speculative drafting (shallow K=1 + BPD adapter directions) verified by exact full-K target",
        "applies_to_inference": True,
        "category": "exact_execution_optimization",
        "inference_speedup_accounting": "ADMITTED_EXACT",
        "reason": "Draft proposals are verified in one chunked target pass with exact KV rollback; greedy output matches serial target 100% identically.",
    },
    {
        "id": "INFER-BPD-FACTORED-EXACT-VS-TRUNC",
        "mechanism": "BPD factored linear W = V U + D vs truncated/component-selective W_eff = V diag(w_k) U + g_k D",
        "applies_to_inference": True,
        "category": "approximate_model_modification",
        "inference_speedup_accounting": "SEPARATE_APPROXIMATE_ONLY",
        "reason": "Evaluating exact (x V) U + x D costs STRICTLY MORE FLOPs than dense x W (2*r*(d_in+d_out) extra MACs). Only dropping/replacing D (approximate) reduces MACs.",
    },
)


def audit_fuse_inference_applicability(
    width: int = 512,
    rank: int = 32,
    seq_len: int = 32,
    loops: int = 4,
    seed: int = 1401,
) -> dict[str, Any]:
    """Executable witness proving exact dense-vs-factored cost & precast BF16 parity."""
    g = torch.Generator().manual_seed(seed)
    w_fp32 = torch.randn(width, width, generator=g, dtype=torch.float32) * (width**-0.5)
    v = torch.randn(width, rank, generator=g, dtype=torch.float32) * (width**-0.5)
    u = torch.randn(rank, width, generator=g, dtype=torch.float32) * (rank**-0.5)
    d_mat = w_fp32 - (v @ u).T
    x_fp32 = torch.randn(1, seq_len, width, generator=g, dtype=torch.float32)

    w_bf16 = w_fp32.to(torch.bfloat16)
    x_bf16 = x_fp32.to(torch.bfloat16)

    with torch.inference_mode():
        # 1. Pre-cast BF16 exact parity vs autocast BF16
        t0 = time.perf_counter()
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            y_ac = x_fp32
            for _ in range(loops):
                y_ac = F.linear(y_ac, w_fp32)
        t_ac_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        y_pre = x_bf16
        for _ in range(loops):
            y_pre = F.linear(y_pre, w_bf16)
        t_pre_ms = (time.perf_counter() - t0) * 1000.0

        precast_max_abs = float((y_ac.float() - y_pre.float()).abs().max().item())
        precast_bitwise = bool(torch.equal(y_ac.to(torch.bfloat16).view(torch.uint8), y_pre.view(torch.uint8)))

        # 2. Exact dense x @ W.T vs exact factored (x @ V) @ U + x @ D.T
        dense_macs = seq_len * width * width * loops
        exact_factored_macs = seq_len * (width * width + 2 * width * rank) * loops
        truncated_bpd_macs = seq_len * (2 * width * rank) * loops

        y_dense = F.linear(x_fp32, w_fp32)
        y_exact_fact = (x_fp32 @ v) @ u + F.linear(x_fp32, d_mat)
        y_trunc = (x_fp32 @ v) @ u

        exact_fact_max_abs = float((y_dense - y_exact_fact).abs().max().item())
        trunc_rel_err = float((y_dense - y_trunc).norm() / y_dense.norm().clamp_min(1e-12))

    return {
        "schema": "bpd.infer.01.fuse_audit.v1",
        "mechanisms": list(FUSE_MECHANISM_REGISTRY),
        "backward_only_excluded_count": sum(1 for m in FUSE_MECHANISM_REGISTRY if not m["applies_to_inference"]),
        "exact_inference_admitted_count": sum(
            1 for m in FUSE_MECHANISM_REGISTRY if m["category"] == "exact_execution_optimization"
        ),
        "approximate_modification_count": sum(
            1 for m in FUSE_MECHANISM_REGISTRY if m["category"] == "approximate_model_modification"
        ),
        "executable_witnesses": {
            "width": width,
            "rank": rank,
            "seq_len": seq_len,
            "loops": loops,
            "precast_bf16_vs_autocast_max_abs": precast_max_abs,
            "precast_bf16_bitwise_equal": precast_bitwise,
            "autocast_ms": round(t_ac_ms, 4),
            "precast_ms": round(t_pre_ms, 4),
            "dense_macs": dense_macs,
            "exact_factored_macs": exact_factored_macs,
            "exact_factored_overhead_ratio": round(exact_factored_macs / dense_macs, 4),
            "exact_factored_max_abs": exact_fact_max_abs,
            "truncated_bpd_macs": truncated_bpd_macs,
            "truncated_bpd_mac_ratio": round(truncated_bpd_macs / dense_macs, 4),
            "truncated_bpd_rel_l2_error": round(trunc_rel_err, 6),
        },
    }
