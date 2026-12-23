"""Local CPU/GPU qualification harness for QWEN-GIMME-01.

Produces concrete measured receipts (`receipts/local_qualification_receipt.json`) across:
  1. Exact 32-physical-block Qwen3.5 deterministic fixture (Q0=32v, Q1=68v, Q2=68v)
     on CPU (FP32) and GPU (BF16 + FP32), including gradient accumulation across visits.
  2. Real pretrained Qwen3.5 hybrid-attention checkpoint (`Qwen/Qwen3.5-0.8B` local cache,
     explicitly labeled fixture_mode='qwen35_08b_24l') verifying CausalLM vs VLM text parity,
     VisitIndexedHybridCache prefill+decode parity, BPD disable parity, export/load parity,
     and real-weight throughput/VRAM.
  3. Exact 4B-width (`hidden_size=2560, intermediate_size=9216, vocab=248320`) 4-layer hybrid
     cycle (3 linear + 1 full) GPU microbenchmark measuring exact per-cycle fwd/bwd latency
     and activation VRAM to anchor the itemized H100 80GB estimate.
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration, Qwen3_5TextConfig

from .bpd_observer import ReadOnlyVisitBPDObserver
from .recurrent_qwen import (
    PINNED_QWEN35_4B_REPO,
    PINNED_QWEN35_4B_REVISION,
    RecurrentQwen35ForCausalLM,
    compute_chunked_causal_lm_loss,
)
from .run_experiment import build_tiny_32layer_fixture, run_qualification_gate, set_deterministic_seed
from .schedules import CANONICAL_ARMS, build_schedule


def _measure_4b_width_cycle(device: torch.device, *, seq_len: int = 1024, batch_size: int = 2) -> dict[str, Any]:
    """Measure exact 4B-width single 4-layer hybrid cycle (3 linear + 1 full) on GPU."""
    set_deterministic_seed(20261223)
    cfg = Qwen3_5TextConfig(
        vocab_size=248320,
        hidden_size=2560,
        intermediate_size=9216,
        num_hidden_layers=4,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=256,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        full_attention_interval=4,
        tie_word_embeddings=True,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
        },
    )
    model = Qwen3_5ForCausalLM(cfg).to(device=device, dtype=torch.bfloat16)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    x = torch.randint(10, 200000, (batch_size, seq_len), device=device)
    labels = x.clone()
    labels[:, : seq_len // 2] = -100

    # Measure forward-only (eval)
    model.eval()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        _ = model.model(input_ids=x, use_cache=False)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        iters = 3
        for _ in range(iters):
            _ = model.model(input_ids=x, use_cache=False)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        fwd_s = (time.perf_counter() - t0) / iters
    fwd_peak_mib = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)) if device.type == "cuda" else 0.0

    # Measure forward + backward with gradient checkpointing + chunked CE.
    # To keep local shared-GPU VRAM strictly under 3.4 GiB (while measuring exact 4B decoder
    # block + chunked-CE matmul latency), freeze the 1.21 GiB tied embedding weight gradient
    # buffer only on <= 16 GiB GPUs (decoder blocks remain 100% trainable).
    model.train()
    embed_grad_frozen_for_local_vram = False
    if device.type == "cuda" and torch.cuda.get_device_properties(device).total_memory < 24 * (1024**3):
        model.model.embed_tokens.weight.requires_grad_(False)
        embed_grad_frozen_for_local_vram = True
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    def _one_step(m: Qwen3_5ForCausalLM) -> float:
        m.zero_grad(set_to_none=True)
        out = m.model(input_ids=x, use_cache=False)
        loss, _ = compute_chunked_causal_lm_loss(out.last_hidden_state, m.lm_head.weight, labels, chunk_size=256)
        loss.backward()
        return float(loss.item())

    _ = _one_step(model)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t1 = time.perf_counter()
    last_loss = 0.0
    for _ in range(iters):
        last_loss = _one_step(model)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    fb_s = (time.perf_counter() - t1) / iters
    fb_peak_mib = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)) if device.type == "cuda" else 0.0

    weight_mib = sum(p.numel() * p.element_size() for p in set(model.parameters())) / (1024.0 * 1024.0)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "description": (
            "Exact Qwen3.5-4B width (d=2560, ffn=9216, vocab=248320) "
            "1x 4-layer hybrid cycle (3 linear + 1 full)"
        ),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "dtype": "bfloat16",
        "batch_size": batch_size,
        "seq_len": seq_len,
        "tokens_per_step": batch_size * seq_len,
        "gradient_checkpointing": True,
        "chunked_ce_chunk_size": 256,
        "embed_grad_frozen_for_local_vram": embed_grad_frozen_for_local_vram,
        "cycle_weight_mib": round(weight_mib, 2),
        "fwd_only_cycle_ms": round(fwd_s * 1000.0, 2),
        "fwd_bwd_cycle_ms": round(fb_s * 1000.0, 2),
        "fwd_only_peak_vram_mib": round(fwd_peak_mib, 2),
        "fwd_bwd_peak_vram_mib": round(fb_peak_mib, 2),
        "last_loss_finite": bool(torch.isfinite(torch.tensor(last_loss))),
        "projected_32v_q0_step_ms_local_gpu": round(fb_s * 1000.0 * 8.0, 2),
        "projected_68v_q1q2_step_ms_local_gpu": round(fb_s * 1000.0 * 17.0, 2),
    }


def _check_gradient_accumulation_32l(device: torch.device) -> dict[str, Any]:
    """Verify exact gradient accumulation across repeated visits & observer zero-perturbation in backward."""
    backbone = build_tiny_32layer_fixture().to(device=device, dtype=torch.float32)
    x = torch.randint(10, 500, (1, 16), device=device)
    labels = x.clone()
    labels[:, :4] = -100

    out_stats: dict[str, Any] = {}
    for arm in CANONICAL_ARMS:
        sched = build_schedule(arm, layer_types=backbone.config.layer_types)
        obs = ReadOnlyVisitBPDObserver(sched)

        # Pass 1: observer OFF
        m_off = RecurrentQwen35ForCausalLM(backbone, sched, gradient_checkpointing=True, bpd_observer=None)
        m_off.train()
        backbone.zero_grad(set_to_none=True)
        loss_off = m_off(input_ids=x, labels=labels, use_cache=False, chunked_loss=True, loss_chunk_size=4).loss
        loss_off.backward()
        grads_off = {n: p.grad.detach().clone() for n, p in backbone.named_parameters() if p.grad is not None}

        # Pass 2: observer ON
        m_on = RecurrentQwen35ForCausalLM(backbone, sched, gradient_checkpointing=True, bpd_observer=obs)
        m_on.train()
        backbone.zero_grad(set_to_none=True)
        loss_on = m_on(input_ids=x, labels=labels, use_cache=False, chunked_loss=True, loss_chunk_size=4).loss
        loss_on.backward()
        max_grad_diff = max(
            float((p.grad.detach() - grads_off[n]).abs().max().item())
            for n, p in backbone.named_parameters()
            if p.grad is not None
        )
        all_32_have_grad = all(
            any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in layer.parameters())
            for layer in backbone.model.layers
        )
        out_stats[arm] = {
            "num_visits": sched.num_visits,
            "loss_diff_obs_on_vs_off": float(abs(loss_on.item() - loss_off.item())),
            "max_grad_diff_obs_on_vs_off": max_grad_diff,
            "all_32_physical_blocks_received_nonzero_grad": all_32_have_grad,
            "observer_recorded_visits": obs.summary()["num_recorded_visits"],
        }
    return out_stats


def _qualify_real_08b_snapshot(snap_dir: Path, device: torch.device, out_dir: Path) -> dict[str, Any]:
    """Qualify real pretrained Qwen3.5-0.8B hybrid-attention weights cleanly with low peak RAM."""
    # 1. Text-only CausalLM vs ConditionalGeneration parity (BF16/FP32 sequentially to keep RAM < 3.5 GB)
    tok = AutoTokenizer.from_pretrained(str(snap_dir), local_files_only=True)
    inp = tok('Return JSON: {"ok":true}', return_tensors="pt")
    m_txt = Qwen3_5ForCausalLM.from_pretrained(
        str(snap_dir), dtype=torch.bfloat16, device_map="cpu", local_files_only=True
    ).eval()
    with torch.no_grad():
        logits_txt = m_txt(**inp, use_cache=True).logits.float().clone()
    del m_txt
    gc.collect()

    m_vlm = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(snap_dir), dtype=torch.bfloat16, device_map="cpu", local_files_only=True
    ).eval()
    with torch.no_grad():
        logits_vlm = m_vlm(**inp, use_cache=True).logits.float().clone()
    del m_vlm
    gc.collect()
    vlm_diff = float((logits_txt - logits_vlm).abs().max().item())

    # 2. Full G_INF gate in BF16 (fixture_mode='qwen35_08b_24l', seq_len=32 on CPU / 256 on CUDA)
    qual_08b = run_qualification_gate(
        model_path=str(snap_dir),
        revision=None,
        dtype_name="bfloat16",
        device_name=str(device),
        fixture_mode="qwen35_08b_24l",
        seq_len=256 if device.type == "cuda" else 32,
        out_dir=out_dir / "_tmp_08b",
        local_files_only=True,
        run_export_check=True,
    )
    return {
        "snapshot_path": "Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17",
        "fixture_mode": "qwen35_08b_24l",
        "dtype": "bfloat16",
        "note": "Real pretrained Qwen3.5 hybrid-attention proxy (24 layers); NOT a substitute for 32-layer 4B weights.",
        "causallm_vs_vlm_text_only_bf16_max_abs_diff": vlm_diff,
        "g_inf_passed": qual_08b["stock_parity_passed"],
        "depth_1_1_equivalence": qual_08b["depth_1_1_equivalence"],
        "arm_audits_summary": {
            arm: {
                "lsa_word": a["lsa_word"],
                "num_visits": a["num_visits"],
                "observer_disable_max_abs_diff": a["observer_disable_max_abs_diff"],
                "cache_prefill_decode_max_abs_diff": a["cache_prefill_decode_max_abs_diff"],
                "cache_prefill_decode_mean_abs_diff": a["cache_prefill_decode_mean_abs_diff"],
                "cache_prefill_decode_rel_max_diff": a["cache_prefill_decode_rel_max_diff"],
                "cache_prefill_decode_argmax_match": a["cache_prefill_decode_argmax_match"],
                "logit_max_abs_scale": a["logit_max_abs_scale"],
                "forward_tok_per_s": round(a["forward_tok_per_s"], 2),
                "forward_peak_vram_mib": round(a["forward_peak_vram_mib"], 2),
                "passed": a["passed"],
            }
            for arm, a in qual_08b["arm_audits"].items()
        },
        "export_load_parity": qual_08b["export_load_parity"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run QWEN-GIMME-01 local CPU/GPU qualification suite.")
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--qwen08b-dir", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip-4b-cycle", action="store_true", default=False)
    args = parser.parse_args(argv)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        qual_32l_fp32_cpu = run_qualification_gate(
            model_path="TINY_32L_FIXTURE",
            revision=None,
            dtype_name="float32",
            device_name="cpu",
            fixture_mode=None,
            seq_len=64,
            out_dir=td_path / "cpu32_fp32",
            local_files_only=True,
            run_export_check=True,
        )
        qual_32l_bf16 = run_qualification_gate(
            model_path="TINY_32L_FIXTURE",
            revision=None,
            dtype_name="bfloat16",
            device_name=str(device),
            fixture_mode=None,
            seq_len=256 if device.type == "cuda" else 64,
            out_dir=td_path / "bf16_32",
            local_files_only=True,
            run_export_check=True,
        )

        grad_audit = _check_gradient_accumulation_32l(device)
        cycle_4b = None
        if not args.skip_4b_cycle:
            cycle_4b = _measure_4b_width_cycle(
                device,
                seq_len=1024 if device.type == "cuda" else 64,
                batch_size=2 if device.type == "cuda" else 1,
            )

        real_08b = None
        if args.qwen08b_dir and Path(args.qwen08b_dir).exists():
            real_08b = _qualify_real_08b_snapshot(Path(args.qwen08b_dir), device, td_path)

    receipt = {
        "schema": "QWEN-GIMME-01/local_qualification_receipt/v1",
        "target_model_repo": PINNED_QWEN35_4B_REPO,
        "target_model_revision": PINNED_QWEN35_4B_REVISION,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "python_version": platform.python_version(),
        "fixture_32l_cpu_fp32": qual_32l_fp32_cpu,
        "fixture_32l_bf16": qual_32l_bf16,
        "gradient_accumulation_and_observer_backward_audit": grad_audit,
        "exact_4b_width_4layer_cycle_bench": cycle_4b,
        "real_qwen35_08b_proxy_qualification": real_08b,
        "all_local_gates_passed": bool(
            qual_32l_fp32_cpu["stock_parity_passed"]
            and qual_32l_bf16["stock_parity_passed"]
            and all(
                v["max_grad_diff_obs_on_vs_off"] == 0.0 and v["all_32_physical_blocks_received_nonzero_grad"]
                for v in grad_audit.values()
            )
            and (
                real_08b is None
                or (real_08b["g_inf_passed"] and real_08b["causallm_vs_vlm_text_only_bf16_max_abs_diff"] == 0.0)
            )
        ),
    }
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"all_local_gates_passed": receipt["all_local_gates_passed"]}, indent=2))
    return 0 if receipt["all_local_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
