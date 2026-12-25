"""Local CPU/GPU qualification harness for QWEN-GIMME-01 (0.8B 24L primary + 4B 32L secondary).

Produces concrete measured receipts (`receipts/local_qualification_receipt.json`) across:
  1. Primary 24-physical-block Qwen3.5-0.8B deterministic fixture (`0.8b_24l`: Q0=24v, Q1=44v,
     Q2=44v) in FP32 and BF16 with XLA nilpotent GatedDeltaNet enabled, dynamic + static XLA
     cache parity, gradient accumulation across all 24 physical blocks with BPD observer ON vs
     OFF bitwise 0.0 parity, and KahanBF16AdamW small-LR non-underflow parity vs FP32 AdamW.
  2. Secondary 32-physical-block Qwen3.5-4B deterministic fixture (`4b_32l`: Q0=32v, Q1=68v,
     Q2=68v) in FP32 to ensure zero regression on the 4B scale-up profile.
  3. Optional real pretrained `Qwen/Qwen3.5-0.8B` qualification (`--qwen08b-dir`).
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import tempfile
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration

from .bpd_observer import ReadOnlyVisitBPDObserver
from .recurrent_qwen import (
    PINNED_QWEN35_08B_REPO,
    PINNED_QWEN35_08B_REVISION,
    RecurrentQwen35ForCausalLM,
)
from .run_experiment import build_tiny_fixture, run_qualification_gate, set_deterministic_seed
from .schedules import CANONICAL_ARMS, build_schedule
from .tpu_backend import KahanBF16AdamW


def _check_gradient_accumulation(device: torch.device, *, num_layers: int = 24) -> dict[str, Any]:
    """Verify exact gradient accumulation across repeated visits & observer zero-perturbation in backward."""
    backbone = build_tiny_fixture(num_layers=num_layers).to(device=device, dtype=torch.float32)
    x = torch.randint(10, 500, (1, 16), device=device)
    labels = x.clone()
    labels[:, :4] = -100

    out_stats: dict[str, Any] = {}
    for arm in CANONICAL_ARMS:
        sched = build_schedule(arm, layer_types=backbone.config.layer_types, num_layers=num_layers)
        obs = ReadOnlyVisitBPDObserver(sched)

        # Pass 1: observer OFF (with XLA nilpotent delta rule enabled)
        m_off = RecurrentQwen35ForCausalLM(
            backbone, sched, gradient_checkpointing=True, bpd_observer=None, xla_delta_rule=True
        )
        m_off.train()
        backbone.zero_grad(set_to_none=True)
        loss_off = m_off(input_ids=x, labels=labels, use_cache=False, chunked_loss=True, loss_chunk_size=4).loss
        loss_off.backward()
        grads_off = {n: p.grad.detach().clone() for n, p in backbone.named_parameters() if p.grad is not None}

        # Pass 2: observer ON
        m_on = RecurrentQwen35ForCausalLM(
            backbone, sched, gradient_checkpointing=True, bpd_observer=obs, xla_delta_rule=True
        )
        m_on.train()
        backbone.zero_grad(set_to_none=True)
        loss_on = m_on(input_ids=x, labels=labels, use_cache=False, chunked_loss=True, loss_chunk_size=4).loss
        loss_on.backward()
        max_grad_diff = max(
            float((p.grad.detach() - grads_off[n]).abs().max().item())
            for n, p in backbone.named_parameters()
            if p.grad is not None
        )
        all_blocks_have_grad = all(
            any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in layer.parameters())
            for layer in backbone.model.layers
        )
        out_stats[arm] = {
            "profile": sched.profile,
            "num_physical_blocks": num_layers,
            "num_visits": sched.num_visits,
            "loss_diff_obs_on_vs_off": float(abs(loss_on.item() - loss_off.item())),
            "max_grad_diff_obs_on_vs_off": max_grad_diff,
            "all_physical_blocks_received_nonzero_grad": all_blocks_have_grad,
            "observer_recorded_visits": obs.summary()["num_recorded_visits"],
        }
    return out_stats


def _check_kahan_bf16_adamw_small_lr(device: torch.device) -> dict[str, Any]:
    """Prove KahanBF16AdamW tracks FP32 AdamW at lr=2e-5 where naive BF16 AdamW stalls completely."""
    set_deterministic_seed(20261223)
    w0 = torch.ones((64, 64), dtype=torch.float32, device=device)
    g = torch.full((64, 64), 0.1, dtype=torch.float32, device=device)

    p_fp32 = torch.nn.Parameter(w0.clone())
    p_kahan = torch.nn.Parameter(w0.to(torch.bfloat16).clone())
    p_naive = torch.nn.Parameter(w0.to(torch.bfloat16).clone())

    opt_fp32 = torch.optim.AdamW([p_fp32], lr=2e-5, betas=(0.9, 0.95), weight_decay=0.01)
    opt_kahan = KahanBF16AdamW([p_kahan], lr=2e-5, betas=(0.9, 0.95), weight_decay=0.01)
    opt_naive = torch.optim.AdamW([p_naive], lr=2e-5, betas=(0.9, 0.95), weight_decay=0.01)

    n_steps = 400
    for _ in range(n_steps):
        p_fp32.grad = g.clone()
        p_kahan.grad = g.to(torch.bfloat16).clone()
        p_naive.grad = g.to(torch.bfloat16).clone()
        opt_fp32.step()
        opt_kahan.step()
        opt_naive.step()

    fp32_shift = float((p_fp32.detach() - w0).abs().mean().item())
    kahan_shift = float((p_kahan.detach().float() - w0).abs().mean().item())
    naive_shift = float((p_naive.detach().float() - w0).abs().mean().item())
    kahan_vs_fp32 = float((p_kahan.detach().float() - p_fp32.detach()).abs().max().item())
    naive_vs_fp32 = float((p_naive.detach().float() - p_fp32.detach()).abs().max().item())
    passed = (naive_shift == 0.0) and (kahan_shift > 0.005) and (kahan_vs_fp32 < 0.005)
    return {
        "steps": n_steps,
        "lr": 2e-5,
        "fp32_adamw_mean_shift": fp32_shift,
        "kahan_bf16_adamw_mean_shift": kahan_shift,
        "naive_bf16_adamw_mean_shift": naive_shift,
        "kahan_vs_fp32_max_abs_diff": kahan_vs_fp32,
        "naive_vs_fp32_max_abs_diff": naive_vs_fp32,
        "passed": passed,
    }


def _qualify_real_08b_snapshot(snap_dir: Path, device: torch.device, out_dir: Path) -> dict[str, Any]:
    """Qualify real pretrained Qwen3.5-0.8B hybrid-attention weights cleanly with low peak RAM."""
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

    qual_08b = run_qualification_gate(
        model_path=str(snap_dir),
        revision=None,
        dtype_name="bfloat16",
        device_name=str(device),
        profile="0.8b_24l",
        seq_len=256 if device.type == "cuda" else 32,
        out_dir=out_dir / "_tmp_08b",
        local_files_only=True,
        run_export_check=True,
        xla_delta_rule=True,
    )
    return {
        "snapshot_path": f"{PINNED_QWEN35_08B_REPO}@{PINNED_QWEN35_08B_REVISION}",
        "profile": "0.8b_24l",
        "dtype": "bfloat16",
        "causallm_vs_vlm_text_only_bf16_max_abs_diff": vlm_diff,
        "g_inf_passed": qual_08b["stock_parity_passed"],
        "depth_1_1_equivalence": qual_08b["depth_1_1_equivalence"],
        "arm_audits_summary": {
            arm: {
                "lsa_word": a["lsa_word"],
                "num_visits": a["num_visits"],
                "observer_disable_max_abs_diff": a["observer_disable_max_abs_diff"],
                "cache_prefill_decode_max_abs_diff": a["cache_prefill_decode_max_abs_diff"],
                "static_xla_cache_max_abs_diff": a["static_xla_cache_max_abs_diff"],
                "cache_prefill_decode_rel_max_diff": a["cache_prefill_decode_rel_max_diff"],
                "cache_prefill_decode_argmax_match": a["cache_prefill_decode_argmax_match"],
                "forward_tok_per_s": round(a["forward_tok_per_s"], 2),
                "forward_peak_vram_mib": round(a["forward_peak_vram_mib"], 2),
                "passed": a["passed"],
            }
            for arm, a in qual_08b["arm_audits"].items()
        },
        "export_load_parity": qual_08b["export_load_parity"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run QWEN-GIMME-01 local qualification suite (0.8B 24L + 4B 32L).")
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--qwen08b-dir", default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        qual_24l_fp32 = run_qualification_gate(
            model_path="TINY_24L_FIXTURE",
            revision=None,
            dtype_name="float32",
            device_name="cpu",
            profile="0.8b_24l",
            seq_len=64,
            out_dir=td_path / "cpu24_fp32",
            local_files_only=True,
            run_export_check=True,
            xla_delta_rule=True,
        )
        qual_24l_bf16 = run_qualification_gate(
            model_path="TINY_24L_FIXTURE",
            revision=None,
            dtype_name="bfloat16",
            device_name=str(device),
            profile="0.8b_24l",
            seq_len=256 if device.type == "cuda" else 64,
            out_dir=td_path / "bf16_24",
            local_files_only=True,
            run_export_check=True,
            xla_delta_rule=True,
        )
        qual_32l_fp32 = run_qualification_gate(
            model_path="TINY_32L_FIXTURE",
            revision=None,
            dtype_name="float32",
            device_name="cpu",
            profile="4b_32l",
            seq_len=64,
            out_dir=td_path / "cpu32_fp32",
            local_files_only=True,
            run_export_check=False,
            xla_delta_rule=True,
        )

        grad_audit_24l = _check_gradient_accumulation(device, num_layers=24)
        kahan_audit = _check_kahan_bf16_adamw_small_lr(device)

        real_08b = None
        if args.qwen08b_dir and Path(args.qwen08b_dir).exists():
            real_08b = _qualify_real_08b_snapshot(Path(args.qwen08b_dir), device, td_path)

    all_ok = bool(
        qual_24l_fp32["stock_parity_passed"]
        and qual_24l_bf16["stock_parity_passed"]
        and qual_32l_fp32["stock_parity_passed"]
        and kahan_audit["passed"]
        and all(
            v["max_grad_diff_obs_on_vs_off"] == 0.0 and v["all_physical_blocks_received_nonzero_grad"]
            for v in grad_audit_24l.values()
        )
        and (
            real_08b is None
            or (real_08b["g_inf_passed"] and real_08b["causallm_vs_vlm_text_only_bf16_max_abs_diff"] == 0.0)
        )
    )

    receipt = {
        "schema": "QWEN-GIMME-01/local_qualification_receipt/v2",
        "primary_target_model_repo": PINNED_QWEN35_08B_REPO,
        "primary_target_model_revision": PINNED_QWEN35_08B_REVISION,
        "primary_execution_target": "google_colab_tpu_v5e_1",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "python_version": platform.python_version(),
        "fixture_24l_cpu_fp32_xla_rule": qual_24l_fp32,
        "fixture_24l_bf16_xla_rule": qual_24l_bf16,
        "fixture_32l_scaleup_cpu_fp32_xla_rule": qual_32l_fp32,
        "gradient_accumulation_and_observer_backward_audit_24l": grad_audit_24l,
        "kahan_bf16_adamw_small_lr_audit": kahan_audit,
        "real_qwen35_08b_qualification": real_08b,
        "all_local_gates_passed": all_ok,
    }
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"all_local_gates_passed": all_ok}, indent=2))
    return 0 if all_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
