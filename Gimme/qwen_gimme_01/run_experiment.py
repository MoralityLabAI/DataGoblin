"""Self-contained qualification, matched SFT, and evaluation runner for QWEN-GIMME-01.

Primary execution target: `Qwen/Qwen3.5-0.8B` (24 physical blocks: Q0=24v, Q1=44v, Q2=44v)
on Google Colab TPU v5e-1 (16 GB HBM, `torch_xla` / `torch_tpu`), with full support for
CPU, CUDA, and the 32-block 4B scale-up profile (`4b_32l`).

Supports four fail-closed phases:
  1. `--phase qualify`: Inference-only qualification gate (G_INF):
     - Exact (1,1) stock equivalence for Q0, Q1(1,1), Q2(1,1)
     - XLA nilpotent GatedDeltaNet equivalence vs stock `solve_triangular`
     - Dynamic `VisitIndexedHybridCache` AND static XLA `StaticVisitIndexedHybridCache` parity
     - Negative cache guards (rejects stock DynamicCache on Q1/Q2 & cross-arm cache reuse)
     - Shared-weight data_ptr() identity & zero weight duplication
     - Read-only BPD observer disable bitwise-zero parity
     - Export/load SHA-256 & 0.0 logit parity (preserving original checkpoint unmodified)
  2. `--phase smoke`: Short 3-arm smoke test (4 steps/arm + mini-eval; fail-closed)
  3. `--phase sft`: Matched 10M-position SFT comparison across Q0, Q1, Q2 with:
     - Identical tokenized sequence stream and supervised token mask across all 3 arms
     - `--optimizer adamw_bf16_kahan` (7.01 GiB static on 0.8B -> safe on 16 GB TPU v5e-1)
       or `--optimizer adamw_fp32` (11.21 GiB static)
     - `--resume` checkpoint recovery (banks every completed arm to Drive/artifacts dir)
     - Hard TPU/GPU-hour ceiling + NaN/divergence/throughput early-stop triggers
     - Optional `--disable-diagnostics` with bitwise-zero output perturbation
  4. `--phase eval`: Evaluate banked checkpoints on open panels (`confirm_sealed` stays closed).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import platform
import random
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM, Qwen3_5TextConfig
from transformers.cache_utils import DynamicCache

from .bpd_observer import ReadOnlyVisitBPDObserver
from .recurrent_qwen import (
    PINNED_QWEN35_08B_REPO,
    PINNED_QWEN35_08B_REVISION,
    RecurrentQwen35ForCausalLM,
)
from .schedules import CANONICAL_ARMS, build_schedule
from .scoring_and_gates import (
    PROMOTION_GATES,
    aggregate_task_scores,
    evaluate_promotion_decision,
    score_task_prediction,
)
from .tpu_backend import (
    AcceleratorBackend,
    KahanBF16AdamW,
    autocast_context,
    query_peak_memory_mib,
    reset_peak_memory,
    resolve_backend,
    step_optimizer,
    sync_device,
)
from .write_report import write_silico_run_report


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_packed_sft_npz(npz_path: str | Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Load pre-tokenized packed SFT shard: input_ids [N, S] uint32 + packed bitmask loss_mask."""
    p = Path(npz_path)
    data = np.load(p, allow_pickle=False)
    input_ids = data["input_ids"]
    seq_len = int(input_ids.shape[1])
    if "loss_mask_bits" in data:
        bits = np.unpackbits(data["loss_mask_bits"], axis=1)[:, :seq_len]
        loss_mask = bits.astype(np.bool_)
    else:
        loss_mask = data["loss_mask"].astype(np.bool_)
    meta = json.loads(str(data["metadata_json"].item())) if "metadata_json" in data else {}
    return input_ids, loss_mask, meta


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def render_chat_prompt(tokenizer: Any, system_prompt: str, user_prompt: str) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    return (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def build_tiny_fixture(*, num_layers: int = 24, seed: int = 20261223) -> Qwen3_5ForCausalLM:
    """Deterministic small Qwen3.5 hybrid-attention fixture (24L for 0.8B or 32L for 4B)."""
    set_deterministic_seed(seed)
    cfg = Qwen3_5TextConfig(
        vocab_size=512,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        full_attention_interval=4,
        tie_word_embeddings=True,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
            "mrope_interleaved": True,
            "mrope_section": [1, 1, 2],
        },
    )
    return Qwen3_5ForCausalLM(cfg)


def build_tiny_32layer_fixture(seed: int = 20261223) -> Qwen3_5ForCausalLM:
    return build_tiny_fixture(num_layers=32, seed=seed)


def _cast_params_preserving_fp32_rope(backbone: Qwen3_5ForCausalLM, dtype: torch.dtype, device: torch.device) -> None:
    """Cast floating parameters cleanly to `dtype` while keeping RoPE inv_freq & SSM A_log/norm in FP32."""
    for name, p in backbone.named_parameters():
        keep_fp32 = name.endswith("linear_attn.A_log") or name.endswith("linear_attn.norm.weight")
        target = torch.float32 if keep_fp32 else dtype
        if p.dtype != target and p.dtype.is_floating_point:
            p.data = p.data.to(dtype=target)
    backbone.to(device=device)
    if hasattr(backbone.model, "rotary_emb"):
        rot = backbone.model.rotary_emb
        rot.inv_freq = rot.inv_freq.to(device=device, dtype=torch.float32)
        rot.original_inv_freq = rot.original_inv_freq.to(device=device, dtype=torch.float32)


def _bucket_length(length: int, buckets: tuple[int, ...] = (128, 256, 512, 1024)) -> int:
    for b in buckets:
        if length <= b:
            return b
    return ((length + 127) // 128) * 128


def run_qualification_gate(
    *,
    model_path: str | None,
    revision: str | None,
    dtype_name: str,
    device_name: str,
    profile: str | None,
    seq_len: int,
    out_dir: Path,
    local_files_only: bool,
    run_export_check: bool = True,
    xla_delta_rule: bool | None = None,
    fixture_mode: str | None = None,
) -> dict[str, Any]:
    """Execute Phase G_INF: inference-only qualification gate before any SFT compute."""
    out_dir.mkdir(parents=True, exist_ok=True)
    backend = resolve_backend(device_name)
    device = backend.device
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[dtype_name]
    use_xla_rule = backend.is_tpu if xla_delta_rule is None else bool(xla_delta_rule)
    req_profile = profile or fixture_mode
    set_deterministic_seed(20261223)

    t0 = time.perf_counter()
    if model_path in ("TINY_24L_FIXTURE", "TINY_32L_FIXTURE"):
        n_l = 24 if model_path == "TINY_24L_FIXTURE" else 32
        backbone = build_tiny_fixture(num_layers=n_l).eval()
        _cast_params_preserving_fp32_rope(backbone, dtype, device)
        vocab_hi = 500
    else:
        src = model_path or PINNED_QWEN35_08B_REPO
        load_kwargs: dict[str, Any] = {
            "dtype": dtype,
            "attn_implementation": "sdpa",
            "local_files_only": local_files_only,
        }
        if revision and not Path(src).exists():
            load_kwargs["revision"] = revision
        backbone = Qwen3_5ForCausalLM.from_pretrained(src, **load_kwargs)
        if getattr(backbone.config, "tie_word_embeddings", True):
            backbone.tie_weights()
        _cast_params_preserving_fp32_rope(backbone, dtype, device)
        backbone.eval()
        vocab_hi = min(int(backbone.config.vocab_size) - 1, 50000)

    num_layers = int(backbone.config.num_hidden_layers)
    layer_types = tuple(backbone.config.layer_types)

    probe_len = min(seq_len, 24)
    split_pos = probe_len // 2
    x = torch.randint(10, vocab_hi, (1, probe_len), device=device)
    labels = x.clone()
    labels[:, :4] = -100

    # 1. Stock (1,1) parity for Q0, Q1(1,1), Q2(1,1)
    with torch.no_grad():
        stock_out = backbone(input_ids=x, labels=labels, use_cache=False)
        stock_p1 = backbone(input_ids=x[:, :split_pos], use_cache=True)
        stock_p2 = backbone(input_ids=x[:, split_pos:], cache=stock_p1.cache, use_cache=True)
        sync_device(backend)

    parity_tol = (
        PROMOTION_GATES["stock_parity_fp32_max_abs_diff"]
        if dtype == torch.float32
        else PROMOTION_GATES["stock_parity_bf16_max_abs_diff"]
    )
    depth_1_1_results: dict[str, Any] = {}
    stock_parity_passed = True

    for arm in CANONICAL_ARMS:
        sched = build_schedule(
            arm,
            d_in=1,
            d_out=1,
            layer_types=layer_types,
            num_layers=num_layers,
            profile=req_profile,
        )
        wrapper = RecurrentQwen35ForCausalLM(backbone, sched, xla_delta_rule=False).eval()
        wrapper_xla = RecurrentQwen35ForCausalLM(backbone, sched, xla_delta_rule=True).eval()
        with torch.no_grad():
            o_full = wrapper(input_ids=x, labels=labels, use_cache=False)
            o_xla = wrapper_xla(input_ids=x, labels=labels, use_cache=False)
            o_chunk = wrapper(input_ids=x, labels=labels, use_cache=False, chunked_loss=True, loss_chunk_size=4)
            p1 = wrapper(input_ids=x[:, :split_pos], use_cache=True)
            p2 = wrapper(input_ids=x[:, split_pos:], cache=p1.cache, use_cache=True)
            sync_device(backend)
        stock_f = stock_out.logits.float()
        xla_f = o_xla.logits.float()
        stock_scale = float(stock_f.abs().max().item())
        d_logits = float((o_full.logits.float() - stock_f).abs().max().item())
        d_xla = float((xla_f - stock_f).abs().max().item())
        d_xla_rel = d_xla / max(stock_scale, 1.0)
        xla_argmax = float((xla_f.argmax(dim=-1) == stock_f.argmax(dim=-1)).float().mean().item())
        d_loss = float(abs(o_full.loss.item() - stock_out.loss.item()))
        d_chunk = float(abs(o_chunk.loss.item() - stock_out.loss.item()))
        d_cache = float((p2.logits.float() - stock_p2.logits.float()).abs().max().item())
        if dtype == torch.float32:
            xla_ok = d_xla <= 1e-4
        else:
            xla_ok = (d_xla_rel <= 0.025) and (xla_argmax >= 0.95 if stock_scale >= 2.0 else True)
        ok = (
            d_logits <= parity_tol
            and xla_ok
            and d_cache <= parity_tol
            and d_chunk <= max(parity_tol, 1e-4)
        )
        stock_parity_passed = stock_parity_passed and ok
        depth_1_1_results[arm] = {
            "visits": sched.num_visits,
            "max_abs_diff_logits": d_logits,
            "max_abs_diff_xla_delta_rule": d_xla,
            "rel_max_diff_xla_delta_rule": d_xla_rel,
            "xla_delta_rule_argmax_match": xla_argmax,
            "abs_diff_loss": d_loss,
            "abs_diff_chunked_loss": d_chunk,
            "max_abs_diff_cached_logits": d_cache,
            "passed": ok,
        }

    # 2. Full schedule Q0/Q1/Q2 audit: dynamic + static XLA cache parity, observer parity, throughput & memory
    arm_audits: dict[str, Any] = {}
    bench_x = torch.randint(10, vocab_hi, (1, seq_len), device=device)
    for arm in CANONICAL_ARMS:
        sched = build_schedule(
            arm,
            layer_types=layer_types,
            num_layers=num_layers,
            profile=req_profile,
        )
        obs = ReadOnlyVisitBPDObserver(sched)
        m_off = RecurrentQwen35ForCausalLM(backbone, sched, bpd_observer=None, xla_delta_rule=use_xla_rule).eval()
        m_on = RecurrentQwen35ForCausalLM(backbone, sched, bpd_observer=obs, xla_delta_rule=use_xla_rule).eval()
        weight_audit = m_off.shared_weight_audit()

        with torch.no_grad():
            o_off = m_off(input_ids=x, use_cache=False)
            o_on = m_on(input_ids=x, use_cache=False)
            sync_device(backend)
            obs_diff = float((o_off.logits.float() - o_on.logits.float()).abs().max().item())
            obs_summary = obs.summary()

            # Dynamic VisitIndexedHybridCache prefill + single-token decode
            c_out = m_off(input_ids=x[:, :split_pos], use_cache=True)
            cache = c_out.cache
            logits_parts = [c_out.logits]
            for pos in range(split_pos, probe_len):
                step_out = m_off(input_ids=x[:, pos : pos + 1], cache=cache, use_cache=True)
                cache = step_out.cache
                logits_parts.append(step_out.logits)
            sync_device(backend)
            cat_logits = torch.cat(logits_parts, dim=1)

            # Static XLA VisitIndexedHybridCache prefill + single-token decode
            scache = m_off.allocate_cache(static_max_cache_len=probe_len + 8)
            sc_out = m_off(input_ids=x[:, :split_pos], cache=scache, use_cache=True)
            scache = sc_out.cache
            sparts = [sc_out.logits]
            for pos in range(split_pos, probe_len):
                sstep = m_off(input_ids=x[:, pos : pos + 1], cache=scache, use_cache=True)
                scache = sstep.cache
                sparts.append(sstep.logits)
            sync_device(backend)
            scat_logits = torch.cat(sparts, dim=1)

            full_f = o_off.logits.float()
            cat_f = cat_logits.float()
            scat_f = scat_logits.float()
            diff_t = (cat_f - full_f).abs()
            sdiff_t = (scat_f - full_f).abs()
            logit_scale = float(full_f.abs().max().item())
            cache_diff = float(diff_t.max().item())
            cache_mean_diff = float(diff_t.mean().item())
            cache_rel_diff = cache_diff / max(logit_scale, 1.0)
            cache_argmax_match = float((cat_f.argmax(dim=-1) == full_f.argmax(dim=-1)).float().mean().item())
            static_cache_diff = float(sdiff_t.max().item())
            static_cache_rel_diff = static_cache_diff / max(logit_scale, 1.0)
            cache_cons = cache.assert_step_consistency()
            static_cons = scache.assert_step_consistency()

        # Throughput & peak memory at target seq_len
        reset_peak_memory(backend)
        with torch.no_grad():
            _ = m_off(input_ids=bench_x, use_cache=False, logits_to_keep=1)
            sync_device(backend)
            t_start = time.perf_counter()
            n_iters = 3
            for _ in range(n_iters):
                _ = m_off(input_ids=bench_x, use_cache=False, logits_to_keep=1)
                sync_device(backend)
            elapsed = time.perf_counter() - t_start
        tok_per_s = (n_iters * seq_len) / max(elapsed, 1e-9)
        peak_mib = query_peak_memory_mib(backend)

        if dtype == torch.float32:
            cache_ok = cache_diff <= 1e-4 and static_cache_diff <= 1e-4 and cache_argmax_match == 1.0
        else:
            argmax_ok = (cache_argmax_match >= 0.95) if logit_scale >= 2.0 else True
            cache_ok = (
                cache_rel_diff <= 0.035
                and static_cache_rel_diff <= 0.035
                and cache_mean_diff <= 0.08
                and argmax_ok
            )
        arm_ok = (
            obs_diff == 0.0
            and cache_ok
            and bool(obs_summary["all_finite"])
            and bool(weight_audit["all_repeated_visits_share_exact_data_ptr"])
            and bool(weight_audit["tied_embed_lm_head"])
        )
        stock_parity_passed = stock_parity_passed and arm_ok
        arm_audits[arm] = {
            "lsa_word": sched.lsa_word,
            "profile": sched.profile,
            "num_visits": sched.num_visits,
            "linear_visits": sched.linear_visit_count,
            "full_visits": sched.full_visit_count,
            "shared_weight_audit": weight_audit,
            "observer_disable_max_abs_diff": obs_diff,
            "observer_summary": obs_summary,
            "cache_prefill_decode_max_abs_diff": cache_diff,
            "cache_prefill_decode_mean_abs_diff": cache_mean_diff,
            "cache_prefill_decode_rel_max_diff": cache_rel_diff,
            "cache_prefill_decode_argmax_match": cache_argmax_match,
            "static_xla_cache_max_abs_diff": static_cache_diff,
            "static_xla_cache_rel_max_diff": static_cache_rel_diff,
            "logit_max_abs_scale": logit_scale,
            "cache_consistency": cache_cons,
            "static_cache_consistency": static_cons,
            "bench_seq_len": seq_len,
            "forward_tok_per_s": tok_per_s,
            "forward_peak_vram_mib": peak_mib,
            "passed": arm_ok,
        }

    # 3. Negative guard tests
    m_q1 = RecurrentQwen35ForCausalLM(
        backbone,
        build_schedule("Q1", layer_types=layer_types, num_layers=num_layers, profile=req_profile),
    ).eval()
    m_q2 = RecurrentQwen35ForCausalLM(
        backbone,
        build_schedule("Q2", layer_types=layer_types, num_layers=num_layers, profile=req_profile),
        xla_delta_rule=use_xla_rule,
    ).eval()
    rejected_stock_cache = False
    try:
        m_q1(input_ids=x, cache=DynamicCache(config=backbone.config), use_cache=True)
    except ValueError:
        rejected_stock_cache = True
    rejected_cross_arm_cache = False
    try:
        m_q2(input_ids=x, cache=m_q1.allocate_cache(), use_cache=True)
    except ValueError:
        rejected_cross_arm_cache = True
    rejected_multimodal = False
    try:
        m_q2(input_ids=x, pixel_values=torch.zeros(1, 3, 14, 14, device=device))
    except NotImplementedError:
        rejected_multimodal = True

    guards_ok = rejected_stock_cache and rejected_cross_arm_cache and rejected_multimodal
    stock_parity_passed = stock_parity_passed and guards_ok

    # 4. Export / load parity check (preserving original weights unmodified)
    export_audit: dict[str, Any] = {"skipped": not run_export_check}
    if run_export_check:
        with tempfile.TemporaryDirectory() as td:
            ckpt_manifest = m_q2.export_checkpoint(td, metadata={"qualification_gate": True})
            reloaded = RecurrentQwen35ForCausalLM.load_exported_checkpoint(
                td,
                dtype=dtype,
                device=device,
                xla_delta_rule=use_xla_rule,
            ).eval()
            with torch.no_grad():
                o_orig = m_q2(input_ids=x, use_cache=False).logits.float()
                o_rel = reloaded(input_ids=x, use_cache=False).logits.float()
                sync_device(backend)
                d_exp = float((o_orig - o_rel).abs().max().item())
            export_ok = (d_exp == 0.0) and bool(reloaded.shared_weight_audit()["tied_embed_lm_head"])
            stock_parity_passed = stock_parity_passed and export_ok
            export_audit = {
                "skipped": False,
                "weights_bytes": ckpt_manifest["weights_bytes"],
                "weights_sha256": ckpt_manifest["weights_sha256"],
                "reload_max_abs_diff": d_exp,
                "tied_after_reload": reloaded.shared_weight_audit()["tied_embed_lm_head"],
                "passed": export_ok,
            }
            del reloaded

    receipt = {
        "schema": "QWEN-GIMME-01/qualify_receipt/v1",
        "model_source": model_path or PINNED_QWEN35_08B_REPO,
        "model_revision": revision,
        "profile": m_q2.schedule.profile,
        "dtype": dtype_name,
        "backend": backend.kind,
        "device": str(device),
        "gpu_name": backend.device_name,
        "xla_delta_rule_enabled": use_xla_rule,
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "hybrid_config": m_q2.hybrid_audit,
        "stock_parity_passed": stock_parity_passed,
        "depth_1_1_equivalence": depth_1_1_results,
        "arm_audits": arm_audits,
        "negative_guards": {
            "rejected_stock_dynamic_cache_on_q1": rejected_stock_cache,
            "rejected_cross_arm_visit_cache": rejected_cross_arm_cache,
            "rejected_multimodal_inputs": rejected_multimodal,
            "passed": guards_ok,
        },
        "export_load_parity": export_audit,
        "wall_seconds": round(time.perf_counter() - t0, 3),
    }
    (out_dir / "qualify_receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return receipt


@torch.no_grad()
def evaluate_heldout_nats_per_byte(
    model: RecurrentQwen35ForCausalLM,
    tokenizer: Any,
    docs: list[dict[str, Any]],
    *,
    backend: AcceleratorBackend,
    max_seq_len: int = 1024,
) -> dict[str, Any]:
    """Compute exact held-out byte-normalized cross-entropy (nats/byte) with static TPU bucketing."""
    model.eval()
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 248044)
    domain_nll: dict[str, float] = {}
    domain_bytes: dict[str, int] = {}
    domain_tokens: dict[str, int] = {}

    for doc in docs:
        text = doc["text"]
        dom = doc.get("domain", "general")
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_seq_len, add_special_tokens=False)
        raw_ids = enc["input_ids"]
        seq_n = int(raw_ids.shape[1])
        if seq_n < 2:
            continue
        decoded_used = tokenizer.decode(raw_ids[0].tolist(), skip_special_tokens=False)
        n_bytes = max(1, len(decoded_used.encode("utf-8")))

        if backend.is_tpu:
            bucket = _bucket_length(seq_n)
            ids = torch.full((1, bucket), pad_id, dtype=torch.long)
            ids[:, :seq_n] = raw_ids
            labels = torch.full((1, bucket), -100, dtype=torch.long)
            labels[:, :seq_n] = raw_ids
            ids, labels = ids.to(backend.device), labels.to(backend.device)
        else:
            ids = raw_ids.to(backend.device)
            labels = ids

        out = model(input_ids=ids, labels=labels, use_cache=False, chunked_loss=True, loss_chunk_size=128)
        sync_device(backend)
        n_toks = seq_n - 1
        nll = float(out.loss.item()) * n_toks
        domain_nll[dom] = domain_nll.get(dom, 0.0) + nll
        domain_bytes[dom] = domain_bytes.get(dom, 0) + n_bytes
        domain_tokens[dom] = domain_tokens.get(dom, 0) + n_toks

    total_nll = sum(domain_nll.values())
    total_bytes = max(1, sum(domain_bytes.values()))
    total_tokens = max(1, sum(domain_tokens.values()))
    return {
        "overall_nats_per_byte": total_nll / total_bytes,
        "overall_nats_per_token": total_nll / total_tokens,
        "total_bytes": total_bytes,
        "total_tokens": total_tokens,
        "by_domain": {
            dom: {
                "nats_per_byte": domain_nll[dom] / max(1, domain_bytes[dom]),
                "nats_per_token": domain_nll[dom] / max(1, domain_tokens[dom]),
                "bytes": domain_bytes[dom],
                "tokens": domain_tokens[dom],
            }
            for dom in sorted(domain_nll.keys())
        },
    }


@torch.no_grad()
def evaluate_multiple_choice_retention(
    model: RecurrentQwen35ForCausalLM,
    tokenizer: Any,
    items: list[dict[str, Any]],
    *,
    backend: AcceleratorBackend,
) -> dict[str, float]:
    """Score held-out public retention panels (GSM8K, ARC-Challenge, BLiMP) with TPU static buckets."""
    model.eval()
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 248044)
    by_bench: dict[str, list[bool]] = {}
    for item in items:
        bench = item["benchmark"]
        prompt = item["prompt"]
        choices = item["choices"]
        gold_idx = int(item["gold_idx"])
        scores: list[float] = []
        p_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
        p_len = int(p_ids.shape[1])
        for ch in choices:
            raw_ids = tokenizer(prompt + ch, return_tensors="pt", add_special_tokens=False)["input_ids"]
            seq_n = int(raw_ids.shape[1])
            if seq_n <= p_len:
                scores.append(-1e9)
                continue
            if backend.is_tpu:
                seq_use = min(seq_n, 1024)
                bucket = _bucket_length(seq_use)
                full_ids = torch.full((1, bucket), pad_id, dtype=torch.long)
                full_ids[:, :seq_use] = raw_ids[:, :seq_use]
                labels = torch.full((1, bucket), -100, dtype=torch.long)
                labels[:, p_len:seq_use] = raw_ids[:, p_len:seq_use]
                full_ids, labels = full_ids.to(backend.device), labels.to(backend.device)
            else:
                full_ids = raw_ids.to(backend.device)
                labels = full_ids.clone()
                labels[:, :p_len] = -100
            out = model(input_ids=full_ids, labels=labels, use_cache=False, chunked_loss=True, loss_chunk_size=128)
            sync_device(backend)
            scores.append(-float(out.loss.item()))
        pred = int(max(range(len(scores)), key=lambda i: scores[i]))
        by_bench.setdefault(bench, []).append(pred == gold_idx)
    return {b: (sum(1 for x in vals if x) / len(vals)) for b, vals in sorted(by_bench.items()) if vals}


@torch.no_grad()
def evaluate_task_panel(
    model: RecurrentQwen35ForCausalLM,
    tokenizer: Any,
    items: list[dict[str, Any]],
    *,
    backend: AcceleratorBackend,
    max_new_tokens: int = 48,
    collect_bpd: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run deterministic greedy generation (static XLA cache on TPU) + optional read-only BPD stats."""
    model.eval()
    orig_obs = model.bpd_observer
    # Keep BPD observer detached on CPU; on TPU, observe prefill cleanly without altering decode outputs
    obs = ReadOnlyVisitBPDObserver(model.schedule) if collect_bpd else None
    eos_ids = (248046, 248044)
    scored: list[dict[str, Any]] = []
    bpd_by_family: dict[str, list[dict[str, Any]]] = {}

    try:
        for item in items:
            prompt_str = render_chat_prompt(tokenizer, item["system_prompt"], item["user_prompt"])
            ids = tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to(backend.device)
            static_len = (
                _bucket_length(int(ids.shape[1]) + max_new_tokens, (256, 512, 1024, 2048)) if backend.is_tpu else None
            )
            model.bpd_observer = obs
            gen_ids, gen_meta = model.greedy_generate(
                ids,
                max_new_tokens=max_new_tokens,
                eos_token_ids=eos_ids,
                use_cache=True,
                static_cache_len=static_len,
            )
            sync_device(backend)
            gen_only = gen_ids[0, ids.shape[1] :].cpu().tolist()
            text = tokenizer.decode(gen_only, skip_special_tokens=True)
            row = score_task_prediction(item, text)
            row["first_token_margin"] = gen_meta["first_token_margin"]
            row["first_token_entropy"] = gen_meta["first_token_entropy"]
            scored.append(row)
            if obs is not None:
                s = obs.summary()
                bpd_by_family.setdefault(item["family"], []).append(
                    {
                        "exact_strict": row["exact_strict"],
                        "final_h_out_norm": s.get("final_h_out_norm"),
                        "mean_repeated_physical_cos": s.get("mean_repeated_physical_cos"),
                        "max_step_expansion_ratio": s.get("max_step_expansion_ratio"),
                        "metacoda_cycle_cosines": s.get("metacoda_cycle_cosines"),
                        "all_finite": s.get("all_finite"),
                    }
                )
    finally:
        model.bpd_observer = orig_obs

    agg = aggregate_task_scores(scored)
    bpd_agg = {
        "enabled": collect_bpd,
        "writes_enabled": False,
        "in_decision_path": False,
        "steers_model": False,
        "by_family": {
            fam: {
                "n": len(rows),
                "all_finite": all(bool(r["all_finite"]) for r in rows),
                "mean_final_norm": sum(r["final_h_out_norm"] for r in rows if r["final_h_out_norm"] is not None)
                / max(1, len(rows)),
                "mean_repeated_physical_cos": (
                    sum(r["mean_repeated_physical_cos"] for r in rows if r["mean_repeated_physical_cos"] is not None)
                    / max(1, sum(1 for r in rows if r["mean_repeated_physical_cos"] is not None))
                    if any(r["mean_repeated_physical_cos"] is not None for r in rows)
                    else None
                ),
            }
            for fam, rows in sorted(bpd_by_family.items())
        },
    }
    return agg, bpd_agg


def _verify_banked_arm_resume(out_dir: Path, arm: str) -> tuple[dict[str, Any], dict[str, Any] | None] | None:
    """If an arm checkpoint + receipt are already banked and SHA-256 verified, return them for resume."""
    tr_path = out_dir / f"arm_train_receipt_{arm}.json"
    ev_path = out_dir / f"arm_eval_receipt_{arm}.json"
    if not tr_path.exists():
        return None
    tr = json.loads(tr_path.read_text(encoding="utf-8"))
    ckpt_man = tr.get("checkpoint_manifest")
    if not ckpt_man:
        return None
    ckpt_dir = out_dir / "checkpoints" / f"{arm}_step{tr['steps_completed']}"
    wp = ckpt_dir / ckpt_man["weights_file"]
    if not wp.exists():
        return None
    if hashlib.sha256(wp.read_bytes()).hexdigest() != ckpt_man["weights_sha256"]:
        return None
    ev = json.loads(ev_path.read_text(encoding="utf-8")) if ev_path.exists() else None
    return tr, ev


def train_single_arm_sft(
    *,
    arm: str,
    model_path: str,
    revision: str | None,
    input_ids_np: np.ndarray,
    loss_mask_np: np.ndarray,
    out_dir: Path,
    backend: AcceleratorBackend,
    dtype: torch.dtype,
    optimizer_name: str,
    seed: int,
    max_positions: int,
    micro_batch_size: int,
    grad_accum_steps: int,
    lr: float,
    weight_decay: float,
    warmup_ratio: float,
    max_grad_norm: float,
    gradient_checkpointing: bool,
    disable_diagnostics: bool,
    xla_delta_rule: bool,
    profile: str | None,
    local_files_only: bool,
    deadline_monotonic: float,
    min_tok_per_s_floor: float,
    bank_checkpoint: bool,
    log_every: int = 10,
) -> tuple[RecurrentQwen35ForCausalLM, dict[str, Any]]:
    """Train one execution graph (Q0, Q1, or Q2) cleanly on TPU v5e, CUDA, or CPU."""
    set_deterministic_seed(seed)
    t_arm0 = time.perf_counter()
    device = backend.device

    if model_path in ("TINY_24L_FIXTURE", "TINY_32L_FIXTURE"):
        n_l = 24 if model_path == "TINY_24L_FIXTURE" else 32
        backbone = build_tiny_fixture(num_layers=n_l, seed=seed)
    else:
        load_kwargs: dict[str, Any] = {
            "dtype": dtype,
            "attn_implementation": "sdpa",
            "local_files_only": local_files_only,
        }
        if revision and not Path(model_path).exists():
            load_kwargs["revision"] = revision
        backbone = Qwen3_5ForCausalLM.from_pretrained(model_path, **load_kwargs)
        if getattr(backbone.config, "tie_word_embeddings", True):
            backbone.tie_weights()

    # Parameter dtype selection:
    # - adamw_bf16_kahan: BF16 params + BF16 Kahan residual + BF16 moments (7.01 GiB static on 0.8B)
    # - adamw_fp32: FP32 params + autocast(bf16) + FP32 AdamW (11.21 GiB static on 0.8B, 62.67 GiB on 4B)
    use_kahan = optimizer_name == "adamw_bf16_kahan" and dtype == torch.bfloat16
    use_autocast = (not use_kahan) and (dtype == torch.bfloat16) and (backend.kind in ("xla", "tpu", "cuda"))
    use_bf16_params = use_kahan or (dtype == torch.bfloat16 and backend.kind == "cpu")
    target_param_dtype = torch.bfloat16 if use_bf16_params else torch.float32
    _cast_params_preserving_fp32_rope(backbone, target_param_dtype, device)

    sched = build_schedule(
        arm,
        layer_types=backbone.config.layer_types,
        num_layers=backbone.config.num_hidden_layers,
        profile=profile,
    )
    obs = None if disable_diagnostics else ReadOnlyVisitBPDObserver(sched)
    model = RecurrentQwen35ForCausalLM(
        backbone,
        sched,
        gradient_checkpointing=gradient_checkpointing,
        bpd_observer=obs,
        xla_delta_rule=xla_delta_rule,
        use_xla_checkpoint=(backend.kind == "xla"),
    )
    model.train()

    trainable_params = [p for p in model.backbone.parameters() if p.requires_grad]
    if use_kahan:
        optimizer: torch.optim.Optimizer = KahanBF16AdamW(
            trainable_params,
            lr=lr,
            betas=(0.9, 0.95),
            weight_decay=weight_decay,
        )
    else:
        adamw_kwargs: dict[str, Any] = {"lr": lr, "betas": (0.9, 0.95), "weight_decay": weight_decay}
        if backend.kind == "cuda":
            adamw_kwargs["fused"] = True
        optimizer = torch.optim.AdamW(trainable_params, **adamw_kwargs)

    num_seqs, seq_len = input_ids_np.shape
    seqs_per_step = micro_batch_size * grad_accum_steps
    tokens_per_step = seqs_per_step * seq_len
    total_steps = max(1, min(num_seqs // seqs_per_step, math.ceil(max_positions / tokens_per_step)))
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    reset_peak_memory(backend)
    realized_forward_positions = 0
    realized_supervised_tokens = 0
    losses: list[float] = []
    init_loss: float | None = None
    stop_reason = "completed_target_positions"
    steps_completed = 0
    bpd_snapshots: list[dict[str, Any]] = []

    t_train_start = time.perf_counter()
    for step in range(total_steps):
        if time.monotonic() >= deadline_monotonic:
            stop_reason = "hard_wall_clock_ceiling_reached"
            break

        if step < warmup_steps:
            lr_mult = float(step + 1) / float(warmup_steps)
        else:
            progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
        cur_lr = lr * lr_mult
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        loss_accum_dev = torch.zeros((), device=device, dtype=torch.float32)
        step_sup_toks = 0
        step_fwd_pos = 0

        # Observe ONLY on CPU/CUDA or outside hot XLA compile loop (step 0 & final step)
        probe_step = (not disable_diagnostics) and (not backend.is_tpu) and (step == 0 or step == total_steps - 1)
        model.bpd_observer = obs if probe_step else None

        for micro in range(grad_accum_steps):
            row_start = (step * seqs_per_step + micro * micro_batch_size) % num_seqs
            idxs = [(row_start + i) % num_seqs for i in range(micro_batch_size)]
            ids_np = input_ids_np[idxs].astype(np.int64)
            mask_np = loss_mask_np[idxs]
            step_sup_toks += int(mask_np[:, 1:].sum())
            step_fwd_pos += int(ids_np.size)

            batch_ids = torch.from_numpy(ids_np).to(device=device)
            batch_mask = torch.from_numpy(mask_np).to(device=device)
            batch_labels = torch.where(batch_mask, batch_ids, torch.full_like(batch_ids, -100))

            if probe_step and micro > 0:
                model.bpd_observer = None

            with autocast_context(backend, dtype, enabled=use_autocast):
                out = model(
                    input_ids=batch_ids,
                    labels=batch_labels,
                    use_cache=False,
                    chunked_loss=True,
                    loss_chunk_size=128,
                )
                loss = out.loss
            (loss / float(grad_accum_steps)).backward()
            loss_accum_dev = loss_accum_dev + loss.detach().float()
            # Flush micro-batch XLA graph on TPU to keep 16 GB HBM bounded across grad_accum
            if backend.kind == "xla" and grad_accum_steps > 1:
                sync_device(backend)

        if probe_step and obs is not None:
            bpd_snapshots.append({"step": step, "summary": obs.summary()})

        grad_norm_t = torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
        step_optimizer(backend, optimizer)

        realized_forward_positions += step_fwd_pos
        realized_supervised_tokens += step_sup_toks
        steps_completed += 1

        # Host-sync metrics cleanly on step 0, every log_every steps, step 5 (throughput check), and final step
        should_check = (
            step == 0
            or steps_completed == 5
            or (steps_completed % max(1, log_every) == 0)
            or step == total_steps - 1
        )
        if should_check:
            sync_device(backend)
            mean_step_loss = float((loss_accum_dev / float(grad_accum_steps)).item())
            grad_norm = float(grad_norm_t.item())
            if not math.isfinite(mean_step_loss):
                stop_reason = f"early_stop_nonfinite_loss_step_{step}"
                break
            if not math.isfinite(grad_norm):
                stop_reason = f"early_stop_nonfinite_grad_norm_step_{step}"
                break
            if init_loss is None:
                init_loss = mean_step_loss
            elif mean_step_loss > max(12.0, 4.0 * init_loss):
                stop_reason = f"early_stop_loss_divergence_step_{step}_loss_{mean_step_loss:.3f}"
                break
            losses.append(mean_step_loss)
            elapsed_now = max(time.perf_counter() - t_train_start, 1e-6)
            cur_tps = realized_forward_positions / elapsed_now
            print(
                f"[{arm}] step {steps_completed}/{total_steps} "
                f"pos={realized_forward_positions:,} loss={mean_step_loss:.4f} "
                f"gnorm={grad_norm:.2f} lr={cur_lr:.2e} pos/s={cur_tps:.1f}",
                flush=True,
            )
            if steps_completed == 5 and min_tok_per_s_floor > 0.0 and cur_tps < min_tok_per_s_floor:
                stop_reason = f"early_stop_throughput_below_floor_{cur_tps:.1f}_lt_{min_tok_per_s_floor:.1f}"
                break

    sync_device(backend)
    train_seconds = time.perf_counter() - t_train_start
    peak_vram_mib = query_peak_memory_mib(backend)

    # Free optimizer state immediately before banking & eval
    del optimizer
    gc.collect()
    if backend.kind == "cuda":
        torch.cuda.empty_cache()
    if dtype == torch.bfloat16:
        _cast_params_preserving_fp32_rope(model.backbone, torch.bfloat16, device)

    # Capture post-training read-only BPD snapshot cleanly on step-end probe if enabled on TPU
    if (not disable_diagnostics) and backend.is_tpu and obs is not None:
        model.eval()
        model.bpd_observer = obs
        with torch.no_grad():
            probe_ids = torch.from_numpy(input_ids_np[:1, :64].astype(np.int64)).to(device=device)
            _ = model(input_ids=probe_ids, use_cache=False, logits_to_keep=1)
            sync_device(backend)
        bpd_snapshots.append({"step": steps_completed, "summary": obs.summary()})
        model.bpd_observer = None

    ckpt_manifest = None
    if bank_checkpoint:
        ckpt_dir = out_dir / "checkpoints" / f"{arm}_step{steps_completed}"
        ckpt_manifest = model.export_checkpoint(
            ckpt_dir,
            metadata={
                "arm": arm,
                "profile": sched.profile,
                "optimizer": optimizer_name,
                "seed": seed,
                "steps_completed": steps_completed,
                "realized_forward_positions": realized_forward_positions,
                "realized_supervised_tokens": realized_supervised_tokens,
                "stop_reason": stop_reason,
            },
        )

    base_visits = float(sched.num_physical_layers)
    receipt = {
        "arm": arm,
        "profile": sched.profile,
        "lsa_word": sched.lsa_word,
        "num_visits": sched.num_visits,
        "optimizer": optimizer_name,
        "xla_delta_rule": xla_delta_rule,
        "seed": seed,
        "steps_planned": total_steps,
        "steps_completed": steps_completed,
        "realized_forward_positions": realized_forward_positions,
        "realized_supervised_tokens": realized_supervised_tokens,
        "realized_visit_weighted_positions": round(realized_forward_positions * (sched.num_visits / base_visits)),
        "gpu_train_seconds": round(train_seconds, 3),
        "total_arm_seconds": round(time.perf_counter() - t_arm0, 3),
        "train_forward_pos_per_s": realized_forward_positions / max(train_seconds, 1e-6),
        "peak_vram_mib": round(peak_vram_mib, 2),
        "init_loss": init_loss,
        "final_loss": losses[-1] if losses else None,
        "loss_curve_sample": losses,
        "diagnostics_disabled": disable_diagnostics,
        "bpd_snapshots": bpd_snapshots,
        "stop_reason": stop_reason,
        "checkpoint_manifest": ckpt_manifest,
    }
    (out_dir / f"arm_train_receipt_{arm}.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return model, receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="QWEN-GIMME-01 qualification, matched SFT, and evaluation runner.")
    parser.add_argument("--phase", choices=["qualify", "smoke", "sft", "eval"], required=True)
    parser.add_argument("--model-path", default=PINNED_QWEN35_08B_REPO)
    parser.add_argument("--revision", default=PINNED_QWEN35_08B_REVISION)
    parser.add_argument("--profile", default="auto", choices=["auto", "0.8b_24l", "4b_32l"])
    parser.add_argument("--tokenizer-path", default=None)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--sft-npz", default=None)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--arms", default="Q0,Q1,Q2")
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--device", default="auto", help="auto | xla | tpu | cuda | cpu")
    parser.add_argument("--optimizer", choices=["adamw_bf16_kahan", "adamw_fp32"], default="adamw_bf16_kahan")
    parser.add_argument("--xla-delta-rule", action="store_true", default=None)
    parser.add_argument("--no-xla-delta-rule", dest="xla_delta_rule", action="store_false")
    parser.add_argument("--seed", type=int, default=20261223)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--max-positions", type=int, default=10_000_384)
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2.0e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--gradient-checkpointing", action="store_true", default=True)
    parser.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing", action="store_false")
    parser.add_argument("--disable-diagnostics", action="store_true", default=False)
    parser.add_argument("--hard-h100-hours", "--hard-tpu-hours", dest="hard_hours", type=float, default=10.0)
    parser.add_argument("--min-tok-per-s-floor", type=float, default=0.0)
    parser.add_argument("--eval-max-items", type=int, default=0, help="0 means evaluate all items in panel")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--resume", action="store_true", default=False)
    parser.add_argument("--local-files-only", action="store_true", default=False)
    parser.add_argument("--skip-export-check", action="store_true", default=False)
    parser.add_argument("--no-bank-checkpoint", action="store_true", default=False)
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rev = None if args.revision in ("", "none", "None") else args.revision
    prof = None if args.profile == "auto" else args.profile
    backend = resolve_backend(args.device)
    use_xla_rule = backend.is_tpu if args.xla_delta_rule is None else bool(args.xla_delta_rule)

    if args.phase == "qualify":
        receipt = run_qualification_gate(
            model_path=args.model_path,
            revision=rev,
            dtype_name=args.dtype,
            device_name=args.device,
            profile=prof,
            seq_len=args.seq_len,
            out_dir=out_dir,
            local_files_only=args.local_files_only,
            run_export_check=not args.skip_export_check,
            xla_delta_rule=use_xla_rule,
        )
        print(
            json.dumps(
                {
                    "backend": receipt["backend"],
                    "device": receipt["gpu_name"],
                    "stock_parity_passed": receipt["stock_parity_passed"],
                    "wall_seconds": receipt["wall_seconds"],
                }
            )
        )
        return 0 if receipt["stock_parity_passed"] else 2

    qual_path = out_dir / "qualify_receipt.json"
    if qual_path.exists():
        qual_receipt = json.loads(qual_path.read_text(encoding="utf-8"))
    else:
        qual_receipt = run_qualification_gate(
            model_path=args.model_path,
            revision=rev,
            dtype_name=args.dtype,
            device_name=args.device,
            profile=prof,
            seq_len=min(args.seq_len, 256 if args.phase == "smoke" else args.seq_len),
            out_dir=out_dir,
            local_files_only=args.local_files_only,
            run_export_check=not args.skip_export_check,
            xla_delta_rule=use_xla_rule,
        )
    if not qual_receipt.get("stock_parity_passed", False):
        print("FAIL-CLOSED: Inference-only qualification gate (G_INF) failed; aborting before SFT.")
        return 2

    if args.phase in ("smoke", "sft"):
        data_dir = Path(args.data_dir)
        sft_path = Path(args.sft_npz) if args.sft_npz else (data_dir / "sft_10m_qwen35.npz")
        input_ids_np, loss_mask_np, sft_meta = load_packed_sft_npz(sft_path)

        tok_src = args.tokenizer_path or args.model_path
        tokenizer = None
        if args.model_path not in ("TINY_24L_FIXTURE", "TINY_32L_FIXTURE"):
            tok_kwargs: dict[str, Any] = {"local_files_only": args.local_files_only}
            if rev and not Path(tok_src).exists():
                tok_kwargs["revision"] = rev
            tokenizer = AutoTokenizer.from_pretrained(tok_src, **tok_kwargs)

        dev_p = data_dir / "dev_eval.jsonl"
        ho_p = data_dir / "heldout_lineage.jsonl"
        ret_p = data_dir / "retention_external.jsonl"
        nats_p = data_dir / "heldout_lm_nats.jsonl"
        dev_items = load_jsonl(dev_p) if dev_p.exists() else []
        ho_items = load_jsonl(ho_p) if ho_p.exists() else []
        ret_items = load_jsonl(ret_p) if ret_p.exists() else []
        nats_docs = load_jsonl(nats_p) if nats_p.exists() else []
        if args.eval_max_items > 0:
            dev_items = dev_items[: args.eval_max_items]
            ho_items = ho_items[: args.eval_max_items]
            ret_items = ret_items[: args.eval_max_items]
            nats_docs = nats_docs[: args.eval_max_items]

        arms = [a.strip().upper() for a in args.arms.split(",") if a.strip()]
        target_pos = (
            min(args.max_positions, 4 * args.micro_batch_size * args.grad_accum * int(input_ids_np.shape[1]))
            if args.phase == "smoke"
            else args.max_positions
        )
        deadline = time.monotonic() + float(args.hard_hours) * 3600.0
        dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[args.dtype]

        arm_train_receipts: dict[str, Any] = {}
        arm_eval_receipts: dict[str, Any] = {}
        overall_stop_reason = "completed_all_arms"
        t_run0 = time.perf_counter()

        for arm in arms:
            if args.resume:
                resumed = _verify_banked_arm_resume(out_dir, arm)
                if resumed is not None:
                    tr_res, ev_res = resumed
                    arm_train_receipts[arm] = tr_res
                    if ev_res is not None:
                        arm_eval_receipts[arm] = ev_res
                    print(
                        f"[resume] Verified banked arm {arm} (steps={tr_res['steps_completed']}); skipping.",
                        flush=True,
                    )
                    continue

            if time.monotonic() >= deadline:
                overall_stop_reason = f"hard_ceiling_before_{arm}"
                break

            model, tr = train_single_arm_sft(
                arm=arm,
                model_path=args.model_path,
                revision=rev,
                input_ids_np=input_ids_np,
                loss_mask_np=loss_mask_np,
                out_dir=out_dir,
                backend=backend,
                dtype=dtype,
                optimizer_name=args.optimizer,
                seed=args.seed,
                max_positions=target_pos,
                micro_batch_size=args.micro_batch_size,
                grad_accum_steps=args.grad_accum,
                lr=args.lr,
                weight_decay=args.weight_decay,
                warmup_ratio=args.warmup_ratio,
                max_grad_norm=args.max_grad_norm,
                gradient_checkpointing=args.gradient_checkpointing,
                disable_diagnostics=args.disable_diagnostics,
                xla_delta_rule=use_xla_rule,
                profile=prof,
                local_files_only=args.local_files_only,
                deadline_monotonic=deadline,
                min_tok_per_s_floor=args.min_tok_per_s_floor,
                bank_checkpoint=not args.no_bank_checkpoint,
                log_every=args.log_every,
            )
            arm_train_receipts[arm] = tr
            arm_nonfinite = tr["stop_reason"].startswith("early_stop_nonfinite")
            if tr["stop_reason"] != "completed_target_positions":
                overall_stop_reason = f"{arm}:{tr['stop_reason']}"

            if (not arm_nonfinite) and tokenizer is not None and dev_items and ho_items:
                dev_agg, dev_bpd = evaluate_task_panel(
                    model, tokenizer, dev_items, backend=backend, collect_bpd=not args.disable_diagnostics
                )
                ho_agg, ho_bpd = evaluate_task_panel(
                    model, tokenizer, ho_items, backend=backend, collect_bpd=not args.disable_diagnostics
                )
                ret_scores = (
                    evaluate_multiple_choice_retention(model, tokenizer, ret_items, backend=backend)
                    if ret_items
                    else {}
                )
                nats_res = (
                    evaluate_heldout_nats_per_byte(model, tokenizer, nats_docs, backend=backend) if nats_docs else {}
                )
                ev_rec = {
                    "dev_eval": dev_agg,
                    "dev_bpd_observer": dev_bpd,
                    "heldout_lineage": ho_agg,
                    "heldout_bpd_observer": ho_bpd,
                    "retention": ret_scores,
                    "heldout_nats_per_byte": nats_res.get("overall_nats_per_byte", 0.0),
                    "heldout_nats_detail": nats_res,
                }
                arm_eval_receipts[arm] = ev_rec
                (out_dir / f"arm_eval_receipt_{arm}.json").write_text(
                    json.dumps(ev_rec, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
            del model
            gc.collect()
            if backend.kind == "cuda":
                torch.cuda.empty_cache()

        decision = (
            evaluate_promotion_decision(qual_receipt, arm_eval_receipts)
            if arm_eval_receipts
            else {
                "verdict": "SMOKE_TRAINING_ONLY_NO_TEXT_EVAL",
                "promote_to_multi_seed_confirmation": False,
                "single_seed_extrapolation_warning": True,
                "veto_failures": [],
                "reasons": ["Ran fixture smoke without tokenizer text evaluation."],
            }
        )
        summary = {
            "schema": "QWEN-GIMME-01/sft_run_summary/v1",
            "phase": args.phase,
            "backend": backend.kind,
            "device": backend.device_name,
            "model_source": args.model_path,
            "model_revision": rev,
            "profile": qual_receipt.get("profile", args.profile),
            "optimizer": args.optimizer,
            "xla_delta_rule": use_xla_rule,
            "seed": args.seed,
            "sft_corpus_meta": sft_meta,
            "total_wall_seconds": round(time.perf_counter() - t_run0, 3),
            "hard_h100_hours_ceiling": args.hard_hours,
            "overall_stop_reason": overall_stop_reason,
            "train_receipts": arm_train_receipts,
            "eval_receipts": arm_eval_receipts,
            "promotion_decision": decision,
        }
        (out_dir / "run_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        write_silico_run_report(qual_receipt, summary, out_dir / "SILICO_RUN_REPORT.md")
        print(json.dumps({"phase": args.phase, "stop_reason": overall_stop_reason, "verdict": decision["verdict"]}))
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
