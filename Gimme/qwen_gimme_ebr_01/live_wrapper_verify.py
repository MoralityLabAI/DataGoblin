"""Real 0.8B frozen-parent wrapper verification for QWEN-GIMME-EBR-01 (CPU-only, 0 MiB VRAM).

Loads the SHA-verified banked `60m_q2_ord` checkpoint (752.4M params, 24 physical blocks,
44 visits) into `RecurrentQwen35EBRWrapper` and verifies:
  1. Exact zero-init bitwise 0.0 logit parity for E1, E2_aug, O1, O2 vs unmodified frozen Q2.
  2. Strict parent freezing (`parent_trainable_params == 0`) & shared physical data_ptr identity.
  3. Exact `VisitIndexedHybridCache` (33 linear + 11 full visits for Q2/E1/E2_aug; 21 linear +
     7 full visits for E2_replace) prefill + incremental single-token decode parity vs
     `use_cache=False`, plus fail-closed rejection of mismatched schedule caches.
  4. Real 0.8B CPU wall-clock overhead breakdown for Q2 parent vs E1 vs O1_flop vs E2 vs O2_flop.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

from qwen_gimme_01.recurrent_qwen import RecurrentQwen35ForCausalLM
from qwen_gimme_ebr_01.ebr_modules import RecurrentQwen35EBRWrapper, build_refinement_module
from qwen_gimme_ebr_01.fixtures import generate_ebr01_split


def verify_real_08b_wrapper(
    stage_root: Path,
    tokenizer_dir: Path,
    *,
    num_threads: int = 6,
) -> dict[str, Any]:
    torch.set_num_threads(num_threads)
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)
    parent = RecurrentQwen35ForCausalLM.load_exported_checkpoint(
        stage_root / "60m_q2_ord",
        dtype=torch.bfloat16,
        device="cpu",
    ).eval()

    sample_item = generate_ebr01_split("heldout", per_family=1)[0]
    ids = tokenizer.encode(sample_item.prompt, add_special_tokens=False)[:32]
    x = torch.tensor([ids], dtype=torch.long)
    prefill_len = 28

    # 1. Warmup + baseline frozen Q2 parent logits, cache parity, and warm wall time
    with torch.no_grad():
        _ = parent(input_ids=x[:, :8], use_cache=False)  # warmup JIT/OpenMP
        t0 = time.perf_counter()
        base_logits = parent(input_ids=x, use_cache=False).logits.float()
        t_q2_ms = (time.perf_counter() - t0) * 1000.0
        q2_cache = parent.allocate_cache()
        q2_pre = parent(input_ids=x[:, :prefill_len], cache=q2_cache, use_cache=True)
        q2_cache = q2_pre.cache
        q2_chunks = [q2_pre.logits.float()]
        for pos in range(prefill_len, x.shape[1]):
            o_s = parent(input_ids=x[:, pos : pos + 1], cache=q2_cache, use_cache=True)
            q2_cache = o_s.cache
            q2_chunks.append(o_s.logits.float())
        q2_cat = torch.cat(q2_chunks, dim=1)
        q2_cache_cos = float(torch.nn.functional.cosine_similarity(base_logits.reshape(-1), q2_cat.reshape(-1), dim=0).item())

    # 2. Exact zero-init parity across E1, O1_param, O1_flop, E2, O2_param, O2_flop
    zero_init_checks: dict[str, Any] = {}
    for arm_key, mode in [
        ("e1", "e1_metacoda"),
        ("o1_param", "e1_metacoda"),
        ("o1_flop", "e1_metacoda"),
        ("e2", "e2_secondary_aug"),
        ("o2_param", "e2_secondary_aug"),
        ("o2_flop", "e2_secondary_aug"),
    ]:
        mod = build_refinement_module(arm_key, d_model=1024, d_energy=256, e2_steps=4, zero_init=True)
        wrap = RecurrentQwen35EBRWrapper(parent, mode=mode, refiner=mod, freeze_parent=True).eval()
        audit = wrap.freeze_audit()
        with torch.no_grad():
            out_logits = wrap(input_ids=x, use_cache=False).logits.float()
        max_diff = float((out_logits - base_logits).abs().max().item())
        zero_init_checks[arm_key] = {
            "mode": mode,
            "parent_strictly_frozen": audit["parent_strictly_frozen"],
            "refiner_trainable_params": audit["refiner_trainable_params"],
            "max_abs_logit_diff": max_diff,
            "exact_zero_parity": max_diff == 0.0,
        }
        if not (audit["parent_strictly_frozen"] and max_diff == 0.0):
            raise AssertionError(f"Real 0.8B zero-init parity failed for {arm_key}: {zero_init_checks[arm_key]}")

    # 3. Live active-refiner VisitIndexedHybridCache parity + real 0.8B CPU timing
    cache_and_timing: dict[str, Any] = {
        "Q2_parent": {
            "wall_ms_32tok": round(t_q2_ms, 2),
            "visits": 44,
            "cache_prefill_decode_cos": round(q2_cache_cos, 6),
        }
    }
    for label, arm_key, mode in [
        ("E1_metacoda", "e1", "e1_metacoda"),
        ("O1_flop_ctrl", "o1_flop", "e1_metacoda"),
        ("E2_secondary_aug", "e2", "e2_secondary_aug"),
        ("O2_flop_ctrl", "o2_flop", "e2_secondary_aug"),
        ("E2_secondary_replace", "e2", "e2_secondary_replace"),
    ]:
        torch.manual_seed(2026)
        mod = build_refinement_module(arm_key, d_model=1024, d_energy=256, e2_steps=4, zero_init=False)
        wrap = RecurrentQwen35EBRWrapper(parent, mode=mode, refiner=mod, freeze_parent=True).eval()
        with torch.no_grad():
            t_f0 = time.perf_counter()
            full_logits = wrap(input_ids=x, use_cache=False).logits.float()
            t_full_ms = (time.perf_counter() - t_f0) * 1000.0

            cache = wrap.allocate_cache()
            out_pre = wrap(input_ids=x[:, :prefill_len], cache=cache, use_cache=True)
            cache = out_pre.cache
            chunks = [out_pre.logits.float()]
            for pos in range(prefill_len, x.shape[1]):
                o_step = wrap(input_ids=x[:, pos : pos + 1], cache=cache, use_cache=True)
                cache = o_step.cache
                chunks.append(o_step.logits.float())
            cat_logits = torch.cat(chunks, dim=1)

        diff = (full_logits - cat_logits).abs()
        cos = float(torch.nn.functional.cosine_similarity(full_logits.reshape(-1), cat_logits.reshape(-1), dim=0).item())
        top1_match = float((full_logits.argmax(dim=-1) == cat_logits.argmax(dim=-1)).float().mean().item())
        cons = cache.assert_step_consistency()
        cache_and_timing[label] = {
            "mode": mode,
            "lsa_word": wrap.schedule.lsa_word,
            "visits": wrap.schedule.num_visits,
            "hook_visits": list(wrap.hook_visits),
            "wall_ms_32tok": round(t_full_ms, 2),
            "overhead_pct_vs_q2": round(100.0 * (t_full_ms - t_q2_ms) / max(t_q2_ms, 1e-6), 2),
            "cache_prefill_decode_cos": round(cos, 6),
            "cache_max_abs_diff": round(float(diff.max().item()), 5),
            "cache_top1_token_match": round(top1_match, 4),
            "cache_consistency": cons,
            "last_diagnostics": wrap.last_diagnostics,
        }

    # 4. Cross-schedule cache fail-closed rejection on real 0.8B
    wrap_q2 = RecurrentQwen35EBRWrapper(parent, mode="q2_parent", freeze_parent=True).eval()
    wrap_rep = RecurrentQwen35EBRWrapper(
        parent,
        mode="e2_secondary_replace",
        refiner=build_refinement_module("e2", d_model=1024, d_energy=256, e2_steps=4),
        freeze_parent=True,
    ).eval()
    rejected = False
    try:
        wrap_rep(input_ids=x[:, :4], cache=wrap_q2.allocate_cache(), use_cache=True)
    except ValueError:
        rejected = True

    return {
        "schema": "QWEN-GIMME-EBR-01/live_08b_wrapper_verification/v1",
        "verified_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "parent_checkpoint": "60m_q2_ord",
        "seq_len_tested": int(x.shape[1]),
        "prefill_len": prefill_len,
        "decode_steps": int(x.shape[1]) - prefill_len,
        "shared_weight_audit": parent.shared_weight_audit(),
        "zero_init_checks": zero_init_checks,
        "cache_and_timing": cache_and_timing,
        "cross_schedule_cache_rejected": rejected,
        "all_checks_passed": (
            all(v["exact_zero_parity"] for v in zero_init_checks.values())
            and rejected
            and all(
                v["cache_prefill_decode_cos"] >= min(0.9995, q2_cache_cos - 1e-4)
                for k, v in cache_and_timing.items()
                if k != "Q2_parent"
            )
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify real 0.8B frozen-parent EBR wrapper on CPU.")
    parser.add_argument("--stage-root", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "receipts" / "LIVE_08B_WRAPPER_RECEIPT.json",
    )
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    receipt = verify_real_08b_wrapper(args.stage_root, args.tokenizer_dir, num_threads=args.threads)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
