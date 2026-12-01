"""FG-GPU-04 End-to-End Orchestrator (Phases A-G) + Weight-Free Receipt Auditor.

Supports:
  --fixture --out DIR          : Deterministic CPU CI fixture covering Phases A-G
  --execute --checkpoint ...   : Full RTX 5080 BF16 CUDA campaign (<=10 GiB VRAM, <=45 min wall)
  --audit DIR                  : Weight-free receipt & hash integrity audit
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import torch

from . import CHECKPOINT_400M_SHA256, SCHEMA, TOKENIZER_SHA256
from .adapters import (
    HORIZONS,
    ShallowDraftAdapter,
    _compute_gradient_attribution,
    draft_forward,
    evaluate_adapter_horizons,
    train_adapter_arm,
)
from .engine import (
    NativeGPUFloodgatesEngine,
    StaticKVCache,
    decode_autoregressive,
    decode_floodgates,
    load_native_checkpoint,
    mini_model,
    weights_digest,
)
from .panels import DOMAINS, build_panels, save_panel_redacted
from .policies import (
    X6GPUController,
    calibrate_x6,
    distill_ldt_policy,
    fit_context_table,
    make_ldt_proposer,
)
from .subspaces import run_phase_f
from .telemetry import (
    BudgetExceeded,
    EnergyTracker,
    NVMLMonitor,
    SessionBudget,
    atomic_json,
    digest_json,
    paired_root_bootstrap,
    percentile,
    sha256_file,
    summarize_tps,
)


def _peak_vram_bytes(device: torch.device) -> int:
    if device.type == "cuda":
        return int(torch.cuda.max_memory_allocated(device))
    return 0


def _reset_vram(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


@torch.inference_mode()
def phase_a_qualify(
    engine: NativeGPUFloodgatesEngine,
    open_rows: list[dict],
    verifier_hash_before: str,
    *,
    fixture: bool = False,
) -> dict:
    """Phase A: Qualify BF16 CUDA incremental K, per-depth cache, batched verify, rollback & parity."""
    t0 = time.perf_counter()
    sample_ids = open_rows[0]["ids"][:24]
    p1 = torch.tensor([sample_ids], device=engine.device, dtype=torch.long)

    # 1. Incremental K=1..4 & per-depth KV distinctness
    inc = engine.incremental_depth_prefill(p1, max_loops=4)
    kv_distinct = inc["pass1_vs_pass2_kv_max_abs"]
    # Compare incremental K=2 against standalone cold static prefill
    cold_cache = StaticKVCache(24, 1, engine.model.kv_heads, len(sample_ids) + 4, engine.model.head_dim,
                               engine.device, engine.dtype)
    cold_logits, _ = engine.prefill_static(p1, cold_cache, return_logits=True)
    inc_vs_cold_max_abs = float((inc[2]["logits_last"] - cold_logits[:, -1, :]).abs().max().item())
    inc_argmax_match = inc[2]["argmax_last"] == cold_logits[:, -1, :].argmax(dim=-1).tolist()

    # 2. Native autoregressive reference at B=1 and B=4
    gen_n = 12 if fixture else 24
    ref_b1, ar_b1 = decode_autoregressive(engine, p1, gen_n, use_static=True, use_graph=False)
    eager_b1, _ = decode_autoregressive(engine, p1, gen_n, use_static=False, use_graph=False)
    static_vs_eager_match = bool(torch.equal(ref_b1, eager_b1))

    b4_len = min(len(open_rows[i]["ids"]) for i in range(4))
    p4 = torch.tensor([open_rows[i]["ids"][:b4_len] for i in range(4)], device=engine.device, dtype=torch.long)
    ref_b4, ar_b4 = decode_autoregressive(engine, p4, gen_n, use_static=True, use_graph=False)

    # 3. Batched verification & forced rollback across widths W=2,4,8,16,32 (fixture: 2,4,8)
    widths = (2, 4, 8) if fixture else (2, 4, 8, 16, 32)
    verify_checks = {}
    forced_rollback_ok = True
    for w in widths:
        out_b1, _ = decode_floodgates(engine, p1, gen_n, width=w, mode="C3")
        out_b4, _ = decode_floodgates(engine, p4, gen_n, width=w, mode="C3")
        # Forced-mismatch rollback check at every acceptance position 0..min(w, 4)
        for reject_at in range(min(w, 4) + 1):
            c_test = StaticKVCache(24, 1, engine.model.kv_heads, len(sample_ids) + w + 8, engine.model.head_dim,
                                   engine.device, engine.dtype)
            first, _ = engine.prefill_static(p1, c_test, return_logits=False)
            tok0 = first[:, -1:]
            draft = ref_b1[:, 1:1 + w].clone()
            if reject_at < w:
                draft[0, reject_at] = (draft[0, reject_at] + 1) % engine.model.vocab
            kv_before = c_test.length
            preds, _ = engine.step_static(torch.cat((tok0, draft), dim=1), c_test, compact=True)
            acc = 0
            while acc < w and int(preds[0, acc].item()) == int(draft[0, acc].item()):
                acc += 1
            if acc != reject_at:
                forced_rollback_ok = False
            c_test.rollback(kv_before + acc + 1)
            # Verify next step after rollback equals exact autoregressive token!
            if acc + 1 < gen_n:
                nxt, _ = engine.step_static(preds[:, acc:acc + 1], c_test, compact=True)
                if int(nxt[0, 0].item()) != int(ref_b1[0, acc + 2].item()) if acc + 2 < gen_n else False:
                    forced_rollback_ok = False
        verify_checks[f"W{w}"] = {
            "b1_exact_greedy_parity": bool(torch.equal(out_b1, ref_b1)),
            "b4_exact_greedy_parity": bool(torch.equal(out_b4, ref_b4)),
        }

    # 4. CUDA Graph parity check (if CUDA)
    cuda_graph_parity = None
    if engine.device.type == "cuda":
        g_b1, _ = decode_floodgates(engine, p1, gen_n, width=4, mode="C4")
        g_b4, _ = decode_floodgates(engine, p4, gen_n, width=4, mode="C4")
        g_ar, _ = decode_autoregressive(engine, p1, gen_n, use_static=True, use_graph=True)
        cuda_graph_parity = {
            "c4_b1_exact": bool(torch.equal(g_b1, ref_b1)),
            "c4_b4_exact": bool(torch.equal(g_b4, ref_b4)),
            "ar_graph_b1_exact": bool(torch.equal(g_ar, ref_b1)),
        }

    verifier_hash_after = weights_digest(engine.model)
    all_parity = (
        inc_argmax_match
        and static_vs_eager_match
        and forced_rollback_ok
        and all(v["b1_exact_greedy_parity"] and v["b4_exact_greedy_parity"] for v in verify_checks.values())
        and (cuda_graph_parity is None or all(cuda_graph_parity.values()))
        and verifier_hash_before == verifier_hash_after
    )
    return {
        "passed": bool(all_parity),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "dtype": str(engine.dtype),
        "incremental_k2_vs_cold_max_abs": inc_vs_cold_max_abs,
        "incremental_k2_argmax_match": inc_argmax_match,
        "pass1_vs_pass2_kv_max_abs": round(kv_distinct, 6),
        "static_vs_eager_ar_exact": static_vs_eager_match,
        "forced_rollback_exact": forced_rollback_ok,
        "batched_verify_checks": verify_checks,
        "cuda_graph_parity": cuda_graph_parity,
        "ar_b1_tps": round(ar_b1["tokens_per_second"], 2),
        "ar_b4_tps": round(ar_b4["tokens_per_second"], 2),
        "verifier_weights_unchanged": verifier_hash_before == verifier_hash_after,
        "peak_vram_bytes": _peak_vram_bytes(engine.device),
    }


@torch.inference_mode()
def phase_b_profile(
    engine: NativeGPUFloodgatesEngine,
    profile_prompts: dict[int, list[list[int]]],
    nvml: NVMLMonitor,
    budget: SessionBudget,
    out_dir: Path,
    *,
    fixture: bool = False,
) -> dict:
    """Phase B: Profile existing adaptive Floodgates (C0) across B in {1,4}, P in {128,512,2048}, G in {32,64,128}."""
    t0 = time.perf_counter()
    batches = (1, 4)
    prompt_lens = (16, 32) if fixture else (128, 512, 2048)
    gen_lens = (8, 16) if fixture else (32, 64, 128)
    cells = []

    for b in batches:
        for plen in prompt_lens:
            p_tensor = torch.tensor(profile_prompts[plen][:b], device=engine.device, dtype=torch.long)
            for glen in gen_lens:
                budget.check(f"phase_b:B{b}_P{plen}_G{glen}")
                _reset_vram(engine.device)
                with EnergyTracker(nvml) as et:
                    _, st = decode_floodgates(engine, p_tensor, glen, width=4, mode="C0")
                j = et.joules(st["wall_seconds"])
                tm = st["timers_ms"]
                kernel_ms = tm["prefill_ms"] + tm["verify_ms"]
                wall_ms = st["wall_seconds"] * 1000.0
                sync_overhead_ms = max(
                    0.0,
                    wall_ms - (kernel_ms + tm["draft_ms"] + tm["score_sync_ms"] + tm["rollback_ms"]),
                )
                cells.append({
                    "batch_size": b,
                    "prompt_len": plen,
                    "gen_len": glen,
                    "committed_tokens": st["committed_tokens"],
                    "tokens_per_second": round(st["tokens_per_second"], 2),
                    "wall_ms": round(wall_ms, 2),
                    "p95_round_ms": round(percentile(st["round_ms"], 95.0), 3),
                    "verifier_calls": st["verifier_calls"],
                    "acceptance_rate": round(st["acceptance_rate"], 4),
                    "breakdown_ms": {
                        "prefill_ms": tm["prefill_ms"],
                        "drafting_ms": tm["draft_ms"],
                        "verification_ms": tm["verify_ms"],
                        "score_and_memory_sync_ms": tm["score_sync_ms"],
                        "rollback_ms": tm["rollback_ms"],
                        "host_dispatch_sync_gap_ms": round(sync_overhead_ms, 3),
                    },
                    "peak_vram_bytes": _peak_vram_bytes(engine.device),
                    "energy_mj_per_tok": round((j * 1000.0) / st["committed_tokens"], 3) if j is not None else None,
                })

    # Detailed torch.profiler kernel / memory / sync breakdown on representative B=1, P=128/16, G=32/8 cell
    rep_p = 16 if fixture else 128
    rep_g = 8 if fixture else 32
    p_rep = torch.tensor(profile_prompts[rep_p][:1], device=engine.device, dtype=torch.long)
    acts = [torch.profiler.ProfilerActivity.CPU]
    if engine.device.type == "cuda":
        acts.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(activities=acts, record_shapes=False) as prof:
        decode_floodgates(engine, p_rep, rep_g, width=4, mode="C0")
    key_avgs = prof.key_averages()
    top_ops = []
    total_cuda_us = 0.0
    total_memcpy_us = 0.0
    total_sync_us = 0.0
    for evt in key_avgs:
        dev_us = float(getattr(evt, "self_device_time_total", getattr(evt, "self_cuda_time_total", 0.0)))
        cpu_us = float(evt.self_cpu_time_total)
        name = evt.key
        total_cuda_us += dev_us
        if "memcpy" in name.lower() or "copy_" in name.lower() or "cat" in name.lower():
            total_memcpy_us += dev_us + (cpu_us if engine.device.type == "cpu" else 0.0)
        if "synchronize" in name.lower() or "item" in name.lower() or "tolist" in name.lower():
            total_sync_us += cpu_us
        top_ops.append({"op": name, "calls": int(evt.count), "cpu_ms": round(cpu_us / 1e3, 3),
                        "device_ms": round(dev_us / 1e3, 3)})
    top_ops.sort(key=lambda x: -(x["device_ms"] if engine.device.type == "cuda" else x["cpu_ms"]))
    prof_summary = {
        "representative_cell": {"batch_size": 1, "prompt_len": rep_p, "gen_len": rep_g},
        "total_device_kernel_ms": round(total_cuda_us / 1e3, 3),
        "memory_movement_ms": round(total_memcpy_us / 1e3, 3),
        "cpu_sync_ms": round(total_sync_us / 1e3, 3),
        "top_ops": top_ops[:20],
    }
    atomic_json(out_dir / "phase_b_profiler_summary.json", prof_summary)
    return {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "cells": cells,
        "profiler_summary": prof_summary,
    }


@torch.inference_mode()
def phase_c_interventions(
    engine: NativeGPUFloodgatesEngine,
    dev_rows: list[dict],
    nvml: NVMLMonitor,
    budget: SessionBudget,
    *,
    fixture: bool = False,
) -> dict:
    """Phase C: Independently measure C0 -> C1 -> C2 -> C3 -> C4 + CUDA AR with exact greedy parity."""
    t0 = time.perf_counter()
    gen_n = 16 if fixture else 64
    roots = dev_rows[:3] if fixture else dev_rows[:6]
    # Precompute exact native AR reference outputs for every root
    refs = {}
    ar_by_root = {}
    for row in roots:
        p = torch.tensor([row["ids"]], device=engine.device, dtype=torch.long)
        seq, st = decode_autoregressive(engine, p, gen_n, use_static=True, use_graph=(engine.device.type == "cuda"))
        refs[row["root"]] = seq
        ar_by_root[row["root"]] = {"tokens": st["committed_tokens"], "seconds": st["wall_seconds"]}

    arms = ("C0", "C1", "C2", "C3", "C4") if engine.device.type == "cuda" else ("C0", "C1", "C2", "C3")
    results = {
        "cuda_ar_baseline": {
            "tps": summarize_tps(ar_by_root, resamples=2000),
            "exact_greedy_parity": True,
        }
    }
    c0_by_root = None
    for mode in arms:
        budget.check(f"phase_c:{mode}")
        _reset_vram(engine.device)
        # Warmup once on first root (captures CUDA graphs for C4 cleanly before timing)
        pw = torch.tensor([roots[0]["ids"]], device=engine.device, dtype=torch.long)
        decode_floodgates(engine, pw, gen_n, width=4, mode=mode)
        by_root = {}
        parity_ok = True
        all_round_ms: list[float] = []
        timers_sum = Counter()
        with EnergyTracker(nvml) as et:
            for row in roots:
                p = torch.tensor([row["ids"]], device=engine.device, dtype=torch.long)
                out, st = decode_floodgates(engine, p, gen_n, width=4, mode=mode)
                if not torch.equal(out, refs[row["root"]]):
                    parity_ok = False
                by_root[row["root"]] = {"tokens": st["committed_tokens"], "seconds": st["wall_seconds"]}
                all_round_ms.extend(st["round_ms"])
                for k, v in st["timers_ms"].items():
                    timers_sum[k] += v
        total_tok = sum(x["tokens"] for x in by_root.values())
        total_sec = sum(x["seconds"] for x in by_root.values())
        j = et.joules(total_sec)
        if mode == "C0":
            c0_by_root = by_root
        results[mode] = {
            "exact_greedy_parity": parity_ok,
            "tps": summarize_tps(by_root, resamples=2000),
            "speedup_vs_cuda_ar": paired_root_bootstrap(by_root, ar_by_root, resamples=2000),
            "speedup_vs_c0": paired_root_bootstrap(by_root, c0_by_root, resamples=2000) if c0_by_root else None,
            "p95_round_ms": round(percentile(all_round_ms, 95.0), 3),
            "timers_ms_total": {k: round(v, 2) for k, v in timers_sum.items()},
            "peak_vram_bytes": _peak_vram_bytes(engine.device),
            "energy_mj_per_tok": round((j * 1000.0) / max(total_tok, 1), 3) if j is not None else None,
        }

    # Also measure isolated verify call latency table across W in {0, 2, 4, 8, 16, 32} (used by Phase E LDT!)
    p_cost = torch.tensor([roots[0]["ids"]], device=engine.device, dtype=torch.long)
    verify_ms: dict[int, float] = {}
    for w in (0, 2, 4, 8, 16, 32):
        c_tmp = engine.get_static_cache(1, len(roots[0]["ids"]) + 64)
        engine.prefill_static(p_cost, c_tmp, return_logits=False)
        vin = torch.ones((1, w + 1), device=engine.device, dtype=torch.long)
        # Warmup
        for _ in range(2):
            c_tmp.rollback(len(roots[0]["ids"]))
            if engine.device.type == "cuda":
                engine.step_graph(vin, c_tmp)
            else:
                engine.step_static(vin, c_tmp, compact=True)
        samples = []
        for _ in range(5):
            c_tmp.rollback(len(roots[0]["ids"]))
            if engine.device.type == "cuda":
                torch.cuda.synchronize(engine.device)
            ts = time.perf_counter()
            if engine.device.type == "cuda":
                engine.step_graph(vin, c_tmp)
                torch.cuda.synchronize(engine.device)
            else:
                engine.step_static(vin, c_tmp, compact=True)
            samples.append((time.perf_counter() - ts) * 1000.0)
        verify_ms[w] = round(statistics.median(samples), 4)

    return {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "interventions": results,
        "measured_verify_ms": {str(k): v for k, v in verify_ms.items()},
    }


@torch.inference_mode()
def collect_teacher_trajectories(
    engine: NativeGPUFloodgatesEngine,
    rows: list[dict],
    gen_len: int,
) -> list[dict]:
    """Collect exact frozen target autoregressive trajectories + mature static KV caches + logit stats."""
    trajs = []
    for row in rows:
        p_ids = torch.tensor([row["ids"]], device=engine.device, dtype=torch.long)
        seq_t, _ = decode_autoregressive(engine, p_ids, gen_len, use_static=True,
                                         use_graph=(engine.device.type == "cuda"))
        gen_list = seq_t[0].tolist()
        full = row["ids"] + gen_list
        # Prefill full[:-1] into one static cache so mature pass-2 KV is ready for adapter training & eval
        cache = StaticKVCache(24, 1, engine.model.kv_heads, len(full) + 4, engine.model.head_dim,
                              engine.device, engine.dtype)
        logits, _ = engine.prefill_static(torch.tensor([full[:-1]], device=engine.device, dtype=torch.long),
                                          cache, return_logits=True)
        # Extract margin & entropy at generation positions
        plen = len(row["ids"])
        gen_logits = logits[0, plen - 1:plen - 1 + gen_len]
        top2 = torch.topk(gen_logits, 2, dim=-1).values
        margins = (top2[:, 0] - top2[:, 1]).cpu().tolist()
        logp = torch.log_softmax(gen_logits, dim=-1)
        entropies = (-(logp.exp() * logp).sum(dim=-1)).cpu().tolist()
        trajs.append({
            "root": row["root"],
            "domain": row["domain"],
            "split": row["split"],
            "prompt_ids": row["ids"],
            "prompt_len": plen,
            "gen_ids": gen_list,
            "gen_len": gen_len,
            "full_ids": full,
            "cache": cache,
            "margins": margins,
            "entropies": entropies,
        })
    return trajs


def phase_d_adapters(
    engine: NativeGPUFloodgatesEngine,
    fit_trajs: list[dict],
    cal_trajs: list[dict],
    dev_trajs: list[dict],
    budget: SessionBudget,
    *,
    fixture: bool = False,
) -> tuple[dict, ShallowDraftAdapter, dict[int, float]]:
    """Phase D: Train 5 matched rank-4 shallow-loop adapter arms & sweep horizons 2/4/8/16/32."""
    t0 = time.perf_counter()
    updates = 8 if fixture else 160
    horizons = (2, 4, 8) if fixture else HORIZONS
    arms = ("ordinary", "learned_transport", "bpd_causal", "gradient_selection", "random_norm_matched")

    # Shared gradient attribution & SVD cache for BPD / gradient selection (fit_trajs only!)
    probe_ad = ShallowDraftAdapter(engine.model, rank=4, with_transport=False).to(engine.device)
    grads = _compute_gradient_attribution(engine, probe_ad, fit_trajs, horizon=min(8, max(horizons)),
                                          draws=4 if fixture else 16)
    del probe_ad
    svd_cache: dict = {}

    arm_receipts = {}
    trained_models: dict[str, ShallowDraftAdapter] = {}
    for arm in arms:
        budget.check(f"phase_d:{arm}")
        ad, rec = train_adapter_arm(
            engine, arm, fit_trajs, updates=updates, lr=3e-4, grads=grads, svd_cache=svd_cache, budget=budget
        )
        cal_h = evaluate_adapter_horizons(engine, ad, cal_trajs, horizons=horizons)
        dev_h = evaluate_adapter_horizons(engine, ad, dev_trajs, horizons=horizons)
        # Real GPU throughput check on dev_trajs[:2] at width=4
        tps_vals = []
        parity_ok = True
        for tr in dev_trajs[:2]:
            p = torch.tensor([tr["prompt_ids"]], device=engine.device, dtype=torch.long)
            ref = torch.tensor([tr["gen_ids"]], device=engine.device, dtype=torch.long)

            def _prop(_hist, rem, cache, last_tok, _m, _e, _ad=ad):
                w = min(4, rem)
                if w <= 0:
                    return 0, None
                z = draft_forward(engine, last_tok, cache, cache.length, _ad, w)
                return w, z.argmax(dim=-1)

            out, st = decode_floodgates(engine, p, tr["gen_len"], width=4,
                                        mode=("C4" if engine.device.type == "cuda" else "C3"), proposer_fn=_prop)
            if not torch.equal(out, ref):
                parity_ok = False
            tps_vals.append(st["tokens_per_second"])
        rec["cal_horizons"] = cal_h
        rec["dev_horizons"] = dev_h
        rec["dev_decode_w4_tps"] = round(sum(tps_vals) / max(len(tps_vals), 1), 2)
        rec["dev_decode_exact_parity"] = parity_ok
        arm_receipts[arm] = rec
        trained_models[arm] = ad

    # Select best adapter arm strictly on CAL horizon-4 mean accepted prefix
    best_arm = max(arms, key=lambda a: arm_receipts[a]["cal_horizons"]["4"]["mean_accepted_prefix"])
    best_ad = trained_models[best_arm]
    draft_ms = {int(h): arm_receipts[best_arm]["cal_horizons"][str(h)]["draft_ms_per_call"] for h in horizons}
    return {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "updates_per_arm": updates,
        "horizons_swept": list(horizons),
        "selected_arm_on_cal": best_arm,
        "arms": arm_receipts,
    }, best_ad, draft_ms


def phase_e_ldt_and_x6(
    engine: NativeGPUFloodgatesEngine,
    fit_trajs: list[dict],
    cal_trajs: list[dict],
    dev_trajs: list[dict],
    best_adapter: ShallowDraftAdapter,
    verify_ms: dict[int, float],
    draft_ms: dict[int, float],
    budget: SessionBudget,
) -> tuple[dict, dict, dict, object]:
    """Phase E: Distill LDT policy from actual GPU timings & compare against fixed best, X6, and oracle."""
    t0 = time.perf_counter()
    fit_records = [(tr["root"], tr["prompt_ids"], tr["gen_ids"]) for tr in fit_trajs]
    cal_records = [(tr["root"], tr["prompt_ids"], tr["gen_ids"]) for tr in cal_trajs]
    ctx_table = fit_context_table(fit_records)
    x6_cal = calibrate_x6(cal_records, ctx_table)
    ldt_pol, ldt_summary = distill_ldt_policy(
        fit_trajs, cal_trajs, ctx_table, engine, best_adapter, verify_ms, draft_ms
    )

    # Select strongest fixed width on CAL (from {2, 4, 8, 16, 32})
    mode_fast = "C4" if engine.device.type == "cuda" else "C3"
    fixed_cal_tps = {}
    for w in (2, 4, 8, 16, 32):
        budget.check(f"phase_e:cal_w{w}")
        toks, secs = 0, 0.0
        for tr in cal_trajs[:3]:
            p = torch.tensor([tr["prompt_ids"]], device=engine.device, dtype=torch.long)
            _, st = decode_floodgates(engine, p, tr["gen_len"], width=w, mode=mode_fast)
            toks += st["committed_tokens"]
            secs += st["wall_seconds"]
        fixed_cal_tps[w] = toks / max(secs, 1e-9)
    best_fixed_w = max(fixed_cal_tps, key=lambda w: fixed_cal_tps[w])

    # Evaluate on dev_trajs: cuda_ar, fixed_best, x6_online, ldt_distilled, oracle_w16
    eval_arms = {}
    ar_by_root = {}
    for tr in dev_trajs:
        p = torch.tensor([tr["prompt_ids"]], device=engine.device, dtype=torch.long)
        _, st = decode_autoregressive(engine, p, tr["gen_len"], use_static=True,
                                      use_graph=(engine.device.type == "cuda"))
        ar_by_root[tr["root"]] = {"tokens": st["committed_tokens"], "seconds": st["wall_seconds"]}
    eval_arms["cuda_ar"] = {"tps": summarize_tps(ar_by_root, resamples=2000), "exact_greedy_parity": True}

    def run_dev_arm(name: str, fn):
        by_root = {}
        ok = True
        acc_tot, d_tot = 0, 0
        for tr in dev_trajs:
            p = torch.tensor([tr["prompt_ids"]], device=engine.device, dtype=torch.long)
            ref = torch.tensor([tr["gen_ids"]], device=engine.device, dtype=torch.long)
            out, st = fn(p, tr, ref)
            if not torch.equal(out, ref):
                ok = False
            by_root[tr["root"]] = {"tokens": st["committed_tokens"], "seconds": st["wall_seconds"]}
            acc_tot += st["total_accepted"]
            d_tot += st["total_drafted"]
        eval_arms[name] = {
            "exact_greedy_parity": ok,
            "tps": summarize_tps(by_root, resamples=2000),
            "speedup_vs_cuda_ar": paired_root_bootstrap(by_root, ar_by_root, resamples=2000),
            "acceptance_rate": round(acc_tot / max(d_tot, 1), 4),
        }

    run_dev_arm(f"fixed_best_w{best_fixed_w}", lambda p, tr, _r: decode_floodgates(
        engine, p, tr["gen_len"], width=best_fixed_w, mode=mode_fast))

    x6_ctrl = X6GPUController(ctx_table, x6_cal, verify_ms, online=True)
    run_dev_arm("x6_online_controller", lambda p, tr, _r: decode_floodgates(
        engine, p, tr["gen_len"], width=16, mode=mode_fast, proposer_fn=x6_ctrl.make_proposer(engine.device)))

    ldt_counts: Counter = Counter()
    run_dev_arm("ldt_distilled_policy", lambda p, tr, _r: decode_floodgates(
        engine, p, tr["gen_len"], width=16, mode=mode_fast,
        proposer_fn=make_ldt_proposer(ldt_pol, ctx_table, engine, best_adapter, ldt_counts)))

    run_dev_arm("perfect_draft_oracle_w16", lambda p, tr, r: decode_floodgates(
        engine, p, tr["gen_len"], width=16, mode=mode_fast, oracle_tokens=r))

    receipt = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "best_fixed_width_on_cal": best_fixed_w,
        "cal_fixed_tps": {str(k): round(v, 2) for k, v in fixed_cal_tps.items()},
        "ldt_distillation": ldt_summary,
        "x6_controller_sources": dict(x6_ctrl.sources),
        "ldt_action_choices": dict(ldt_counts),
        "dev_comparison": eval_arms,
    }
    return receipt, ctx_table, x6_cal, (ldt_pol, best_fixed_w)


@torch.inference_mode()
def phase_g_sealed_confirmation(
    engine: NativeGPUFloodgatesEngine,
    sealed_panel: dict,
    ctx_table: dict,
    x6_cal: dict,
    ldt_pol,
    best_fixed_w: int,
    best_adapter: ShallowDraftAdapter,
    verify_ms: dict[int, float],
    verifier_hash_initial: str,
    nvml: NVMLMonitor,
    budget: SessionBudget,
    *,
    fixture: bool = False,
) -> dict:
    """Phase G: Sealed confirmation on fresh independent 5-domain roots with 3 randomized repeats."""
    t0 = time.perf_counter()
    rows = sealed_panel["rows"]
    gen_n = 16 if fixture else 64
    repeats = 3
    mode_fast = "C4" if engine.device.type == "cuda" else "C3"

    # Compute exact frozen AR references on every sealed root first (never used for training/routing!)
    refs = {}
    for row in rows:
        p = torch.tensor([row["ids"]], device=engine.device, dtype=torch.long)
        seq, _ = decode_autoregressive(engine, p, gen_n, use_static=True,
                                       use_graph=(engine.device.type == "cuda"))
        refs[row["root"]] = seq

    # Warmup CUDA graphs cleanly before timed repetitions
    pw = torch.tensor([rows[0]["ids"]], device=engine.device, dtype=torch.long)
    decode_autoregressive(engine, pw, gen_n, use_static=True, use_graph=(engine.device.type == "cuda"))
    decode_floodgates(engine, pw, gen_n, width=best_fixed_w, mode=mode_fast)
    decode_floodgates(engine, pw, gen_n, width=16, mode=mode_fast)

    arm_names = [
        "cuda_ar_baseline",
        "existing_gpu_c0_eager",
        f"fg_gpu_04_fixed_w{best_fixed_w}",
        "fg_gpu_04_x6_online",
        "fg_gpu_04_ldt_policy",
        "perfect_draft_oracle_w8",
        "perfect_draft_oracle_w16",
    ]
    raw_trials: list[dict] = []
    per_arm_root_secs: dict[str, dict[str, list[float]]] = {a: {r["root"]: [] for r in rows} for a in arm_names}
    per_arm_metrics: dict[str, dict] = {
        a: {"parity_ok": True, "round_ms": [], "accepted": 0, "drafted": 0, "vcalls": 0,
            "guard_resolutions": 0, "joules": 0.0, "has_energy": False, "peak_vram": 0, "tokens_total": 0}
        for a in arm_names
    }
    x6_sources = Counter()
    ldt_actions = Counter()

    rng = random.Random(20261201)
    for rep in range(repeats):
        order = list(rows)
        rng.shuffle(order)
        for row in order:
            budget.check(f"phase_g:rep{rep}:{row['root']}")
            p = torch.tensor([row["ids"]], device=engine.device, dtype=torch.long)
            ref = refs[row["root"]]
            arm_order = list(arm_names)
            rng.shuffle(arm_order)
            for arm in arm_order:
                _reset_vram(engine.device)
                with EnergyTracker(nvml) as et:
                    if arm == "cuda_ar_baseline":
                        out, st = decode_autoregressive(
                            engine, p, gen_n, use_static=True, use_graph=(engine.device.type == "cuda"))
                    elif arm == "existing_gpu_c0_eager":
                        out, st = decode_floodgates(engine, p, gen_n, width=4, mode="C0")
                    elif arm == f"fg_gpu_04_fixed_w{best_fixed_w}":
                        out, st = decode_floodgates(engine, p, gen_n, width=best_fixed_w, mode=mode_fast)
                    elif arm == "fg_gpu_04_x6_online":
                        ctrl = X6GPUController(ctx_table, x6_cal, verify_ms, online=True)
                        out, st = decode_floodgates(
                            engine, p, gen_n, width=16, mode=mode_fast,
                            proposer_fn=ctrl.make_proposer(engine.device))
                        x6_sources.update(ctrl.sources)
                    elif arm == "fg_gpu_04_ldt_policy":
                        out, st = decode_floodgates(
                            engine, p, gen_n, width=16, mode=mode_fast,
                            proposer_fn=make_ldt_proposer(ldt_pol, ctx_table, engine, best_adapter, ldt_actions))
                    elif arm == "perfect_draft_oracle_w8":
                        out, st = decode_floodgates(engine, p, gen_n, width=8, mode=mode_fast, oracle_tokens=ref)
                    elif arm == "perfect_draft_oracle_w16":
                        out, st = decode_floodgates(engine, p, gen_n, width=16, mode=mode_fast, oracle_tokens=ref)
                    else:
                        raise ValueError(arm)
                j = et.joules(st["wall_seconds"])
                exact = bool(torch.equal(out, ref))
                m = per_arm_metrics[arm]
                m["parity_ok"] = m["parity_ok"] and exact
                m["round_ms"].extend(st.get("round_ms", st.get("step_ms", [])))
                m["accepted"] += st.get("total_accepted", 0)
                m["drafted"] += st.get("total_drafted", 0)
                m["vcalls"] += st["verifier_calls"]
                m["guard_resolutions"] += st.get("guard_resolutions", 0)
                m["tokens_total"] += st["committed_tokens"]
                m["peak_vram"] = max(m["peak_vram"], _peak_vram_bytes(engine.device))
                if j is not None:
                    m["joules"] += j
                    m["has_energy"] = True
                per_arm_root_secs[arm][row["root"]].append(st["wall_seconds"])
                raw_trials.append({
                    "repeat": rep,
                    "root": row["root"],
                    "domain": row["domain"],
                    "arm": arm,
                    "committed_tokens": st["committed_tokens"],
                    "wall_seconds": round(st["wall_seconds"], 6),
                    "tps": round(st["tokens_per_second"], 3),
                    "exact_greedy_parity": exact,
                    "verifier_calls": st["verifier_calls"],
                    "accepted": st.get("total_accepted", 0),
                    "drafted": st.get("total_drafted", 0),
                })

    # Aggregate median across 3 repeats per root for paired root bootstrap
    by_root_median: dict[str, dict[str, dict[str, float]]] = {}
    for arm in arm_names:
        by_root_median[arm] = {
            r["root"]: {"tokens": float(gen_n), "seconds": statistics.median(per_arm_root_secs[arm][r["root"]])}
            for r in rows
        }

    ar_med = by_root_median["cuda_ar_baseline"]
    c0_med = by_root_median["existing_gpu_c0_eager"]
    arm_summary = {}
    for arm in arm_names:
        m = per_arm_metrics[arm]
        dom_tps = {}
        for dom in DOMAINS:
            sub = {r["root"]: by_root_median[arm][r["root"]] for r in rows if r["domain"] == dom}
            if sub:
                tok = sum(x["tokens"] for x in sub.values())
                sec = sum(x["seconds"] for x in sub.values())
                dom_tps[dom] = round(tok / max(sec, 1e-9), 2)
        arm_summary[arm] = {
            "exact_greedy_parity": m["parity_ok"],
            "tps": summarize_tps(by_root_median[arm], resamples=10000),
            "speedup_vs_cuda_ar": paired_root_bootstrap(by_root_median[arm], ar_med, resamples=10000),
            "speedup_vs_existing_gpu_c0": paired_root_bootstrap(by_root_median[arm], c0_med, resamples=10000),
            "acceptance_rate": round(m["accepted"] / max(m["drafted"], 1), 4) if m["drafted"] else None,
            "tokens_per_verifier_call": round(m["tokens_total"] / max(m["vcalls"], 1), 4),
            "margin_guard_resolutions": m["guard_resolutions"],
            "p95_step_ms": round(percentile(m["round_ms"], 95.0), 3),
            "peak_vram_bytes": m["peak_vram"],
            "energy_mj_per_tok": (
                round((m["joules"] * 1000.0) / max(m["tokens_total"], 1), 3) if m["has_energy"] else None
            ),
            "by_domain_tps": dom_tps,
        }

    deployable = [f"fg_gpu_04_fixed_w{best_fixed_w}", "fg_gpu_04_x6_online", "fg_gpu_04_ldt_policy"]
    best_dep = max(deployable, key=lambda a: arm_summary[a]["tps"]["point"])
    best_vs_c0 = arm_summary[best_dep]["speedup_vs_existing_gpu_c0"]
    best_vs_ar = arm_summary[best_dep]["speedup_vs_cuda_ar"]
    oracle16_tps = arm_summary["perfect_draft_oracle_w16"]["tps"]["point"]
    verifier_hash_final = weights_digest(engine.model)

    return {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "sealed_panel_sha256": sealed_panel["panel_sha256"],
        "roots": len(rows),
        "domains": list(DOMAINS),
        "repeats": repeats,
        "gen_tokens_per_root": gen_n,
        "verifier_weights_hash_initial": verifier_hash_initial,
        "verifier_weights_hash_final": verifier_hash_final,
        "verifier_weights_unchanged": verifier_hash_initial == verifier_hash_final,
        "arms": arm_summary,
        "best_deployable_arm": best_dep,
        "promotion_gate": {
            "criterion": ">= 1.10x over strongest existing GPU implementation (C0) with exact greedy parity",
            "best_deployable_vs_c0_point": best_vs_c0["point"],
            "best_deployable_vs_c0_lo95": best_vs_c0["lo95"],
            "best_deployable_vs_ar_point": best_vs_ar["point"],
            "best_deployable_vs_ar_lo95": best_vs_ar["lo95"],
            "exact_greedy_parity": arm_summary[best_dep]["exact_greedy_parity"],
            "promoted": bool(best_vs_c0["point"] >= 1.10 and arm_summary[best_dep]["exact_greedy_parity"]),
            "target_2x_vs_ar_reached": bool(best_vs_ar["point"] >= 2.0),
            "oracle_w16_tps": oracle16_tps,
            "fraction_of_oracle_w16": round(arm_summary[best_dep]["tps"]["point"] / max(oracle16_tps, 1e-9), 4),
        },
        "x6_sources": dict(x6_sources),
        "ldt_actions": dict(ldt_actions),
        "raw_trials": raw_trials,
    }


def run_campaign(
    out_dir: Path,
    *,
    checkpoint: Path | None = None,
    checkpoint_sha256: str | None = CHECKPOINT_400M_SHA256,
    tokenizer_json: Path | None = None,
    device: str = "cuda:0",
    max_cuda_gib: float = 10.0,
    max_wall_seconds: float = 2700.0,
    fixture: bool = False,
) -> dict:
    """Execute Phases A-G with incremental partial receipt saving on every phase or timeout."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    budget = SessionBudget(max_seconds=max_wall_seconds, reserve_seconds=60.0)
    nvml = NVMLMonitor(0)

    receipt: dict = {
        "schema": SCHEMA,
        "status": "running",
        "fixture": fixture,
        "caps": {"max_cuda_gib": max_cuda_gib, "max_adapter_updates": 256, "max_wall_seconds": max_wall_seconds},
        "phases": {},
    }

    def flush(status: str = "partial") -> None:
        receipt["status"] = status
        receipt["elapsed_seconds"] = round(budget.elapsed, 2)
        atomic_json(out_dir / "fg_gpu_04_receipt.json", receipt)

    try:
        if fixture:
            dev = torch.device("cpu")
            dtype = torch.float32
            model = mini_model(404)
            meta = {"checkpoint_sha256": "fixture_mini_model", "parameters": sum(p.numel() for p in model.parameters()),
                    "dtype": str(dtype), "device": "cpu", "weights_digest": weights_digest(model)}
            tok_sha = "fixture_tokenizer"
        else:
            if not torch.cuda.is_available():
                raise RuntimeError("FG-GPU-04 requires an available CUDA GPU before launch")
            if checkpoint is None or tokenizer_json is None:
                raise ValueError("--checkpoint and --tokenizer are required for --execute")
            tok_sha = sha256_file(tokenizer_json)
            if tok_sha != TOKENIZER_SHA256:
                raise ValueError(f"tokenizer sha256 mismatch: {tok_sha} != {TOKENIZER_SHA256}")
            dev = torch.device(device)
            dtype = torch.bfloat16
            model, meta = load_native_checkpoint(
                checkpoint, checkpoint_sha256, device=device, dtype=dtype, max_cuda_gib=max_cuda_gib
            )
            meta["gpu_name"] = torch.cuda.get_device_name(dev)
            meta["torch_version"] = torch.__version__
            meta["cuda_version"] = str(torch.version.cuda)

        receipt["model"] = meta
        receipt["tokenizer_sha256"] = tok_sha
        open_panel, sealed_panel, profile_prompts = build_panels(tokenizer_json, fixture=fixture)
        save_panel_redacted(out_dir / "open_panel.redacted.json", open_panel)
        save_panel_redacted(out_dir / "sealed_panel.redacted.json", sealed_panel)
        receipt["open_panel_sha256"] = digest_json(open_panel)
        receipt["sealed_commitment"] = open_panel["sealed_commitment"]

        engine = NativeGPUFloodgatesEngine(model, device=dev, dtype=dtype, max_seq=256 if fixture else 2304)
        open_rows = open_panel["rows"]
        fit_rows = [r for r in open_rows if r["split"] == "fit"]
        cal_rows = [r for r in open_rows if r["split"] == "cal"]
        dev_rows = [r for r in open_rows if r["split"] == "dev"]

        print("[Phase A] Qualifying BF16 CUDA incremental execution, rollback & parity...", flush=True)
        receipt["phases"]["A"] = phase_a_qualify(engine, open_rows, meta["weights_digest"], fixture=fixture)
        flush("after_phase_a")
        if not receipt["phases"]["A"]["passed"]:
            raise AssertionError("Phase A qualification failed")

        print("[Phase B] Profiling existing adaptive Floodgates across B/P/G matrix...", flush=True)
        receipt["phases"]["B"] = phase_b_profile(engine, profile_prompts, nvml, budget, out_dir, fixture=fixture)
        flush("after_phase_b")

        print("[Phase C] Measuring GPU optimizations C0->C1->C2->C3->C4 independently...", flush=True)
        receipt["phases"]["C"] = phase_c_interventions(engine, dev_rows, nvml, budget, fixture=fixture)
        flush("after_phase_c")

        # Collect open-split frozen teacher trajectories once for Phases D, E, F
        t_gen = 16 if fixture else 48
        fit_trajs = collect_teacher_trajectories(engine, fit_rows[:5] if fixture else fit_rows, t_gen)
        cal_trajs = collect_teacher_trajectories(engine, cal_rows[:5] if fixture else cal_rows, t_gen)
        dev_trajs = collect_teacher_trajectories(engine, dev_rows[:5] if fixture else dev_rows, t_gen)

        print("[Phase D] Training 5 matched rank-4 shallow-loop adapter arms & sweeping horizons...", flush=True)
        phase_d_rec, best_ad, draft_ms = phase_d_adapters(
            engine, fit_trajs, cal_trajs, dev_trajs, budget, fixture=fixture
        )
        receipt["phases"]["D"] = phase_d_rec
        flush("after_phase_d")

        print("[Phase E] Distilling LDT policy from GPU timing receipts & comparing vs X6...", flush=True)
        verify_ms = {int(k): float(v) for k, v in receipt["phases"]["C"]["measured_verify_ms"].items()}
        phase_e_rec, ctx_table, x6_cal, (ldt_pol, best_fixed_w) = phase_e_ldt_and_x6(
            engine, fit_trajs, cal_trajs, dev_trajs, best_ad, verify_ms, draft_ms, budget
        )
        receipt["phases"]["E"] = phase_e_rec
        flush("after_phase_e")

        print("[Phase F] Running predictive subspace probes, BPD interventions & delayed observability...", flush=True)
        receipt["phases"]["F"] = run_phase_f(engine, best_ad, fit_trajs, cal_trajs + dev_trajs[:3], budget=budget)
        flush("after_phase_f")

        # Free teacher KV caches before sealed Phase G
        del fit_trajs, cal_trajs, dev_trajs
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        print("[Phase G] Running sealed confirmation on fresh 5-domain roots (3 repeats)...", flush=True)
        phase_g_rec = phase_g_sealed_confirmation(
            engine, sealed_panel, ctx_table, x6_cal, ldt_pol, best_fixed_w, best_ad,
            verify_ms, meta["weights_digest"], nvml, budget, fixture=fixture,
        )
        raw_trials = phase_g_rec.pop("raw_trials")
        with (out_dir / "phase_g_raw_trials.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for row in raw_trials:
                f.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        phase_g_rec["raw_trials_sha256"] = sha256_file(out_dir / "phase_g_raw_trials.jsonl")
        phase_g_rec["raw_trials_count"] = len(raw_trials)
        receipt["phases"]["G"] = phase_g_rec
        flush("complete")
        print(f"[DONE] FG-GPU-04 complete in {receipt['elapsed_seconds']}s", flush=True)
        return receipt
    except BudgetExceeded as exc:
        receipt["timeout_reason"] = str(exc)
        flush("timeout_partial")
        return receipt
    except Exception as exc:
        receipt["error"] = f"{type(exc).__name__}: {exc}"
        flush("failed")
        raise


def audit_receipts(out_dir: Path) -> dict:
    """Weight-free integrity audit of a completed FG-GPU-04 receipt directory."""
    out_dir = Path(out_dir)
    r = json.loads((out_dir / "fg_gpu_04_receipt.json").read_text(encoding="utf-8"))
    if r.get("schema") != SCHEMA:
        raise ValueError("schema mismatch")
    if r.get("status") != "complete":
        raise ValueError(f"incomplete run status: {r.get('status')}")
    for ph in ("A", "B", "C", "D", "E", "F", "G"):
        if ph not in r["phases"]:
            raise ValueError(f"missing phase {ph}")
    if not r["phases"]["A"]["passed"] or not r["phases"]["A"]["verifier_weights_unchanged"]:
        raise ValueError("Phase A qualification failed")
    pg = r["phases"]["G"]
    if not pg["verifier_weights_unchanged"]:
        raise ValueError("verifier weights mutated in Phase G")
    trials_path = out_dir / "phase_g_raw_trials.jsonl"
    if sha256_file(trials_path) != pg["raw_trials_sha256"]:
        raise ValueError("Phase G raw trials sha256 mismatch")
    rows = [json.loads(line) for line in trials_path.read_text(encoding="utf-8").splitlines() if line]
    if len(rows) != pg["raw_trials_count"]:
        raise ValueError("Phase G raw trial count mismatch")
    parity_pass = sum(1 for row in rows if row["exact_greedy_parity"])
    all_parity = parity_pass == len(rows)
    if pg["promotion_gate"]["promoted"] and not all_parity:
        raise ValueError("invalid promotion: greedy parity violation present in Phase G trials")
    return {
        "status": "audited",
        "fixture": r["fixture"],
        "phases": sorted(r["phases"].keys()),
        "phase_g_trials": len(rows),
        "phase_g_parity_pass_trials": parity_pass,
        "all_exact_greedy_parity": all_parity,
        "best_deployable_arm": pg["best_deployable_arm"],
        "promoted": pg["promotion_gate"]["promoted"],
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture", action="store_true")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--audit", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--checkpoint-sha256", default=CHECKPOINT_400M_SHA256)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--max-cuda-gib", type=float, default=10.0)
    p.add_argument("--max-wall-seconds", type=float, default=2700.0)
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    if a.audit:
        print(json.dumps(audit_receipts(a.audit), sort_keys=True))
        return 0
    if not a.out or (a.fixture == a.execute):
        p.error("specify --out and exactly one of --fixture or --execute")
    rec = run_campaign(
        a.out,
        checkpoint=a.checkpoint,
        checkpoint_sha256=a.checkpoint_sha256,
        tokenizer_json=a.tokenizer,
        device=a.device,
        max_cuda_gib=a.max_cuda_gib,
        max_wall_seconds=a.max_wall_seconds,
        fixture=a.fixture,
    )
    pg = rec["phases"].get("G", {}).get("promotion_gate")
    print(json.dumps({"status": rec["status"], "elapsed_seconds": rec["elapsed_seconds"],
                      "promotion_gate": pg}, sort_keys=True))
    return 0 if rec["status"] == "complete" else 2


if __name__ == "__main__":
    sys.exit(main())
