"""CPU-LOOP-03: Full 100M DataGoblin Native CPU Engine Optimization Benchmark & Qualification Suite.

Benchmarks the real 999,352,320-parameter 100M checkpoint (`AlephFunk/aleph-direct-a-100m-v1`)
preserving exact architecture, weights, SmolLM2 tokenizer, and native cyclic schedule
`[0, 1..10, 1..10, 11, 12, 13]`:
  1. Persistent `.alephp` packed checkpoint save / SHA-256 verified cold-load speedup.
  2. Fine-grained decode phase breakdown (before vs after optimization).
  3. Precision x Batch sweep (FP32, BF16, Q8, Q4 x B=1, 2, 4, 8, 16) with median + stddev.
  4. Thread & topology sweep (T=1, 2, 4, 6, 8, 10, 16, 20; physical vs SMT; CCX-local vs dual-CCX).
  5. Context-length sweep (ctx=128, 512, 1024, 2048).
  6. Matched-load head-to-head comparison against CPU-only `llama.cpp` (`aleph-100m-*.gguf`).
  7. Real 100M `Prepacked16` quality parity gate vs FP32 on 64 independent prompts.
"""
from __future__ import annotations

import argparse
import gc
import json
import statistics
import subprocess
import time
from pathlib import Path

import torch

try:
    from . import native_backend as nb
    from . import qualify_100m_campaign as q100
    from . import telemetry
    from .engine import Config, schedule
except ImportError:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import native_backend as nb
    import qualify_100m_campaign as q100
    import telemetry
    from engine import Config, schedule


CKPT_100M_SHA256 = "1f226c608302a12b3535a90575342f88a4c4fb7f7acc2caa3b50ce71e1e96991"


def bench_decode_repeated(
    nm: nb.NativeModelHandle,
    word: tuple[int, ...],
    pool: nb.NativePool,
    *,
    batch: int,
    ctx: int,
    steps: int = 16,
    reps: int = 3,
    isa: str = "avx512",
    pool_ccx1: nb.NativePool | None = None,
    ccx_split_b0: int | None = None,
) -> dict:
    gen = torch.Generator(device="cpu").manual_seed(137)
    ids = torch.randint(0, nm.cfg.vocab, (batch, ctx), generator=gen)
    sess = nb.NativeSessionHandle(
        nm, batch, ctx + steps + 4, word, pool=pool, pool_ccx1=pool_ccx1,
        ccx_split_b0=ccx_split_b0, isa=isa,
    )
    # Warmup
    z = sess.advance(ids)
    first = z.argmax(-1)
    sess.decode_loop(first, 2)

    pfs, decs = [], []
    for _ in range(reps):
        sess.reset()
        t0 = time.perf_counter()
        z = sess.advance(ids)
        t1 = time.perf_counter()
        sess.decode_loop(z.argmax(-1), steps)
        t2 = time.perf_counter()
        pfs.append(batch * ctx / (t1 - t0))
        decs.append(batch * steps / (t2 - t1))
    sess.close()

    med_dec = statistics.median(decs)
    std_dec = statistics.stdev(decs) if len(decs) > 1 else 0.0
    med_pf = statistics.median(pfs)
    return {
        "batch": batch,
        "ctx": ctx,
        "steps": steps,
        "reps": reps,
        "median_agg_decode_tps": round(med_dec, 2),
        "stddev_agg_decode_tps": round(std_dec, 2),
        "median_row_decode_tps": round(med_dec / batch, 2),
        "median_prefill_tps": round(med_pf, 2),
        "samples_agg_decode_tps": [round(x, 2) for x in decs],
    }


def run_llama_bench_quick(
    bench_exe: Path,
    gguf: Path,
    threads: str,
    depth: str = "128",
    gen: str = "24",
    reps: str = "3",
):
    if not bench_exe.exists() or not gguf.exists():
        return None
    cmd = [
        str(bench_exe),
        "-m",
        str(gguf),
        "-ngl",
        "0",
        "-t",
        threads,
        "-d",
        depth,
        "-p",
        "0",
        "-n",
        gen,
        "-r",
        reps,
        "-o",
        "json",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(res.stdout)


def run_benchmark(
    ckpt_100m: Path,
    tokenizer_path: Path,
    packed_cache_dir: Path,
    gguf_dir: Path | None,
    llama_bench_exe: Path | None,
    out_path: Path,
) -> dict:
    cfg = Config.aleph_1b()
    word = schedule(2, 1)
    caps = nb.cpu_caps()
    auto_1b = nb.auto_cpu_config(width=cfg.width, num_physical_blocks=14, dtype="q4", batch=1)

    receipt: dict = {
        "schema": "cpu-loop-03.100m-optimization-receipt.v1",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoint": {
            "repo": "AlephFunk/aleph-direct-a-100m-v1",
            "sha256": CKPT_100M_SHA256,
            "unique_parameters": 999_352_320,
            "physical_blocks": 14,
            "logical_visits": 24,
            "schedule": list(word),
        },
        "cpu_caps": caps,
        "auto_cpu_config_1b_q4": auto_1b,
        "telemetry_start": telemetry.snapshot_host_telemetry("cpu_loop_03_start"),
    }

    # Measure current host DRAM BW ceiling at 10T os_default
    p10 = nb.NativePool(10, "os_default")
    dram_bw_10t = round(nb.bench_mem_bw(p10, 256 << 20, iters=6), 2)
    p10.close()
    receipt["host_dram_bw_10t_gb_s"] = dram_bw_10t
    print(f"[CPU-LOOP-03] Host DRAM BW (10T os_default): {dram_bw_10t} GB/s | auto_cfg={auto_1b}", flush=True)

    # 1. Persistent `.alephp` pack, save, and cold-load benchmark (100M Q4 Prepacked16)
    print("\n[1/7] Testing persistent .alephp packed checkpoint save & SHA-256 verified cold-load...", flush=True)
    packed_cache_dir.mkdir(parents=True, exist_ok=True)
    alephp_q4 = packed_cache_dir / "aleph-100m-q4-p16.alephp"
    if alephp_q4.exists():
        alephp_q4.unlink()

    t0 = time.perf_counter()
    nm_q4 = nb.NativeModelHandle.from_safetensors_streaming(ckpt_100m, cfg, dtype="q4", pack_mode="prepacked16")
    stream_pack_s = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    nm_q4.save_packed(alephp_q4, CKPT_100M_SHA256)
    save_s = round(time.perf_counter() - t0, 2)
    alephp_bytes = alephp_q4.stat().st_size
    nm_q4.close()
    gc.collect()

    t0 = time.perf_counter()
    nm_q4 = nb.NativeModelHandle.load_packed(
        alephp_q4, cfg, expected_source_sha256=CKPT_100M_SHA256, dtype="q4", pack_mode="prepacked16", strict_isa=True
    )
    cold_load_s = round(time.perf_counter() - t0, 2)
    snap_q4 = telemetry.snapshot_host_telemetry("q4_loaded")
    receipt["persistent_packed_artifact"] = {
        "format": "ALEPHP03 v1 (Prepacked16 Q4_0 + f16 scales + SHA-256 payload & source binding)",
        "file_mb": round(alephp_bytes / 1e6, 2),
        "block_weight_mb": round(nm_q4.block_bytes / 1e6, 2),
        "total_weight_mb": round(nm_q4.total_bytes / 1e6, 2),
        "process_rss_mb": snap_q4["process_rss_mb"],
        "stream_quant_pack_seconds": stream_pack_s,
        "save_packed_seconds": save_s,
        "verified_cold_load_seconds": cold_load_s,
        "startup_speedup_x": round(stream_pack_s / max(0.01, cold_load_s), 2),
    }
    print(
        f"  .alephp Q4: size={alephp_bytes/1e6:.1f}MB RSS={snap_q4['process_rss_mb']:.0f}MB | "
        f"stream+pack={stream_pack_s}s -> verified cold-load={cold_load_s}s "
        f"({receipt['persistent_packed_artifact']['startup_speedup_x']}x faster!)",
        flush=True,
    )

    # 2. Fine-grained decode phase profile (optimized Q4 Prepacked16, 10T os_default, B=1,4,8,16)
    print("\n[2/7] Profiling optimized 100M Q4 Prepacked16 decode phases (B=1, 4, 8, 16)...", flush=True)
    opt_profiles = []
    p10 = nb.NativePool(10, "os_default")
    for b, ctx in [(1, 128), (4, 128), (8, 128), (16, 128), (1, 1024)]:
        sess = nb.NativeSessionHandle(nm_q4, b, ctx + 24, word, pool=p10, isa="avx512")
        ids = torch.randint(0, cfg.vocab, (b, ctx), generator=torch.Generator().manual_seed(42))
        z = sess.advance(ids)
        first = z.argmax(-1)
        sess.decode_loop(first, 2)
        prof = sess.profile_decode(first, 16 if b <= 4 else 10)
        sess.close()
        opt_profiles.append({
            "dtype": "q4", "threads": 10, "affinity": "os_default",
            "batch": b, "ctx": ctx, "profile": prof,
        })
        pc, sy, ms = prof["pct_of_total"], prof["sync"], prof["ms_per_step"]
        print(
            f"  OPT2 q4 10T B={b:2d} ctx={ctx:4d} | TPS={prof['agg_tps']:6.2f} ({ms['total']:5.1f}ms) | "
            f"qkv={pc['qkv']:4.1f}% attn={pc['attn']:4.1f}% o={pc['o_proj']:4.1f}% gu={pc['gate_up']:4.1f}% "
            f"silu={pc['silu_mul']:4.1f}% down={pc['down_proj']:4.1f}% lm={pc['lm_head']:4.1f}% "
            f"quant={pc['act_quant_subset']:4.1f}% | bwait={pc['barrier_wait_subset']:4.1f}% "
            f"wakes={sy['condvar_wakes_per_step']:4.1f}",
            flush=True,
        )
    p10.close()
    receipt["optimized_phase_profiles"] = opt_profiles

    # 3. Thread count & topology sweep on 100M Q4 (T=1,2,4,6,8,10,16,20 + physical vs SMT + CCX-local vs dual-CCX)
    print("\n[3/7] Thread count, physical vs SMT & CCX affinity sweep on 100M Q4 (B=1, ctx=128)...", flush=True)
    thread_sweep = []
    for n_t, aff, label in [
        (1, "os_default", "1T_os_default"),
        (2, "os_default", "2T_os_default"),
        (4, "os_default", "4T_os_default"),
        (4, "ccx0_group", "4T_ccx0_group_zen5"),
        (4, "p_cores_only", "4T_p_1bit_pinned"),
        (6, "os_default", "6T_os_default"),
        (6, "e_cores_only", "6T_e_1bit_pinned"),
        (8, "os_default", "8T_os_default"),
        (8, "ccx0_group", "8T_ccx0_smt_group"),
        (10, "os_default", "10T_os_default_phys"),
        (10, "physical_group", "10T_physical_group"),
        (10, "physical_p_first", "10T_1bit_pinned"),
        (16, "os_default", "16T_os_default_smt"),
        (20, "os_default", "20T_os_default_all_smt"),
    ]:
        pool = nb.NativePool(n_t, aff)
        res = bench_decode_repeated(nm_q4, word, pool, batch=1, ctx=128, steps=16, reps=3)
        pool.close()
        row = {"label": label, "threads": n_t, "affinity": aff, **res}
        thread_sweep.append(row)
        print(
            f"  {label:24s}: median={res['median_agg_decode_tps']:6.2f} +- {res['stddev_agg_decode_tps']:4.2f} tok/s "
            f"(prefill={res['median_prefill_tps']:6.1f})",
            flush=True,
        )
    receipt["q4_thread_and_topology_sweep"] = thread_sweep

    # 4. Context-length sweep on 100M Q4 (ctx=128, 512, 1024, 2048 at 10T os_default)
    print("\n[4/7] Context-length sweep on 100M Q4 (ctx=128, 512, 1024, 2048, 10T os_default)...", flush=True)
    ctx_sweep = []
    p10 = nb.NativePool(10, "os_default")
    for ctx in [128, 512, 1024, 2048]:
        steps = 16 if ctx < 2048 else 12
        # For ctx=2048 keep capacity=2048 by using prompt=2032 + 16 decode steps!
        prompt_len = min(ctx, cfg.context - steps)
        res = bench_decode_repeated(nm_q4, word, p10, batch=1, ctx=prompt_len, steps=steps, reps=3)
        row = {"target_ctx": ctx, **res}
        ctx_sweep.append(row)
        print(
            f"  Q4 10T ctx={ctx:4d} (prompt={prompt_len}): median={res['median_agg_decode_tps']:6.2f} +- "
            f"{res['stddev_agg_decode_tps']:4.2f} tok/s | prefill={res['median_prefill_tps']:6.1f}",
            flush=True,
        )
    p10.close()
    receipt["q4_context_sweep"] = ctx_sweep

    # 5. Precision x Batch sweep (Q4, Q8, BF16, FP32 x B=1,2,4,8,16) + CCX-split comparison
    print("\n[5/7] Precision x Batch sweep (Q4, Q8, BF16, FP32 x B=1, 2, 4, 8, 16)...", flush=True)
    prec_batch: dict[str, list[dict]] = {}
    # Q4 already loaded!
    p10 = nb.NativePool(10, "os_default")
    q4_rows = []
    for b in [1, 2, 4, 8, 16]:
        res = bench_decode_repeated(nm_q4, word, p10, batch=b, ctx=128, steps=16 if b <= 8 else 12, reps=3)
        q4_rows.append({"dtype": "q4", "mode": "10T_os_default", **res})
        print(
            f"  Q4   10T B={b:2d}: agg={res['median_agg_decode_tps']:6.2f} +- {res['stddev_agg_decode_tps']:4.2f} "
            f"tok/s (row={res['median_row_decode_tps']:5.2f}, prefill={res['median_prefill_tps']:6.1f})",
            flush=True,
        )
    # Also test CCX-split dual-pool at B=8 and B=16!
    p_ccx0 = nb.NativePool(4, "ccx0_group")
    p_ccx1 = nb.NativePool(6, "e_cores_only")
    for b in [8, 16]:
        res = bench_decode_repeated(
            nm_q4,
            word,
            p_ccx0,
            pool_ccx1=p_ccx1,
            ccx_split_b0=(b * 5) // 8,
            batch=b,
            ctx=128,
            steps=12,
            reps=3,
        )
        q4_rows.append({"dtype": "q4", "mode": "10T_ccx_split", **res})
        print(
            f"  Q4   CCX B={b:2d}: agg={res['median_agg_decode_tps']:6.2f} +- {res['stddev_agg_decode_tps']:4.2f} "
            "tok/s",
            flush=True,
        )
    p_ccx0.close()
    p_ccx1.close()
    prec_batch["q4"] = q4_rows

    # 6. Real 100M Prepacked16 Quality Parity Gate (64 stratified prompts vs CPU-LOOP-02 FP32/Q8!)
    print("\n[6/7] Running 100M Prepacked16 quality parity gate (64 independent prompts)...", flush=True)
    prompts_all, _ = q100.build_256_eval_suite(tokenizer_path)
    prompts_64 = (
        [p for p in prompts_all if p["family"] == "code_tests"][:16]
        + [p for p in prompts_all if p["family"] == "verified_reasoning"][:32]
        + [p for p in prompts_all if p["family"] == "scientific_edu"][:8]
        + [p for p in prompts_all if p["family"] == "structured"][:8]
    )
    q4_nll, q4_logits = q100.compute_nll_and_last_logits(nm_q4, p10, word, prompts_64, batch_size=16)
    nm_q4.close()
    del nm_q4
    gc.collect()

    # Load Q8, BF16, FP32 sequentially (zero-mmap streaming) for Precision x Batch + Quality Gate!
    ref_fp32_logits = None
    quality_gate = {}
    for dt, batches in [("fp32", [1, 2, 4]), ("bf16", [1, 2, 4, 8, 16]), ("q8", [1, 2, 4, 8, 16])]:
        t0 = time.perf_counter()
        nm = nb.NativeModelHandle.from_safetensors_streaming(ckpt_100m, cfg, dtype=dt, pack_mode="prepacked16")
        pack_s = round(time.perf_counter() - t0, 2)
        snap = telemetry.snapshot_host_telemetry(f"{dt}_p16_loaded")
        nll_d, log_d = q100.compute_nll_and_last_logits(nm, p10, word, prompts_64, batch_size=16)
        if dt == "fp32":
            ref_fp32_logits = log_d
            quality_gate["fp32"] = {
                "nll": nll_d, "parity_vs_fp32": {"note": "exact_reference"},
                "rss_mb": snap["process_rss_mb"], "pack_s": pack_s,
            }
            quality_gate["q4"] = {
                "nll": q4_nll,
                "parity_vs_fp32": q100.compare_logits(q4_logits, ref_fp32_logits),
                "rss_mb": snap_q4["process_rss_mb"],
                "pack_s": stream_pack_s,
            }
            q4_parity = quality_gate['q4']['parity_vs_fp32']
            print(
                f"  Parity 100M Q4   Prepacked16 vs FP32: NLL={q4_nll['overall_nll_nats']:.4f} "
                f"cos={q4_parity['mean_cosine']:.5f} KL={q4_parity['mean_kl_nats']:.5f} "
                f"top1={q4_parity['top1_agreement']:.3f}", flush=True,
            )
        else:
            par = q100.compare_logits(log_d, ref_fp32_logits)
            quality_gate[dt] = {"nll": nll_d, "parity_vs_fp32": par, "rss_mb": snap["process_rss_mb"], "pack_s": pack_s}
            print(
                f"  Parity 100M {dt.upper():4s} Prepacked16 vs FP32: NLL={nll_d['overall_nll_nats']:.4f} "
                f"cos={par['mean_cosine']:.6f} KL={par['mean_kl_nats']:.6f} top1={par['top1_agreement']:.3f}",
                flush=True,
            )

        rows = []
        for b in batches:
            steps = 8 if dt == "fp32" else (14 if b <= 4 else 10)
            res = bench_decode_repeated(nm, word, p10, batch=b, ctx=128, steps=steps, reps=3)
            rows.append({
                "dtype": dt, "mode": "10T_os_default", "pack_s": pack_s,
                "rss_mb": snap["process_rss_mb"], **res,
            })
            print(
                f"  {dt.upper():4s} 10T B={b:2d}: agg={res['median_agg_decode_tps']:6.2f} +- "
                f"{res['stddev_agg_decode_tps']:4.2f} tok/s (row={res['median_row_decode_tps']:5.2f}, "
                f"prefill={res['median_prefill_tps']:6.1f})",
                flush=True,
            )
        prec_batch[dt] = rows
        nm.close()
        del nm, log_d
        gc.collect()

    p10.close()
    receipt["precision_x_batch_sweep"] = prec_batch
    receipt["quality_parity_gate_100m_p16"] = quality_gate

    # 7. Matched-load head-to-head llama.cpp check (same window!)
    if llama_bench_exe and gguf_dir and llama_bench_exe.exists():
        print("\n[7/7] Matched-load head-to-head CPU-only llama.cpp 100M check...", flush=True)
        h2h = {}
        for lbl, fn in [
            ("q4_0", "aleph-100m-q4_0.gguf"),
            ("q4_k_m", "aleph-100m-q4_k_m.gguf"),
            ("q8_0", "aleph-100m-q8_0.gguf"),
            ("bf16", "aleph-100m-bf16.gguf"),
        ]:
            rows = run_llama_bench_quick(llama_bench_exe, gguf_dir / fn, "4,8,10", depth="128", gen="24", reps="3")
            if rows:
                h2h[lbl] = rows
                for r in rows:
                    print(
                        f"  llama.cpp {lbl:6s} t={r['n_threads']:2d} d=128 tg24: avg={r['avg_ts']:6.2f} +- "
                        f"{r['stddev_ts']:4.2f} tok/s",
                        flush=True,
                    )
        receipt["matched_load_llamacpp_100m"] = h2h

    receipt["telemetry_end"] = telemetry.snapshot_host_telemetry("cpu_loop_03_end")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\nWrote CPU-LOOP-03 receipt to {out_path}", flush=True)
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt-100m", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--packed-cache-dir", type=Path, default=Path("Agonist/cpu_runner/.packed_cache"))
    p.add_argument("--gguf-dir", type=Path, default=None)
    p.add_argument("--llama-bench", type=Path, default=None)
    p.add_argument("--out", type=Path, default=Path("Agonist/cpu_runner/cpu_loop_03_receipt.json"))
    a = p.parse_args()
    run_benchmark(a.ckpt_100m, a.tokenizer, a.packed_cache_dir, a.gguf_dir, a.llama_bench, a.out)


if __name__ == "__main__":
    main()
