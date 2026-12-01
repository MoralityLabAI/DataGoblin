"""Stage H: Real-width (d=2048) Aleph-100M runtime profiling, batching, and kernel roadmap."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from Agonist.cpu_runner import native_backend as nb
from Agonist.cpu_runner.engine import Config, schedule

ALEPH_SOURCE_SHA256 = "1f226c608302a12b3535a90575342f88a4c4fb7f7acc2caa3b50ce71e1e96991"


def run_stage_h(
    *,
    packed_path: Path,
    out_path: Path,
    threads: int = 4,
    affinity: str = "physical_p_first",
) -> dict[str, Any]:
    """Profile real 2048-wide Aleph-100M Q4-P16 decode/prefill/batching/recurrence on default VNNI."""
    cfg = Config.aleph_1b()
    caps = nb.cpu_caps()
    t0 = time.perf_counter()
    model = nb.NativeModelHandle.load_packed(
        packed_path,
        cfg,
        expected_source_sha256=ALEPH_SOURCE_SHA256,
        dtype="q4",
        pack_mode="prepacked16",
    )
    pool = nb.NativePool(threads, affinity)
    load_s = time.perf_counter() - t0

    try:
        word_r2 = schedule(2, 1)  # 24 visits (native Aleph)
        word_r1 = schedule(1, 1)  # 14 visits
        word_r3 = schedule(3, 1)  # 34 visits

        # 1. Exact per-phase decode profile at batch=1, 2, 4 (batched repair rollouts!)
        batch_profiles: dict[str, Any] = {}
        for batch in (1, 2, 4):
            sess = nb.NativeSessionHandle(model, batch, 256, word_r2, pool=pool, isa="auto")
            prompt = torch.randint(10, 4000, (batch, 64), dtype=torch.long)
            t_pf0 = time.perf_counter()
            logits = sess.advance(prompt)
            prefill_wall_s = time.perf_counter() - t_pf0
            first_tok = torch.argmax(logits, dim=-1)
            prof = sess.profile_decode(first_tok, steps=16)
            sess.close()
            batch_profiles[f"batch_{batch}"] = {
                "batch": batch,
                "prefill_tokens": 64 * batch,
                "prefill_wall_s": round(prefill_wall_s, 4),
                "prefill_agg_tps": round((64 * batch) / max(1e-9, prefill_wall_s), 2),
                "decode_profile": prof,
            }
            pf_tps = batch_profiles[f"batch_{batch}"]["prefill_agg_tps"]
            print(
                f"[Stage H] VNNI default B={batch}: prefill={pf_tps:.1f} tok/s | "
                f"decode={prof['agg_tps']:.2f} tok/s ({prof['ms_per_step']['total']:.2f} ms/step)",
                flush=True,
            )

        # 2. Recurrent block weight residency comparison across R=1, R=2, R=3 at B=1
        recurrence_profiles: dict[str, Any] = {}
        for label, w in (("R1_14v", word_r1), ("R2_24v", word_r2), ("R3_34v", word_r3)):
            sess = nb.NativeSessionHandle(model, 1, 256, w, pool=pool, isa="auto")
            prompt = torch.randint(10, 4000, (1, 64), dtype=torch.long)
            logits = sess.advance(prompt)
            prof = sess.profile_decode(torch.argmax(logits, dim=-1), steps=12)
            sess.close()
            recurrence_profiles[label] = {
                "visits": len(w),
                "ms_per_step": prof["ms_per_step"]["total"],
                "ms_per_visit": round(prof["ms_per_step"]["total"] / len(w), 4),
                "agg_tps": prof["agg_tps"],
                "gate_up_pct": prof["pct_of_total"]["gate_up"],
                "down_proj_pct": prof["pct_of_total"]["down_proj"],
                "qkv_pct": prof["pct_of_total"]["qkv"],
                "o_proj_pct": prof["pct_of_total"]["o_proj"],
                "lm_head_pct": prof["pct_of_total"]["lm_head"],
                "act_quant_pct": prof["pct_of_total"]["act_quant_subset"],
                "barrier_wait_pct": prof["pct_of_total"]["barrier_wait_subset"],
            }

        # 3. Real-width (d=2048) Q4-P16 microbenchmarks for dominant Aleph projection shapes
        gemm_shapes = {
            "qkv_2048x3072_m1": (1, 3072, 2048),
            "qkv_2048x3072_m4": (4, 3072, 2048),
            "o_proj_2048x2048_m1": (1, 2048, 2048),
            "gate_up_2048x17920_m1": (1, 17920, 2048),
            "gate_up_2048x17920_m4": (4, 17920, 2048),
            "down_proj_8960x2048_m1": (1, 2048, 8960),
            "down_proj_8960x2048_m4": (4, 2048, 8960),
            "lm_head_2048x49152_m1": (1, 49152, 2048),
        }
        gemm_bench: dict[str, Any] = {}
        for name, (m, n, k) in gemm_shapes.items():
            res = nb.bench_gemm(pool, m, n, k, dtype="q4", pack_mode="prepacked16", isa="auto", iters=20)
            gemm_bench[name] = {k2: round(v, 3) if isinstance(v, float) else v for k2, v in res.items()}

        # Memory bandwidth ceiling on 64 MiB buffer (exceeds L3 cache)
        mem_bw_gb_s = round(nb.bench_mem_bw(pool, 64 << 20, 12), 2)

        # 4. Identify top hotspot shares at B=1 and compute quantitative speedup headroom
        b1_prof = batch_profiles["batch_1"]["decode_profile"]
        pct = b1_prof["pct_of_total"]
        mlp_share_pct = round(pct["gate_up"] + pct["down_proj"] + pct["silu_mul"], 2)
        attn_proj_share_pct = round(pct["qkv"] + pct["o_proj"], 2)
        b4_speedup_agg = round(
            batch_profiles["batch_4"]["decode_profile"]["agg_tps"] / max(1e-9, b1_prof["agg_tps"]), 4
        )
        b2_speedup_agg = round(
            batch_profiles["batch_2"]["decode_profile"]["agg_tps"] / max(1e-9, b1_prof["agg_tps"]), 4
        )

        b4_tps = batch_profiles["batch_4"]["decode_profile"]["agg_tps"]
        r2_ms_v = recurrence_profiles["R2_24v"]["ms_per_visit"]
        result = {
            "schema": "dg-rsi-03.stage_h_runtime_profiling.v1",
            "baseline_policy": {
                "vnni_default_preserved": True,
                "k02_avx2_p16_status": "retained_explicit_feature_parity_qualified_3.42x_to_6.56x_on_avx2_only",
                "k04_k05_status": "archived_negative_results_do_not_enable_on_vnni",
                "rollback_preserved": True,
            },
            "host_caps": caps,
            "runtime_config": {
                "threads": threads,
                "affinity": affinity,
                "isa": "auto_vnni_default",
                "packed_bytes": model.total_bytes,
                "resident_load_wall_s": round(load_s, 4),
                "mem_bw_64mib_gb_s": mem_bw_gb_s,
            },
            "batched_repair_rollouts": batch_profiles,
            "batched_throughput_scaling": {
                "b1_agg_tps": b1_prof["agg_tps"],
                "b2_agg_tps": batch_profiles["batch_2"]["decode_profile"]["agg_tps"],
                "b4_agg_tps": b4_tps,
                "b2_vs_b1_scaling": b2_speedup_agg,
                "b4_vs_b1_scaling": b4_speedup_agg,
            },
            "recurrent_residency_sweep": recurrence_profiles,
            "real_width_q4_p16_gemm": gemm_bench,
            "hotspot_analysis_b1_vnni": {
                "mlp_share_pct": mlp_share_pct,
                "attn_proj_share_pct": attn_proj_share_pct,
                "lm_head_share_pct": pct["lm_head"],
                "act_quant_subset_pct": pct["act_quant_subset"],
                "barrier_wait_subset_pct": pct["barrier_wait_subset"],
                "dispatches_per_step": b1_prof["sync"]["dispatches_per_step"],
            },
            "candidate_kernel_roadmap": [
                {
                    "id": "H1_batched_repair_rollouts",
                    "category": "batched_repair_rollouts",
                    "measured_status": "qualified_positive",
                    "observed_gain": (
                        f"B=4 achieves {b4_speedup_agg:.2f}x aggregate decode tok/s "
                        f"({b4_tps:.1f} vs {b1_prof['agg_tps']:.1f} tok/s) by amortizing "
                        "Q4 weight reads and barrier wakes across 4 candidates/rollouts"
                    ),
                    "risk": "low",
                },
                {
                    "id": "H2_q4_activation_quant_reuse_and_fused_gate_up",
                    "category": "q4_unpack_dequant_reuse",
                    "measured_status": "high_priority_next_kernel",
                    "hotspot_pct": round(pct["gate_up"] + pct["down_proj"], 2),
                    "rationale": (
                        f"MLP gate_up ({pct['gate_up']:.1f}%) + down_proj ({pct['down_proj']:.1f}%) "
                        "dominate decode; fusing gate+up activation quantization and register-blocking "
                        "2-4 rollout tokens reuses unpacked Q4 nibbles across batch elements"
                    ),
                    "risk": "low_medium_parity_gated",
                },
                {
                    "id": "H3_frontier_drafting_pr159_fg_x5",
                    "category": "frontier_drafting_pr159",
                    "measured_status": "architecture_compatible_next_integration",
                    "source_pr": 159,
                    "rationale": (
                        "PR #159 FG-X5 extracts shallow (visit 10) and deep-minus-shallow (visit 20) "
                        "frontier residuals from the exact 24-visit word without rerunning recurrent "
                        "passes, pairing naturally with batched suffix verification and tile-local Q4 readout"
                    ),
                    "risk": "medium_requires_same_isa_parity_gate",
                },
                {
                    "id": "H4_cache_aware_recurrent_block_residency",
                    "category": "recurrent_block_residency",
                    "measured_status": "measured_diagnostic",
                    "rationale": (
                        f"Aleph-100M Q4-P16 weights = {model.total_bytes / 1e6:.1f} MB vs L3 (~24 MB), "
                        f"so core blocks stream from DRAM per pass (ms/visit ~{r2_ms_v:.3f} ms across R=1..3); "
                        "L3 residency gains require batch>=4 or block-major/BPD rank reduction"
                    ),
                    "risk": "low",
                },
                {
                    "id": "H5_avx2_only_host_k02_qualification",
                    "category": "avx2_only_host_qualification",
                    "measured_status": "qualified_explicit_feature_on_k06",
                    "rationale": (
                        "K02 (rsi-q4-p16-avx2) delivered 3.42x-6.56x verified decode speedup over "
                        "scalar fallback on AVX2-only paths with exact parity; remains opt-in"
                    ),
                    "risk": "low",
                },
            ],
        }
        Path(out_path).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(
            f"[Stage H] COMPLETE | B=1: {b1_prof['agg_tps']:.1f} tok/s | "
            f"B=4: {b4_tps:.1f} tok/s ({b4_speedup_agg:.2f}x) | "
            f"MLP share={mlp_share_pct:.1f}% | mem_bw={mem_bw_gb_s:.1f} GB/s",
            flush=True,
        )
        return result
    finally:
        pool.close()
        model.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packed", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    run_stage_h(packed_path=args.packed, out_path=args.out, threads=args.threads)


if __name__ == "__main__":
    main()
