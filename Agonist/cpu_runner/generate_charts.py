"""Generate CPU-LOOP-01 Baby Goblin 3-layer CPU architecture performance maps."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")


def generate(receipt_path: Path, out_dir: Path) -> list[Path]:
    d = json.loads(receipt_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
    })

    # --- Figure 1: CPU Architecture Performance Map ---
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=150)

    # (A) Memory Hierarchy & Baby Goblin Working-Set Overlay
    ax = axes[0, 0]
    curves = d["memory_hierarchy"]["curves"]
    colors = {"4T_P_CCX0": "#1f77b4", "6T_E_CCX1": "#2ca02c", "10T_Phys": "#d62728"}
    for name, pts in curves.items():
        xs = [p["mb"] for p in pts]
        ys = [p["gb_s"] for p in pts]
        ax.plot(xs, ys, marker="o", linewidth=2, label=name, color=colors.get(name))
    ax.set_xscale("log")
    for xmb, lbl, col in [
        (5.1, "3L-512 Q4\n(5.1 MB)", "#9467bd"),
        (10.2, "3L-512 Q8\n(10.2 MB)", "#8c564b"),
        (16.0, "CCX0 L3\n(16 MB)", "#444444"),
        (40.8, "Unrolled 24L Q4\n(40.8 MB)", "#e377c2"),
    ]:
        ax.axvline(xmb, linestyle="--", linewidth=1.1, color=col, alpha=0.8)
        ax.text(xmb * 1.05, ax.get_ylim()[1] * 0.82, lbl, fontsize=7.5, color=col, rotation=90, va="top")
    ax.set_title("A. Empirical Memory Hierarchy & Baby Goblin 3L Working Sets")
    ax.set_xlabel("Working Set Size (MB, log scale)")
    ax.set_ylabel("Sustained Read Bandwidth (GB/s)")
    ax.legend(loc="lower left", fontsize=8)

    # (B) Thread & Affinity Scaling
    ax = axes[0, 1]
    ts = d["thread_and_affinity_sweep"]
    labels = [r["label"] for r in ts]
    b1 = [r["b1_tps"] or 0.0 for r in ts]
    b8 = [r["b8_agg_tps"] for r in ts]
    x = np.arange(len(labels))
    w = 0.38
    ax.bar(x - w / 2, b1, w, label="Single-Stream (B=1)", color="#1f77b4")
    ax.bar(x + w / 2, b8, w, label="Batched Aggregate (B=8)", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=42, ha="right", fontsize=7.5)
    ax.set_ylabel("Decode Throughput (tok/s)")
    ax.set_title("B. Physical Cores vs SMT, Affinity & CCX-Split (BabyGoblin-3L Q4, R=8)")
    ax.legend(fontsize=8)

    # (C) Batch Scaling (B=1..64) x Execution Mode & Precision
    ax = axes[1, 0]
    bs = d["batch_scaling_sweep"]
    for dt, mode, ls, col in [
        ("bf16", "4T_P", "-", "#1f77b4"),
        ("bf16", "10T_CCX_Split", "--", "#2ca02c"),
        ("bf16", "10T_Phys", ":", "#9467bd"),
        ("q4", "10T_CCX_Split", "-", "#d62728"),
        ("q4", "4T_P", "--", "#ff7f0e"),
    ]:
        pts = [r for r in bs if r["dtype"] == dt and r["mode"] == mode]
        if pts:
            ax.plot([p["batch"] for p in pts], [p["agg_tps"] for p in pts],
                    marker="s", linestyle=ls, linewidth=2, color=col, label=f"{dt.upper()} {mode}")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Batch Size (concurrent streams)")
    ax.set_ylabel("Aggregate Decode TPS")
    ax.set_title("C. Layer-Major Batched Execution Scaling (BabyGoblin-3L-512, 24 visits)")
    ax.legend(fontsize=8)

    # (D) Matched-FLOPs Looped vs Unrolled Speedup
    ax = axes[1, 1]
    cc = d["conventional_vs_looped"]
    c_labels = [
        f"{r['scenario'].split('(')[0]}\n{r['dtype'].upper()} "
        f"({r['looped_block_mb']:.0f} vs {r['unrolled_block_mb']:.0f}MB)" for r in cc
    ]
    sp_b1 = [r["matched_flops_b1_speedup"] for r in cc]
    sp_b8 = [r["matched_flops_b8_speedup"] for r in cc]
    xc = np.arange(len(c_labels))
    ax.bar(xc - 0.19, sp_b1, 0.38, label="B=1 Speedup (Looped / Unrolled)", color="#2ca02c")
    ax.bar(xc + 0.19, sp_b8, 0.38, label="B=8 Speedup (Looped / Unrolled)", color="#1f77b4")
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1)
    ax.set_xticks(xc)
    ax.set_xticklabels(c_labels, rotation=38, ha="right", fontsize=7.2)
    ax.set_ylabel("Throughput Ratio (Looped / Conventional)")
    ax.set_title("D. Matched-Executed-FLOPs: Cache-Resident Looped vs DRAM Unrolled")
    ax.legend(fontsize=8)

    fig.suptitle(
        "CPU-LOOP-01: Baby Goblin 3-Layer Looped CPU Architecture Performance Map (AMD Ryzen AI 9 365)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p1 = out_dir / "cpu_loop_01_architecture_map.png"
    fig.savefig(p1)
    plt.close(fig)

    # --- Figure 2: Kernel, Heterogeneity, KV-Cache & Adaptive Depth Deep Dive ---
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=150)

    # (A) ISA & Precision vs PyTorch Baseline
    ax = axes[0, 0]
    ip = d["isa_precision_packing_sweep"]
    sel = [r for r in ip if r["pack_mode"] in ("prepacked4", "torch")]
    ilabels = [f"{r['backend'][:3]}\n{r['dtype'].upper()}\n{r['isa'][:6]}" for r in sel]
    ib1 = [r["b1_tps"] for r in sel]
    ib8 = [r["b8_agg_tps"] for r in sel]
    xi = np.arange(len(ilabels))
    ax.bar(xi - 0.19, ib1, 0.38, label="B=1 TPS", color="#1f77b4")
    ax.bar(xi + 0.19, ib8, 0.38, label="B=8 Aggregate TPS", color="#ff7f0e")
    ax.set_xticks(xi)
    ax.set_xticklabels(ilabels, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Decode Throughput (tok/s)")
    ax.set_title("A. ISA (Scalar/AVX2/AVX-512) & Precision vs PyTorch MKL Baseline")
    ax.legend(fontsize=8)

    # (B) Parallel Heterogeneous Recurrent Modules
    ax = axes[0, 1]
    hm = d["parallel_heterogeneous_modules"]
    for dt, col in [("q4", "#d62728"), ("bf16", "#1f77b4")]:
        pts = [r for r in hm if r["dtype"] == dt]
        ax.plot([p["batch"] for p in pts], [p["speedup"] for p in pts],
                marker="o", linewidth=2, color=col, label=f"{dt.upper()} CCX0+CCX1 vs 10T Seq")
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("Batch Size")
    ax.set_ylabel("Speedup (Parallel Dual-CCX / Sequential 10T)")
    ax.set_title("B. Parallel Execution of Heterogeneous Recurrent Modules")
    ax.legend(fontsize=8)

    # (C) KV-Cache Precision & Sharing vs Context Length
    ax = axes[1, 0]
    kv = d["kv_cache_sweep"]
    for kv_dt, sh, lbl, col in [
        ("fp32", False, "FP32 Per-Visit (up to 197 MB)", "#1f77b4"),
        ("fp32", True, "FP32 Shared-Block (up to 25 MB)", "#2ca02c"),
        ("bf16", False, "BF16 Per-Visit (up to 98 MB)", "#ff7f0e"),
        ("q8", False, "Q8 Per-Visit (up to 52 MB)", "#d62728"),
    ]:
        pts = [r for r in kv if r["kv_dtype"] == kv_dt and r["shared_kv_by_block"] == sh]
        ax.plot([p["prompt_len"] for p in pts], [p["agg_decode_tps"] for p in pts],
                marker="o", linewidth=2, color=col, label=lbl)
    ax.set_xlabel("Prompt / Context Length (tokens, B=4, 24 logical visits)")
    ax.set_ylabel("Aggregate Decode TPS")
    ax.set_title("C. KV-Cache Bandwidth, Precision & Locality Scaling")
    ax.legend(fontsize=8)

    # (D) Adaptive Recurrence Depth (Early Halting)
    ax = axes[1, 1]
    ad = d["adaptive_recurrence_sweep"]
    ax.plot([r["mean_executed_visits"] for r in ad], [r["b1_tps"] for r in ad],
            marker="D", linewidth=2.2, color="#9467bd")
    for r in ad:
        ax.annotate(f"tau={r['tau']:.2f}", (r["mean_executed_visits"], r["b1_tps"]),
                    textcoords="offset points", xytext=(5, 4), fontsize=7.5)
    ax.invert_xaxis()
    ax.set_xlabel("Mean Executed Block Visits (out of 48 max, R=16)")
    ax.set_ylabel("Single-Stream Decode TPS (B=1)")
    ax.set_title("D. Adaptive Recurrence Depth Early Halting Speedup (Q4)")

    fig.suptitle(
        "CPU-LOOP-01: Kernel ISA, Dual-CCX Heterogeneity, KV-Cache & Adaptive Depth",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p2 = out_dir / "cpu_loop_01_deep_dive.png"
    fig.savefig(p2)
    plt.close(fig)
    return [p1, p2]


def generate_cpu_loop_02(receipt_path: Path, out_dir: Path) -> list[Path]:
    """Generate CPU-LOOP-02 100M qualification, depth map & compression retention figures."""
    d = json.loads(receipt_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=150)

    # (A) Stage A: 10M vs 100M Held-out NLL across FP32 / BF16 / Q8 / Q4 (256 prompts)
    ax = axes[0, 0]
    precs = ["fp32", "bf16", "q8", "q4"]
    x = np.arange(len(precs))
    w = 0.36
    sa = d["stage_a_10m_vs_100m"]
    nll_10m = [sa["10m"][p]["nll_eval"]["overall_nll_nats"] for p in precs]
    nll_100m = [sa["100m"][p]["nll_eval"]["overall_nll_nats"] for p in precs]
    b1 = ax.bar(x - w / 2, nll_10m, w, label="10M Checkpoint (step 39)", color="#7f7f7f")
    b2 = ax.bar(x + w / 2, nll_100m, w, label="100M Checkpoint (step 383)", color="#1f77b4")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h),
                        ha="center", va="bottom", fontsize=7.5, xytext=(0, 2), textcoords="offset points")
    ax.set_ylim(0, 11.4)
    ax.set_xticks(x)
    ax.set_xticklabels([p.upper() for p in precs])
    ax.set_ylabel("Held-Out Cross-Entropy NLL (nats, lower = better)")
    ax.set_title("A. Stage A: 10M vs 100M NLL Across Precisions (256 Prompts)")
    ax.legend(loc="upper right", fontsize=8)

    # (B) Stage A: 100M Quantization Fidelity vs Controlled B=4 Decode TPS
    ax = axes[0, 1]
    qprecs = ["bf16", "q8", "q4"]
    xq = np.arange(len(qprecs))
    cos_100 = [sa["100m"][p]["parity_vs_fp32"]["mean_cosine"] for p in qprecs]
    top1_100 = [sa["100m"][p]["parity_vs_fp32"]["top1_agreement"] for p in qprecs]
    tok8_100 = [sa["100m"][p]["autoregressive_8tok"]["per_token_match"] for p in qprecs]
    ctrl = d.get("controlled_100m_throughput_sweep", {}).get("rows", {})
    tps_lbls = []
    for p in qprecs:
        cr = ctrl.get(f"100m_{p}_r2_cyclic", {}).get("throughput")
        if cr:
            tps_lbls.append(f"{p.upper()}\n(B1:{cr['b1_agg_decode_tps']:.1f} / B4:{cr['b4_agg_decode_tps']:.1f})")
        else:
            t1 = sa["100m"][p]["throughput"]["b1_agg_decode_tps"]
            tps_lbls.append(f"{p.upper()}\n({t1:.1f} tok/s)")
    ax.bar(xq - 0.25, cos_100, 0.24, label="Full-Logit Cosine", color="#1f77b4")
    ax.bar(xq, top1_100, 0.24, label="Top-1 Agreement", color="#2ca02c")
    ax.bar(xq + 0.25, tok8_100, 0.24, label="8-Tok Per-Token Match", color="#ff7f0e")
    ax.set_ylim(0, 1.12)
    ax.set_xticks(xq)
    ax.set_xticklabels(tps_lbls)
    ax.set_ylabel("Agreement vs FP32 Oracle (0-1)")
    ax.set_title("B. 100M Quantization Fidelity & Decode TPS (4T Zen 5)")
    ax.legend(loc="lower left", fontsize=7.5)

    # (C) Stage C.1: Trained Recurrent Depth Map (R=1..4) — Quality vs Speed
    ax = axes[1, 0]
    dm = d["stage_c_trained_depth_map"]
    rs = [r["reasoning_loops_R"] for r in dm]
    vis = [r["logical_visits"] for r in dm]
    nlls = [r["q8_nll_64prompts"]["overall_nll_nats"] for r in dm]
    tps_b1, tps_b4 = [], []
    for r_row in dm:
        r_idx = r_row["reasoning_loops_R"]
        ck = f"100m_q4_r{r_idx}_cyclic"
        cr = ctrl.get(ck, {}).get("throughput") or r_row["q4_throughput"]
        tps_b1.append(cr["b1_agg_decode_tps"])
        tps_b4.append(cr["b4_agg_decode_tps"])
    l1 = ax.plot(rs, nlls, marker="o", linewidth=2.2, color="#d62728", label="Q8 Held-Out NLL (nats)")
    ax.set_xticks(rs)
    ax.set_xticklabels([f"R={r}\n({v} visits)" for r, v in zip(rs, vis, strict=True)])
    ax.set_ylabel("Held-Out NLL (nats, lower = better)", color="#d62728")
    ax.tick_params(axis="y", labelcolor="#d62728")
    ax2 = ax.twinx()
    l2 = ax2.plot(rs, tps_b1, marker="s", linestyle="--", linewidth=2, color="#1f77b4", label="Q4 B=1 Decode TPS")
    l3 = ax2.plot(rs, tps_b4, marker="^", linestyle=":", linewidth=2, color="#2ca02c", label="Q4 B=4 Agg TPS")
    ax2.set_ylabel("Q4 Decode Throughput (tok/s)", color="#1f77b4")
    ax2.tick_params(axis="y", labelcolor="#1f77b4")
    ax2.grid(False)
    lines = l1 + l2 + l3
    ax.legend(lines, [line.get_label() for line in lines], loc="upper center", fontsize=7.5)
    ax.set_title("C. Stage C: 100M Trained Recurrent Depth Map (Native R=2)")

    # (D) Stage C.2 & Stage B: Compression & Architecture Map (MATCHED 64-prompt NLL vs Active Block MB)
    ax = axes[1, 1]
    pts = []
    # Native R=2 (matched 64-prompt NLL) and R=1 (matched 64-prompt NLL)
    pts.append((
        505.7, dm[1]["q8_nll_64prompts"]["overall_nll_nats"], "Native R=2\n(10 core x2)",
        "o", "#1f77b4", (8, -4)
    ))
    pts.append((
        505.7, dm[0]["q8_nll_64prompts"]["overall_nll_nats"], "Depth R=1\n(10 core x1)",
        "*", "#2ca02c", (-68, -16)
    ))
    # Block-major distinct architecture (matched 64-prompt NLL)
    bm = d["stage_b_cyclic_vs_block_major_100m"]["block_major_distinct"]
    pts.append((505.7, bm["nll"]["overall_nll_nats"], "Block-Major\n(distinct fn)", "X", "#e377c2", (8, 6)))
    # Core subsets (matched 64-prompt NLL)
    sub_offsets = {
        "5core_even_x4": (6, 4),
        "5core_first_x4": (6, -12),
        "3core_spread_x7": (6, -4),
        "3core_first_x7": (6, -6),
        "shell_only_0core": (6, 4),
    }
    for c in d["stage_c_core_subset_compression"]:
        if c["compression"] == "full_10core_x2_native":
            continue
        short = c["compression"].replace("_matched20", "").replace("_matched21", "").replace("_4visits", "")
        pts.append((
            c["active_blocks_q4_mb"], c["nll"]["overall_nll_nats"], short,
            "s", "#9467bd", sub_offsets.get(short, (5, 3))
        ))
    # SVD 100M (matched 64-prompt NLL)
    svd_offsets = {0.75: (-76, 16), 0.5: (6, -8), 0.25: (6, -10)}
    for s in d["stage_c_svd_compression_100m"]:
        r_v = s["svd_rank_ratio"]
        pts.append((s["block_weight_mb"], s["nll"]["overall_nll_nats"],
                    f"SVD r={r_v:.2f}\n({s['block_weight_mb']:.0f} MB)", "D", "#d62728", svd_offsets.get(r_v, (5, 3))))

    for mb_v, nll_v, lbl, mk, col, (dx, dy) in pts:
        ax.scatter([mb_v], [nll_v], marker=mk, s=60, color=col, zorder=3)
        ax.annotate(lbl, (mb_v, nll_v), textcoords="offset points", xytext=(dx, dy), fontsize=7.2)
    # Connect SVD Pareto frontier
    svd_xs = [505.7] + [s["block_weight_mb"] for s in d["stage_c_svd_compression_100m"]]
    svd_ys = [dm[1]["q8_nll_64prompts"]["overall_nll_nats"]] + [
        s["nll"]["overall_nll_nats"] for s in d["stage_c_svd_compression_100m"]
    ]
    ax.plot(svd_xs, svd_ys, linestyle="--", color="#d62728", alpha=0.6, linewidth=1.5, label="SVD Compression Frontier")
    ax.set_xlim(100, 600)
    ax.set_ylim(4.12, 7.55)
    ax.set_xlabel("Active Block Footprint in Q4_0 (MB, lower = smaller working set)")
    ax.set_ylabel("Matched 64-Prompt Held-Out NLL (nats)")
    ax.set_title("D. 100M Compression Retention: Post-Hoc SVD vs Core-Block Pruning")
    ax.legend(loc="upper right", fontsize=7.5)

    fig.suptitle(
        "CPU-LOOP-02: Trained Baby Goblin 100M Qualification, Depth Map & Recurrent Compression",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p_out = out_dir / "cpu_loop_02_100m_qualification.png"
    fig.savefig(p_out)
    plt.close(fig)
    return [p_out]


def generate_cpu_loop_03(receipt_path: Path, baseline_path: Path, out_dir: Path) -> list[Path]:
    """Generate CPU-LOOP-03 100M Optimization, Scaling & Head-to-Head llama.cpp Map."""
    d = json.loads(receipt_path.read_text(encoding="utf-8"))
    base = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else None
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.4), dpi=150)

    # (A) Before vs After Phase Latency Breakdown (ms/step, 100M Q4 10T B=1 & B=8)
    ax = axes[0, 0]
    b_profs = {
        (r["dtype"], r["threads"], r["batch"], r["ctx"]): r["profile"] for r in (base["profiles"] if base else [])
    }
    o_profs = { (r["dtype"], r["threads"], r["batch"], r["ctx"]): r["profile"] for r in d["optimized_phase_profiles"] }
    bars_cfg = [
        ("Before\n10T B=1", b_profs.get(("q4", 10, 1, 128))),
        ("After\n10T B=1", o_profs.get(("q4", 10, 1, 128))),
        ("Before\n10T B=8", b_profs.get(("q4", 10, 8, 128))),
        ("After\n10T B=8", o_profs.get(("q4", 10, 8, 128))),
    ]
    bars_cfg = [(lbl, pr) for lbl, pr in bars_cfg if pr is not None]
    x = np.arange(len(bars_cfg))
    cats = [
        ("FFN (Gate+Up+Down)", lambda m: m["gate_up"] + m["down_proj"], "#1f77b4"),
        ("QKV + O Proj", lambda m: m["qkv"] + m["o_proj"], "#2ca02c"),
        ("Attention (GQA)", lambda m: m["attn"], "#ff7f0e"),
        ("SiLU*Up", lambda m: m["silu_mul"], "#d62728"),
        ("LM Head + Norm/Other",
         lambda m: m["lm_head"] + m["rmsnorm"] + m["rope_kv"] + m["residual"] + m["embed"] + m["sched_other"],
         "#9467bd"),
    ]
    bottoms = np.zeros(len(bars_cfg))
    for cname, fn, col in cats:
        vals = np.array([fn(pr["ms_per_step"]) for _, pr in bars_cfg])
        ax.bar(x, vals, 0.52, bottom=bottoms, label=cname, color=col)
        bottoms += vals
    for i, (_, pr) in enumerate(bars_cfg):
        tot = pr["ms_per_step"]["total"]
        ax.annotate(f"{tot:.1f} ms\n({pr['agg_tps']:.1f} tok/s)", (i, bottoms[i]),
                    ha="center", va="bottom", fontsize=7.5, fontweight="bold",
                    xytext=(0, 3), textcoords="offset points")
    ax.set_ylim(0, max(bottoms) * 1.18)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _ in bars_cfg])
    ax.set_ylabel("Latency per Decode Step (ms, lower = faster)")
    ax.set_title("A. Before vs After Decode Phase Breakdown (Real 1B 100M Q4)")
    ax.legend(loc="upper right", fontsize=7.5)

    # (B) Thread Scaling & Affinity vs Head-to-Head llama.cpp (100M Q4_0, B=1, ctx=128)
    ax = axes[0, 1]
    ts = d["q4_thread_and_topology_sweep"]
    os_pts = [r for r in ts if r["affinity"] == "os_default"]
    ax.errorbar([r["threads"] for r in os_pts], [r["median_agg_decode_tps"] for r in os_pts],
                yerr=[r["stddev_agg_decode_tps"] for r in os_pts],
                marker="o", linewidth=2.2, capsize=3, color="#1f77b4",
                label="DataGoblin Native Q4 (Prepacked16, os_default)")
    pin_pts = [r for r in ts if r["affinity"] in ("p_cores_only", "physical_p_first")]
    if pin_pts:
        ax.plot([r["threads"] for r in pin_pts], [r["median_agg_decode_tps"] for r in pin_pts],
                marker="x", linestyle=":", linewidth=1.8, color="#d62728", label="DataGoblin Native Q4 (1-bit pinned)")
    grp_pts = [r for r in ts if r["affinity"] in ("ccx0_group", "physical_group")]
    if grp_pts:
        ax.scatter([r["threads"] for r in grp_pts], [r["median_agg_decode_tps"] for r in grp_pts],
                   marker="D", s=55, color="#9467bd", zorder=4, label="Group Mask (CCX0 / Physical Group)")
    lcpp = d.get("matched_load_llamacpp_100m", {}).get("q4_0")
    if lcpp:
        ax.errorbar([r["n_threads"] for r in lcpp], [r["avg_ts"] for r in lcpp],
                    yerr=[r["stddev_ts"] for r in lcpp],
                    marker="s", linestyle="--", linewidth=2, capsize=3, color="#2ca02c",
                    label="llama.cpp Q4_0 (matched load)")
    ax.axhline(30.0, color="#555555", linestyle="-.", linewidth=1.0, alpha=0.7, label="30 TPS Single-Stream Target")
    ax.set_xlabel("Thread Count")
    ax.set_ylabel("Single-Stream Decode TPS (B=1, ctx=128)")
    ax.set_title("B. Thread Scaling, Affinity & Head-to-Head vs llama.cpp (100M Q4)")
    ax.legend(loc="lower right", fontsize=7.2)

    # (C) Layer-Major Batched Decode Scaling (B=1..16 across FP32, BF16, Q8, Q4)
    ax = axes[1, 0]
    pb = d["precision_x_batch_sweep"]
    for dt_k, lbl, col, mk in [
        ("q4", "Q4_0 Prepacked16 (10T)", "#1f77b4", "o"),
        ("q8", "Q8_0 Prepacked16 (10T)", "#2ca02c", "s"),
        ("bf16", "BF16 Prepacked16 (10T)", "#ff7f0e", "^"),
        ("fp32", "FP32 Prepacked16 (10T)", "#7f7f7f", "v"),
    ]:
        pts = [r for r in pb.get(dt_k, []) if r["mode"] == "10T_os_default"]
        if pts:
            ax.plot([p["batch"] for p in pts], [p["median_agg_decode_tps"] for p in pts],
                    marker=mk, linewidth=2.2, color=col, label=lbl)
            for p in pts:
                if p["batch"] in (1, 16) or (dt_k == "q4" and p["batch"] == 8):
                    ax.annotate(f"{p['median_agg_decode_tps']:.1f}", (p["batch"], p["median_agg_decode_tps"]),
                                textcoords="offset points", xytext=(0, 5), ha="center", fontsize=7.2)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Batch Size (concurrent streams)")
    ax.set_ylabel("Aggregate Decode Throughput (tok/s)")
    ax.set_title("C. Layer-Major 8x16 Batched GEMM Scaling (Real 1B 100M)")
    ax.legend(loc="upper left", fontsize=7.5)

    # (D) Context-Length Scaling (ctx=128..2048) & Head-to-Head Precision Bar
    ax = axes[1, 1]
    cs = d["q4_context_sweep"]
    ax.errorbar([r["target_ctx"] for r in cs], [r["median_agg_decode_tps"] for r in cs],
                yerr=[r["stddev_agg_decode_tps"] for r in cs],
                marker="o", linewidth=2.2, capsize=3, color="#1f77b4", label="DataGoblin Q4 Decode (10T, GQA-4)")
    for r in cs:
        ax.annotate(f"{r['median_agg_decode_tps']:.1f} tok/s", (r["target_ctx"], r["median_agg_decode_tps"]),
                    textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.8)
    ax.set_xticks([128, 512, 1024, 2048])
    ax.set_xlabel("Context Length (tokens, B=1)")
    ax.set_ylabel("Single-Stream Decode TPS (tok/s)")
    ax.set_ylim(0, max(r["median_agg_decode_tps"] for r in cs) * 1.25)
    ax.set_title("D. Zero-Alloc GQA-4 Attention Context Scaling (128 to 2048)")
    ax.legend(loc="lower left", fontsize=8)

    fig.suptitle(
        "CPU-LOOP-03: Native DataGoblin 1B (100M Checkpoint) CPU Optimization Map (AMD Ryzen AI 9 365)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p_out = out_dir / "cpu_loop_03_optimization_map.png"
    fig.savefig(p_out)
    plt.close(fig)
    return [p_out]


if __name__ == "__main__":
    base = Path("Agonist/cpu_runner")
    paths = generate(base / "baby_goblin_3l_receipt.json", base / "figures")
    r2 = base / "cpu_loop_02_100m_receipt.json"
    if r2.exists():
        paths.extend(generate_cpu_loop_02(r2, base / "figures"))
    r3 = base / "cpu_loop_03_receipt.json"
    if r3.exists():
        paths.extend(generate_cpu_loop_03(r3, base / "cpu_loop_03_baseline_profile.json", base / "figures"))
    for p in paths:
        print("Generated:", p)
