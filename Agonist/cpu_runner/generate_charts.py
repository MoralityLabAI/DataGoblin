"""Generate CPU-LOOP-01 Baby Goblin 3-layer CPU architecture performance maps."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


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
    c_labels = [f"{r['scenario'].split('(')[0]}\n{r['dtype'].upper()} ({r['looped_block_mb']:.0f} vs {r['unrolled_block_mb']:.0f}MB)" for r in cc]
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

    fig.suptitle("CPU-LOOP-01: Baby Goblin 3-Layer Looped CPU Architecture Performance Map (AMD Ryzen AI 9 365)", fontsize=12, fontweight="bold")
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

    fig.suptitle("CPU-LOOP-01: Kernel ISA, Dual-CCX Heterogeneity, KV-Cache & Adaptive Depth", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p2 = out_dir / "cpu_loop_01_deep_dive.png"
    fig.savefig(p2)
    plt.close(fig)
    return [p1, p2]


if __name__ == "__main__":
    base = Path("Agonist/cpu_runner")
    paths = generate(base / "baby_goblin_3l_receipt.json", base / "figures")
    for p in paths:
        print("Generated:", p)
