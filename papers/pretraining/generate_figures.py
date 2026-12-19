"""Generate deterministic publication figures for papers/pretraining/ALEPH_1B_PRETRAINING.md.

Reads exclusively from verified primary-source JSON ledgers under papers/pretraining/data/
and writes 300-DPI PNG figures to papers/pretraining/figures/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIGS = ROOT / "figures"

# Colorblind-safe Okabe-Ito palette
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_GREEN = "#009E73"
C_VERM = "#D55E00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GRAY = "#6B7280"
C_DARK = "#1F2937"


def _style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.7)


def make_fig1() -> None:
    traj = json.loads((DATA / "shard_trajectory_s18_s53.json").read_text(encoding="utf-8"))
    diloco = json.loads((DATA / "het_diloco_replicates.json").read_text(encoding="utf-8"))
    shards = traj["shards"]

    pos_all = [s["absolute_positions"] / 1e9 for s in shards]
    nll_all = [s["overall_nll"] for s in shards]

    lane_shards = [s for s in shards if s["per_lane_dev"]]
    pos_l = [s["absolute_positions"] / 1e9 for s in lane_shards]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: Overall dev_panel_gold NLL
    ax1.axvspan(2.66, 3.47, color=C_SKY, alpha=0.08, label="Hyperstack H100 (no_remat)")
    ax1.axvspan(3.47, 4.26, color=C_ORANGE, alpha=0.08, label="Colab A100-40GB (remat)")
    ax1.axvspan(4.26, 4.87, color=C_PURPLE, alpha=0.08, label="Colab G4 96GB (no_remat)")
    ax1.axvspan(4.87, 5.07, color=C_SKY, alpha=0.08)
    ax1.axvspan(5.07, 6.22, color=C_ORANGE, alpha=0.08)

    ax1.plot(
        pos_all,
        nll_all,
        color=C_DARK,
        linewidth=2.0,
        marker="o",
        markersize=4.2,
        label="Raw constant-LR iterate (2.5e-4)",
    )
    ax1.axvline(3.961, color=C_VERM, linestyle=":", linewidth=1.6)
    ax1.annotate(
        "shard_32 corpus shift\n(aleph-next-6b-v1)\n-0.117 nats in 1 shard",
        xy=(4.062, 2.3327),
        xytext=(4.32, 2.375),
        fontsize=8.4,
        color=C_VERM,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_VERM, "lw": 1.2},
    )

    r1_d = diloco["round_1"]["swa_control"]["diloco_alpha_0.7"]["overall_nll"]
    r2_d = diloco["round_2"]["ab_eval"]["evals"]["diloco_alpha_0.7"]["overall_nll"]
    r2_swa = diloco["round_2"]["ab_eval"]["evals"]["serial_3pt_equal"]["overall_nll"]
    ax1.scatter(
        [5.874, 6.176],
        [r1_d, r2_d],
        color=C_GREEN,
        marker="D",
        s=58,
        zorder=5,
        label="Het DiLoCo alpha=0.7 (valley floor)",
    )
    ax1.scatter([6.176], [r2_swa], color=C_BLUE, marker="*", s=110, zorder=6, label="3-pt Serial SWA (2.1656)")
    ax1.annotate(
        f"SWA / DiLoCo floor\n{r2_d:.4f} (-0.060 vs raw)",
        xy=(6.176, r2_d),
        xytext=(4.85, 2.150),
        fontsize=8.4,
        color=C_GREEN,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_GREEN, "lw": 1.2},
    )

    ax1.set_title("A. Overall dev_panel_gold NLL (2.66B -> 6.18B tokens)", fontsize=11, fontweight="bold", pad=10)
    ax1.set_xlabel("Processed Non-Padding Positions (Billions)", fontsize=9.5)
    ax1.set_ylabel("Validation NLL (nats/token, 65,536 pos/lane)", fontsize=9.5)
    ax1.set_xlim(2.58, 6.32)
    ax1.set_ylim(2.13, 2.63)
    ax1.legend(loc="upper right", fontsize=7.6, framealpha=0.94)
    _style_axes(ax1)

    # Panel B: Per-lane NLL trajectories
    lanes = [
        ("research_taste_gold", "research_taste_gold", C_VERM),
        ("teichai_frontier_gold", "teichai_frontier_gold", C_ORANGE),
        ("open_swe_resolved", "open_swe_resolved", C_BLUE),
        ("openthoughts3_gold", "openthoughts3_gold", C_GREEN),
    ]
    r2_swa_lanes = diloco["round_2"]["ab_eval"]["evals"]["serial_3pt_equal"]["per_lane"]
    for key, label, col in lanes:
        vals = [s["per_lane_dev"][key] for s in lane_shards]
        lbl = f"{label} ({vals[-1]:.3f} raw / {r2_swa_lanes[key]:.3f} SWA)"
        ax2.plot(pos_l, vals, color=col, linewidth=1.9, marker="o", markersize=3.4, label=lbl)
        ax2.scatter(
            [6.176],
            [r2_swa_lanes[key]],
            color=col,
            marker="*",
            s=95,
            zorder=6,
            edgecolors=C_DARK,
            linewidths=0.4,
        )

    ax2.axvline(3.961, color=C_GRAY, linestyle=":", linewidth=1.4)
    ax2.annotate(
        "open_swe_resolved\n-0.382 nats at shard_32",
        xy=(4.062, 1.7282),
        xytext=(4.35, 1.98),
        fontsize=8.3,
        color=C_BLUE,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_BLUE, "lw": 1.1},
    )
    ax2.set_title(
        "B. Per-Lane dev_panel_gold Trajectories (star = 3-pt SWA at 6.18B)",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
    )
    ax2.set_xlabel("Processed Non-Padding Positions (Billions)", fontsize=9.5)
    ax2.set_ylabel("Lane Validation NLL (nats/token)", fontsize=9.5)
    ax2.set_xlim(2.78, 6.32)
    ax2.set_ylim(1.42, 3.55)
    ax2.legend(loc="center left", bbox_to_anchor=(0.01, 0.72), fontsize=7.6, framealpha=0.94)
    _style_axes(ax2)

    plt.tight_layout()
    plt.savefig(FIGS / "fig1_pretraining_nll_trajectory.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2() -> None:
    prog = json.loads((DATA / "tpu_muon_progression.json").read_text(encoding="utf-8"))
    arms = prog["arms"]
    labels = [a["label"] for a in arms]
    pos_s = [a["pos_per_s"] for a in arms]
    cu_sh = [a["cu_per_shard"] for a in arms]
    hbm = [a["peak_hbm_gib"] for a in arms]
    cat_color = {
        "baseline": C_GRAY,
        "accepted": C_SKY,
        "rejected": C_VERM,
        "winner": C_BLUE,
        "production": C_GREEN,
    }
    colors = [cat_color[a["category"]] for a in arms]

    x = np.arange(len(arms))
    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(12.4, 8.6),
        dpi=300,
        sharex=True,
        gridspec_kw={"height_ratios": [1.4, 1.0]},
    )
    fig.patch.set_facecolor("white")

    # Top panel: Sustained throughput + CU/shard labels
    bars = ax1.bar(x, pos_s, color=colors, width=0.62, edgecolor=C_DARK, linewidth=0.5, alpha=0.9)
    for bar, val, cu in zip(bars, pos_s, cu_sh, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 90,
            f"{val:,.0f}\n({cu:.2f} CU)",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color=C_DARK,
        )
    ax1.set_ylabel("Sustained Throughput (pos/s)", fontsize=9.5, fontweight="bold")
    ax1.set_ylim(0, 7950)
    ax1.set_title(
        "Single-Chip 16 GiB TPU v5e-1 Prime-RL v0.12.0 Muon Optimization Progression (0.000000 FP32 Parity)",
        fontsize=11.0,
        fontweight="bold",
        pad=12,
    )
    _style_axes(ax1)

    legend_elems = [
        Patch(facecolor=C_GRAY, edgecolor=C_DARK, label="Incumbent scalar baseline (21.89 CU/sh)"),
        Patch(facecolor=C_SKY, edgecolor=C_DARK, label="DG-03 CanonicalWideBucket (21.38 CU/sh)"),
        Patch(facecolor=C_VERM, edgecolor=C_DARK, label="Rejected / negative arms (DG-04/05)"),
        Patch(facecolor=C_BLUE, edgecolor=C_DARK, label="DG-04B/05 winner: TransientSlab (16.52 CU/sh)"),
        Patch(
            facecolor=C_GREEN,
            edgecolor=C_DARK,
            label="Production 384g shards: TransientSlab + core4_ch1 (16.44-17.48 CU/sh)",
        ),
    ]
    ax1.legend(handles=legend_elems, loc="upper left", fontsize=7.8, framealpha=0.94, ncol=2)

    # Bottom panel: True allocator peak HBM vs 85% fail-closed ceiling
    bars2 = ax2.bar(x, hbm, color=colors, width=0.62, edgecolor=C_DARK, linewidth=0.5, alpha=0.88)
    ax2.axhline(
        13.600,
        color=C_VERM,
        linestyle="--",
        linewidth=1.8,
        label="Fail-closed 85% HBM ceiling (13.600 GiB / 16.000 GiB)",
    )
    for bar, val in zip(bars2, hbm, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.08,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color=C_DARK,
        )
    ax2.set_ylabel("True Allocator Peak HBM (GiB)", fontsize=9.5, fontweight="bold")
    ax2.set_ylim(11.5, 14.55)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.6, rotation=18, ha="right")
    ax2.legend(loc="upper left", fontsize=8.1, framealpha=0.94)
    ax2.set_title(
        "Colab CU/100M-shard reference: A100-40GB = 26.80 CU | G4 96GB = 19.80 CU | "
        "Optimized TPU v5e-1 = 16.44-17.48 CU (-35% to -39% vs A100)",
        fontsize=8.4,
        color=C_DARK,
        pad=6,
    )
    _style_axes(ax2)

    plt.tight_layout()
    plt.savefig(FIGS / "fig2_tpu_muon_throughput_hbm.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3() -> None:
    d = json.loads((DATA / "het_diloco_replicates.json").read_text(encoding="utf-8"))
    r1_m = d["round_1"]["merge_eval"]
    r1_s = d["round_1"]["swa_control"]
    r2_e = d["round_2"]["ab_eval"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2), dpi=300)
    fig.patch.set_facecolor("white")

    r1_pts = {
        0.5: r1_s["diloco_alpha_0.5"]["overall_nll"],
        0.6: r1_s["diloco_alpha_0.6"]["overall_nll"],
        0.7: r1_s["diloco_alpha_0.7"]["overall_nll"],
        0.8: r1_m["merges"]["0.8"]["overall_nll"],
        0.9: r1_s["diloco_alpha_0.9"]["overall_nll"],
        1.0: r1_m["merges"]["1.0"]["overall_nll"],
        1.2: r1_m["merges"]["1.2"]["overall_nll"],
        1.33: r1_m["merges"]["1.33"]["overall_nll"],
        1.5: r1_m["merges"]["1.5"]["overall_nll"],
        1.75: r1_m["merges"]["1.75"]["overall_nll"],
        2.0: r1_m["merges"]["2.0"]["overall_nll"],
    }
    r2_pts = {
        0.7: r2_e["evals"]["diloco_alpha_0.7"]["overall_nll"],
        0.8: r2_e["evals"]["diloco_alpha_0.8"]["overall_nll"],
        1.0: r2_e["evals"]["diloco_alpha_1.0"]["overall_nll"],
        1.2: r2_e["evals"]["diloco_alpha_1.2"]["overall_nll"],
    }

    a1, y1 = zip(*sorted(r1_pts.items()), strict=True)
    a2, y2 = zip(*sorted(r2_pts.items()), strict=True)
    ax1.plot(
        a1,
        y1,
        color=C_BLUE,
        linewidth=2.1,
        marker="o",
        markersize=5.2,
        label="Round 1 Het DiLoCo (s48 -> {A100 s49, TPU s50})",
    )
    ax1.plot(
        a2,
        y2,
        color=C_GREEN,
        linewidth=2.1,
        marker="s",
        markersize=5.5,
        label="Round 2 Het DiLoCo (s51 -> {A100 s52, TPU s53})",
    )
    ax1.axhline(
        r1_m["baselines"]["serial_a100_s50"]["overall_nll"],
        color=C_BLUE,
        linestyle="--",
        linewidth=1.2,
        alpha=0.7,
        label="R1 raw serial A100 s50 (2.2293)",
    )
    ax1.axhline(
        r2_e["evals"]["serial_a100_s53"]["overall_nll"],
        color=C_GREEN,
        linestyle=":",
        linewidth=1.4,
        alpha=0.85,
        label="R2 raw serial A100 s53 (2.2257)",
    )
    ax1.axvline(1.0, color=C_GRAY, linestyle="-.", linewidth=1.1, alpha=0.7)
    ax1.annotate(
        "Valley-floor optimum\nalpha = 0.7 (2.167-2.168)",
        xy=(0.7, 2.167),
        xytext=(0.95, 2.150),
        fontsize=8.3,
        color=C_DARK,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_DARK, "lw": 1.1},
    )
    ax1.annotate(
        "Overshoots high-LR\nbasin wall (alpha >= 1.5)",
        xy=(1.75, 2.289),
        xytext=(1.32, 2.315),
        fontsize=8.2,
        color=C_VERM,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_VERM, "lw": 1.1},
    )
    ax1.set_title(
        "A. Outer Step-Size (alpha) Sweep - Two 200M-Token Replicates",
        fontsize=10.6,
        fontweight="bold",
        pad=10,
    )
    ax1.set_xlabel("Outer Step Size alpha  [theta = theta_0 - alpha * 0.5 * (Delta_A100 + Delta_TPU)]", fontsize=8.6)
    ax1.set_ylabel("Canonical dev_panel_gold NLL (65,536 pos/lane)", fontsize=9.2)
    ax1.set_xlim(0.45, 2.08)
    ax1.set_ylim(2.14, 2.37)
    ax1.legend(loc="upper left", fontsize=7.6, framealpha=0.94)
    _style_axes(ax1)

    groups = [
        "R1: 2-pt Tail\n(alpha=1.0)",
        "R2: 2-pt Tail\n(alpha=1.0)",
        "R1: 3-pt Matched\n(alpha=0.8)",
        "R2: 3-pt Matched\n(alpha=0.8)",
    ]
    diloco_vals = [
        r1_s["diloco_alpha_1.0"]["overall_nll"],
        r2_e["evals"]["diloco_alpha_1.0"]["overall_nll"],
        r1_s["diloco_alpha_0.8"]["overall_nll"],
        r2_e["evals"]["diloco_alpha_0.8"]["overall_nll"],
    ]
    serial_vals = [
        r1_s["serial_tail_50_50"]["overall_nll"],
        r2_e["evals"]["serial_tail_50_50"]["overall_nll"],
        r1_s["serial_3pt_20_40_40"]["overall_nll"],
        r2_e["evals"]["serial_3pt_20_40_40"]["overall_nll"],
    ]

    gx = np.arange(len(groups))
    w = 0.34
    ax2.bar(
        gx - w / 2,
        diloco_vals,
        width=w,
        color=C_GREEN,
        edgecolor=C_DARK,
        linewidth=0.6,
        label="Het DiLoCo (A100 CUDA + TPU v5e-1 XLA)",
    )
    ax2.bar(
        gx + w / 2,
        serial_vals,
        width=w,
        color=C_ORANGE,
        edgecolor=C_DARK,
        linewidth=0.6,
        label="Weight-Matched Serial A100 Control",
    )
    for i, (dv, sv) in enumerate(zip(diloco_vals, serial_vals, strict=True)):
        diff = dv - sv
        ax2.text(gx[i] - w / 2, dv + 0.0005, f"{dv:.4f}", ha="center", va="bottom", fontsize=7.5, color=C_DARK)
        ax2.text(gx[i] + w / 2, sv + 0.0005, f"{sv:.4f}", ha="center", va="bottom", fontsize=7.5, color=C_DARK)
        ax2.text(
            gx[i],
            max(dv, sv) + 0.0038,
            f"Delta = {diff:+.4f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=C_GREEN if diff <= 0 else C_VERM,
        )

    ax2.set_title(
        "B. Exact Weight-Matched Serial-SWA vs Het DiLoCo (Lower is Better)",
        fontsize=10.6,
        fontweight="bold",
        pad=10,
    )
    ax2.set_xticks(gx)
    ax2.set_xticklabels(groups, fontsize=8.5)
    ax2.set_ylabel("Canonical dev_panel_gold NLL (65,536 pos/lane)", fontsize=9.2)
    ax2.set_ylim(2.155, 2.195)
    ax2.legend(loc="upper right", fontsize=7.9, framealpha=0.94)
    _style_axes(ax2)

    cos1 = r1_m["geometry"]["all"]["cos_serial_vs_avg"]
    cos2 = r2_e["geometry"]["all"]["cos_serial_vs_avg"]
    ax2.text(
        0.50,
        0.05,
        f"128-Tensor FP32 Alignment cos(Delta_serial, avg(Delta_A100, Delta_TPU)):\n"
        f"Round 1 = +{cos1:.4f} (AdamW +0.8955)   |   Round 2 = +{cos2:.4f} (AdamW +0.8952)",
        transform=ax2.transAxes,
        ha="center",
        va="bottom",
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#ECFDF5", "edgecolor": C_GREEN, "alpha": 0.95},
    )

    plt.tight_layout()
    plt.savefig(FIGS / "fig3_het_diloco_replicates.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated 3 figures in", FIGS)


if __name__ == "__main__":
    main()
