"""Render Figure 2: Scale-05 prospective calibration audit & Scale-06 compute-efficiency comparison.

Colorblind-safe Okabe-Ito palette, publication layout, SVG + 300-DPI PNG.
"""
from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Okabe-Ito palette
OI_BLUE = "#0072B2"
OI_GREEN = "#009E73"
OI_ORANGE = "#E69F00"
OI_VERMILION = "#D55E00"
OI_PURPLE = "#CC79A7"
OI_GRAY = "#565656"

SHORT_LABELS = {
    "train_end_raw_ce_warning": "train end CE*",
    "hs2_val_clear_64_abs_sticky_bias": "HS2 clear |A-B|",
    "blimp_300": "BLiMP /300",
    "tb2_harbor_5_valid_tool_rate": "TB2 valid-tool",
    "hs2_val_ties_64_abs_sticky_bias": "HS2 ties |A-B|",
    "nl_custody_gate_v1_overall": "NL custody /80",
    "distillbench_dev_16_strict": "DistillBench /16",
    "nl_custody_gate_v1_false_admit": "NL false admit",
    "practice_dev_14_valid_tool_rate": "Practice vtr",
    "account_inky_dev_8_parsed": "Inky parsed /8",
    "practice_dev_14_passed": "Practice /14",
    "hs2_val_clear_64_both_order_k": "HS2 clear both",
    "of10k_val_59_bpb": "OF10k BPB",
    "cooldown_disjoint_200_bpb": "Cooldown BPB",
    "account_inky_dev_8_full_close": "Inky close /8",
    "empty_think_diag_math_16": "ET math /16",
    "empty_think_diag_stop_32": "ET stop /32",
    "lmcb_dev_16_exact_k": "LMCB /16",
    "mrmb_dev_18_strict": "MRMB /18",
    "tb2_harbor_5_passed": "TB2 pass /5",
}


def render_fig2(receipts_dir: pathlib.Path, fig_dir: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    cal = json.loads((receipts_dir / "nutrition_calibration_v2.json").read_text(encoding="utf-8"))
    s06 = json.loads((receipts_dir / "scale06_outcomes_and_efficiency.json").read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.size": 8.5,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
        "figure.facecolor": "white",
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.2, 5.4), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )

    # Panel A: Scale-05 sealed 20-endpoint CI80 standardized error from midpoint
    rows = sorted(cal["v1_prospective_audit"]["all_endpoints"], key=lambda r: r["z_from_midpoint"])
    labels = [SHORT_LABELS.get(r["endpoint"], r["endpoint"]) for r in rows]
    zvals = [r["z_from_midpoint"] for r in rows]
    colors = []
    for r in rows:
        if r["floor_breached"]:
            colors.append(OI_VERMILION)
        elif not r["in_ci80"]:
            colors.append(OI_ORANGE)
        else:
            colors.append(OI_BLUE)

    y = np.arange(len(rows))
    ax1.axvspan(-1.0, 1.0, color="#EEF3F8", zorder=0, label="Sealed v1 CI80 band ([-1, +1] hw)")
    ax1.axvline(0.0, color=OI_GRAY, linewidth=0.9, linestyle="-", zorder=1)
    ax1.axvline(-1.0, color=OI_GRAY, linewidth=0.7, linestyle="--", zorder=1)
    ax1.axvline(1.0, color=OI_GRAY, linewidth=0.7, linestyle="--", zorder=1)
    ax1.barh(y, zvals, height=0.68, color=colors, edgecolor="white", linewidth=0.4, zorder=2)

    for yi, zv, r in zip(y, zvals, rows, strict=True):
        if not r["in_ci80"] or r["floor_breached"]:
            tag = "BREACH" if r["floor_breached"] else "miss"
            ha = "left" if zv >= 0 else "right"
            off = 0.08 if zv >= 0 else -0.08
            ax1.text(zv + off, yi, tag, va="center", ha=ha, fontsize=6.6, fontweight="bold",
                     color=OI_VERMILION if r["floor_breached"] else "#A06200")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=7.6)
    ax1.set_xlim(-3.5, 3.0)
    ax1.set_xlabel("Standardized error: (actual - CI80 midpoint) / half-width")
    ax1.set_title("A. Scale-05 Sealed v1 Forecast Audit (14/20 = 70% CI80, 3 breaches)")
    from matplotlib.patches import Patch
    ax1.legend(
        handles=[
            Patch(facecolor=OI_BLUE, label="In CI80 (14)"),
            Patch(facecolor=OI_ORANGE, label="Outside CI80 (3)"),
            Patch(facecolor=OI_VERMILION, label="Floor breach (3)"),
            Patch(facecolor="#EEF3F8", edgecolor=OI_GRAY, linestyle="--", label="v1 CI80 band"),
        ],
        loc="lower right",
        fontsize=7.1,
        frameon=True,
    )
    ax1.grid(axis="x", alpha=0.25, linestyle=":")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Scale-06 BF16 + NPU Q4_1 key outcomes with compute-per-useful-token annotations
    arms = [
        ("ordinary_5m", "ord_5m\n3.82x pos/uniq\nCE 1.22 (1.20*)"),
        ("ordinary_5m_qar", "ord_5m_qar\n3.82x pos/uniq\nCE 1.24 (1.21*)"),
        ("targeted_5m", "tgt_5m\n6.25x pos/uniq\nCE 0.80 (1.05*)"),
    ]
    metric_defs = [
        ("DB /16\n(BF16)", lambda a: 100.0 * a["bf16_dev"]["distillbench_dev_16_strict"] / 16.0, OI_BLUE),
        ("Practice /14\n(BF16)", lambda a: 100.0 * a["bf16_dev"]["practice_dev_14_passed"] / 14.0, OI_GREEN),
        ("TB2 vtr\n(BF16)", lambda a: 100.0 * a["bf16_dev"]["tb2_harbor_5_vtr"], OI_ORANGE),
        ("DB /16\n(NPU Q4_1)", lambda a: 100.0 * a["npu_q4_1_0mib"]["distillbench_dev_16_strict"] / 16.0, OI_PURPLE),
        ("Practice /14\n(NPU Q4_1)", lambda a: 100.0 * a["npu_q4_1_0mib"]["practice_dev_14_passed"] / 14.0, OI_VERMILION),
    ]
    x = np.arange(len(arms))
    w = 0.155
    for idx, (mlabel, fn, col) in enumerate(metric_defs):
        vals = [fn(s06["arms"][k]) for k, _ in arms]
        pos = x + (idx - 2) * w
        bars = ax2.bar(pos, vals, width=w * 0.92, color=col, edgecolor="white", linewidth=0.4, label=mlabel)
        for b, v in zip(bars, vals, strict=True):
            ax2.text(b.get_x() + b.get_width() / 2.0, v + 1.4, f"{v:.0f}%",
                     ha="center", va="bottom", fontsize=6.0, color="#222222")

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in arms], fontsize=7.8)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Score / valid-tool rate (%)")
    ax2.set_title("B. Scale-06 Compute-Efficiency & NPU Q4_1 Parity (0 MiB VRAM)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.00), ncol=3, fontsize=6.7, frameon=True)
    ax2.grid(axis="y", alpha=0.25, linestyle=":")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.text(
        0.5, 0.01,
        "*Scale-05 single-step end CE was 1.037 vs tail-10 mean 1.218 (parent v2 tail-10 = 1.195). "
        "Scale-06 CE values show end CE (tail-10 mean in parens); targeted_5m used +46.2% fwd pos / +36.1% wall time.",
        ha="center", fontsize=6.9, color=OI_GRAY,
    )
    plt.tight_layout(rect=(0, 0.035, 1, 1))

    fig_dir.mkdir(parents=True, exist_ok=True)
    png_path = fig_dir / "fig2_scale05_06_calibration.png"
    svg_path = fig_dir / "fig2_scale05_06_calibration.svg"
    fig.savefig(png_path, dpi=300)
    fig.savefig(svg_path)
    plt.close(fig)
    return png_path, svg_path


if __name__ == "__main__":
    base = pathlib.Path(__file__).resolve().parent.parent
    p, s = render_fig2(base / "receipts", base / "figures")
    print(f"wrote {p.name} ({p.stat().st_size} B) and {s.name} ({s.stat().st_size} B)")
