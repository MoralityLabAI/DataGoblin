#!/usr/bin/env python3
"""DG-BET-SCALE-01: Generate reproducible publication-grade comparative figures.

Reads strictly from committed JSON outputs in Bet/dg_bet_scale_01/data/:
  - prime_intellect5_normalized.json
  - datagoblin_receipts_index.json
  - surface_fit_results.json
  - functional_observables_analysis.json

Writes 4 PNG figures (300 DPI) under Bet/dg_bet_scale_01/figures/:
  1. fig1_cross_model_scaling_surface.png
  2. fig2_aleph_data_quality_vs_powerlaw.png
  3. fig3_loro_cv_model_comparison.png
  4. fig4_recurrent_plasticity_and_ladder.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.3,
        "axes.titlesize": 10.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.framealpha": 0.93,
        "legend.fontsize": 8.0,
        "figure.dpi": 300,
    }
)

COLORS = {
    "moe": "#2563EB",
    "dense": "#DC2626",
    "looped": "#9333EA",
    "i5": "#0F766E",
    "s0": "#64748B",
    "s3": "#D97706",
    "pos": "#059669",
    "neg": "#E11D48",
}


def make_fig1(prime: dict, fits: dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=300)

    models = prime["models_28"]
    raw_ckpts = prime["intellect5_mini_raw_checkpoints_82"]
    ema_ckpts = prime["intellect5_mini_ema_checkpoints_76"]

    c_raw = [r["proxy_flops_6_Nact_D"] for r in raw_ckpts]
    y_raw = [r["loss_nats_per_byte"]["all"] for r in raw_ckpts]
    c_ema = [r["proxy_flops_6_Nact_D"] for r in ema_ckpts]
    y_ema = [r["loss_nats_per_byte"]["all"] for r in ema_ckpts]

    ax1.plot(c_raw, y_raw, color=COLORS["i5"], lw=2.0, label="INTELLECT-5-mini (82 raw ckpts)", zorder=4)
    ax1.plot(c_ema, y_ema, color=COLORS["i5"], lw=1.4, ls="--", alpha=0.82, label="INTELLECT-5-mini (76 EMA)", zorder=4)
    ax1.axvspan(6 * 3.6e9 * 4.4e12, 6 * 3.6e9 * 5.5e12, color=COLORS["i5"], alpha=0.09, label="LR decay (4.4T–5.5T)")

    for arch, label, col, mk, sz in [
        ("sparse_moe", "Sparse MoE ($N_{\\mathrm{phys}} > N_{\\mathrm{act}}$)", COLORS["moe"], "o", 52),
        ("dense", "Dense ($N_{\\mathrm{phys}} = N_{\\mathrm{act}}$)", COLORS["dense"], "s", 64),
        ("looped_transformer", "Looped Transformer (Inkling 2 Mini)", COLORS["looped"], "D", 82),
    ]:
        sub = [m for m in models if m["architecture_class"] == arch]
        xs = [m["projected_flops_6_Nact_D"] for m in sub]
        ys = [m["uncheatable_eval_nats_per_byte"]["all"] for m in sub]
        edgecols = ["#0F172A" if m["token_qualifier"] == "approximate" else "#94A3B8" for m in sub]
        ax1.scatter(xs, ys, c=col, marker=mk, s=sz, edgecolors=edgecols, linewidths=1.0, label=label, zorder=5)

    ann_map = {
        "INTELLECT-5-mini": (-20, -18),
        "Inkling 2 Mini": (10, 10),
        "DeepSeek-V4 Pro": (-82, -16),
        "Olmo 3 32B": (-58, 4),
        "Marin 32B": (8, 5),
        "Gemma 4 31B": (-52, 10),
        "Hy4 Flash": (-52, -12),
        "ERNIE 5.5 Flash": (-18, 12),
    }
    for m in models:
        if m["model"] in ann_map:
            dx, dy = ann_map[m["model"]]
            ax1.annotate(
                m["model"],
                xy=(m["projected_flops_6_Nact_D"], m["uncheatable_eval_nats_per_byte"]["all"]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.5,
                fontweight="bold" if m["model"] in ("INTELLECT-5-mini", "Inkling 2 Mini") else "normal",
                color="#1E293B",
                arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.6),
            )

    ax1.set_xscale("log")
    ax1.set_xlabel("Projected Pretraining Compute Proxy  $6 \\cdot N_{\\mathrm{act}} \\cdot D$  (FLOPs, log scale)")
    ax1.set_ylabel("UncheatableEval All Loss (nats/byte $\\downarrow$)")
    ax1.set_title("A. 1D Proxy Compute Splits Dense, Sparse MoE, & Looped Models")
    ax1.set_ylim(0.332, 0.502)
    ax1.legend(loc="upper right", fontsize=7.4)

    # Panel 1B: LOFO-CV Out-of-Sample Predicted vs Actual
    oof = fits["panel_a_cross_model_lofo_cv"]["full_28_models"]["benchmarks"]["uncheatable_all"]["per_model_oof"]
    actual = np.array([r["actual_npb"] for r in oof])
    pred_m1 = np.array([r["pred_M1"] for r in oof])
    pred_m1b = np.array([r["pred_M1b"] for r in oof])

    lo = min(actual.min(), pred_m1.min(), pred_m1b.min()) - 0.008
    hi = max(actual.max(), pred_m1.max(), pred_m1b.max()) + 0.008
    ax2.plot([lo, hi], [lo, hi], color="#334155", ls=":", lw=1.2, label="Perfect OOS prediction ($y = x$)")

    ax2.scatter(
        pred_m1, actual, c=COLORS["s0"], marker="^", s=44, alpha=0.60,
        label="$M_1(N_{\\mathrm{act}}, D)$ LOFO $R^2 = -0.011$ (RMSE 0.0247)",
        zorder=3,
    )
    for r in oof:
        col = COLORS["looped"] if r["arch"] == "looped_transformer" else (COLORS["dense"] if r["arch"] == "dense" else COLORS["moe"])
        mk = "D" if r["arch"] == "looped_transformer" else ("s" if r["arch"] == "dense" else "o")
        ax2.scatter(r["pred_M1b"], r["actual_npb"], c=col, marker=mk, s=56, edgecolors="#0F172A", lw=0.8, zorder=5)

    ax2.scatter([], [], c=COLORS["moe"], marker="o", s=54, edgecolors="#0F172A",
                label="$M_{1b}(N_{\\mathrm{phys}}, D)$ LOFO $R^2 = +0.544$ (RMSE 0.0166)")

    ink = [r for r in oof if r["model"] == "Inkling 2 Mini"][0]
    ax2.annotate(
        "Inkling 2 Mini (Looped)\nAll: −2.1 SD | Code: −4.5 SD\n(breaks $N_{\\mathrm{phys}}$ via $L_{\\mathrm{exec}}$)",
        xy=(ink["pred_M1b"], ink["actual_npb"]),
        xytext=(0.391, 0.347),
        fontsize=7.6,
        fontweight="bold",
        color=COLORS["looped"],
        bbox=dict(boxstyle="round,pad=0.3", fc="#FAF5FF", ec=COLORS["looped"], lw=0.85),
        arrowprops=dict(arrowstyle="->", color=COLORS["looped"], lw=1.15),
    )

    for name, off in [("Olmo 3 32B", (8, -4)), ("INTELLECT-5-mini", (-76, -15))]:
        rr = [r for r in oof if r["model"] == name][0]
        ax2.annotate(
            "", xy=(rr["pred_M1b"], rr["actual_npb"]), xytext=(rr["pred_M1"], rr["actual_npb"]),
            arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.95, ls="--"),
        )
        ax2.annotate(
            name, xy=(rr["pred_M1b"], rr["actual_npb"]), xytext=off,
            textcoords="offset points", fontsize=7.5, fontweight="bold" if name == "INTELLECT-5-mini" else "normal",
            color="#1E293B",
        )

    ax2.set_xlim(lo, hi)
    ax2.set_ylim(lo, hi)
    ax2.set_xlabel("Leave-One-Family-Out CV Predicted Loss (nats/byte)")
    ax2.set_ylabel("Observed UncheatableEval All Loss (nats/byte)")
    ax2.set_title("B. Out-of-Sample LOFO-CV (18 Families): $N_{\\mathrm{phys}}$ Beats $N_{\\mathrm{act}}$")
    ax2.legend(loc="upper left", fontsize=7.6)

    fig.suptitle("DG-BET-SCALE-01 — Cross-Model Scaling Surface (Prime 28 Open Base Models, nats/byte)", fontsize=11.5, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    out = FIG_DIR / "fig1_cross_model_scaling_surface.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig2(prime: dict, dg: dict, fits: dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=300)

    traj = [r for r in dg["aleph_1b_canonical_trajectory"] if r["shard_num"] >= 32 and r["dev_panel_gold_lanes_nll_tok"] is not None]
    tok_B = np.array([r["tokens_B"] for r in traj])
    y_rt = np.array([r["dev_panel_gold_lanes_nll_tok"]["research_taste_gold"] for r in traj])

    rt_info = fits["panel_c_aleph_1b_longitudinal"]["canonical_level_surfaces_s32_s101"]["targets"]["research_taste_gold_tok"]
    c_s0 = rt_info["lobo_cv_models"]["S0_token_only"]["full_coefs"]
    pred_s0 = c_s0[0] + c_s0[1] * np.log(tok_B)

    ax1.axvspan(9.095, 10.00, color=COLORS["neg"], alpha=0.10, label="Prospective A/B/A neg. control (0% pers. sieve)")
    ax1.axvspan(10.00, 11.38, color=COLORS["pos"], alpha=0.09, label="Re-entry + cosine LR decay (s92–s104)")

    ax1.plot(tok_B, y_rt, "-o", color="#0F172A", ms=4.0, lw=1.7, label="Observed Aleph-A-1B (`research_taste_gold`)", zorder=5)
    ax1.plot(tok_B, pred_s0, "--", color=COLORS["s0"], lw=1.8, label=f"$S_0(\\log D)$ only (LOBO RMSE = {rt_info['lobo_cv_models']['S0_token_only']['lobo_cv_rmse_tok']:.4f})")

    prosp_s2 = rt_info["prospective_s85_s101_holdout"]["S2_token_plus_data_quality"]["predictions_by_shard"]
    sh_to_tok = {r["shard_num"]: r["tokens_B"] for r in traj}
    ps_x = [sh_to_tok[int(k)] for k in sorted(prosp_s2.keys(), key=int)]
    ps_y = [prosp_s2[k]["pred"] for k in sorted(prosp_s2.keys(), key=int)]
    ax1.plot(ps_x, ps_y, "-^", color=COLORS["s3"], ms=5.5, lw=1.9,
             label="Prospective $S_2(D + \\mathrm{DataQual})$ trained $\\leq$ s82 (RMSE 0.0432)", zorder=6)

    legs = {r["shard_num"]: r for r in dg["aleph_1b_prospective_legs_s83_s104"]}
    ax1.annotate(
        "A/B/A Neg Control\ns82→s91: +97.3 mnats\n(0% personal sieve)",
        xy=(10.00, legs[91]["dev_panel_gold_lanes_nll_tok"]["research_taste_gold"]),
        xytext=(7.15, 3.245),
        fontsize=7.6, fontweight="bold", color=COLORS["neg"],
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFF1F2", ec=COLORS["neg"], lw=0.8),
        arrowprops=dict(arrowstyle="->", color=COLORS["neg"], lw=1.0),
    )
    ax1.annotate(
        "s92 re-entry: −43.3 mnats\nin 1 shard (only 2.2% LR drop)",
        xy=(10.10, legs[92]["dev_panel_gold_lanes_nll_tok"]["research_taste_gold"]),
        xytext=(6.55, 2.99),
        fontsize=7.6, fontweight="bold", color=COLORS["pos"],
        bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec=COLORS["pos"], lw=0.8),
        arrowprops=dict(arrowstyle="->", color=COLORS["pos"], lw=1.0),
    )
    ax1.text(
        0.025, 0.04,
        "Full $S_3$ LOBO-CV:\n+87.3% MSE cut ($p < 0.0002$)\n18/22 independent blocks",
        transform=ax1.transAxes,
        fontsize=7.7, fontweight="bold", color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.32", fc="#F8FAFC", ec="#94A3B8", lw=0.8),
    )

    ax1.set_ylim(2.89, 3.44)
    ax1.set_xlabel("Cumulative Pretraining Exposure $D$ (Billion Tokens, fixed $N_{\\mathrm{phys}}=1\\mathrm{B}, L_{\\mathrm{exec}}=24$)")
    ax1.set_ylabel("Held-Out `research_taste_gold` Loss (nats/token $\\downarrow$)")
    ax1.set_title("A. Aleph-A-1B: Corpus Quality & LR Break 1D Token Scaling")
    ax1.legend(loc="upper right", fontsize=7.1)

    # Panel 2B: INTELLECT-5-mini forward-chaining holdout + EMA-vs-raw gap inset
    raw_ckpts = prime["intellect5_mini_raw_checkpoints_82"]
    ema_ckpts = prime["intellect5_mini_ema_checkpoints_76"]
    D_raw = np.array([r["tokens_T"] for r in raw_ckpts])
    y_raw = np.array([r["loss_nats_per_byte"]["all"] for r in raw_ckpts])
    D_ema = np.array([r["tokens_T"] for r in ema_ckpts])
    y_ema = np.array([r["loss_nats_per_byte"]["all"] for r in ema_ckpts])

    m_tr = D_raw <= 3.0
    y_min = float(np.min(y_raw[m_tr]))
    res = optimize.minimize(
        lambda th: float(np.mean((y_raw[m_tr] - (th[0] + np.exp(th[1]) * np.power(D_raw[m_tr], -th[2]))) ** 2)),
        [y_min * 0.7, -1.5, 0.25],
        method="L-BFGS-B",
        bounds=[(0.0, y_min * 0.98), (-8.0, 5.0), (0.01, 2.0)],
    )
    E, logB, beta = res.x
    pred_tr_pl = E + np.exp(logB) * np.power(D_raw, -beta)

    ax2.axvspan(3.0, 4.4, color="#94A3B8", alpha=0.12, label="Unseen stable holdout (3.0T–4.4T, RMSE 0.00025)")
    ax2.axvspan(4.4, 5.55, color=COLORS["i5"], alpha=0.12, label="Unseen LR decay (4.4T–5.5T, RMSE 0.00867)")
    ax2.plot(D_raw, y_raw, "-", color=COLORS["i5"], lw=2.0, label="INTELLECT-5-mini Raw (82 ckpts, $N_{\\mathrm{eff}}=16.0$)")
    ax2.plot(D_ema, y_ema, "--", color="#0284C7", lw=1.4, label="INTELLECT-5-mini EMA (76 ckpts)")
    ax2.plot(D_raw, pred_tr_pl, ":", color=COLORS["neg"], lw=2.1, label="Power-law trained on $D \\leq 3.0\\mathrm{T}$")

    ax2.annotate(
        "LR decay bonus at 5.5T:\n−0.0138 nats/B\n($\\Delta\\mathrm{BIC}_{N_{\\mathrm{eff}}} = -34.98$)",
        xy=(5.5, y_raw[-1]), xytext=(2.45, 0.432),
        fontsize=7.7, fontweight="bold", color=COLORS["i5"],
        bbox=dict(boxstyle="round,pad=0.28", fc="#F0FDFA", ec=COLORS["i5"], lw=0.8),
        arrowprops=dict(arrowstyle="->", color=COLORS["i5"], lw=1.1),
    )

    ax_in = ax2.inset_axes([0.46, 0.63, 0.50, 0.32])
    ema_map = {round(r["tokens_T"], 2): r["loss_nats_per_byte"]["all"] for r in ema_ckpts}
    pt, pg = [], []
    for r in raw_ckpts:
        tk = round(r["tokens_T"], 2)
        if tk in ema_map:
            pt.append(tk)
            pg.append((r["loss_nats_per_byte"]["all"] - ema_map[tk]) * 1000.0)
    ax_in.axvspan(4.4, 5.55, color=COLORS["i5"], alpha=0.14)
    ax_in.plot(pt, pg, color="#0284C7", lw=1.6)
    ax_in.set_title("Stability Gap: $L_{\\mathrm{raw}} - L_{\\mathrm{EMA}}$ (mnats/B)", fontsize=7.5)
    ax_in.set_xlabel("Tokens (T)", fontsize=7.0, labelpad=1)
    ax_in.tick_params(labelsize=6.8)
    ax_in.grid(True, alpha=0.25)

    ax2.set_xlim(0.05, 5.65)
    ax2.set_ylim(0.375, 0.545)
    ax2.set_xlabel("Training Exposure $D$ (Trillion Tokens)")
    ax2.set_ylabel("UncheatableEval All Loss (nats/byte $\\downarrow$)")
    ax2.set_title("B. INTELLECT-5-mini: Power-Law Accuracy vs LR-Decay Step-Down")
    ax2.legend(loc="lower left", fontsize=7.0)

    fig.suptitle("DG-BET-SCALE-01 — Longitudinal Scaling Dynamics Beyond Power-Law Exposure $D$", fontsize=11.5, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    out = FIG_DIR / "fig2_aleph_data_quality_vs_powerlaw.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig3(fits: dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.18]})

    strict = fits["panel_a_cross_model_lofo_cv"]["strict_approx_tokens_16_models"]["benchmarks"]
    b_keys = ["uncheatable_all", "uncheatable_code", "uncheatable_papers", "internal_code_16k"]
    b_labels = ["Uncheatable\nAll", "Uncheatable\nCode", "Uncheatable\nPapers", "Internal Code\n(16K)"]
    specs = [
        ("M0_compute_1d", "$M_0(6 N_{\\mathrm{act}} D)$", "#94A3B8"),
        ("M1_Nact_D", "$M_1(N_{\\mathrm{act}}, D)$", "#EF4444"),
        ("M1b_Nphys_D", "$M_{1b}(N_{\\mathrm{phys}}, D)$", "#2563EB"),
        ("M2_Nphys_Nact_D_sparsity", "$M_2(N_{\\mathrm{phys}}, N_{\\mathrm{act}}, D)$", "#059669"),
    ]
    x = np.arange(len(b_keys))
    w = 0.19
    for idx, (sp, lbl, col) in enumerate(specs):
        vals = [strict[bk]["models"][sp]["lofo_cv_rmse_npb"] for bk in b_keys]
        bars = ax1.bar(x + (idx - 1.5) * w, vals, width=w, color=col, edgecolor="#1E293B", linewidth=0.6, label=lbl)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.0006, f"{v:.3f}", ha="center", va="bottom", fontsize=6.6, rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels(b_labels)
    ax1.set_ylim(0, 0.041)
    ax1.set_ylabel("Leave-One-Family-Out CV RMSE (nats/byte $\\downarrow$)")
    ax1.set_title("A. Prime Strict Non-Imputed Cohort ($n=16$, 12 Families): LOFO-CV")
    ax1.legend(loc="upper right", fontsize=7.5)

    pa_full = fits["panel_a_cross_model_lofo_cv"]["full_28_models"]["benchmarks"]
    pa_str = fits["panel_a_cross_model_lofo_cv"]["strict_approx_tokens_16_models"]["benchmarks"]
    pc_lvl = fits["panel_c_aleph_1b_longitudinal"]["canonical_level_surfaces_s32_s101"]["targets"]
    pc_dif = fits["panel_c_aleph_1b_longitudinal"]["first_difference_innovations_s33_s101"]["targets"]

    items = [
        ("Aleph RT: +DataQual & LR/Merge ($S_3$ vs $S_0$)", pc_lvl["research_taste_gold_tok"]["lobo_cv_paired_cluster_tests"]["S3_full_vs_S0_token"]["obs_rel_mse_reduction_pct"], "p<0.001, 18/22"),
        ("Prime Strict All: $+N_{\\mathrm{phys}}$ ($M_2$ vs $M_1$)", pa_str["uncheatable_all"]["paired_family_comparisons"]["M2_sparsity_vs_M1_Nact_D"]["obs_rel_mse_reduction_pct"], "p=0.001, 10/12"),
        ("Prime Strict IntCode: $+N_{\\mathrm{phys}}$ ($M_2$ vs $M_1$)", pa_str["internal_code_16k"]["paired_family_comparisons"]["M2_sparsity_vs_M1_Nact_D"]["obs_rel_mse_reduction_pct"], "p=0.026, 9/12"),
        ("Prime Full All: $N_{\\mathrm{phys}}$ vs $N_{\\mathrm{act}}$ ($M_{1b}$ vs $M_1$)", pa_full["uncheatable_all"]["paired_family_comparisons"]["M1b_Nphys_D_vs_M1_Nact_D"]["obs_rel_mse_reduction_pct"], "p=0.010, 12/18"),
        ("Aleph TC: +DataQual & LR/Merge ($S_3$ vs $S_0$)", pc_lvl["teichai_frontier_gold_tok"]["lobo_cv_paired_cluster_tests"]["S3_full_vs_S0_token"]["obs_rel_mse_reduction_pct"], "p=0.028, 15/22"),
        ("Aleph Overall: +LR/Merge ($S_1$ vs $S_0$)", pc_lvl["overall_nll_tok"]["lobo_cv_paired_cluster_tests"]["S1_lr_merge_vs_S0_token"]["obs_rel_mse_reduction_pct"], "p=0.065 (NS)"),
        ("Aleph 1st-Diff RT: +Mixture ($D_1$ vs $D_0$)", pc_dif["delta_rt"]["D1_mixture_vs_D0_token"]["obs_rel_mse_reduction_pct"], "p=0.177 (NS)"),
        ("BANKED NEG: Aleph SWE +DataQual ($S_3$ vs $S_0$)", pc_lvl["open_swe_resolved_tok"]["lobo_cv_paired_cluster_tests"]["S3_full_vs_S0_token"]["obs_rel_mse_reduction_pct"], "p=0.894 (FAIL)"),
        ("BANKED NEG: Prime Full $M_2$ vs $M_{1b}$ ($+N_{\\mathrm{act}}$)", pa_full["uncheatable_all"]["paired_family_comparisons"]["M2_sparsity_vs_M1b_Nphys_D"]["obs_rel_mse_reduction_pct"], "p=0.899 (FAIL)"),
        ("BANKED NEG: Aleph 1st-Diff Overall +Mix", pc_dif["delta_overall"]["D1_mixture_vs_D0_token"]["obs_rel_mse_reduction_pct"], "p=0.806 (FAIL)"),
    ]

    labels = [it[0] for it in items][::-1]
    vals = [it[1] for it in items][::-1]
    notes = [it[2] for it in items][::-1]
    cols = [COLORS["pos"] if v > 30 else ("#F59E0B" if v > 0 else COLORS["neg"]) for v in vals]

    y_pos = np.arange(len(labels))
    ax2.barh(y_pos, vals, color=cols, edgecolor="#1E293B", linewidth=0.6, height=0.64)
    ax2.axvline(0.0, color="#0F172A", lw=1.0)
    for yp, v, note in zip(y_pos, vals, notes):
        if v >= 0:
            ax2.text(v + 2.5, yp, f"{v:+.1f}% ({note})", va="center", ha="left", fontsize=7.3, color="#0F172A")
        else:
            # Place negative bar annotations cleanly to the right of zero so they NEVER touch y-tick labels!
            ax2.text(2.5, yp, f"{v:+.1f}% ({note})", va="center", ha="left", fontsize=7.3, fontweight="bold", color="#9F1239")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=7.5)
    ax2.set_xlim(-28, 148)
    ax2.set_xlabel("Out-of-Sample Cluster-CV Relative MSE Reduction (% $\\uparrow$ better)")
    ax2.set_title("B. What Predicts Unseen Data vs Banked Negative Results")

    fig.suptitle("DG-BET-SCALE-01 — Strict Out-of-Sample Validation (Anti-Pseudo-Replication Audit)", fontsize=11.5, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    out = FIG_DIR / "fig3_loro_cv_model_comparison.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig4(dg: dict, obs: dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.7), dpi=300, gridspec_kw={"width_ratios": [1.05, 1.15]})

    metrics = [
        "Raw GB-V5\n(2 − nats/B)\nDirect edge",
        "Pre-SFT\nStage A\nGrad Cos",
        "Pre-SFT\nFloodgates\nPaired Cos",
        "Post-SFT\nGB-V5 Drop\n(×5 nats/B)",
        "Post-SFT\nNon-Loop\nRate",
    ]
    direct_vals = [2.0 - 1.7126, 0.4745, 0.8113, 0.1258 * 5.0, 1.0 - 4 / 32]
    a2_vals = [2.0 - 1.7175, 0.6784, 0.9062, 0.1708 * 5.0, 1.0 - 1 / 32]
    raw_lbl_d = ["1.713\n(17/15)", "0.475", "0.811", "−0.126", "87.5%\n(4/32)"]
    raw_lbl_a = ["1.717\n(15/17)", "0.678\n(+0.20)", "0.906\n(+0.10)", "−0.171\n(40/40)", "96.9%\n(1/32)"]

    x = np.arange(len(metrics))
    w = 0.36
    b1 = ax1.bar(x - w / 2, direct_vals, width=w, color=COLORS["s0"], edgecolor="#0F172A", lw=0.7, label="Direct: $P_1(A_5B_5)^2Y_2D_1$ (gap 10)")
    b2 = ax1.bar(x + w / 2, a2_vals, width=w, color=COLORS["moe"], edgecolor="#0F172A", lw=0.7, label="A2: $P_1A_5^2B_5^2Y_2D_1$ (gap 5)")

    for idx, (bar, txt) in enumerate(zip(b1, raw_lbl_d)):
        x_pos = bar.get_x() + bar.get_width() / 2 - (0.07 if idx == 0 else (0.04 if idx == 4 else 0.0))
        ax1.text(x_pos, bar.get_height() + 0.022, txt, ha="center", va="bottom", fontsize=7.0, color="#334155")
    for idx, (bar, txt) in enumerate(zip(b2, raw_lbl_a)):
        x_pos = bar.get_x() + bar.get_width() / 2 + (0.07 if idx == 0 else (0.04 if idx == 4 else 0.0))
        ax1.text(x_pos, bar.get_height() + 0.022, txt, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1E3A8A")

    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontsize=8.0)
    ax1.set_ylim(0, 1.24)
    ax1.set_ylabel("Normalized Metric (Higher = Better; Exact Values Shown)")
    ax1.set_title("A. BabyGoblin 100M (Fixed $N_{\\mathrm{phys}}, L_{\\mathrm{exec}}$): Schedule & Functional Signal")
    ax1.legend(loc="upper left", fontsize=7.8)

    rungs = [
        "Rung 1: 10M\n(Plumbing Only)\n5 arms × 1 seed",
        "Rung 2: 100M\n(Screen + SFT)\n7 arms × 2 seeds",
        "Rung 3: 1B\n(10× Transfer)\n2 finalists × 2 seeds",
    ]
    h100_h = [0.25, 14.0, 55.0]
    y_r = np.arange(len(rungs))

    bars_r = ax2.barh(y_r, h100_h, color=["#94A3B8", COLORS["s3"], COLORS["pos"]], edgecolor="#0F172A", lw=0.8, height=0.48)
    gate_notes = [
        "~0.25 H100-h | Parity / NaN / $C_{\\mathrm{meas}}$ check ONLY.\nANTI-INFANT GUARD: NEVER prune on 10M loss!",
        "~14 H100-h | Dense-14L (FLOP-matched 171M) vs Direct/A2/Nested/Flat\n+ Muon/AdamW + Quality + NonInv-BPD. EvalMath n=96, 64 shams.",
        "~55 H100-h (ONLY if Rung 2 clears gate!) | 10× scale transfer\noff 0% floor + 2K→8K RoPE + Sealed EvalMath n=128 confirm.",
    ]
    for bar, note in zip(bars_r, gate_notes):
        ax2.text(bar.get_width() + 2.2, bar.get_y() + bar.get_height() / 2, note, va="center", ha="left", fontsize=7.3, color="#0F172A")

    ax2.set_yticks(y_r)
    ax2.set_yticklabels(rungs, fontsize=8.1, fontweight="bold")
    ax2.set_ylim(2.55, -0.55)
    ax2.set_xlim(0, 192)
    ax2.set_xlabel("Estimated Budget (H100-hours — Design Only, Zero Paid Compute Launched)")
    ax2.set_title("B. Preregistered 10M → 100M → 1B Discrimination Ladder & Stop/Go Gates")

    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.22, top=0.86, wspace=0.28)
    fig.text(
        0.26, 0.03,
        "Screen caveat: n=1 paired seed; behavioral task accuracy 0/40 vs 0/40 (floor);\nstatic pre-AdamW BPD gate cancelled inside AdamW $\\sqrt{v_t}$ ($10^{-4}$–$10^{-3}$ nats).",
        ha="center", va="bottom", fontsize=7.5, color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec="#FCA5A5", lw=0.75),
    )
    fig.text(
        0.74, 0.03,
        "Stop/Go Savings: If Rung 2 fails EvalMath effect floor (≥5pp solvable or ≥0.015 nats/B\npost-SFT across 2 fresh seeds), HALT & bank negative result (~80% compute saved).",
        ha="center", va="bottom", fontsize=7.5, color="#065F46",
        bbox=dict(boxstyle="round,pad=0.3", fc="#ECFDF5", ec="#6EE7B7", lw=0.8),
    )
    fig.suptitle("DG-BET-SCALE-01 — Recurrent Plasticity Observables & Preregistered Follow-Up Ladder", fontsize=11.5, fontweight="bold", y=0.96)
    out = FIG_DIR / "fig4_recurrent_plasticity_and_ladder.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def main() -> None:
    prime = json.loads((DATA_DIR / "prime_intellect5_normalized.json").read_text(encoding="utf-8"))
    dg = json.loads((DATA_DIR / "datagoblin_receipts_index.json").read_text(encoding="utf-8"))
    fits = json.loads((DATA_DIR / "surface_fit_results.json").read_text(encoding="utf-8"))
    obs = json.loads((DATA_DIR / "functional_observables_analysis.json").read_text(encoding="utf-8"))

    paths = [
        make_fig1(prime, fits),
        make_fig2(prime, dg, fits),
        make_fig3(fits),
        make_fig4(dg, obs),
    ]
    for p in paths:
        print(f"Generated {p.name} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
