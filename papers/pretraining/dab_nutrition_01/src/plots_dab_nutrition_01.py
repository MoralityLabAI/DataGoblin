"""Publication-grade Okabe-Ito 3-panel plot for DAB-NUTRITION-01."""
from __future__ import annotations

import json
import pathlib
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = pathlib.Path(__file__).resolve().parents[1]
OKABE = {
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "green": "#009E73",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "gray": "#6E6E6E",
}


def make_plots() -> dict[str, str]:
    ledger = json.loads((BASE / "receipts" / "historical_nutritional_ledger.json").read_text(encoding="utf-8"))
    sc = json.loads((BASE / "receipts" / "nutrition_scorecard.json").read_text(encoding="utf-8"))
    s05 = json.loads((BASE / "receipts" / "pack_manifest_scale05_30m_proposed.json").read_text(encoding="utf-8"))

    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(19.5, 6.2))
    fig.subplots_adjust(wspace=0.28, top=0.81, bottom=0.26)

    # Panel A: Real Scale-03 / Scale-04 v1 / Scale-04 v2 outcomes (normalized to [0, 1])
    pk_keys = ["scale_03_muon_30m", "scale_04_v1_tb_30m", "scale_04_v2_tb_30m"]
    pk_lbls = ["Scale-03\n(CE=n/a)", "Scale-04 v1\n(CE=0.90!)", "Scale-04 v2\n(CE=1.34)"]
    metrics = [
        ("DB /16", lambda e: e["distillbench_dev_16"]["strict_k"] / 16.0, OKABE["blue"]),
        ("Practice /14", lambda e: e["practice_dev_14"]["passed_k"] / 14.0, OKABE["green"]),
        ("MRMB /18", lambda e: e["mrmb_dev_18"]["strict_k"] / 18.0, OKABE["orange"]),
        ("BLiMP /300", lambda e: e["blimp_300"]["k"] / 300.0, OKABE["purple"]),
    ]
    xs = np.arange(len(pk_keys))
    bw = 0.19
    for idx, (lbl, fn, col) in enumerate(metrics):
        vals = [fn(ledger["packs"][k]["eval_outcomes"]) for k in pk_keys]
        ax_a.bar(xs + (idx - 1.5) * bw, vals, width=bw * 0.9, color=col, label=lbl, zorder=3)
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels(pk_lbls, fontsize=8.4)
    ax_a.set_ylim(0, 1.08)
    ax_a.set_ylabel("Exact Accuracy (Measured BF16)")
    ax_a.set_title("A. Real Lineage: Low-CE Trap in v1 vs v2", pad=10)
    ax_a.grid(axis="y", linestyle=":", alpha=0.5)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=7.6)

    # Panel B: DAB-NUTRITION-01 OOD Held-Out Families (n=96) Net Gain/M vs Retention Loss & False Adm
    pol_order = [
        ("baseline_low_ce_proxy", "Low-CE\nProxy"),
        ("baseline_uniform_balanced_replay", "Uniform\nReplay"),
        ("baseline_frozen_deficit_ordering", "Frozen\nDeficit"),
        ("ablation_feasibility_gate_only", "Gate\nOnly"),
        ("rco_deficit_balanced_policy", "RCO\n1:1"),
        ("omega_floor_protected_policy", "Omega\nFloor"),
        ("rei_gated_adaptation_policy", "REI\nGated"),
        ("learned_nutrition_annotator_v1", "Learned\nBag5"),
    ]
    ood = sc["splits"]["ood_heldout_families"]
    bx = np.arange(len(pol_order))
    gains = [ood[k]["mean_net_gain_per_m_sup"] for k, _ in pol_order]
    cols = [OKABE["vermilion"] if g < 0 else (OKABE["green"] if k == "learned_nutrition_annotator_v1" else OKABE["blue"]) for (k, _), g in zip(pol_order, gains)]
    ax_b.bar(bx, gains, color=cols, width=0.68, zorder=3)
    ax_b.axhline(0.0, color="#333333", linewidth=0.9)
    for i, g in enumerate(gains):
        ax_b.text(i, g + (0.0012 if g >= 0 else -0.0028), f"{g:+.3f}", ha="center", va="bottom" if g >= 0 else "top", fontsize=6.4)
    ax_b.set_ylim(-0.082, 0.017)
    ax_b.set_xticks(bx)
    ax_b.set_xticklabels([l for _, l in pol_order], fontsize=7.0)
    ax_b.set_ylabel("Net Skill Gain / 1M Sup Tokens (Sim)")
    ax_b.set_title("B. OOD Held-Out Families (n=96, 4 Unseen)", pad=10)
    ax_b.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel C: Scale-04 v2 vs Proposed Scale-05 (30M) Key Nutrient Fixes
    v2_m = ledger["packs"]["scale_04_v2_tb_30m"]
    v2_lanes = v2_m["lanes"]
    s05_map = {a["pool_id"]: a["allocated_sup_tokens"] for a in s05["allocations"]}
    def _v2_sum(names: tuple[str, ...]) -> float:
        return sum(v2_lanes.get(n, {}).get("total_sup_tokens", 0) for n in names) / 1e6
    def _s5_sum(names: tuple[str, ...]) -> float:
        return sum(s05_map.get(n, 0) for n in names) / 1e6

    cats = ["Cooldown\nReplay", "Reasoning\n(6 lanes)", "Ext. Term\n(OT / Nem)", "UltraFdbk\n(A-skew)", "MRMB\n(repeat cap)"]
    v2_vals = [
        _v2_sum(("replay_cooldown_cleared", "replay_cooldown_topup")),
        _v2_sum(("openreasoning_code", "openreasoning_math", "synthetic2_verified", "openreasoning_tool", "am_if", "am_chat")),
        _v2_sum(("ot_v1_bash_norm", "nem_norm_data_proc", "nem_norm_data_query", "nem_norm_debugging", "nem_norm_deps", "nem_norm_file_ops", "nem_norm_mixed_dbg", "nem_norm_swe")),
        _v2_sum(("ultrafeedback_strict",)),
        _v2_sum(("mrmb_strict",)),
    ]
    s5_vals = [
        _s5_sum(("replay_cooldown_cleared",)),
        _s5_sum(("openreasoning_code", "openreasoning_math", "synthetic2_verified", "openreasoning_tool", "am_if", "am_chat")),
        _s5_sum(("ot_v1_bash_norm", "nem_norm_diverse_recovered")),
        0.0,
        _s5_sum(("mrmb_strict",)),
    ]
    cx = np.arange(len(cats))
    cw = 0.36
    ax_c.bar(cx - cw / 2, v2_vals, width=cw * 0.9, color=OKABE["orange"], label="Scale-04 v2 (30M)", zorder=3)
    ax_c.bar(cx + cw / 2, s5_vals, width=cw * 0.9, color=OKABE["green"], label="Scale-05 Proposed (30M)", zorder=3)
    ax_c.set_xticks(cx)
    ax_c.set_xticklabels(cats, fontsize=7.0)
    ax_c.set_ylabel("Supervised Tokens (Millions)")
    ax_c.set_title("C. Scale-04 v2 -> Proposed Scale-05 Diet Repair", pad=10)
    ax_c.grid(axis="y", linestyle=":", alpha=0.5)
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=7.8)

    fig.suptitle(
        "DAB-NUTRITION-01: Token-Level Nutritional Ledger, OOD Held-Out Frontier & Proposed 30M Scale-05 Diet",
        fontsize=11.6,
        fontweight="bold",
        y=0.95,
    )
    out_dir = BASE / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    png_p = out_dir / "fig1_dab_nutrition_01.png"
    svg_p = out_dir / "fig1_dab_nutrition_01.svg"
    fig.savefig(png_p, dpi=160, bbox_inches="tight")
    fig.savefig(svg_p, bbox_inches="tight")
    plt.close(fig)
    return {"png": str(png_p), "svg": str(svg_p)}


if __name__ == "__main__":
    print(json.dumps(make_plots(), indent=2))
