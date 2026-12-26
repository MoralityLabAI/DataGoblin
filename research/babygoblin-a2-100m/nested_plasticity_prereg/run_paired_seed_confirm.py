"""Paired-Seed Architecture Confirmation Screen: Direct vs A2 vs A2-VSI x {uniform_base, traj_all}.

Uses 4 fresh paired seeds [20261225, 20261226, 20261227, 20261228] combined with existing
seed 20261223 for n = 5 paired seeds (strictly honoring EvalMath: seed as experimental unit).

Design choices:
  - Prioritizes architecture signal & generic all-visit trajectory protection ONLY
    (drops BPD LR/rank/subset arms that remained below registered thresholds).
  - Keeps bg_confirm_local SEALED and does NOT launch GRPO confirmation.
  - Per-item .backward() + grad_ckpt=True + cache clearing keeps VRAM <= ~4.5 GB (0 spill!).
  - Accepts --direct-safetensors so Direct weights can reside on D: if C: is tight.
  - Evaluates all axes: BPD #438 bg_dev_select (overall + per-family EM, fc_acc, dec_nll,
    pref_margin, schema, Floodgates read-only), dev_panel & cooldown retention, BLiMP,
    procedural_state, and dev-gb 2-action counterfactual reversal.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import PreTrainedTokenizerFast

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import run_adamw_noninv_bpd as ninv  # noqa: E402
from eval_suite_nested import generate_bg_split  # noqa: E402

OUT_DIR = Path(r"C:\Users\patri\.gemini\antigravity\scratch\bg_nested_out\paired_seed_confirm")
PREV_DIR = Path(r"C:\Users\patri\.gemini\antigravity\scratch\bg_nested_out\adamw_noninv_bpd")
ARCHS = ("direct", "a2", "a2_vsi")
ARMS = ("uniform_base", "traj_all")
ALL_SEEDS = (20261223, 20261225, 20261226, 20261227, 20261228)


def summarize_n5(all_rows: dict[tuple[str, str, int], dict[str, Any]]) -> dict[str, Any]:
    """Compute exact seed-level paired means, stds, and win counts across completed seeds."""
    summary: dict[str, Any] = {"schema": "bg_nested.paired_seed_summary.v1", "cells_present": len(all_rows), "by_arch_arm": {}, "contrasts": {}}

    def extract(r: dict[str, Any]) -> dict[str, float]:
        bd = r["bpd_dev_select"]
        fam = bd["greedy"]["by_family_em"]
        fg = bd.get("floodgates_readonly", {}).get("strata", {}).get("non_arithmetic", {}).get("mean_cross_visit_cos", float("nan"))
        return {
            "em": float(bd["greedy"]["exact_match"]),
            "schema": float(bd["greedy"]["json_schema_validity"]),
            "fc_acc": float(bd["forced_choice_acc"]),
            "dec_nll": float(bd["decision_answer_only_nll"]),
            "margin": float(bd["pref_margin_mean"]),
            "strict_json_em": float(fam["strict_json_selection"]),
            "dep_graph_em": float(fam["dependency_graph_reasoning"]),
            "state_em": float(fam["state_tracking_counterfactual"]),
            "stale_em": float(fam["evidence_staleness_custody"]),
            "alloc_em": float(fam["allocation_feasibility"]),
            "ret_cd": float(r["retention_cooldown"]["nats_per_byte"]),
            "dp_nB": float(r["retention_dev_panel"]["overall_nats_per_byte"]),
            "blimp": float(r["babylm"]["blimp"]["acc"]),
            "proc_fc": float(r["procedural_state"]["forced_choice_acc"]),
            "dev_gb_triple": float(r["dev_gb"]["strict_triple_acc"]),
            "fg_cos": float(fg),
        }

    metrics = list(next(iter(all_rows.values())) and extract(next(iter(all_rows.values()))).keys()) if all_rows else []
    for a in ARCHS:
        for c in ARMS:
            vals = [extract(all_rows[(a, c, s)]) for s in ALL_SEEDS if (a, c, s) in all_rows]
            if not vals:
                continue
            summary["by_arch_arm"][f"{a}__{c}"] = {
                "n_seeds": len(vals),
                "mean": {m: round(float(np.mean([v[m] for v in vals])), 5) for m in metrics},
                "std": {m: round(float(np.std([v[m] for v in vals], ddof=1)), 5) if len(vals) > 1 else 0.0 for m in metrics},
            }

    contrast_defs = [
        ("a2_minus_direct__uniform", ("a2", "uniform_base"), ("direct", "uniform_base")),
        ("a2_minus_direct__traj_all", ("a2", "traj_all"), ("direct", "traj_all")),
        ("a2_vsi_minus_a2__uniform", ("a2_vsi", "uniform_base"), ("a2", "uniform_base")),
        ("a2_vsi_minus_a2__traj_all", ("a2_vsi", "traj_all"), ("a2", "traj_all")),
        ("traj_all_minus_uniform__direct", ("direct", "traj_all"), ("direct", "uniform_base")),
        ("traj_all_minus_uniform__a2", ("a2", "traj_all"), ("a2", "uniform_base")),
        ("traj_all_minus_uniform__a2_vsi", ("a2_vsi", "traj_all"), ("a2_vsi", "uniform_base")),
    ]
    for cname, (a1, c1), (a2, c2) in contrast_defs:
        shared_seeds = [s for s in ALL_SEEDS if (a1, c1, s) in all_rows and (a2, c2, s) in all_rows]
        if not shared_seeds:
            continue
        diffs = {
            m: [extract(all_rows[(a1, c1, s)])[m] - extract(all_rows[(a2, c2, s)])[m] for s in shared_seeds]
            for m in metrics
        }
        summary["contrasts"][cname] = {
            "n_paired_seeds": len(shared_seeds),
            "seeds": shared_seeds,
            "mean_diff": {m: round(float(np.mean(vs)), 5) for m, vs in diffs.items()},
            "std_diff": {m: round(float(np.std(vs, ddof=1)), 5) if len(vs) > 1 else 0.0 for m, vs in diffs.items()},
            "wins_pos": {m: sum(1 for x in vs if x > 0) for m, vs in diffs.items()},
            "wins_neg": {m: sum(1 for x in vs if x < 0) for m, vs in diffs.items()},
        }
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--direct-dir", type=Path, default=ninv.DIRECT_DIR, help="Directory holding Direct llama24/ (config.json, model.safetensors, tokenizer.json)")
    p.add_argument("--a2-dir", type=Path, default=ninv.A2_DIR)
    p.add_argument("--archs", default="direct,a2,a2_vsi", help="Comma-separated subset of direct,a2,a2_vsi")
    p.add_argument("--seeds", default="20261225,20261226,20261227,20261228")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=8)
    args = p.parse_args()

    run_archs = tuple(a.strip() for a in args.archs.split(",") if a.strip())
    # Point run_adamw_noninv_bpd DIRECT_DIR / A2_DIR cleanly to supplied local dirs
    ninv.DIRECT_DIR = args.direct_dir
    ninv.A2_DIR = args.a2_dir
    if "direct" in run_archs:
        assert (args.direct_dir / "model.safetensors").is_file(), f"Missing {args.direct_dir / 'model.safetensors'}"
    if "a2" in run_archs or "a2_vsi" in run_archs:
        assert (args.a2_dir / "model.safetensors").is_file(), f"Missing {args.a2_dir / 'model.safetensors'}"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0")
    tok_src = args.direct_dir if (args.direct_dir / "tokenizer.json").is_file() else args.a2_dir
    tok = PreTrainedTokenizerFast(tokenizer_file=str(tok_src / "tokenizer.json"))
    fit_items = generate_bg_split("bg_fit_atlas", allow_sealed=False, items_per_family=1)
    dev_items = generate_bg_split("bg_dev_select", allow_sealed=False, items_per_family=1)

    fresh_seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    unif_lr = {b: 1.0 for b in range(14)}
    unif_rk = {b: 24 for b in range(14)}
    all_core = list(range(1, 11))

    # Load existing seed 20261223 baseline rows cleanly (including Direct if present)
    all_rows: dict[tuple[str, str, int], dict[str, Any]] = {}
    for a in ARCHS:
        for c in ARMS:
            prev_p = PREV_DIR / f"{a}_{c}_s20261223.json"
            if prev_p.is_file():
                all_rows[(a, c, 20261223)] = json.loads(prev_p.read_text(encoding="utf-8"))

    print(f"=== PAIRED-SEED CONFIRMATION | loaded_prev={len(all_rows)}/6 | fresh_seeds={fresh_seeds} | archs={run_archs} | arms={ARMS} ===", flush=True)
    print("Seals intact: bg_confirm_local SEALED, GRPO NOT launched.", flush=True)

    # Run seed-major so every completed seed immediately strengthens paired contrasts!
    for seed in fresh_seeds:
        for arch in run_archs:
            for arm in ARMS:
                out_p = OUT_DIR / f"{arch}_{arm}_s{seed}.json"
                if out_p.is_file():
                    print(f"  [skip] {out_p.name}", flush=True)
                    all_rows[(arch, arm, seed)] = json.loads(out_p.read_text(encoding="utf-8"))
                    continue
                tb = all_core if arm == "traj_all" else []
                res = ninv.run_cell(
                    arch, arm, unif_lr, unif_rk, tb,
                    fit_items, dev_items, tok, dev,
                    epochs=args.epochs, batch_size=args.batch_size, seed=seed,
                    eval_babylm=True,
                )
                out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
                all_rows[(arch, arm, seed)] = res
                # Periodically dump rolling summary so progress is always safe on disk
                (OUT_DIR / "summary_paired_n5.json").write_text(json.dumps(summarize_n5(all_rows), indent=2), encoding="utf-8")
                gc.collect()
                torch.cuda.empty_cache()

    summ = summarize_n5(all_rows)
    (OUT_DIR / "summary_paired_n5.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print(f"\nDONE! Saved {OUT_DIR / 'summary_paired_n5.json'} ({summ['cells_present']} total cells)", flush=True)
    for cname, cv in summ["contrasts"].items():
        md = cv["mean_diff"]
        wp = cv["wins_pos"]
        wn = cv["wins_neg"]
        print(
            f"  [{cname} n={cv['n_paired_seeds']}] "
            f"Δem={md['em']:+.4f} ({wp['em']}/{wn['em']})  "
            f"Δstrict_json={md['strict_json_em']:+.4f} ({wp['strict_json_em']}/{wn['strict_json_em']})  "
            f"Δfc={md['fc_acc']:+.4f} ({wp['fc_acc']}/{wn['fc_acc']})  "
            f"Δdp={md['dp_nB']:+.4f} ({wn['dp_nB']}/{wp['dp_nB']})  "
            f"Δblimp={md['blimp']:+.4f} ({wp['blimp']}/{wn['blimp']})",
            flush=True,
        )


if __name__ == "__main__":
    main()
