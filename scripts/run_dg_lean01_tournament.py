"""DG-LEAN-01 Phase 3 & Phase 4: Matched 18-Arm Tournament, OOD Transfer, and Native Lean 4.19.0 Certification.

Runs CPU-first (0 GB GPU VRAM, single Torch thread, RSS watchdog) matched-seed
training across:
  - 9 canonical tournament arms (flat, tied, untied, reread, coprime,
    value_aux, shuffled_aux, answer_rlt, answer_damp)
  - 1 nonrecurrent neural baseline (mlp_bag)
  - 8 novel architectures (typed_workspace, dual_clock_hrm, plastic_memory,
    bpd_aux, cont_sufficient, learned_halt, hier_trm_ldt, adaptive_alloc)

Then performs independent Phase 4 evaluation across:
  - Public development depth sweep (1, 2, 3, 4, 5, 6, 8) + correct-to-wrong transitions
  - Fresh held-out OOD/transfer splits (test_depth, test_family, test_dep,
    test_mirror_id, test_mirror_deep, test [BPD-LG-02], test_file [Mathlib])
  - Archived proof-graph replay vs actual native Lean 4.19.0 standalone kernel
    certification with strict empty-axiom audits and strong symbolic baselines.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import torch

from datagoblin.training_gym.lean_foundry_corpus import SCHEMA, digest, read, sha_file, write
from datagoblin.training_gym.lean_foundry_model import (
    CANONICAL_NINE_ARMS,
    NOVEL_ARCHITECTURE_ARMS,
    RECIPES,
    ProofTransformer,
    compute_visit_transitions,
    evaluate,
    load_pack,
    train_tournament,
)
from datagoblin.training_gym.lean_foundry_search import evaluate_search


def aggregate_tournament_results(report: dict) -> dict:
    """Aggregate matched-seed metrics per arm for clean reporting and Phase 5 handoff."""
    by_arm = defaultdict(list)
    for r in report["results"]:
        if r.get("status") == "completed":
            by_arm[r["arm"]].append(r)

    summary = {}
    for arm, cells in by_arm.items():
        n = len(cells)
        d4 = [c["depth_curve"]["4"] for c in cells]
        d1 = [c["depth_curve"]["1"] for c in cells]
        d8 = [c["depth_curve"]["8"] for c in cells]
        c2w_rates = []
        w2c_rates = []
        for c in cells:
            for tr in (c.get("visit_transitions") or {}).values():
                if tr.get("c2w_rate") is not None:
                    c2w_rates.append(tr["c2w_rate"])
                    w2c_rates.append(tr["w2c_rate"])
        regrets = [x["conditional_ranking_regret"] for x in d4 if x.get("conditional_ranking_regret") is not None]
        summary[arm] = {
            "seeds_completed": n,
            "unique_parameters": cells[0]["unique_parameters"],
            "mean_visit_examples": round(sum(c["visit_examples"] for c in cells) / n, 1),
            "mean_lexical_positions": round(sum(c["lexical_input_positions"] for c in cells) / n, 1),
            "mean_estimated_train_flops": round(sum(c["estimated_train_flops"] for c in cells) / n, 1),
            "max_peak_rss_mb": max(c["peak_rss_mb"] for c in cells),
            "mean_wall_seconds": round(sum(c["wall_seconds"] for c in cells) / n, 2),
            "dev_d1_top1_all": round(sum(x["top1_all"] for x in d1) / n, 4),
            "dev_d4_top1_all": round(sum(x["top1_all"] for x in d4) / n, 4),
            "dev_d4_top1_given_pos": round(sum(x["top1_given_positive"] for x in d4) / n, 4),
            "dev_d4_root_macro_top1": round(sum(x["root_macro_top1"] for x in d4) / n, 4),
            "dev_d4_pool_coverage": round(sum(x["candidate_pool_coverage"] for x in d4) / n, 4),
            "dev_d4_cond_regret": round(sum(regrets) / len(regrets), 4) if regrets else None,
            "dev_d8_top1_all": round(sum(x["top1_all"] for x in d8) / n, 4),
            "depth_transfer_d8_minus_d4": round(
                (sum(x["top1_all"] for x in d8) - sum(x["top1_all"] for x in d4)) / n, 4
            ),
            "mean_step_c2w_rate": round(sum(c2w_rates) / len(c2w_rates), 4) if c2w_rates else None,
            "mean_step_w2c_rate": round(sum(w2c_rates) / len(w2c_rates), 4) if w2c_rates else None,
            "learning_eff_top1_per_100k_pos": round(
                sum(c["learning_efficiency_top1_per_100k_pos"] for c in cells if c["learning_efficiency_top1_per_100k_pos"] is not None) / n, 5
            ),
            "final_train_loss": round(sum(c["loss_history"][-1]["loss"] for c in cells) / n, 4),
        }
    return summary


@torch.no_grad()
def evaluate_ood_splits(pack: Path, run_dir: Path, out_path: Path, *, max_eval_per_split: int = 256, loops: int = 4) -> dict:
    """Evaluate all completed checkpoints on fresh held-out OOD, family, mirror, Mathlib, and BPD splits."""
    torch.set_num_threads(1)
    proto = read(run_dir / "protocol.json")
    report = read(run_dir / "report.json")
    m = read(pack / "manifest.json")

    ood_splits = [
        s for s in ("test_id", "test_depth", "test_family", "test_dep", "test_mirror_id", "test_mirror_deep", "test", "test_file")
        if s in m["files"]
    ]
    loaded_splits = {}
    split_counts = {}
    for s in ood_splits:
        items, cnt = load_pack(pack, s, max_eval_per_split, proto["max_tokens"], proto["max_actions"], 313)
        if items:
            loaded_splits[s] = items
            split_counts[s] = cnt

    per_cell = []
    agg = defaultdict(lambda: defaultdict(list))
    for cell in report["results"]:
        if cell.get("status") != "completed":
            continue
        arm = cell["arm"]
        seed = cell["seed"]
        ckpt = run_dir / f"{arm}-{seed}.pt"
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        model = ProofTransformer(state["recipe"], proto["width"], proto["slots"], proto["max_tokens"])
        model.load_state_dict(state["state_dict"])
        model.eval()
        cell_scores = {}
        for s, items in loaded_splits.items():
            # Evaluate depth-OOD at both loops=4 and loops=8 to test recurrent extrapolation
            eval_loops = 1 if arm in {"flat", "mlp_bag"} else loops
            ev, _ = evaluate(model, items, eval_loops, batch_size=16)
            cell_scores[s] = {
                "top1_all": round(ev["top1_all"], 4) if ev["top1_all"] is not None else None,
                "top1_given_pos": round(ev["top1_given_positive"], 4) if ev["top1_given_positive"] is not None else None,
                "cond_regret": round(ev["conditional_ranking_regret"], 4) if ev["conditional_ranking_regret"] is not None else None,
                "root_macro_top1": round(ev["root_macro_top1"], 4) if ev["root_macro_top1"] is not None else None,
                "pool_coverage": round(ev["candidate_pool_coverage"], 4) if ev["candidate_pool_coverage"] is not None else None,
                "rows": ev["rows"],
            }
            if ev["top1_all"] is not None:
                agg[arm][s].append(ev["top1_all"])
            if s == "test_depth" and arm not in {"flat", "mlp_bag"}:
                ev8, _ = evaluate(model, items, 8, batch_size=16)
                cell_scores["test_depth_loops8"] = {
                    "top1_all": round(ev8["top1_all"], 4) if ev8["top1_all"] is not None else None,
                    "cond_regret": round(ev8["conditional_ranking_regret"], 4) if ev8["conditional_ranking_regret"] is not None else None,
                }
                if ev8["top1_all"] is not None:
                    agg[arm]["test_depth_loops8"].append(ev8["top1_all"])
        per_cell.append({"arm": arm, "seed": seed, "scores": cell_scores})
        del model

    arm_means = {
        arm: {s: round(sum(vals) / len(vals), 4) for s, vals in split_dict.items() if vals}
        for arm, split_dict in agg.items()
    }
    res = {
        "schema": SCHEMA,
        "scope": "independent held-out OOD, family transfer, misleading-premise mirror, BPD-LG-02, and Mathlib evaluation; never used for model selection",
        "pack_manifest_sha256": proto["pack_manifest_sha256"],
        "split_counts": split_counts,
        "arm_mean_top1_all": arm_means,
        "per_cell": per_cell,
    }
    write(out_path, res)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--lean-exe", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[137, 163])
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--slots", type=int, default=8)
    p.add_argument("--train-cap", type=int, default=4096)
    p.add_argument("--eval-cap", type=int, default=512)
    p.add_argument("--wall-seconds", type=int, default=3600)
    p.add_argument("--search-roots", type=int, default=16)
    args = p.parse_args()

    all_arms = ["mlp_bag", *CANONICAL_NINE_ARMS, *NOVEL_ARCHITECTURE_ARMS]
    run_dir = args.out / "tournament"
    t0 = time.monotonic()
    report = train_tournament(
        args.pack, run_dir,
        arms=all_arms,
        seeds=args.seeds,
        steps=args.steps,
        batch_size=args.batch_size,
        width=args.width,
        slots=args.slots,
        train_cap=args.train_cap,
        eval_cap=args.eval_cap,
        wall_seconds=args.wall_seconds,
    )
    t_train = round(time.monotonic() - t0, 2)
    agg = aggregate_tournament_results(report)
    write(args.out / "tournament_summary.json", {
        "schema": SCHEMA,
        "train_wall_seconds": t_train,
        "planned_cells": report["planned_cells"],
        "completed_cells": report["completed_cells"],
        "arms": agg,
    })
    print(f"TOURNAMENT DONE: {report['completed_cells']}/{report['planned_cells']} in {t_train}s", flush=True)

    # Independent OOD & transfer evaluation
    ood = evaluate_ood_splits(args.pack, run_dir, args.out / "ood_eval.json", max_eval_per_split=256, loops=4)
    print("OOD EVAL DONE", flush=True)

    # Native Lean 4.19.0 kernel-certified proof search on development, test_depth (OOD), and test_mirror_id
    search_reports = {}
    for split in ("development", "test_depth", "test_mirror_id"):
        s_out = args.out / f"search_{split}"
        sr = evaluate_search(
            args.pack, run_dir, s_out,
            split=split, max_roots=args.search_roots, seed=271, budget=48, loops=4, lean_exe=args.lean_exe,
        )
        search_reports[split] = sr
        print(f"SEARCH {split} DONE: {len(sr['aggregates'])} policies evaluated with native Lean 4.19.0", flush=True)

    write(args.out / "search_summary.json", {
        "schema": SCHEMA,
        "splits": {k: {"roots": v["roots"], "budget": v["budget"], "kernel_requested": v["kernel_requested"],
                       "lean_exe_sha256": v["lean_exe_sha256"], "aggregates": v["aggregates"]}
                   for k, v in search_reports.items()},
    })
    print("ALL PHASE 3 & 4 COMPLETE", flush=True)


if __name__ == "__main__":
    main()
