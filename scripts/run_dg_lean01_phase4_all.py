"""Unified Fast Phase 4 Evaluator: 18-Arm OOD Transfer, 3-Seed Fable Falsifiers, and Native Lean 4.19.0 Kernel Replay."""
from __future__ import annotations

import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch

from datagoblin.training_gym.lean_foundry_corpus import SCHEMA, read, write
from datagoblin.training_gym.lean_foundry_model import ProofTransformer, evaluate, load_pack
from datagoblin.training_gym.lean_foundry_search import evaluate_search

FABLE_CONTRAST_ARMS = [
    "mlp_bag",
    "flat",
    "tied",
    "untied",
    "reread",
    "coprime",
    "value_aux",
    "shuffled_aux",
    "cont_sufficient",
    "typed_workspace",
]


def pearson_corr(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return (num / (dx * dy)) if (dx > 0 and dy > 0) else None


@torch.no_grad()
def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=Path("runs/dg_lean01_neon"))
    ap.add_argument("--lean-exe", type=Path, required=True)
    args = ap.parse_args()

    t_start = time.monotonic()
    torch.set_num_threads(4)

    base = args.base
    pack = base / "pack"
    pilot_dir = base / "pilot_18arm"
    tour_dir = pilot_dir / "tournament"
    s3_dir = base / "fable_falsifiers" / "seed211"
    lean_exe = args.lean_exe

    proto = read(tour_dir / "protocol.json")
    report = read(tour_dir / "report.json")
    m = read(pack / "manifest.json")

    # Load all held-out splits once (128 rows per split -> ~256-384 paired evaluations across 2-3 seeds)
    ood_splits = ["test_id", "test_depth", "test_family", "test_dep", "test_mirror_id", "test_mirror_deep", "test", "test_file"]
    loaded = {}
    split_counts = {}
    for s in ood_splits:
        if s in m["files"]:
            items, cnt = load_pack(pack, s, 128, proto["max_tokens"], proto["max_actions"], 313)
            loaded[s] = items
            split_counts[s] = cnt
    print(f"Loaded {len(loaded)} held-out splits in {time.monotonic() - t_start:.1f}s", flush=True)

    # 1. Evaluate all 36 (18 arms x 2 seeds) + 10 (seed 211) = 46 checkpoints in ONE pass
    all_ckpts: list[tuple[str, int, Path]] = []
    for rd in (tour_dir, s3_dir):
        for p in sorted(rd.glob("*.pt")):
            arm, s_str = p.stem.rsplit("-", 1)
            all_ckpts.append((arm, int(s_str), p))

    ood_per_cell = []
    ood_agg = defaultdict(lambda: defaultdict(list))
    falsifier_per_arm_seed = defaultdict(dict)
    depths_sweep = (1, 2, 3, 4, 5, 6, 8)

    for idx, (arm, seed, ckpt) in enumerate(all_ckpts, 1):
        t0 = time.monotonic()
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        model = ProofTransformer(state["recipe"], proto["width"], proto["slots"], proto["max_tokens"])
        model.load_state_dict(state["state_dict"])
        model.eval()

        is_single = arm in {"flat", "mlp_bag"}
        k_std = 1 if is_single else 4
        cell_scores = {}

        # Standard OOD splits for seeds 137, 163 (and also reused for Fable falsifiers!)
        for s in ("test_id", "test_family", "test_dep", "test_mirror_id", "test", "test_file"):
            if s not in loaded:
                continue
            ev, _ = evaluate(model, loaded[s], k_std, batch_size=32)
            cell_scores[s] = {
                "top1_all": round(ev["top1_all"], 4) if ev["top1_all"] is not None else None,
                "top1_given_pos": round(ev["top1_given_positive"], 4) if ev["top1_given_positive"] is not None else None,
                "cond_regret": round(ev["conditional_ranking_regret"], 4) if ev["conditional_ranking_regret"] is not None else None,
                "pool_coverage": round(ev["candidate_pool_coverage"], 4) if ev["candidate_pool_coverage"] is not None else None,
                "rows": ev["rows"],
            }
            if seed in (137, 163) and ev["top1_all"] is not None:
                ood_agg[arm][s].append(ev["top1_all"])

        # test_depth & test_mirror_deep: full loop sweep for Fable contrast arms, K=4 & K=8 for others
        if arm in FABLE_CONTRAST_ARMS:
            md_by_k, md_hits = {}, {}
            td_by_k = {}
            xs_ind, ys_acc = [], []
            if is_single:
                ev_md, h_md = evaluate(model, loaded["test_mirror_deep"], 1, batch_size=32)
                ev_td, _ = evaluate(model, loaded["test_depth"], 1, batch_size=32)
                for k in depths_sweep:
                    md_by_k[str(k)] = {
                        "top1_all": round(ev_md["top1_all"], 4),
                        "top1_given_pos": round(ev_md["top1_given_positive"], 4),
                        "cond_regret": round(ev_md["conditional_ranking_regret"], 4) if ev_md["conditional_ranking_regret"] is not None else None,
                    }
                    md_hits[k] = h_md
                    td_by_k[str(k)] = round(ev_td["top1_all"], 4)
                    for d_str, info in (ev_td.get("by_depth") or {}).items():
                        xs_ind.append(1.0 if k >= math.ceil(int(d_str) / 2.0) else 0.0)
                        ys_acc.append(float(info["top1_all"]))
            else:
                for k in depths_sweep:
                    ev_md, h_md = evaluate(model, loaded["test_mirror_deep"], k, batch_size=32)
                    ev_td, _ = evaluate(model, loaded["test_depth"], k, batch_size=32)
                    md_by_k[str(k)] = {
                        "top1_all": round(ev_md["top1_all"], 4),
                        "top1_given_pos": round(ev_md["top1_given_positive"], 4),
                        "cond_regret": round(ev_md["conditional_ranking_regret"], 4) if ev_md["conditional_ranking_regret"] is not None else None,
                    }
                    md_hits[k] = h_md
                    td_by_k[str(k)] = round(ev_td["top1_all"], 4)
                    for d_str, info in (ev_td.get("by_depth") or {}).items():
                        xs_ind.append(1.0 if k >= math.ceil(int(d_str) / 2.0) else 0.0)
                        ys_acc.append(float(info["top1_all"]))

            c2w_48 = w2c_48 = pos_48 = 0
            for (h4, ok4), (h8, ok8) in zip(md_hits[4], md_hits[8]):
                if not h4:
                    continue
                pos_48 += 1
                if ok4 and not ok8:
                    c2w_48 += 1
                elif (not ok4) and ok8:
                    w2c_48 += 1
            comb = md_by_k["8"]["top1_all"] - 0.5 * (md_by_k["5"]["top1_all"] + md_by_k["6"]["top1_all"])
            rti = pearson_corr(xs_ind, ys_acc)

            falsifier_per_arm_seed[arm][str(seed)] = {
                "mirror_deep_by_K": md_by_k,
                "mirror_deep_comb_K8_minus_K56": round(comb, 4),
                "mirror_deep_c2w_4_to_8": round(c2w_48 / pos_48, 4) if pos_48 else None,
                "mirror_deep_w2c_4_to_8": round(w2c_48 / pos_48, 4) if pos_48 else None,
                "mirror_id_K4": cell_scores["test_mirror_id"]["top1_all"],
                "test_depth_by_K": td_by_k,
                "radius_tracking_index_test_depth": round(rti, 4) if rti is not None else None,
                "test_family_K4": cell_scores["test_family"]["top1_all"],
                "test_dep_K4": cell_scores["test_dep"]["top1_all"],
                "mathlib_test_file_K4_top1_given_pos": cell_scores["test_file"]["top1_given_pos"],
                "mathlib_test_file_pool_coverage": cell_scores["test_file"]["pool_coverage"],
            }
            cell_scores["test_mirror_deep"] = md_by_k["4"]
            cell_scores["test_depth"] = {"top1_all": td_by_k["4"]}
            cell_scores["test_depth_loops8"] = {"top1_all": td_by_k["8"]}
        else:
            ev_md, _ = evaluate(model, loaded["test_mirror_deep"], k_std, batch_size=32)
            ev_td, _ = evaluate(model, loaded["test_depth"], k_std, batch_size=32)
            ev_td8, _ = evaluate(model, loaded["test_depth"], 8, batch_size=32)
            cell_scores["test_mirror_deep"] = {
                "top1_all": round(ev_md["top1_all"], 4),
                "cond_regret": round(ev_md["conditional_ranking_regret"], 4) if ev_md["conditional_ranking_regret"] is not None else None,
            }
            cell_scores["test_depth"] = {"top1_all": round(ev_td["top1_all"], 4)}
            cell_scores["test_depth_loops8"] = {"top1_all": round(ev_td8["top1_all"], 4)}

        if seed in (137, 163):
            ood_agg[arm]["test_mirror_deep"].append(cell_scores["test_mirror_deep"]["top1_all"])
            ood_agg[arm]["test_depth"].append(cell_scores["test_depth"]["top1_all"])
            ood_agg[arm]["test_depth_loops8"].append(cell_scores["test_depth_loops8"]["top1_all"])
            ood_per_cell.append({"arm": arm, "seed": seed, "scores": cell_scores})

        print(f"[{idx}/{len(all_ckpts)}] {arm}-{seed} ({time.monotonic()-t0:.1f}s): depth={cell_scores['test_depth']['top1_all']} mirror_deep={cell_scores['test_mirror_deep']['top1_all']} bpd={cell_scores['test']['top1_all']}", flush=True)
        del model

    ood_means = {
        arm: {s: round(sum(vals) / len(vals), 4) for s, vals in sd.items() if vals}
        for arm, sd in sorted(ood_agg.items())
    }
    ood_out = pilot_dir / "ood_eval.json"
    if ood_out.exists():
        ood_out.unlink()
    write(ood_out, {
        "schema": SCHEMA,
        "scope": "independent held-out OOD, family transfer, misleading-premise mirror, BPD-LG-02, and Mathlib evaluation across all 18 arms",
        "pack_manifest_sha256": proto["pack_manifest_sha256"],
        "split_counts": split_counts,
        "arm_mean_top1_all": ood_means,
        "per_cell": ood_per_cell,
    })

    # Aggregate 3-seed Fable falsifiers
    arm_agg = {}
    for arm, seed_map in sorted(falsifier_per_arm_seed.items()):
        seeds_sorted = sorted(seed_map.keys())
        k_means, k_sds = {}, {}
        for k in ("1", "2", "3", "4", "5", "6", "8"):
            vals = [seed_map[s]["mirror_deep_by_K"][k]["top1_all"] for s in seeds_sorted]
            k_means[k] = round(statistics.mean(vals), 4)
            k_sds[k] = round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0
        combs = [seed_map[s]["mirror_deep_comb_K8_minus_K56"] for s in seeds_sorted]
        c2ws = [seed_map[s]["mirror_deep_c2w_4_to_8"] for s in seeds_sorted if seed_map[s]["mirror_deep_c2w_4_to_8"] is not None]
        w2cs = [seed_map[s]["mirror_deep_w2c_4_to_8"] for s in seeds_sorted if seed_map[s]["mirror_deep_w2c_4_to_8"] is not None]
        rtis = [seed_map[s]["radius_tracking_index_test_depth"] for s in seeds_sorted if seed_map[s]["radius_tracking_index_test_depth"] is not None]
        arm_agg[arm] = {
            "seeds": seeds_sorted,
            "mirror_deep_mean_by_K": k_means,
            "mirror_deep_sd_by_K": k_sds,
            "mirror_deep_comb_mean": round(statistics.mean(combs), 4),
            "mirror_deep_c2w_4_to_8_mean": round(statistics.mean(c2ws), 4) if c2ws else None,
            "mirror_deep_w2c_4_to_8_mean": round(statistics.mean(w2cs), 4) if w2cs else None,
            "mirror_id_K4_mean": round(statistics.mean(seed_map[s]["mirror_id_K4"] for s in seeds_sorted), 4),
            "test_depth_K4_mean": round(statistics.mean(seed_map[s]["test_depth_by_K"]["4"] for s in seeds_sorted), 4),
            "test_depth_K8_mean": round(statistics.mean(seed_map[s]["test_depth_by_K"]["8"] for s in seeds_sorted), 4),
            "radius_tracking_index_mean": round(statistics.mean(rtis), 4) if rtis else None,
            "test_family_K4_mean": round(statistics.mean(seed_map[s]["test_family_K4"] for s in seeds_sorted), 4),
            "test_dep_K4_mean": round(statistics.mean(seed_map[s]["test_dep_K4"] for s in seeds_sorted), 4),
        }

    def paired_diff(a: str, b: str, k: str = "4"):
        common = sorted(set(falsifier_per_arm_seed.get(a, {})) & set(falsifier_per_arm_seed.get(b, {})))
        if not common:
            return None
        diffs = [falsifier_per_arm_seed[a][s]["mirror_deep_by_K"][k]["top1_all"] - falsifier_per_arm_seed[b][s]["mirror_deep_by_K"][k]["top1_all"] for s in common]
        return {"seeds": common, "per_seed": [round(x, 4) for x in diffs], "mean": round(statistics.mean(diffs), 4)}

    contrasts = {
        "coprime_minus_reread_K3": paired_diff("coprime", "reread", "3"),
        "coprime_minus_reread_K4": paired_diff("coprime", "reread", "4"),
        "coprime_minus_reread_K5": paired_diff("coprime", "reread", "5"),
        "coprime_minus_reread_K6": paired_diff("coprime", "reread", "6"),
        "coprime_minus_reread_K8": paired_diff("coprime", "reread", "8"),
        "value_aux_minus_shuffled_aux_K4": paired_diff("value_aux", "shuffled_aux", "4"),
        "cont_sufficient_minus_coprime_K4": paired_diff("cont_sufficient", "coprime", "4"),
        "typed_workspace_minus_coprime_K4": paired_diff("typed_workspace", "coprime", "4"),
        "untied_minus_coprime_K4": paired_diff("untied", "coprime", "4"),
        "coprime_minus_flat_K4": paired_diff("coprime", "flat", "4"),
    }

    fals_out = base / "fable_falsifiers" / "fable_falsifier_eval.json"
    if fals_out.exists():
        fals_out.unlink()
    write(fals_out, {
        "schema": SCHEMA,
        "scope": "3-seed paired evaluation of Phase 2 Fable frozen predictions and falsifiers (128 rows/split x 3 seeds)",
        "split_counts_and_truncation": split_counts,
        "arm_3seed_aggregates": arm_agg,
        "paired_contrasts_mirror_deep": contrasts,
        "per_arm_seed": dict(falsifier_per_arm_seed),
    })
    print(f"OOD + 3-SEED FALSIFIERS DONE in {time.monotonic() - t_start:.1f}s", flush=True)

    # 2. Native Lean 4.19.0 kernel-certified proof search on development, test_depth, and test_mirror_id
    search_reports = {}
    for split in ("development", "test_depth", "test_mirror_id"):
        t_s = time.monotonic()
        s_out = pilot_dir / f"search_{split}"
        sr = evaluate_search(
            pack, tour_dir, s_out,
            split=split, max_roots=12, seed=271, budget=48, loops=4, lean_exe=lean_exe,
        )
        search_reports[split] = sr
        print(f"SEARCH {split} DONE in {time.monotonic()-t_s:.1f}s: {len(sr['aggregates'])} policies, kernel_certified checks completed", flush=True)

    ss_out = pilot_dir / "search_summary.json"
    if ss_out.exists():
        ss_out.unlink()
    write(ss_out, {
        "schema": SCHEMA,
        "splits": {k: {"roots": v["roots"], "budget": v["budget"], "kernel_requested": v["kernel_requested"],
                       "lean_exe_sha256": v["lean_exe_sha256"], "aggregates": v["aggregates"]}
                   for k, v in search_reports.items()},
    })
    print(f"ALL PHASE 4 COMPLETE in {time.monotonic() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
