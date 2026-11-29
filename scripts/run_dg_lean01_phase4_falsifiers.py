"""Phase 4 Targeted Fable Falsifier & 3-Seed Mirror-Deep Loop-Sweep Evaluator.

Directly tests every frozen Phase 2 quantitative prediction and falsifier:
  1. Trains a 3rd paired seed (seed=211) on Fable's primary + secondary + control arms
     (mlp_bag, flat, tied, untied, reread, coprime, value_aux, shuffled_aux,
     cont_sufficient, typed_workspace) using identical protocol/hyperparameters.
  2. Runs full loop sweep K in {1, 2, 3, 4, 5, 6, 8} on test_mirror_deep and test_depth
     across all 3 paired seeds (137, 163, 211), computing:
       - Per-K top1_all, top1_given_positive, conditional_ranking_regret
       - Comb test: acc(K=8) - mean(acc(K=5), acc(K=6)) on mirror_deep
       - Exact c2w(4->8) and w2c(4->8) transitions on mirror_deep
       - Radius-tracking index: Pearson correlation across (d, K) cells between
         accuracy on test_depth and indicator I[K >= ceil(d/2)]
       - Paired arm contrasts with 3-seed means and across-seed standard deviations
       - Per-source pool coverage and truncation/oversize rates
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import torch

from datagoblin.training_gym.lean_foundry_corpus import SCHEMA, digest, read, sha_file, write
from datagoblin.training_gym.lean_foundry_model import (
    RECIPES,
    ProofTransformer,
    evaluate,
    load_pack,
    train_tournament,
)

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
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0 or dy == 0:
        return None
    return num / (dx * dy)


@torch.no_grad()
def evaluate_falsifiers(pack: Path, run_dirs: list[Path], out_path: Path, max_eval: int = 256) -> dict:
    torch.set_num_threads(4)
    proto = read(run_dirs[0] / "protocol.json")
    mirror_deep, md_counts = load_pack(pack, "test_mirror_deep", max_eval, proto["max_tokens"], proto["max_actions"], 401)
    mirror_id, mi_counts = load_pack(pack, "test_mirror_id", max_eval, proto["max_tokens"], proto["max_actions"], 402)
    test_depth, td_counts = load_pack(pack, "test_depth", max_eval, proto["max_tokens"], proto["max_actions"], 403)
    test_family, tf_counts = load_pack(pack, "test_family", max_eval, proto["max_tokens"], proto["max_actions"], 404)
    test_dep, tdep_counts = load_pack(pack, "test_dep", max_eval, proto["max_tokens"], proto["max_actions"], 405)
    test_file, mlib_counts = load_pack(pack, "test_file", max_eval, proto["max_tokens"], proto["max_actions"], 406)

    # Locate checkpoints for (arm, seed) across provided run_dirs
    ckpts: dict[tuple[str, int], Path] = {}
    for rd in run_dirs:
        for p in rd.glob("*.pt"):
            stem = p.stem
            arm, s_str = stem.rsplit("-", 1)
            if arm in FABLE_CONTRAST_ARMS:
                ckpts[(arm, int(s_str))] = p

    depths = (1, 2, 3, 4, 5, 6, 8)
    per_arm_seed = defaultdict(dict)

    for idx, ((arm, seed), ckpt) in enumerate(sorted(ckpts.items()), 1):
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        model = ProofTransformer(state["recipe"], proto["width"], proto["slots"], proto["max_tokens"])
        model.load_state_dict(state["state_dict"])
        model.eval()

        md_by_k = {}
        md_hits = {}
        if arm in {"flat", "mlp_bag"}:
            ev1, hits1 = evaluate(model, mirror_deep, 1, batch_size=32)
            for k in depths:
                md_by_k[str(k)] = {
                    "top1_all": round(ev1["top1_all"], 4),
                    "top1_given_pos": round(ev1["top1_given_positive"], 4),
                    "cond_regret": round(ev1["conditional_ranking_regret"], 4) if ev1["conditional_ranking_regret"] is not None else None,
                }
                md_hits[k] = hits1
        else:
            for k in depths:
                ev, hits = evaluate(model, mirror_deep, k, batch_size=32)
                md_by_k[str(k)] = {
                    "top1_all": round(ev["top1_all"], 4),
                    "top1_given_pos": round(ev["top1_given_positive"], 4),
                    "cond_regret": round(ev["conditional_ranking_regret"], 4) if ev["conditional_ranking_regret"] is not None else None,
                }
                md_hits[k] = hits

        # Direct 4 -> 8 c2w and w2c transitions on mirror_deep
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

        # Radius-tracking index on test_depth across (d, K) cells
        xs_ind = []
        ys_acc = []
        td_by_k = {}
        if arm in {"flat", "mlp_bag"}:
            ev_td1, _ = evaluate(model, test_depth, 1, batch_size=32)
            for k in depths:
                td_by_k[str(k)] = round(ev_td1["top1_all"], 4)
                for d_str, info in (ev_td1.get("by_depth") or {}).items():
                    xs_ind.append(1.0 if k >= math.ceil(int(d_str) / 2.0) else 0.0)
                    ys_acc.append(float(info["top1_all"]))
        else:
            for k in depths:
                ev_td, _ = evaluate(model, test_depth, k, batch_size=32)
                td_by_k[str(k)] = round(ev_td["top1_all"], 4)
                for d_str, info in (ev_td.get("by_depth") or {}).items():
                    xs_ind.append(1.0 if k >= math.ceil(int(d_str) / 2.0) else 0.0)
                    ys_acc.append(float(info["top1_all"]))
        rti = pearson_corr(xs_ind, ys_acc)

        k_eval = 1 if arm in {"flat", "mlp_bag"} else 4
        ev_mi, _ = evaluate(model, mirror_id, k_eval, batch_size=32)
        ev_tf, _ = evaluate(model, test_family, k_eval, batch_size=32)
        ev_tdep, _ = evaluate(model, test_dep, k_eval, batch_size=32)
        ev_mlib, _ = evaluate(model, test_file, k_eval, batch_size=32)

        per_arm_seed[arm][str(seed)] = {
            "mirror_deep_by_K": md_by_k,
            "mirror_deep_comb_K8_minus_K56": round(comb, 4),
            "mirror_deep_c2w_4_to_8": round(c2w_48 / pos_48, 4) if pos_48 else None,
            "mirror_deep_w2c_4_to_8": round(w2c_48 / pos_48, 4) if pos_48 else None,
            "mirror_id_K4": round(ev_mi["top1_all"], 4),
            "test_depth_by_K": td_by_k,
            "radius_tracking_index_test_depth": round(rti, 4) if rti is not None else None,
            "test_family_K4": round(ev_tf["top1_all"], 4),
            "test_dep_K4": round(ev_tdep["top1_all"], 4),
            "mathlib_test_file_K4_top1_given_pos": round(ev_mlib["top1_given_positive"], 4) if ev_mlib["top1_given_positive"] is not None else None,
            "mathlib_test_file_pool_coverage": round(ev_mlib["candidate_pool_coverage"], 4) if ev_mlib["candidate_pool_coverage"] is not None else None,
        }
        print(f"FALSIFIER EVAL [{idx}/{len(ckpts)}] {arm}-{seed}: mirror_deep_K4={md_by_k['4']['top1_all']} K8={md_by_k['8']['top1_all']} c2w48={per_arm_seed[arm][str(seed)]['mirror_deep_c2w_4_to_8']} comb={round(comb,4)}", flush=True)
        del model

    # 3-seed paired aggregates
    arm_agg = {}
    for arm, seed_map in per_arm_seed.items():
        seeds_sorted = sorted(seed_map.keys())
        k_means = {}
        k_sds = {}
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

    # Key paired contrasts
    def paired_diff(a: str, b: str, k: str = "4"):
        common = sorted(set(per_arm_seed.get(a, {})) & set(per_arm_seed.get(b, {})))
        if not common:
            return None
        diffs = [per_arm_seed[a][s]["mirror_deep_by_K"][k]["top1_all"] - per_arm_seed[b][s]["mirror_deep_by_K"][k]["top1_all"] for s in common]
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

    report = {
        "schema": SCHEMA,
        "scope": "3-seed paired evaluation of Phase 2 Fable frozen predictions and falsifiers",
        "split_counts_and_truncation": {
            "test_mirror_deep": md_counts,
            "test_mirror_id": mi_counts,
            "test_depth": td_counts,
            "test_family": tf_counts,
            "test_dep": tdep_counts,
            "test_file_mathlib": mlib_counts,
        },
        "arm_3seed_aggregates": arm_agg,
        "paired_contrasts_mirror_deep": contrasts,
        "per_arm_seed": dict(per_arm_seed),
    }
    write(out_path, report)
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--pilot-tournament-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--seed3", type=int, default=211)
    p.add_argument("--steps", type=int, default=120)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    s3_dir = args.out_dir / f"seed{args.seed3}"
    if not (s3_dir / "report.json").is_file():
        train_tournament(
            args.pack, s3_dir,
            arms=FABLE_CONTRAST_ARMS,
            seeds=[args.seed3],
            steps=args.steps,
            batch_size=8,
            width=64,
            slots=8,
            train_cap=4096,
            eval_cap=512,
            wall_seconds=1800,
        )
    res = evaluate_falsifiers(args.pack, [args.pilot_tournament_dir, s3_dir], args.out_dir / "fable_falsifier_eval.json")
    print(json.dumps({
        "paired_contrasts_mirror_deep": res["paired_contrasts_mirror_deep"],
        "arm_3seed_aggregates": {
            k: {
                "mirror_deep_K4": v["mirror_deep_mean_by_K"]["4"],
                "mirror_deep_K8": v["mirror_deep_mean_by_K"]["8"],
                "comb": v["mirror_deep_comb_mean"],
                "c2w_4_to_8": v["mirror_deep_c2w_4_to_8_mean"],
                "w2c_4_to_8": v["mirror_deep_w2c_4_to_8_mean"],
                "rti_test_depth": v["radius_tracking_index_mean"],
            }
            for k, v in res["arm_3seed_aggregates"].items()
        },
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
