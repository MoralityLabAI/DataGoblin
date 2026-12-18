"""Track 3B: Pareto Frontier, AR x Diffusion Disagreement Harvester & Zero-VRAM NPU Convergence-Router Dyad.

Ingests Track 3A partial benchmark receipts (huginn_npu, basil_npu, aleph_gpu) and emits:
  1. triad_public_benchmarks.json (unified SHA-256 pinned receipt)
  2. compute_frontier.csv + triad_pareto_frontier.png / .svg
  3. PUBLIC_TRIAD_TABLE.md (complete Suite A/B/C comparison table + OpenBookQA open-closed delta)
  4. ar_vs_diff_disagreement_pack.jsonl (short verified AR vs Diffusion disagreement traces for Aleph-A-1B 11B+)
  5. dyad_router_eval.json (strict 50/50 cal/holdout Zero-VRAM tau_lock NPU convergence-router dyad eval)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ALL_BENCHES = [
    "GSM8K",
    "MATH-500",
    "MBPP",
    "HumanEval",
    "ARC-Challenge",
    "MMLU-Pro-STEM",
    "GPQA-Diamond",
    "OpenBookQA-Closed",
    "OpenBookQA-Open",
    "varchain",
    "boolean_repair",
]


def _mean_suite(bmap: Dict[str, Any], names: List[str]) -> float:
    vals = [bmap[n]["accuracy"] for n in names if n in bmap]
    return round(float(np.mean(vals)), 4) if vals else 0.0


def _mean_tps(bmap: Dict[str, Any], names: List[str]) -> float:
    vals = [bmap[n]["decode_tps"] for n in names if n in bmap and bmap[n].get("decode_tps", 0) > 0]
    return round(float(np.mean(vals)), 2) if vals else 0.0


def build_all(args: argparse.Namespace) -> None:
    merged_arms: Dict[str, Any] = {}
    for p in args.inputs:
        data = json.loads(p.read_text(encoding="utf-8"))
        merged_arms.update(data["arms"])

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Compute Frontier CSV rows
    frontier_rows: List[Dict[str, Any]] = []
    suite_a = ["GSM8K", "MATH-500", "MBPP", "HumanEval"]
    suite_b = ["ARC-Challenge", "MMLU-Pro-STEM", "GPQA-Diamond", "OpenBookQA-Closed", "OpenBookQA-Open"]
    suite_c = ["varchain", "boolean_repair"]

    for arm_key, arm in sorted(merged_arms.items()):
        bm = arm["benchmarks"]
        row = {
            "arm": arm_key,
            "model": arm["model"],
            "pretrain_tokens_b": arm["pretrain_tokens_b"],
            "pretrain_flops": arm["pretrain_flops"],
            "active_gflops_per_tok": arm["active_gflops_per_tok"],
            "suite_a_acc": _mean_suite(bm, suite_a),
            "suite_b_acc": _mean_suite(bm, suite_b),
            "suite_c_acc": _mean_suite(bm, suite_c),
            "overall_acc": _mean_suite(bm, ALL_BENCHES),
            "openbookqa_delta": arm.get("openbookqa_open_minus_closed", 0.0),
            "mean_gen_tps": _mean_tps(bm, suite_a + suite_c),
        }
        for b in ALL_BENCHES:
            row[b] = bm[b]["accuracy"] if b in bm else None
        frontier_rows.append(row)

    csv_path = out_dir / "compute_frontier.csv"
    fieldnames = [
        "arm", "model", "pretrain_tokens_b", "pretrain_flops", "active_gflops_per_tok",
        "suite_a_acc", "suite_b_acc", "suite_c_acc", "overall_acc", "openbookqa_delta", "mean_gen_tps",
    ] + ALL_BENCHES
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in frontier_rows:
            w.writerow(r)

    # 2. Plot 3-panel Pareto Frontier (Tokens, FLOPs, Tok/s)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=160)
    colors = {"Huginn": "#2563eb", "basil": "#16a34a", "Aleph": "#dc2626"}
    for r in frontier_rows:
        m = r["model"]
        c = colors["Huginn"] if "Huginn" in m else (colors["basil"] if "basil" in m.lower() else colors["Aleph"])
        lbl = r["arm"].replace("_nothink", "").replace("huginn_0125_npu_", "Huginn-").replace("basil_1b_", "Basil-").replace("aleph_a_1b_s90_", "Aleph-")
        acc_pct = r["overall_acc"] * 100.0
        axes[0].scatter(r["pretrain_tokens_b"], acc_pct, color=c, s=55, alpha=0.88)
        axes[0].annotate(lbl, (r["pretrain_tokens_b"], acc_pct), fontsize=6.5, xytext=(4, 3), textcoords="offset points")
        axes[1].scatter(r["pretrain_flops"], acc_pct, color=c, s=55, alpha=0.88)
        axes[1].annotate(lbl, (r["pretrain_flops"], acc_pct), fontsize=6.5, xytext=(4, 3), textcoords="offset points")
        if r["mean_gen_tps"] > 0:
            axes[2].scatter(r["mean_gen_tps"], acc_pct, color=c, s=55, alpha=0.88)
            axes[2].annotate(lbl, (r["mean_gen_tps"], acc_pct), fontsize=6.5, xytext=(4, 3), textcoords="offset points")

    axes[0].set_xscale("log")
    axes[0].set_xlabel("Pretraining Tokens (Billions, log)")
    axes[0].set_ylabel("Unified Suite A+B+C Accuracy (%)")
    axes[0].set_title("(a) Accuracy vs Pretraining Tokens")
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xscale("log")
    axes[1].set_xlabel("Pretraining FLOPs (log)")
    axes[1].set_title("(b) Accuracy vs Pretraining FLOPs")
    axes[1].grid(True, alpha=0.3)

    axes[2].set_xscale("log")
    axes[2].set_xlabel("Generative Throughput (tok/s, log)")
    axes[2].set_title("(c) Accuracy vs Inference Speed")
    axes[2].grid(True, alpha=0.3)

    fig.suptitle("TRIAD-LOOP-01 Compute & Capability Pareto Frontier (Aleph-1B 10B x Basil-1B 89B x Huginn-0125 800B)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "triad_pareto_frontier.png")
    fig.savefig(out_dir / "triad_pareto_frontier.svg")
    plt.close(fig)

    # 3. Harvest AR x Diffusion Disagreement Pack (Huginn-0125-NPU vs Basil-1B / Basil-1B-TSD-NPU)
    # Pick primary Huginn arm (full 264-item slice) and strongest standalone Basil arm (Basil-1B gated_of R4)
    hug_arms = [k for k in merged_arms if k.startswith("huginn_0125_npu")]
    hug_primary_key = sorted(hug_arms, key=lambda k: len(merged_arms[k]["items"]), reverse=True)[0]
    basil_primary_key = "basil_1b_gated_of_R4_nothink" if "basil_1b_gated_of_R4_nothink" in merged_arms else "basil_1b_tsd_gated_of_R4_nothink"
    basil_tsd_key = "basil_1b_tsd_gated_of_R4_nothink" if "basil_1b_tsd_gated_of_R4_nothink" in merged_arms else basil_primary_key
    aleph_key = "aleph_a_1b_s90_short_prompted" if "aleph_a_1b_s90_short_prompted" in merged_arms else next((k for k in merged_arms if k.startswith("aleph")), None)

    hug_by_id = {(x["bench"], x["id"]): x for x in merged_arms[hug_primary_key]["items"]}
    bas_by_id = {(x["bench"], x["id"]): x for x in merged_arms[basil_primary_key]["items"]}
    bas_tsd_by_id = {(x["bench"], x["id"]): x for x in merged_arms[basil_tsd_key]["items"]}
    ale_by_id = {(x["bench"], x["id"]): x for x in merged_arms[aleph_key]["items"]} if aleph_key else {}

    def _run_pair_eval(b_key: str, b_map: Dict[Tuple[str, str], Any]):
        pack: List[Dict[str, Any]] = []
        n_both_ok = n_hug_only = n_bas_only = n_both_fail = 0
        common = sorted(set(hug_by_id.keys()) & set(b_map.keys()))
        for key in common:
            h = hug_by_id[key]
            b = b_map[key]
            hok, bok = bool(h["correct"]), bool(b["correct"])
            if hok and bok:
                n_both_ok += 1
            elif hok and not bok:
                n_hug_only += 1
                if (not h["repetition_loop"]) and (not h["truncated"]):
                    pack.append({
                        "bench": key[0],
                        "id": key[1],
                        "suite": h["suite"],
                        "winner": "huginn_0125_ar_latent",
                        "loser": b_key,
                        "gold": h["gold"],
                        "verified_solution": h["output"],
                        "loser_output": b["output"],
                        "gen_tokens": h["gen_tokens"],
                        "huginn_tau_lock_005": h.get("tau_lock_005"),
                    })
            elif bok and not hok:
                n_bas_only += 1
                if (not b["repetition_loop"]) and (not b["truncated"]):
                    pack.append({
                        "bench": key[0],
                        "id": key[1],
                        "suite": b["suite"],
                        "winner": b_key,
                        "loser": hug_primary_key,
                        "gold": b["gold"],
                        "verified_solution": b["output"],
                        "loser_output": h["output"],
                        "gen_tokens": b["gen_tokens"],
                        "huginn_tau_lock_005": h.get("tau_lock_005"),
                    })
            else:
                n_both_fail += 1

        cal_keys: List[Tuple[str, str]] = []
        ho_keys: List[Tuple[str, str]] = []
        by_bench_keys: Dict[str, List[Tuple[str, str]]] = {}
        for k in common:
            by_bench_keys.setdefault(k[0], []).append(k)
        for bn, ks in sorted(by_bench_keys.items()):
            mid = len(ks) // 2
            cal_keys.extend(ks[:mid])
            ho_keys.extend(ks[mid:])

        best_thresh = 4
        best_cal_acc = -1.0
        best_policy: Dict[str, str] = {}
        for thresh in (2, 3, 4, 5, 6, 8, 99):
            pol: Dict[str, str] = {}
            cal_hits = 0
            for bn, ks in sorted(by_bench_keys.items()):
                cks = ks[: len(ks) // 2]
                c_hug = sum(int(hug_by_id[k]["correct"]) for k in cks)
                c_bas = sum(int(b_map[k]["correct"]) for k in cks)
                c_ale = sum(int(ale_by_id[k]["correct"]) for k in cks) if ale_by_id else -1
                c_tau = sum(
                    int(hug_by_id[k]["correct"]) if (hug_by_id[k].get("tau_lock_005") or 99) < thresh else int(b_map[k]["correct"])
                    for k in cks
                )
                cands = [("tau_route", c_tau), ("basil", c_bas), ("huginn", c_hug)]
                if ale_by_id:
                    cands.append(("aleph", c_ale))
                winner_mode, winner_hits = max(cands, key=lambda x: x[1])
                pol[bn] = winner_mode
                cal_hits += winner_hits
            cal_acc = cal_hits / max(len(cal_keys), 1)
            if cal_acc > best_cal_acc:
                best_cal_acc = cal_acc
                best_thresh = thresh
                best_policy = pol

        def _eval_keys(ks: List[Tuple[str, str]], mode_fn) -> Tuple[float, float]:
            hits = 0
            gflops = 0.0
            for k in ks:
                choice = mode_fn(k)
                if choice == "huginn":
                    hits += int(hug_by_id[k]["correct"])
                    gflops += merged_arms[hug_primary_key]["active_gflops_per_tok"]
                elif choice == "basil":
                    hits += int(b_map[k]["correct"])
                    gflops += merged_arms[b_key]["active_gflops_per_tok"]
                elif choice == "aleph" and k in ale_by_id:
                    hits += int(ale_by_id[k]["correct"])
                    gflops += merged_arms[aleph_key]["active_gflops_per_tok"]
                else:
                    hits += int(b_map[k]["correct"])
                    gflops += merged_arms[b_key]["active_gflops_per_tok"]
            return round(hits / max(len(ks), 1), 4), round(gflops / max(len(ks), 1), 2)

        ho_hug_acc, ho_hug_gf = _eval_keys(ho_keys, lambda k: "huginn")
        ho_bas_acc, ho_bas_gf = _eval_keys(ho_keys, lambda k: "basil")
        ho_ale_acc, ho_ale_gf = _eval_keys(ho_keys, lambda k: "aleph") if ale_by_id else (0.0, 0.0)
        ho_pure_tau_acc, ho_pure_tau_gf = _eval_keys(
            ho_keys, lambda k: "huginn" if (hug_by_id[k].get("tau_lock_005") or 99) < best_thresh else "basil"
        )
        ho_dyad_acc, ho_dyad_gf = _eval_keys(
            ho_keys,
            lambda k: (
                ("huginn" if (hug_by_id[k].get("tau_lock_005") or 99) < best_thresh else "basil")
                if best_policy[k[0]] == "tau_route"
                else best_policy[k[0]]
            ),
        )
        ho_oracle_acc = round(
            sum(
                int(
                    bool(hug_by_id[k]["correct"])
                    or bool(b_map[k]["correct"])
                    or (bool(ale_by_id[k]["correct"]) if k in ale_by_id else False)
                )
                for k in ho_keys
            )
            / max(len(ho_keys), 1),
            4,
        )
        return {
            "pack": pack,
            "contingency": {
                "total_paired_items": len(common),
                "both_correct": n_both_ok,
                "huginn_only_correct": n_hug_only,
                "basil_only_correct": n_bas_only,
                "both_wrong": n_both_fail,
                "exported_short_verified_pack_count": len(pack),
            },
            "calibration_split_n": len(cal_keys),
            "holdout_split_n": len(ho_keys),
            "calibrated_tau_threshold": best_thresh,
            "calibrated_cal_accuracy": round(best_cal_acc, 4),
            "calibrated_policy_by_bench": best_policy,
            "holdout_comparison": {
                "standalone_huginn_npu": {"accuracy": ho_hug_acc, "mean_active_gflops_tok": ho_hug_gf},
                "standalone_basil_npu": {"accuracy": ho_bas_acc, "mean_active_gflops_tok": ho_bas_gf},
                "standalone_aleph_a_1b": {"accuracy": ho_ale_acc, "mean_active_gflops_tok": ho_ale_gf},
                "pure_tau_lock_router": {"accuracy": ho_pure_tau_acc, "mean_active_gflops_tok": ho_pure_tau_gf},
                "calibrated_npu_dyad_router": {"accuracy": ho_dyad_acc, "mean_active_gflops_tok": ho_dyad_gf},
                "triad_oracle_upper_bound": {"accuracy": ho_oracle_acc},
            },
        }

    primary_eval = _run_pair_eval(basil_primary_key, bas_by_id)
    tsd_eval = _run_pair_eval(basil_tsd_key, bas_tsd_by_id)

    pack_path = out_dir / "ar_vs_diff_disagreement_pack.jsonl"
    with pack_path.open("w", encoding="utf-8") as fh:
        for row in primary_eval["pack"]:
            fh.write(json.dumps(row) + "\n")
    pack_sha = hashlib.sha256(pack_path.read_bytes()).hexdigest()
    primary_eval["contingency"]["pack_sha256"] = pack_sha

    dyad_payload = {
        "schema": "triad_loop_01.dyad_router_eval.v1",
        "hardware": "Zero-VRAM AMD XDNA2 NPU Convergence Router (Huginn tau_lock -> Basil-1B / Aleph-A-1B)",
        "primary_arms": {
            "huginn": hug_primary_key,
            "basil": basil_primary_key,
            "aleph": aleph_key,
        },
        "disagreement_contingency": primary_eval["contingency"],
        "calibration_split_n": primary_eval["calibration_split_n"],
        "holdout_split_n": primary_eval["holdout_split_n"],
        "calibrated_tau_threshold": primary_eval["calibrated_tau_threshold"],
        "calibrated_cal_accuracy": primary_eval["calibrated_cal_accuracy"],
        "calibrated_policy_by_bench": primary_eval["calibrated_policy_by_bench"],
        "holdout_comparison": primary_eval["holdout_comparison"],
        "secondary_basil_tsd_comparison": {
            "basil_arm": basil_tsd_key,
            "disagreement_contingency": tsd_eval["contingency"],
            "calibrated_tau_threshold": tsd_eval["calibrated_tau_threshold"],
            "calibrated_cal_accuracy": tsd_eval["calibrated_cal_accuracy"],
            "holdout_comparison": tsd_eval["holdout_comparison"],
        },
    }
    dyad_payload["sha256"] = hashlib.sha256(json.dumps(dyad_payload, sort_keys=True).encode("utf-8")).hexdigest()
    (out_dir / "dyad_router_eval.json").write_text(json.dumps(dyad_payload, indent=2) + "\n", encoding="utf-8")

    # 5. Unified triad_public_benchmarks.json
    unified = {
        "schema": "triad_loop_01.triad_public_benchmarks.v1",
        "arms": merged_arms,
        "frontier_summary": frontier_rows,
        "disagreement_summary": dyad_payload["disagreement_contingency"],
    }
    unified["sha256"] = hashlib.sha256(json.dumps(unified, sort_keys=True).encode("utf-8")).hexdigest()
    (out_dir / "triad_public_benchmarks.json").write_text(json.dumps(unified, indent=2) + "\n", encoding="utf-8")

    # 6. PUBLIC_TRIAD_TABLE.md
    hc = primary_eval["holdout_comparison"]
    pc = primary_eval["contingency"]
    hc_tsd = tsd_eval["holdout_comparison"]
    pc_tsd = tsd_eval["contingency"]
    lines = [
        "# TRIAD-BENCH-01: Unified Public Capability Frontier (`10B / 89B / 800B`)",
        "",
        "Pinned seed `20261217`, `$0.00` API spend, exact deterministic verifiers (`n=24` per benchmark across all primary arms; Huginn `r∈{4,16,32}` generative sweep arms use `n=8` gen / `n=24` MCQ).",
        "",
        "| Arm | Tokens | FLOPs | Active GF/tok | GSM8K | MATH-500 | MBPP | HumanEval | ARC-C | MMLU-Pro | GPQA-D | OBQA-C | OBQA-O | ΔOBQA | varchain | bool | Overall | Gen tok/s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in frontier_rows:
        def _fmt(v):
            return f"{v*100:.1f}%" if v is not None else "—"
        lines.append(
            f"| `{r['arm']}` | {r['pretrain_tokens_b']:.1f}B | {r['pretrain_flops']:.2e} | {r['active_gflops_per_tok']:.1f} | "
            + " | ".join(_fmt(r[b]) for b in ALL_BENCHES[:9])
            + f" | {r['openbookqa_delta']*100:+.1f}% | "
            + " | ".join(_fmt(r[b]) for b in ALL_BENCHES[9:])
            + f" | **{r['overall_acc']*100:.1f}%** | {r['mean_gen_tps']:.1f} |"
        )
    # Check Aleph dev_panel_gold NLL
    aleph_nll = None
    for a in merged_arms.values():
        if a.get("dev_panel_gold_nll"):
            aleph_nll = a["dev_panel_gold_nll"]
            break
    if aleph_nll and "overall" in aleph_nll:
        lines.extend([
            "",
            "## Aleph-A-1B (`shard_90`, `9.90B` tok) Held-Out `dev_panel_gold` 4-Lane NLL",
            "",
            f"- **4-lane weighted NLL (`{aleph_nll['overall']['tokens']:,}` tok):** `{aleph_nll['overall']['nll']:.5f}` "
            f"(`research_taste_gold={aleph_nll['research_taste_gold']['nll']:.4f}`, "
            f"`open_swe_resolved={aleph_nll['open_swe_resolved']['nll']:.4f}`, "
            f"`openthoughts3_gold={aleph_nll['openthoughts3_gold']['nll']:.4f}`, "
            f"`teichai_frontier_gold={aleph_nll['teichai_frontier_gold']['nll']:.4f}`).",
        ])
    lines.extend([
        "",
        "## AR x Diffusion Disagreement & Zero-VRAM NPU Convergence-Router Dyad (Held-Out 50%)",
        "",
        f"- **Primary pair (`{hug_primary_key}` vs `{basil_primary_key}`, `N={pc['total_paired_items']}`):** both correct=`{pc['both_correct']}`, Huginn-only=`{pc['huginn_only_correct']}`, Basil-only=`{pc['basil_only_correct']}`, both wrong=`{pc['both_wrong']}`.",
        f"- **Exported short verified post-train pack (`ar_vs_diff_disagreement_pack.jsonl`):** `{pc['exported_short_verified_pack_count']}` short non-looping verified traces (`sha256={pack_sha[:16]}`).",
        f"- **Primary Held-Out Dyad (`N={primary_eval['holdout_split_n']}`):** Huginn standalone `{hc['standalone_huginn_npu']['accuracy']*100:.1f}%` (`{hc['standalone_huginn_npu']['mean_active_gflops_tok']}` GF/tok) vs Basil-1B standalone `{hc['standalone_basil_npu']['accuracy']*100:.1f}%` (`{hc['standalone_basil_npu']['mean_active_gflops_tok']}` GF/tok) vs Aleph-A-1B `{hc['standalone_aleph_a_1b']['accuracy']*100:.1f}%` vs **Calibrated NPU Dyad `{hc['calibrated_npu_dyad_router']['accuracy']*100:.1f}%` (`{hc['calibrated_npu_dyad_router']['mean_active_gflops_tok']}` GF/tok)** (Triad oracle `{hc['triad_oracle_upper_bound']['accuracy']*100:.1f}%`).",
        f"- **Secondary Basil-TSD Held-Out Dyad (`{basil_tsd_key}`, `N={tsd_eval['holdout_split_n']}`):** Huginn `{hc_tsd['standalone_huginn_npu']['accuracy']*100:.1f}%` vs Basil-TSD `{hc_tsd['standalone_basil_npu']['accuracy']*100:.1f}%` vs **Calibrated Dyad `{hc_tsd['calibrated_npu_dyad_router']['accuracy']*100:.1f}%` (`{hc_tsd['calibrated_npu_dyad_router']['mean_active_gflops_tok']}` GF/tok)** (Triad oracle `{hc_tsd['triad_oracle_upper_bound']['accuracy']*100:.1f}%`; contingency both=`{pc_tsd['both_correct']}`, Huginn-only=`{pc_tsd['huginn_only_correct']}`, Basil-TSD-only=`{pc_tsd['basil_only_correct']}`).",
    ])
    (out_dir / "PUBLIC_TRIAD_TABLE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"Wrote Track 3B outputs to {out_dir} | pack={pc['exported_short_verified_pack_count']} traces | "
        f"dyad_ho={hc['calibrated_npu_dyad_router']['accuracy']*100:.1f}% (vs Basil-1B {hc['standalone_basil_npu']['accuracy']*100:.1f}%, Huginn {hc['standalone_huginn_npu']['accuracy']*100:.1f}%)",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", type=Path, nargs="+", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    build_all(args)


if __name__ == "__main__":
    main()
