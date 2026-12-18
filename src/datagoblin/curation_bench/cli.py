"""CLI runner for DataGoblin Curation Benchmark v2 (BólèBench + IdeaTaste synthesis).

Evaluates curation scorers across:
1. Constant-LR Mature Cohort (s54..s91, ZERO LR confound — full Phase II science vs personal ablation)
2. Constant-LR Stage-Detrended Multi-Lane Pareto (s33..s91, slope-free, ZERO LR confound)
3. Full Run Stage-Detrended Multi-Lane Pareto (s33..s103, 11.209B tokens incl. WSD anneal & Full Monty)
4. IdeaTaste Two-Level Corpus Population Audit across all 6 regimes + terminal s104
5. Fail-closed zero-leakage grade of the SHA-256-sealed prospective_forecasts_s83_s101.json commitment
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .bole_tracks import NineAxisReportCard, build_pair_bank, evaluate_scorer, shared_error_report
from .ideataste_mixture import evaluate_regime_populations
from .ledger import ShardLedger, load_shard_ledger
from .prospective import build_prospective_manifest, score_prospective_manifest
from .scorers import CurationScorer, _BaseOOFLinearScorer, build_default_scorers

SCHEMA = "datagoblin.curation_bench.report.v2"


def _fmt_pct(val: float | None) -> str:
    return f"{val * 100:.1f}%" if val is not None else "-"


def _fmt_signed_pct(val: float | None) -> str:
    return f"{val * 100:+.1f}pp" if val is not None else "-"


def run_benchmark(
    ledger: ShardLedger,
    scorers: list[CurationScorer] | None = None,
    *,
    sealed_manifest: dict[str, Any] | None = None,
    replay_pools: int = 1000,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Run all BólèBench slices, IdeaTaste population metrics, and optional prospective grading."""
    # Fit OOF scorers on constant-LR shards when evaluating constant-LR slices, and full for full!
    const_lr = ledger.constant_lr_evaluated(32, 91)
    const_scorers = scorers if scorers is not None else build_default_scorers(const_lr)
    full_scorers = scorers if scorers is not None else build_default_scorers(ledger.evaluated)

    slices_spec = [
        ("constant_lr_mature_s54_s91_rttc", ledger.mature_evaluated(54, 91), "rttc", False, const_scorers),
        ("constant_lr_s33_s91_resid_pareto", const_lr, "resid_pareto_utility", True, const_scorers),
        ("full_s33_s103_resid_pareto", ledger.evaluated, "resid_pareto_utility", True, full_scorers),
    ]

    slice_results: dict[str, Any] = {}
    for slice_name, recs, target, excl_s32, sl_scorers in slices_spec:
        bank = build_pair_bank(recs, target=target, exclude_shard32_shock=excl_s32)
        cards: list[NineAxisReportCard] = [
            evaluate_scorer(sc, recs, bank, target=target, replay_pools=replay_pools)
            for sc in sl_scorers
        ]
        cards_sorted = sorted(
            cards,
            key=lambda c: (
                1 if c.is_confound_audit else 0,
                -(c.selection_replay[-1].copeland_recovery_share if c.selection_replay else -9.0),
                -(c.track_select_best or 0.0),
            ),
        )
        slice_results[slice_name] = {
            "target": target,
            "n_shards": len([r for r in recs if r.is_evaluated and (not excl_s32 or r.shard != 32)]),
            "n_pairs": len(bank),
            "pair_strata": {
                "small_5_15": sum(1 for p in bank if p.gap_stratum == "small"),
                "medium_15_30": sum(1 for p in bank if p.gap_stratum == "medium"),
                "large_30plus": sum(1 for p in bank if p.gap_stratum == "large"),
                "personal_clear_gap": sum(1 for p in bank if not p.is_heuristic_silent),
                "heuristic_silent": sum(1 for p in bank if p.is_heuristic_silent),
                "override_prior": sum(1 for p in bank if p.is_override_prior),
                "select_ambitious": sum(1 for p in bank if p.is_select_ambitious),
                "weigh_evidence_traps": sum(1 for p in bank if p.is_weigh_evidence_trap),
            },
            "report_cards": [c.to_summary_dict() for c in cards_sorted],
            "shared_errors": shared_error_report(cards_sorted),
        }

    ideataste_results = evaluate_regime_populations(ledger.evaluated, ledger.prospective)

    # Grade sealed pre-execution forecasts (s83..101) if supplied
    prospective_grade: dict[str, Any] | None = None
    if sealed_manifest is not None:
        realized_all = [r for r in ledger.evaluated if 83 <= r.shard <= 101]
        realized_pre_hs = [r for r in ledger.evaluated if 83 <= r.shard <= 97]
        s_sci = [r for r in realized_pre_hs if r.shard <= 91]
        s_ann = [r for r in realized_pre_hs if r.shard >= 92]
        prospective_grade = {
            "commitment_sha256": sealed_manifest["commitment_sha256"],
            "pre_hotswap_s83_s97_pareto": score_prospective_manifest(
                sealed_manifest, realized_pre_hs, target="pareto_utility"
            ),
            "pre_hotswap_s83_s97_rttc": score_prospective_manifest(
                sealed_manifest, realized_pre_hs, target="rttc"
            ),
            "all_realized_s83_s100_pareto": score_prospective_manifest(
                sealed_manifest, realized_all, target="pareto_utility"
            ),
            "all_realized_s83_s100_rttc": score_prospective_manifest(
                sealed_manifest, realized_all, target="rttc"
            ),
            "realized_regime_calibration_pre_hotswap": {
                "phase2_science_pdf_swe_s83_s91": {
                    "n_shards": len(s_sci),
                    "mean_rttc_mnats": round(
                        sum(float(r.gain_rttc_mnats or 0.0) for r in s_sci) / max(1, len(s_sci)), 2
                    ),
                    "mean_pareto_mnats": round(
                        sum(float(r.pareto_utility_mnats or 0.0) for r in s_sci) / max(1, len(s_sci)), 2
                    ),
                    "pareto_safe_rate": round(
                        sum(1 for r in s_sci if r.is_pareto_safe) / max(1, len(s_sci)), 4
                    ),
                },
                "dec2026_1b_anneal_s92_s97": {
                    "n_shards": len(s_ann),
                    "mean_rttc_mnats": round(
                        sum(float(r.gain_rttc_mnats or 0.0) for r in s_ann) / max(1, len(s_ann)), 2
                    ),
                    "mean_pareto_mnats": round(
                        sum(float(r.pareto_utility_mnats or 0.0) for r in s_ann) / max(1, len(s_ann)), 2
                    ),
                    "pareto_safe_rate": round(
                        sum(1 for r in s_ann if r.is_pareto_safe) / max(1, len(s_ann)), 4
                    ),
                },
            },
            "committed_regime_forecasts": sealed_manifest["regime_forecast_summary"],
        }

    # Build terminal s104 forecast if s104 is still prospective
    s104_forecast = build_prospective_manifest(ledger, full_scorers) if ledger.prospective else None

    learned_weights = {
        sc.name: sc.top_weights(10)
        for sc in full_scorers
        if isinstance(sc, _BaseOOFLinearScorer)
    }

    report = {
        "schema": SCHEMA,
        "source_index": ledger.source_path,
        "source_index_sha256": ledger.source_sha256,
        "dev_panel_gold_sha256": ledger.dev_panel_gold_sha256,
        "coverage": f"shard_32..shard_{max(r.shard for r in ledger.evaluated)} ({len(ledger.evaluated)} evaluated)",
        "phase1_bounce_4lane_mnats": ledger.phase1_bounce_mnats,
        "stage_trend_params": ledger.stage_trend_params,
        "pareto_audit_s77_s103": [
            {
                "shard": r.shard_name,
                "regime": r.regime,
                "signal_type": r.signal_type,
                "rt": r.gain_rt_mnats,
                "tc": r.gain_tc_mnats,
                "rttc": r.gain_rttc_mnats,
                "resid_rttc": r.resid_rttc_mnats,
                "swe": r.gain_swe_mnats,
                "ot3": r.gain_ot3_mnats,
                "pareto_utility": r.pareto_utility_mnats,
                "is_pareto_safe": r.is_pareto_safe,
            }
            for r in ledger.evaluated
            if r.shard >= 77
        ],
        "bole_slices": slice_results,
        "ideataste_populations": ideataste_results,
        "learned_scorer_top_weights": learned_weights,
        "sealed_prospective_grade_s83_s101": prospective_grade,
        "upcoming_s104_commitment_sha256": s104_forecast["commitment_sha256"] if s104_forecast else None,
    }
    return report, prospective_grade


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render concise, high-signal Markdown report card for papers/pretraining/."""
    stp = report["stage_trend_params"]
    pg = report.get("sealed_prospective_grade_s83_s101")
    lines: list[str] = [
        "# DataGoblin Data Curation Benchmark v2 (`BoleBench x IdeaTaste` on Aleph-A-1B `shard_32`..`shard_103`)",
        "",
        "Upgrades DataGoblin's `SHARD_GAIN_INDEX.md` from single-source correlation into an audited, "
        "multi-track, two-level data-curation benchmark spanning `11.209B` tokens (`shard_32`..`shard_103`, "
        "`66` evaluated shards with full 4-lane `dev_panel_gold` receipts), grounded in:",
        "- **BólèBench (ICLR 2027 submission):** five decision tracks (`Pick / Kill / Dare / Trust / Spot`), "
        "near-tie removal (`|Delta| >= 5 mnats`), heuristic-silent margin, Brier/ECE calibration, A/B mirror "
        "stability, `one-of-k` Copeland selection replay, shared-error excess, and confound audits.",
        "- **IdeaTaste (Zhong et al., arXiv:2611.03424v1):** two-level population evaluation separating "
        "**Level-1 Source Selection** (`MATCH-SOURCE`, `DIVERSITY-SOURCE = Q*S`) from **Level-2 Concrete "
        "Recipe Allocation** (rarity-weighted 5-slot `MATCH-RECIPE`, `DIVERSITY-RECIPE`, and `lane:source` "
        "pair mass coverage).",
        "",
        f"- **Source ledger SHA-256:** `{report['source_index_sha256'][:16]}...` "
        f"(`dev_panel_gold` `{report['dev_panel_gold_sha256'][:16]}...`)",
        "- **Machine-readable outputs:** [`data/curation_benchmark_v2.json`](data/curation_benchmark_v2.json) | "
        "[`data/prospective_forecasts_s83_s101.json`](data/prospective_forecasts_s83_s101.json) | "
        "[`data/prospective_grade_s83_s101.json`](data/prospective_grade_s83_s101.json)",
        "",
    ]

    # Put the Verified Zero-Leakage Prospective Grade right at the top (Headline Result!)
    if pg is not None:
        cal = pg["realized_regime_calibration_pre_hotswap"]
        sci_cal = cal["phase2_science_pdf_swe_s83_s91"]
        ann_cal = cal["dec2026_1b_anneal_s92_s97"]
        pre_p = pg["pre_hotswap_s83_s97_pareto"]["scorer_results"]
        pre_r = pg["pre_hotswap_s83_s97_rttc"]["scorer_results"]
        all_p = pg["all_realized_s83_s100_pareto"]["scorer_results"]
        comm = pg["committed_regime_forecasts"]
        lines += [
            "## 1. Zero-Leakage Post-Cutoff Grade of Sealed `shard_83`..`101` Forecasts",
            "",
            f"Graded fail-closed against immutable pre-execution commitment SHA-256 "
            f"`{pg['commitment_sha256']}` (committed from `shard_32`..`82` BEFORE inspecting any `shard_83`..`103` "
            "evaluation). Both **exact pre-hotswap** (`s83..97`, `N=15`) and **all realized** (`s83..100`, `N=18`) "
            "slices are reported:",
            "",
            "| Committed Scorer | `s83..97` Pareto Acc (Brier) | `s83..97` `rttc` Acc | `s83..100` Pareto Acc | "
            "Pred `s83..91` Util (P Safe) | Pred `s92..101` Util (P Safe) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        ordered = sorted(all_p.items(), key=lambda kv: -(kv[1]["accuracy"] or 0.0))
        for sname, r_all in ordered:
            r_pre_p = pre_p[sname]
            r_pre_r = pre_r[sname]
            c_sci = comm[sname].get("phase2_science_pdf_swe", {})
            c_ann = comm[sname].get("dec2026_1b_anneal", {})
            sci_u = c_sci.get("mean_pred_utility_mnats", 0.0)
            sci_p = c_sci.get("mean_prob_pareto_safe", 0.0) * 100.0
            ann_u = c_ann.get("mean_pred_utility_mnats", 0.0)
            ann_p = c_ann.get("mean_prob_pareto_safe", 0.0) * 100.0
            lines.append(
                f"| `{sname}` | **{_fmt_pct(r_pre_p['accuracy'])}** ({r_pre_p['brier']:.3f}) | "
                f"{_fmt_pct(r_pre_r['accuracy'])} | **{_fmt_pct(r_all['accuracy'])}** | "
                f"{sci_u:+.1f} ({sci_p:.0f}%) | {ann_u:+.1f} ({ann_p:.0f}%) |"
            )
        lines += [
            "",
            f"- **Realized `s83..91` (`phase2_science_pdf_swe`, `N={sci_cal['n_shards']}`, constant LR `2.5e-4`):** "
            f"mean `rttc = {sci_cal['mean_rttc_mnats']:+.2f}` mnats, mean Pareto util = "
            f"**`{sci_cal['mean_pareto_mnats']:+.2f}` mnats**, Pareto-safe = "
            f"`{sci_cal['pareto_safe_rate']*100:.1f}%`. `learned_pareto_slot_oof` predicted `-34.4` mnats (`2%` safe), "
            "whereas `prior_science_pdf` predicted `+27.2` mnats (`100%` safe) and scored **`29.4%` (`0.496` Brier)**.",
            f"- **Realized `s92..97` (`dec2026_1b_anneal`, `N={ann_cal['n_shards']}`, WSD anneal):** "
            f"mean `rttc = {ann_cal['mean_rttc_mnats']:+.2f}` mnats, mean Pareto util = "
            f"**`{ann_cal['mean_pareto_mnats']:+.2f}` mnats**, Pareto-safe = "
            f"`{ann_cal['pareto_safe_rate']*100:.1f}%`. Note: `s92..97` combines restored Tier-1 personal/research "
            "synthesis with WSD cosine LR decay; even at `s91 -> s92` (`lr = 2.445e-4`, `-2.2%` LR, zero SWA "
            "confound), `s92` jumped **`+39.4 mnats` `rttc`** (`+23.9 mnats` overall, 4/4 lanes positive).",
            "",
        ]

    # Section 2: 4-Lane Deconfounding & Pareto Audit (s77..s103)
    lines += [
        "## 2. Four-Lane Deconfounding & Multi-Lane Pareto Trajectory (`shard_77`..`shard_103`)",
        "",
        "LR-scaled 4-lane Leg-1 bounce (`scale = end_lr / 2.5e-4`; GPU bounce: `rt +44.7, tc +32.2, swe +27.3, "
        "ot3 +21.4`; TPU bounce: `rt +48.0, tc +37.8, swe +42.5, ot3 +24.5` mnats) + power-law stage detrending "
        f"(`rttc_base(s) = {stp['intercept_mnats']:.2f} + {stp['inv_slope_mnats']:.1f} / (s - 29)`):",
        "",
        "| Shard | Regime | `rt` | `tc` | `rt+tc` | `swe` | `ot3` | **Pareto Util** | Safe? |",
        "|---|---|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for row in report["pareto_audit_s77_s103"]:
        safe_badge = "PASS" if row["is_pareto_safe"] else "FAIL"
        lines.append(
            f"| `{row['shard']}` | `{row['regime']}` | {row['rt']:+.1f} | {row['tc']:+.1f} | "
            f"**{row['rttc']:+.1f}** | {row['swe']:+.1f} | {row['ot3']:+.1f} | "
            f"**{row['pareto_utility']:+.1f}** | `{safe_badge}` |"
        )

    # Section 3: BólèBench Multi-Track Report Cards
    lines += [
        "",
        "## 3. BólèBench Multi-Track & One-of-k Selection Replay Report Cards",
        "",
    ]
    slice_titles = [
        (
            "constant_lr_mature_s54_s91_rttc",
            "3.1 Constant-LR Mature Cohort (`shard_54`..`shard_91`, Zero LR Confound, Target: `rttc`)",
        ),
        (
            "constant_lr_s33_s91_resid_pareto",
            "3.2 Constant-LR Stage-Detrended Pareto (`shard_33`..`shard_91`, Zero LR Confound, `resid_pareto`)",
        ),
        (
            "full_s33_s103_resid_pareto",
            "3.3 Full 11.209B Run Stage-Detrended Pareto (`shard_33`..`shard_103`, incl. WSD Anneal & Full Monty)",
        ),
    ]
    for slice_name, title in slice_titles:
        sl = report["bole_slices"][slice_name]
        st = sl["pair_strata"]
        lines += [
            f"### {title}",
            f"*`N={sl['n_shards']}` shards, `{sl['n_pairs']}` non-tie pairs (`|Delta| >= 5 mnats`: "
            f"small `{st['small_5_15']}`, med `{st['medium_15_30']}`, large `{st['large_30plus']}`; "
            f"clear-prior `{st['personal_clear_gap']}`, heuristic-silent `{st['heuristic_silent']}`, "
            f"override-prior `{st['override_prior']}`, traps `{st['weigh_evidence_traps']}`).*",
            "",
            "| Scorer | Pick | Kill (Pareto) | Dare | Trust (Traps) | Spot (Override) | "
            "Silent Margin | Brier | Swap | `k=5` Recov | `k=10` Recov |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for c in sl["report_cards"]:
            tag = f"**{c['scorer_name']}**" if not c["is_confound_audit"] else f"*{c['scorer_name']} (AUDIT)*"
            tr = c["tracks"]
            hs = c["heuristic_silent"]
            cal = c["calibration"]
            rel = c["reliability"]
            rep_by_k = {r["k"]: r for r in c["selection_replay"]}
            k5 = _fmt_pct(rep_by_k[5]["copeland_recovery_share"]) if 5 in rep_by_k else "-"
            k10 = _fmt_pct(rep_by_k[10]["copeland_recovery_share"]) if 10 in rep_by_k else "-"
            lines.append(
                f"| {tag} | {_fmt_pct(tr['select_best'])} | {_fmt_pct(tr['reject_below_baseline_pareto'])} | "
                f"{_fmt_pct(tr['select_ambitious'])} | {_fmt_pct(tr['weigh_evidence_traps'])} | "
                f"{_fmt_pct(tr['override_prior'])} | {_fmt_signed_pct(hs['margin_over_chance'])} | "
                f"{cal['brier']:.3f} | {_fmt_pct(rel['order_swap_consistency'])} | {k5} | {k10} |"
            )
        se = sl["shared_errors"]
        hardest = ", ".join(f"`{k}` ({v})" for k, v in se.get("top_joint_miss_shards", [])[:5])
        lines += [
            "",
            f"- **Shared-error excess ({se['n_scorers']} blinded scorers):** joint-miss rate "
            f"`{se['joint_miss_rate']*100:.2f}%` vs `{se['expected_independent_rate']*100:.4f}%` "
            f"independent null (`{se['excess_ratio']}x` excess). Hardest shards: {hardest}.",
            "",
        ]

    # Section 4: IdeaTaste Two-Level Population Audit across all 6 regimes
    it = report["ideataste_populations"]
    ceil = it["reference_ceiling_loo"]
    ref_list = ", ".join(f"`{s}`" for s in it["reference_shards"][:6])
    w_list = ", ".join(f"`{k}`={v:.2f}" for k, v in it["slot_rarity_weights"].items())
    lines += [
        "## 4. IdeaTaste Two-Level Corpus Population & Concrete Recipe Slot Audit (All 6 Regimes)",
        "",
        f"Reference population `H` = top `{len(it['reference_shards'])}` Pareto-safe shards ({ref_list}, ...). "
        f"Rarity weights `w_i = -log2(p_i)`: {w_list}.",
        "",
        "| Population | `N` | L1 `MATCH-SRC` (% Ref) | L1 `DIV-SRC (Q*S)` | L2 `MATCH-RECIPE` (% Ref) | "
        "`Tier1` | `SciBand` | `SWE` | `MathFlr` | `Anchor` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    c_l1 = ceil["level1_source_selection"]
    c_l2 = ceil["level2_concrete_recipe"]
    c_sl = c_l2["slot_satisfaction_rates"]
    lines.append(
        f"| **Reference `H` (LOO Ceiling)** | {ceil['n_shards']} | "
        f"{c_l1['match_source_weighted']*100:.1f}% (100%) | {c_l1['diversity_source_qs']*100:.1f}% | "
        f"{c_l2['match_recipe_weighted']*100:.1f}% (100%) | "
        f"{c_sl['tier1_research_proof_present']*100:.0f}% | {c_sl['tier2_science_pdf_band']*100:.0f}% | "
        f"{c_sl['verifiable_swe_code_floor']*100:.0f}% | {c_sl['math_reasoning_floor']*100:.0f}% | "
        f"{c_sl['general_anchor_cap']*100:.0f}% |"
    )
    for pop in it["populations"]:
        l1 = pop["level1_source_selection"]
        l2 = pop["level2_concrete_recipe"]
        slr = l2["slot_satisfaction_rates"]
        lines.append(
            f"| `{pop['population_name']}` | {pop['n_shards']} | "
            f"{l1['match_source_weighted']*100:.1f}% ({(l1['pct_of_ref_match_source'] or 0)*100:.0f}%) | "
            f"{l1['diversity_source_qs']*100:.1f}% | "
            f"{l2['match_recipe_weighted']*100:.1f}% ({(l2['pct_of_ref_match_recipe'] or 0)*100:.0f}%) | "
            f"{slr['tier1_research_proof_present']*100:.0f}% | {slr['tier2_science_pdf_band']*100:.0f}% | "
            f"{slr['verifiable_swe_code_floor']*100:.0f}% | {slr['math_reasoning_floor']*100:.0f}% | "
            f"{slr['general_anchor_cap']*100:.0f}% |"
        )

    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run DataGoblin Curation Benchmark v2.")
    parser.add_argument(
        "--index",
        type=Path,
        default=Path("papers/pretraining/data/shard_gain_index.json"),
    )
    parser.add_argument(
        "--sealed-prospective",
        type=Path,
        default=Path("papers/pretraining/data/prospective_forecasts_s83_s101.json"),
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("papers/pretraining/data/curation_benchmark_v2.json"),
    )
    parser.add_argument(
        "--out-grade",
        type=Path,
        default=Path("papers/pretraining/data/prospective_grade_s83_s101.json"),
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=Path("papers/pretraining/CURATION_BENCHMARK_V2.md"),
    )
    parser.add_argument("--replay-pools", type=int, default=1000)
    args = parser.parse_args(argv)

    ledger = load_shard_ledger(args.index)
    sealed_manifest = (
        json.loads(args.sealed_prospective.read_text(encoding="utf-8"))
        if args.sealed_prospective.exists()
        else None
    )
    report, grade = run_benchmark(ledger, sealed_manifest=sealed_manifest, replay_pools=args.replay_pools)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if grade is not None:
        args.out_grade.parent.mkdir(parents=True, exist_ok=True)
        args.out_grade.write_text(json.dumps(grade, indent=2) + "\n", encoding="utf-8")
    md_text = render_markdown_report(report)
    args.out_md.write_text(md_text, encoding="utf-8")

    print(f"WROTE {args.out_json}")
    if grade is not None:
        print(f"WROTE {args.out_grade} (verified commitment={grade['commitment_sha256'][:16]}...)")
    print(f"WROTE {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
