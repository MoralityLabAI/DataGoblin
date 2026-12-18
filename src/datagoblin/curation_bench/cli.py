"""CLI runner for DataGoblin Curation Benchmark v2 (BólèBench + IdeaTaste synthesis).

Usage:
    python -m datagoblin.curation_bench.cli \
        --index papers/pretraining/data/shard_gain_index.json \
        --out-json papers/pretraining/data/curation_benchmark_v2.json \
        --out-prospective papers/pretraining/data/prospective_forecasts_s83_s101.json \
        --out-md papers/pretraining/CURATION_BENCHMARK_V2.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .bole_tracks import NineAxisReportCard, build_pair_bank, evaluate_scorer, shared_error_report
from .ideataste_mixture import evaluate_regime_populations
from .ledger import ShardLedger, load_shard_ledger
from .prospective import build_prospective_manifest
from .scorers import CurationScorer, _BaseOOFLinearScorer, build_default_scorers

SCHEMA = "datagoblin.curation_bench.report.v2"


def _fmt_pct(val: float | None) -> str:
    return f"{val * 100:.1f}%" if val is not None else "—"


def _fmt_signed_pct(val: float | None) -> str:
    return f"{val * 100:+.1f}pp" if val is not None else "—"


def run_benchmark(
    ledger: ShardLedger,
    scorers: list[CurationScorer] | None = None,
    *,
    replay_pools: int = 1000,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run all BólèBench slices, IdeaTaste population metrics, and prospective forecasts."""
    active_scorers = scorers if scorers is not None else build_default_scorers(ledger.evaluated)

    # Evaluate across three complementary ground-truth targets & cohorts:
    # 1. mature_rttc:          s54..s82 (N=24) raw deconfounded rttc (cleanest regime ablation)
    # 2. full_resid_rttc:      s33..s82 (N=45) stage-detrended rttc (neutralizes slope confound)
    # 3. full_pareto_utility:  s33..s82 (N=45) multi-lane Pareto utility (catches ot3/swe collapses)
    slices_spec = [
        ("mature_s54_s82_rttc", ledger.mature_evaluated(54), "rttc", False),
        ("full_s33_s82_resid_rttc", ledger.evaluated, "resid_rttc", True),
        ("full_s33_s82_resid_pareto", ledger.evaluated, "resid_pareto_utility", True),
    ]

    slice_results: dict[str, Any] = {}
    for slice_name, recs, target, excl_s32 in slices_spec:
        bank = build_pair_bank(recs, target=target, exclude_shard32_shock=excl_s32)
        cards: list[NineAxisReportCard] = [
            evaluate_scorer(sc, recs, bank, target=target, replay_pools=replay_pools)
            for sc in active_scorers
        ]
        # Sort non-audit scorers by k=10 Copeland recovery share then select-best accuracy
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
    prospective_manifest = build_prospective_manifest(ledger, active_scorers)

    learned_weights = {
        sc.name: sc.top_weights(10)
        for sc in active_scorers
        if isinstance(sc, _BaseOOFLinearScorer)
    }

    report = {
        "schema": SCHEMA,
        "source_index": ledger.source_path,
        "source_index_sha256": ledger.source_sha256,
        "dev_panel_gold_sha256": ledger.dev_panel_gold_sha256,
        "phase1_bounce_4lane_mnats": ledger.phase1_bounce_mnats,
        "stage_trend_params": ledger.stage_trend_params,
        "pareto_audit_s74_s82": [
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
            if 74 <= r.shard <= 82
        ],
        "bole_slices": slice_results,
        "ideataste_populations": ideataste_results,
        "learned_scorer_top_weights": learned_weights,
        "prospective_commitment_sha256": prospective_manifest["commitment_sha256"],
    }
    return report, prospective_manifest


def render_markdown_report(report: dict[str, Any], prospective: dict[str, Any]) -> str:
    """Render concise, high-signal Markdown report card for papers/pretraining/."""
    stp = report["stage_trend_params"]
    lines: list[str] = [
        "# DataGoblin Data Curation Benchmark v2 (`BoleBench x IdeaTaste` on Aleph-A-1B `shard_32`..`shard_101`)",
        "",
        "Upgrades DataGoblin's `SHARD_GAIN_INDEX.md` from naive single-source correlation into an audited, "
        "multi-track, two-level data-curation benchmark grounded in:",
        "- **BólèBench (ICLR 2027 submission):** five decision tracks (`Pick / Kill / Dare / Trust / Spot`), "
        "near-tie removal (`|Delta| >= 5 mnats`), heuristic-silent margin, Brier/ECE calibration, A/B mirror "
        "stability, `one-of-k` Copeland selection replay, shared-error excess, and learned surface-cue / "
        "confound audits.",
        "- **IdeaTaste (Zhong et al., arXiv:2611.03424v1):** two-level population evaluation separating "
        "**Level-1 Source Selection** (`MATCH-SOURCE`, `DIVERSITY-SOURCE = Q*S`) from **Level-2 Concrete "
        "Recipe Allocation** (rarity-weighted 5-slot `MATCH-RECIPE`, `DIVERSITY-RECIPE`, and `lane:source` "
        "pair mass coverage).",
        "",
        f"- **Source ledger SHA-256:** `{report['source_index_sha256'][:16]}...` "
        f"(`dev_panel_gold` `{report['dev_panel_gold_sha256'][:16]}...`)",
        f"- **Sealed prospective forecast digest (`shard_83`..`shard_101`):** "
        f"`{report['prospective_commitment_sha256']}`",
        "- **Machine-readable outputs:** [`data/curation_benchmark_v2.json`](data/curation_benchmark_v2.json) | "
        "[`data/prospective_forecasts_s83_s101.json`](data/prospective_forecasts_s83_s101.json)",
        "",
        "## 1. Four-Lane Deconfounding & Multi-Lane Pareto Audit (`shard_74`..`shard_82`)",
        "",
        "Extending Phase-I Leg-1 SWA bounce normalization to **all 4 lanes** (GPU bounce: `rt +44.7`, `tc +32.2`, "
        "`swe +27.3`, `ot3 +21.4` mnats; TPU bounce: `rt +48.0`, `tc +37.8`, `swe +42.5`, `ot3 +24.5` mnats) and "
        f"detrending the early-training power-law slope (`rttc_base(s) = {stp['intercept_mnats']:.2f} + "
        f"{stp['inv_slope_mnats']:.1f} / (s - 29)`) exposes multi-lane Pareto traps hidden by scalar `rt+tc`:",
        "",
        "| Shard | Regime | `rt` | `tc` | `rt+tc` | `resid_rttc` | `swe` | `ot3` | **Pareto Util** | Safe? |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for row in report["pareto_audit_s74_s82"]:
        safe_badge = "PASS" if row["is_pareto_safe"] else "FAIL"
        lines.append(
            f"| `{row['shard']}` | `{row['regime']}` | {row['rt']:+.1f} | {row['tc']:+.1f} | "
            f"**{row['rttc']:+.1f}** | {row['resid_rttc']:+.1f} | {row['swe']:+.1f} | "
            f"{row['ot3']:+.1f} | **{row['pareto_utility']:+.1f}** | `{safe_badge}` |"
        )

    lines += [
        "",
        "> [!IMPORTANT]",
        "> **`shard_79` is a textbook BólèBench `weigh-evidence` Pareto trap:** it posted the #1 raw `rt+tc` "
        "(`+52.5 mnats`) and `+50.4 mnats` `swe`, yet suffered a **`-97.2 mnats` `openthoughts3_gold` collapse** "
        "because `open_math_reasoning` dropped to `0.0M`, dragging its multi-lane Pareto utility down to "
        "**`+11.4 mnats` (`FAIL`)** — below `shard_78` (`+52.4 mnats`, `ot3 -11.1`, `PASS`)!",
        "",
    ]

    # Section 2: BólèBench 5-Track & Selection Replay Tables
    lines += [
        "## 2. BólèBench Multi-Track & One-of-k Selection Replay Report Cards",
        "",
    ]
    slice_titles = [
        (
            "mature_s54_s82_rttc",
            "2.1 Mature Post-53 Cohort (`shard_54`..`shard_82`, Target: Deconfounded `rt+tc`)",
        ),
        (
            "full_s33_s82_resid_rttc",
            "2.2 Full Cohort Stage-Detrended (`shard_33`..`shard_82`, Target: `resid_rttc`, Slope Removed)",
        ),
        (
            "full_s33_s82_resid_pareto",
            "2.3 Full Cohort Stage-Detrended Multi-Lane Pareto (`shard_33`..`shard_82`, `resid_pareto_utility`)",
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

    # Section 3: IdeaTaste Two-Level Population Metrics
    it = report["ideataste_populations"]
    ceil = it["reference_ceiling_loo"]
    ref_list = ", ".join(f"`{s}`" for s in it["reference_shards"][:6])
    w_list = ", ".join(f"`{k}`={v:.2f}" for k, v in it["slot_rarity_weights"].items())
    lines += [
        "## 3. IdeaTaste Two-Level Corpus Population & Concrete Recipe Slot Audit",
        "",
        f"Reference population `H` = top `{len(it['reference_shards'])}` Pareto-safe shards ({ref_list}, ...). "
        f"Rarity weights `w_i = -log2(p_i)`: {w_list}.",
        "",
        "| Population | `N` | L1 `MATCH-SRC` (% Ref) | L1 `DIV-SRC (Q*S)` | L2 `MATCH-RECIPE` (% Ref) | "
        "Lane Mass | Src Mass | `Lane:Src` Pair | `Tier1` | `SciBand` | `SWE` | `MathFlr` | `Anchor` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    c_l1 = ceil["level1_source_selection"]
    c_l2 = ceil["level2_concrete_recipe"]
    c_dp = ceil["direction_pair_coverage"]
    c_sl = c_l2["slot_satisfaction_rates"]
    lines.append(
        f"| **Reference `H` (LOO Ceiling)** | {ceil['n_shards']} | "
        f"{c_l1['match_source_weighted']*100:.1f}% (100%) | {c_l1['diversity_source_qs']*100:.1f}% | "
        f"{c_l2['match_recipe_weighted']*100:.1f}% (100%) | {c_dp['lane_mass_covered']*100:.0f}% | "
        f"{c_dp['source_mass_covered']*100:.0f}% | {c_dp['lane_source_pair_mass_covered']*100:.0f}% | "
        f"{c_sl['tier1_research_proof_present']*100:.0f}% | {c_sl['tier2_science_pdf_band']*100:.0f}% | "
        f"{c_sl['verifiable_swe_code_floor']*100:.0f}% | {c_sl['math_reasoning_floor']*100:.0f}% | "
        f"{c_sl['general_anchor_cap']*100:.0f}% |"
    )
    for pop in it["populations"]:
        l1 = pop["level1_source_selection"]
        l2 = pop["level2_concrete_recipe"]
        dp = pop["direction_pair_coverage"]
        slr = l2["slot_satisfaction_rates"]
        lines.append(
            f"| `{pop['population_name']}` | {pop['n_shards']} | "
            f"{l1['match_source_weighted']*100:.1f}% ({(l1['pct_of_ref_match_source'] or 0)*100:.0f}%) | "
            f"{l1['diversity_source_qs']*100:.1f}% | "
            f"{l2['match_recipe_weighted']*100:.1f}% ({(l2['pct_of_ref_match_recipe'] or 0)*100:.0f}%) | "
            f"{dp['lane_mass_covered']*100:.0f}% | {dp['source_mass_covered']*100:.0f}% | "
            f"{dp['lane_source_pair_mass_covered']*100:.0f}% | "
            f"{slr['tier1_research_proof_present']*100:.0f}% | {slr['tier2_science_pdf_band']*100:.0f}% | "
            f"{slr['verifiable_swe_code_floor']*100:.0f}% | {slr['math_reasoning_floor']*100:.0f}% | "
            f"{slr['general_anchor_cap']*100:.0f}% |"
        )

    # Section 4: Sealed Prospective Forecasts (shard_83..101)
    lines += [
        "",
        "## 4. Sealed Pre-Execution Prospective Forecasts (`shard_83`..`shard_101`)",
        "",
        f"Committed under SHA-256 `{prospective['commitment_sha256']}` before execution completes. "
        "Notice the sharp falsifiable split: `prior_science_pdf` favors `s83..s91` (`phase2_science_pdf_swe`), "
        "whereas `prior_personal_sieve` and **`learned_pareto_slot_oof`** (transferring via functional slots "
        "to unseen `dec2026_*` sources) forecast a large positive swing for `s92..s101` (`dec2026_1b_anneal`).",
        "",
        "| Scorer | `s83..s91` (`phase2_science_pdf_swe`) Pred Util | `s83..s91` P(Safe) | "
        "`s92..s101` (`dec2026_1b_anneal`) Pred Util | `s92..s101` P(Safe) | Predicted Delta (`anneal - sci`) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for sname, rsum in prospective["regime_forecast_summary"].items():
        sci = rsum.get("phase2_science_pdf_swe", {})
        ann = rsum.get("dec2026_1b_anneal", {})
        u_sci = sci.get("mean_pred_utility_mnats", 0.0)
        p_sci = sci.get("mean_prob_pareto_safe", 0.0)
        u_ann = ann.get("mean_pred_utility_mnats", 0.0)
        p_ann = ann.get("mean_prob_pareto_safe", 0.0)
        delta_u = u_ann - u_sci
        lines.append(
            f"| `{sname}` | {u_sci:+.2f} mnats | {p_sci*100:.1f}% | "
            f"{u_ann:+.2f} mnats | {p_ann*100:.1f}% | **{delta_u:+.2f} mnats** |"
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
        "--out-json",
        type=Path,
        default=Path("papers/pretraining/data/curation_benchmark_v2.json"),
    )
    parser.add_argument(
        "--out-prospective",
        type=Path,
        default=Path("papers/pretraining/data/prospective_forecasts_s83_s101.json"),
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=Path("papers/pretraining/CURATION_BENCHMARK_V2.md"),
    )
    parser.add_argument("--replay-pools", type=int, default=1000)
    args = parser.parse_args(argv)

    ledger = load_shard_ledger(args.index)
    report, prospective = run_benchmark(ledger, replay_pools=args.replay_pools)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.out_prospective.parent.mkdir(parents=True, exist_ok=True)
    args.out_prospective.write_text(json.dumps(prospective, indent=2) + "\n", encoding="utf-8")
    md_text = render_markdown_report(report, prospective)
    args.out_md.write_text(md_text, encoding="utf-8")

    print(f"WROTE {args.out_json}")
    print(f"WROTE {args.out_prospective} (sha256={prospective['commitment_sha256'][:16]}...)")
    print(f"WROTE {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
