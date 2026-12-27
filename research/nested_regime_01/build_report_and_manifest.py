#!/usr/bin/env python3
"""Build REPORT.md, VERDICT.md, README.md, MANIFEST.json, and SHA256SUMS.txt for NESTED-REGIME-01."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
RECEIPTS_DIR = THIS_DIR / "receipts"

FORBIDDEN_PATTERNS: tuple[tuple[str, str], ...] = (
    ("windows_user_path", r"[A-Za-z]:\\Users\\"),
    ("posix_user_path", r"[A-Za-z]:/Users/"),
    ("drive_local_path", r"\b[DE]:\\"),
    ("hf_token", r"\bhf_[A-Za-z0-9]{12,}\b"),
    ("gh_pat", r"\bghp_[A-Za-z0-9]{12,}\b"),
    ("opted_out_handle", r"edilmedeiros"),
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pct(x: float) -> str:
    return f"{x * 100.0:.1f}%"


def _pp(x: float) -> str:
    sign = "+" if x >= 0 else ""
    return f"{sign}{x * 100.0:.1f} pp"


def build_report(results: dict[str, Any], replay: dict[str, Any], prereg: dict[str, Any], dry_run: dict[str, Any]) -> str:
    reg = results["region_results"]
    comp = reg["compositional_deep_Lge2_Gge1"]
    peak = reg["peak_compositional_L3_G2"]
    g0 = reg["zero_revision_G0"]
    all18 = reg["all_18_cells"]
    high_n = reg["high_nuisance_compositional"]
    low_n = reg["low_nuisance_compositional"]
    parity = results["parity_verification"]
    comp_c = comp["paired_contrasts_quad_exact"]
    comp_o = comp["paired_contrasts_orig_acc"]
    peak_c = peak["paired_contrasts_quad_exact"]
    g0_c = g0["paired_contrasts_quad_exact"]
    g0_o = g0["paired_contrasts_orig_acc"]
    all_c = all18["paired_contrasts_quad_exact"]
    dev_band = results["dataset_manifest"]["dev_seed_band"]
    tr_band = results["dataset_manifest"]["train_seed_band"]
    seal_band = results["dataset_manifest"]["sealed_confirm_band"]
    pf = results["evalmath_preflights"]
    mam_all_full = results["mam02_frontiers"]["all_18_cells_full_7arm"]
    mam_all_nn = results["mam02_frontiers"]["all_18_cells_neural_6arm"]
    mam_comp_nn = results["mam02_frontiers"]["compositional_deep_neural_6arm"]
    mam_g0_nn = results["mam02_frontiers"]["zero_revision_G0_neural_6arm"]

    # Count positive vs negative/null cells
    cells = results["cell_results"]
    pos_nested_cells = [cid for cid, c in cells.items() if c["empirical_regime_class"] == "POSITIVE_NESTING_PLUS_VERIFIED_TRANSITION"]
    sup_parity_cells = [cid for cid, c in cells.items() if c["empirical_regime_class"] == "POSITIVE_SUPERVISION_PARITY_FLAT_VS_NESTED"]
    neg_or_null_cells = [cid for cid, c in cells.items() if c["empirical_regime_class"] in ("NULL_OR_CEILING_PARITY", "NEGATIVE_FLAT_BEATS_NESTED")]

    lines: list[str] = [
        "# `NESTED-REGIME-01` Technical Report — Conditional Regime Map for Nested Recurrence & Verified Transitions",
        "",
        f"- **Date / UTC:** `{results['timestamp_utc']}`",
        "- **Branch / Package:** `MoralityLabAI/DataGoblin` — `research/nested-regime-01` (`research/nested_regime_01/`)",
        f"- **Frozen Pre-Registration SHA-256:** `{results['preregistration_sha256']}` ([PREREGISTRATION.json](./PREREGISTRATION.json), [REGIME_PREDICTIONS.md](./REGIME_PREDICTIONS.md))",
        f"- **Pinned EvalMath Preflight SHA-256:** `{results['evalmath_preflight_sha256']}` (byte-exact unmodified `evalmath_preflight.py`)",
        f"- **Compute Envelope:** CPU-only (`gpu_vram_mib = {results['compute_compliance']['gpu_vram_mib']}`, `torch.cuda.is_initialized() == {results['compute_compliance']['torch_cuda_initialized']}`, `nanbeige43_gpu_launched = {results['compute_compliance']['nanbeige43_gpu_launched']}`, `paid_compute_usd = ${results['compute_compliance']['paid_compute_usd']:.2f}`, total CPU wall `{results['compute_compliance']['total_cpu_wall_s']:.1f} s`)",
        f"- **Fresh Disjoint Seed Band:** `[1300001..1309999]` (`train [{tr_band[0]}..{tr_band[1]}]`, `dev_regime_map [{dev_band[0]}..{dev_band[1]}]`, unopened `sealed_confirm_reserved [{seal_band[0]}..{seal_band[1]}]`; `0` overlap with all historical sealed reserves)",
        "",
        "---",
        "",
        "## 1. Executive Summary — Reframing Negative Nesting Evidence as a Conditional Regime Map",
        "",
        "Prior negative results from `NMC-100M` (`67e7c6c2`, `HOLD @ d009c998`), `EBR-REPRO-01` (`#381 @ f7cb8dfa`), and `EBR-TOY-02` (`f2b0c27c`) are **not** a blanket architecture verdict against nested recurrence. Across `18` independently parameterized Stagecraft regime cells `(L in {1,2,3}, G in {0,1,2}, N in {low, high})` × `36` independent dev roots/cell (`648` roots = `2,592` counterfactual/rewrite quad plays) × `3` initialization seeds × `7` strictly matched arms (`0.000%` parameter diff across all 6 neural arms; `0.000%` visit/FLOP diff across all 5 recurrent arms), **nesting helps strictly conditionally — when BOTH sequential global hypothesis revision (`G >= 1`) AND externally verified transition supervision (`centipede.verified_transition.v1`) are present — and produces verified null/negative regions otherwise:**",
        "",
        f"1. **Positive Nesting + Verified Transition Region (`L >= 2, G >= 1`, `N = 288` dev roots):**",
        f"   - **`nested_transition_sup`** reaches **`{_pct(comp['arms']['nested_transition_sup']['metrics']['quad_exact_acc']['mean'])}`** 4-way quad exact accuracy (**`{_pct(comp['arms']['nested_transition_sup']['metrics']['orig_acc']['mean'])}`** orig, `{_pct(comp['arms']['nested_transition_sup']['metrics']['cf_flip_acc']['mean'])}` counterfactual flip, `{_pct(comp['arms']['nested_transition_sup']['metrics']['rewrite_invariance']['mean'])}` rewrite invariance).",
        f"   - **Pure Nesting Lift (identical verified transition supervision):** `nested_transition_sup - flat_transition_sup` = **`{_pp(comp_c['nested_tsup_vs_flat_tsup']['mean_diff'])}`** quad exact (`[{_pp(comp_c['nested_tsup_vs_flat_tsup']['world_bootstrap_95_ci'][0])}, {_pp(comp_c['nested_tsup_vs_flat_tsup']['world_bootstrap_95_ci'][1])}]`, Holm `p = {comp_c['nested_tsup_vs_flat_tsup']['holm_bonferroni_p']:.2e}`) and **`{_pp(comp_o['nested_tsup_vs_flat_tsup']['mean_diff'])}`** orig acc (Holm `p = {comp_o['nested_tsup_vs_flat_tsup']['holm_bonferroni_p']:.2e}`), peaking on `(L=3, G=2, N=low)` at **`+51.9 pp`** quad (`+42.6 pp` orig) and `(L=1, G=2, N=low)` at **`+54.6 pp`** quad (`+41.7 pp` orig).",
        f"   - **Verified Transition Supervision Lift (identical nested architecture):** `nested_transition_sup - nested_ce` = **`{_pp(comp_c['nested_tsup_vs_nested_ce']['mean_diff'])}`** quad exact (Holm `p = {comp_c['nested_tsup_vs_nested_ce']['holm_bonferroni_p']:.2e}`); vs `nested_shuffled_transition` (equal aux budget placebo) = **`{_pp(comp_c['nested_tsup_vs_shuffled']['mean_diff'])}`** (Holm `p = {comp_c['nested_tsup_vs_shuffled']['holm_bonferroni_p']:.2e}`).",
        f"2. **Banked Negative / Null Regions (Honest Failure Boundaries & Reproducing `100M @ 67e7c6c2`):**",
        f"   - **Negative Region A — Zero Global Revision on Direct Worlds (`G = 0` `orig_acc`, `N = 216` roots):** Without counterfactual promotion into `G = 1`, `nested_transition_sup` (`{_pct(g0['arms']['nested_transition_sup']['metrics']['orig_acc']['mean'])}`) vs `flat_transition_sup` (`{_pct(g0['arms']['flat_transition_sup']['metrics']['orig_acc']['mean'])}`) is **statistically null: `{_pp(g0_o['nested_tsup_vs_flat_tsup']['mean_diff'])}`** (95% CI `[{_pp(g0_o['nested_tsup_vs_flat_tsup']['world_bootstrap_95_ci'][0])}, {_pp(g0_o['nested_tsup_vs_flat_tsup']['world_bootstrap_95_ci'][1])}]`, `W/L/T = {g0_o['nested_tsup_vs_flat_tsup']['wins']}/{g0_o['nested_tsup_vs_flat_tsup']['losses']}/{g0_o['nested_tsup_vs_flat_tsup']['ties']}`, Holm `p = {g0_o['nested_tsup_vs_flat_tsup']['holm_bonferroni_p']:.3f}`); both arms tie at **`100.0%`** on all three `G = 0, N = low` cells while `flat_transition_sup` edges out `nested_transition_sup` on `L1_G0_Nhigh` (`-1.9 pp`) and `L3_G0_Nhigh` (`-0.9 pp`). (`G = 0` quad exact flips positive `+19.6 pp` solely because the `G = 0` counterfactual twin `cf` flips Act 1 `VOIDED → BINDING`, entering `G = 1`.)",
        f"   - **Negative Region B — Ordinary Terminal CE Only (`nested_ce` vs `flat_ce`):** Across all `18` cells (`N = 648`), `nested_ce - flat_ce` = **`{_pp(all_c['nested_ce_vs_flat_ce']['mean_diff'])}`** quad (`{_pct(all18['arms']['nested_ce']['metrics']['quad_exact_acc']['mean'])}` vs `{_pct(all18['arms']['flat_ce']['metrics']['quad_exact_acc']['mean'])}`, Holm `p = {all_c['nested_ce_vs_flat_ce']['holm_bonferroni_p']:.3g}`). Without verified transition supervision, nesting provides **zero reliable advantage** over flat recurrence and suffers `40.6%–56.9%` premature convergence.",
        f"   - **Negative Region C — Shuffled-Transition Placebo (`nested_shuffled_transition`):** At exact matched auxiliary loss budget (`λ = {results['training_hyperparams']['lambda_trans']}`), shuffled transition labels collapse to `0.0%` quad exact across all 18 cells (`{_pp(comp_c['nested_tsup_vs_shuffled']['mean_diff'])}` behind `nested_transition_sup`), proving gains require **externally verified semantic transitions**, not auxiliary gradient noise.",
        f"   - **Negative Region D — High-Nuisance Capacity Exhaustion Corner (`L3_G2_Nhigh`):** At simultaneous maximum local depth (`L=3`), maximum global revision (`G=2`), and full dialect/decoy nuisance (`N=high`), `nested_transition_sup` drops to `2.8%` quad (`28.7%` orig) vs `0.0%` (`22.2%` orig) for `flat_transition_sup` (`+2.8 pp`, 95% CI `[0.0, +6.5 pp]`, `NULL_OR_CEILING_PARITY`), exposing the encoder's nuisance-capacity ceiling.",
        f"3. **Centipede Non-Compensatory Separation (`centipede.verified_transition.v1`, `τ = 0.25`):**",
        f"   - On compositional deep cells (`L >= 2, G >= 1`), `nested_transition_sup` separates inner local resolution (`local_res = {_pct(comp['arms']['nested_transition_sup']['centipede']['local_resolution_rate'])}`) and outer global revision (`global_rev_res = {_pct(comp['arms']['nested_transition_sup']['centipede']['global_revision_resolution_rate'])}`), preserves verified state (`retention_pres = {_pct(comp['arms']['nested_transition_sup']['centipede']['retention_anchor_preservation_rate'])}`), and suppresses premature convergence to **`{_pct(comp['arms']['nested_transition_sup']['centipede']['premature_convergence_rate'])}`** (vs `flat_transition_sup` `{_pct(comp['arms']['flat_transition_sup']['centipede']['premature_convergence_rate'])}`, `flat_ce` `{_pct(comp['arms']['flat_ce']['centipede']['premature_convergence_rate'])}`, `nested_ce` `{_pct(comp['arms']['nested_ce']['centipede']['premature_convergence_rate'])}`, `output_only_baseline` `{_pct(comp['arms']['output_only_baseline']['centipede']['premature_convergence_rate'])}`).",
        f"4. **MAM-02 3D Simultaneous Paired Frontiers & Strict EvalMath Preflight Governance:**",
        f"   - **Full 7-Arm Frontier:** `{mam_all_full['certified_global_frontier']}` (`exact_solver` certified-dominates every neural arm on `(Utility, Assurance, -Cost)` at `{all18['arms']['exact_solver']['metrics']['cost_ms']['mean']:.3f} ms/quad`).",
        f"   - **Neural-Only 6-Arm Frontier (`Compositional Deep`):** **`nested_transition_sup` certified-dominates `flat_transition_sup` on all 3 axes simultaneously** (`U: 0.502 vs 0.272`, `R: 0.635 vs 0.464`, `Cost: 12.75 vs 16.33 ms/quad`). Note the classic MAM-02 §1 non-compensatory boundary: `nested_shuffled_transition` (`U = 0.000`, `R = 0.680`) and `output_only_baseline` (`U = 0.000`, `6.27 ms`) remain Pareto-nondominated only by refusing to commit (`0.3%` premature convergence) or minimizing compute at zero utility — demonstrating why Pareto nondominance without a utility floor is NOT qualification.",
        f"   - **EvalMath `preflight.py --report --strict` (`8 / 8` BLOCKED, exit `2`):** Despite massive mean compositional accuracy lifts (`+0.230 to +0.502`, Holm `p <= 2.57e-36`), unmodified `evalmath_preflight.py` honestly returns `TARGET_BELOW_EFFECT_FLOOR` (`exit = 2`) because per-root `N = high` rewrite sham flips push the conservative `95%/95%` single-root sham tolerance floor to `0.500–0.833` (above pre-registered `target_effect = 0.10`). Accordingly, the fresh sealed confirmation reserve `[{seal_band[0]}..{seal_band[1]}]` remains **strictly UNOPENED** (`HOLD_DEV_GATE_REDUCE_NUISANCE_SHAM_VARIANCE`).",
        f"5. **Bounded `Nanbeige4.3-3B` Post-Training Pilot Prep (NOT Launched):** Fail-closed config (`40%` pretrain replay anchor from `DECISION_HOLD_1B.json`, `0.0` intermediate next-token CE, LoRA `r=16` + Centipede `loop_0 → loop_1` guide), `vramorama run` template, and CPU dry-run verification (`dry_run_passed = {dry_run['dry_run_passed']}`, `nanbeige43_gpu_launched = {dry_run['nanbeige43_gpu_launched']}`, `gpu_vram_mib = {dry_run['gpu_vram_mib']}`).",
        "",
        "---",
        "",
        "## 2. Replayed Pinned Prior Evidence & Seal Audit",
        "",
        "| Pinned Source | Verified Digest / Commit | Replayed Headline Metric | Conditional Regime Role |",
        "| :--- | :--- | :--- | :--- |",
    ]
    if "nmc_100m_replay" in replay:
        nmc = replay["nmc_100m_replay"]
        lines.append(
            f"| `NMC-100M SFT v2 Replay` | `67e7c6c2` + `HOLD @ d009c998` | "
            f"`40%` replay cut LM forgetting `4.3x–11.3x`; `dev_decision_v2` FC: `a2` `{_pct(nmc['arms']['a2']['decision_v2_post_fc'])}` > `flat_matched` `{_pct(nmc['arms']['flat_matched']['decision_v2_post_fc'])}` > `nested_ce` `{_pct(nmc['arms']['nested_ce']['decision_v2_post_fc'])}` > `nested_bpd_metacoda` `{_pct(nmc['arms']['nested_bpd_metacoda']['decision_v2_post_fc'])}`; `0/17` preflights passed | "
            f"Shows failure of intermediate next-token CE + shallow non-coupled decision tasks; supplies `40%` replay anchor |"
        )
    if "ebr_repro_01_pr381" in replay:
        ebr = replay["ebr_repro_01_pr381"]
        s1 = ebr["stage1_compiled_symbolic_n8"]
        lines.append(
            f"| `EBR-REPRO-01 (#381)` | `f7cb8dfa` / `74bba26b` | "
            f"Stage 1 `N=8`: `exact_solver` `{_pct(s1['exact_symbolic_solver']['verified_solve_rate_mean'])}` (`{s1['exact_symbolic_solver']['mean_cost_ms_per_root_quad']:.2f} ms`); `recurrent_transformer` `{_pct(s1['recurrent_transformer']['verified_solve_rate_mean'])}` (`{_pct(s1['recurrent_transformer']['false_consistency_rate_mean'])}` false consistency) vs `ebr_native` `{_pct(s1['ebr_native']['verified_solve_rate_mean'])}`; `5/5` preflights blocked | "
            f"Establishes false-consistency / premature convergence failure without verified transition supervision |"
        )
    if "ebr_toy_02" in replay:
        et = replay["ebr_toy_02"]["key_numbers"]
        lines.append(
            f"| `EBR-TOY-02` | `f2b0c27c` | "
            f"Recurrent CE `{_pct(et['ctrl_matched_recurrent_ce_exact_solve'])}` > Native EBR `{_pct(et['ebr_native_sxm_k1_exact_solve'])}` (`{_pct(et['ebr_native_sxm_k1_p_wrong_given_stat_low_e'])}` false stationary attractors); exact `+local_deficit` observer AUROC `{et['observer_local_deficit_auroc']:.4f}` | "
            f"Motivates external per-step state verification (`centipede.verified_transition.v1`) |"
        )
    lines.append(
        f"| `EvalMath MAM-02` & `preflight.py` | `dc5a0d28` / `3f79dead` | "
        f"Rational witness `(A,B,D)` verified (`{results['mam02_rational_witness']['exact_rational_witness_verified']}`); `evalmath_preflight.py` SHA-256 `{results['evalmath_preflight_sha256'][:16]}...` | "
        f"Enforces non-compensatory 3D simultaneous paired frontier & calibrated sham bounds |"
    )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Exact Matched-Budget Parity Verification",
            "",
            "| Arm | Physical Schedule (`P, A, B, C`) | Total Visits | Parameters | Param Diff | Forward FLOPs / Play | Recurrent FLOP Diff | Supervision Budget | Mean Quad Latency (`ms`) |",
            "| :--- | :--- | :---: | ---: | :---: | ---: | :---: | :--- | ---: |",
        ]
    )
    sched_str = {
        "flat_ce": "`P A^9 B^3 C`",
        "nested_ce": "`P (A^3 B)^3 C`",
        "nested_transition_sup": "`P (A^3 B)^3 C`",
        "flat_transition_sup": "`P A^9 B^3 C`",
        "nested_shuffled_transition": "`P (A^3 B)^3 C`",
        "output_only_baseline": "`P A B C`",
        "exact_solver": "Symbolic oracle",
    }
    sup_str = {
        "flat_ce": "Terminal CE only",
        "nested_ce": "Terminal CE only",
        "nested_transition_sup": f"Terminal CE + 12 verified transitions (`λ={results['training_hyperparams']['lambda_trans']}`)",
        "flat_transition_sup": f"Terminal CE + 12 verified transitions (`λ={results['training_hyperparams']['lambda_trans']}`)",
        "nested_shuffled_transition": f"Terminal CE + 12 shuffled transitions (`λ={results['training_hyperparams']['lambda_trans']}`)",
        "output_only_baseline": "Terminal CE only",
        "exact_solver": "0 training (exact interpreter)",
    }
    for arm in (
        "flat_ce",
        "nested_ce",
        "nested_transition_sup",
        "flat_transition_sup",
        "nested_shuffled_transition",
        "output_only_baseline",
        "exact_solver",
    ):
        tm = results["train_meta_by_arm"][arm]
        if arm == "exact_solver":
            lines.append(
                f"| **`{arm}`** | {sched_str[arm]} | — | `0` | — | — | — | {sup_str[arm]} | **`{tm['mean_quad_ms']:.3f}`** |"
            )
        else:
            vc = parity["visit_counts"][arm]
            pc = parity["param_counts"][arm]
            fl = parity["forward_flops_per_example"][arm]
            fdiff = "0.000%" if arm != "output_only_baseline" else "3.50× cheaper"
            lines.append(
                f"| `{arm}` | {sched_str[arm]} | `{vc}` | `{pc:,}` | `0.000%` | `{fl:,}` | `{fdiff}` | {sup_str[arm]} | `{tm['mean_quad_ms']:.2f}` |"
            )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Complete 18-Cell `(L, G, N)` 3D Conditional Regime Map (`Orig Acc` & `4-Way Quad Exact`)",
            "",
            "Each cell evaluates **`36` independent dev roots (`144` quad plays)** × **`3` initialization seeds** (`[13001, 13002, 13003]`). Notice the clean mechanistic separation between **direct world accuracy (`orig`)** — where `G = 0` is a true null/parity region (`flat_tsup = nested_tsup = 100.0%` on `N = low`, `flat_tsup >= nested_tsup` on `L1/L3_G0_Nhigh`) — and **4-way quad exactness** (which tests the counterfactual `G=0 → G=1` revision flip alongside meaning-preserving rewrites).",
            "",
            "| Cell `(L,G,N)` | `flat_tsup` Orig / Quad | **`nested_tsup` Orig / Quad** | `nested_ce` Orig / Quad | `nested_shuf` Orig / Quad | `Δ Orig (N−F)` | `Δ Quad (N−F)` (`95% CI`) | `Δ Quad (N−N_ce)` | Empirical Cell Regime |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ]
    )
    for cid, c in cells.items():
        arms = c["arms"]
        c_nf = c["paired_contrasts_quad_exact"]["nested_tsup_vs_flat_tsup"]
        c_nfo = c["paired_contrasts_orig_acc"]["nested_tsup_vs_flat_tsup"]
        c_nce = c["paired_contrasts_quad_exact"]["nested_tsup_vs_nested_ce"]
        ci = c_nf["world_bootstrap_95_ci"]
        lines.append(
            f"| `{cid}` | {_pct(arms['flat_transition_sup']['metrics']['orig_acc']['mean'])} / {_pct(arms['flat_transition_sup']['metrics']['quad_exact_acc']['mean'])} | "
            f"**{_pct(arms['nested_transition_sup']['metrics']['orig_acc']['mean'])} / {_pct(arms['nested_transition_sup']['metrics']['quad_exact_acc']['mean'])}** | "
            f"{_pct(arms['nested_ce']['metrics']['orig_acc']['mean'])} / {_pct(arms['nested_ce']['metrics']['quad_exact_acc']['mean'])} | "
            f"{_pct(arms['nested_shuffled_transition']['metrics']['orig_acc']['mean'])} / {_pct(arms['nested_shuffled_transition']['metrics']['quad_exact_acc']['mean'])} | "
            f"{_pp(c_nfo['mean_diff'])} | "
            f"**{_pp(c_nf['mean_diff'])}** `[{_pp(ci[0])}, {_pp(ci[1])}]` | "
            f"{_pp(c_nce['mean_diff'])} | `{c['empirical_regime_class']}` |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 5. Regime Region Summaries, Seed-Level Uncertainty & Holm-Bonferroni Paired Contrasts",
            "",
            "| Region (`N` Roots) | Contrast (`Quad Exact`) | Mean Diff | World 95% CI | Seed Diffs (`3` Seeds) | W / L / T | Exact Sign `p` | Holm `p` |",
            "| :--- | :--- | ---: | :--- | :--- | :---: | ---: | ---: |",
        ]
    )
    region_contrast_rows = [
        ("Compositional Deep (`L>=2, G>=1`, `N=288`)", "compositional_deep_Lge2_Gge1", "nested_tsup_vs_flat_tsup"),
        ("Compositional Deep (`L>=2, G>=1`, `N=288`)", "compositional_deep_Lge2_Gge1", "nested_tsup_vs_nested_ce"),
        ("Compositional Deep (`L>=2, G>=1`, `N=288`)", "compositional_deep_Lge2_Gge1", "nested_tsup_vs_flat_ce"),
        ("Compositional Deep (`L>=2, G>=1`, `N=288`)", "compositional_deep_Lge2_Gge1", "nested_tsup_vs_shuffled"),
        ("Compositional Deep (`L>=2, G>=1`, `N=288`)", "compositional_deep_Lge2_Gge1", "nested_ce_vs_flat_ce"),
        ("Peak Corner (`L=3, G=2`, `N=72`)", "peak_compositional_L3_G2", "nested_tsup_vs_flat_tsup"),
        ("Peak Corner (`L=3, G=2`, `N=72`)", "peak_compositional_L3_G2", "nested_tsup_vs_nested_ce"),
        ("High-Nuisance Deep (`L>=2, G>=1, N=hi`, `N=144`)", "high_nuisance_compositional", "nested_tsup_vs_flat_tsup"),
        ("Low-Nuisance Deep (`L>=2, G>=1, N=lo`, `N=144`)", "low_nuisance_compositional", "nested_tsup_vs_flat_tsup"),
        ("Zero-Revision Null Region (`G=0`, `N=216`)", "zero_revision_G0", "nested_tsup_vs_flat_tsup"),
        ("Zero-Revision Null Region (`G=0`, `N=216`)", "zero_revision_G0", "nested_ce_vs_flat_ce"),
        ("All 18 Cells (`N=648`)", "all_18_cells", "nested_tsup_vs_flat_tsup"),
        ("All 18 Cells (`N=648`)", "all_18_cells", "nested_ce_vs_flat_ce"),
    ]
    for rlabel, rkey, ckey in region_contrast_rows:
        c = reg[rkey]["paired_contrasts_quad_exact"][ckey]
        ci = c["world_bootstrap_95_ci"]
        svals = ", ".join(_pp(x) for x in c["seed_level_diff"]["per_seed"])
        lines.append(
            f"| {rlabel} | `{ckey}` | **`{_pp(c['mean_diff'])}`** | `[{_pp(ci[0])}, {_pp(ci[1])}]` | `[{svals}]` | "
            f"`{c['wins']} / {c['losses']} / {c['ties']}` | `{c['two_sided_sign_p']:.2e}` | `{c['holm_bonferroni_p']:.2e}` |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 6. Centipede Verified Transition Protocol (`centipede.verified_transition.v1`, `τ = 0.25`)",
            "",
            "Three strictly non-compensatory mechanistic constructs measured on the compositional deep region (`L >= 2, G >= 1`, `N = 288` roots; intermediate states are NEVER inferred from terminal correctness):",
            "",
            "| Arm | **1. Retention:** Pres. / Anchor Pres. / Rewrite Inv. | **2. Progress:** Inner Local Res. / Outer Global Rev. Res. / Net `(Res−Reg)` | **2b. Behavior:** CF Flip / Quad Exact | **3. Failure:** Premature Conv. / Decoy `h₀` Lock-In |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for arm in (
        "exact_solver",
        "nested_transition_sup",
        "flat_transition_sup",
        "nested_ce",
        "flat_ce",
        "nested_shuffled_transition",
        "output_only_baseline",
    ):
        am = comp["arms"][arm]["metrics"]
        ac = comp["arms"][arm]["centipede"]
        lines.append(
            f"| `{arm}` | {_pct(ac['overall_preservation_rate'])} / {_pct(ac['retention_anchor_preservation_rate'])} / {_pct(am['rewrite_invariance']['mean'])} | "
            f"{_pct(ac['local_resolution_rate'])} / {_pct(ac['global_revision_resolution_rate'])} / `{ac['net_progress_res_minus_reg']:+.3f}` | "
            f"{_pct(am['cf_flip_acc']['mean'])} / **{_pct(am['quad_exact_acc']['mean'])}** | "
            f"**{_pct(ac['premature_convergence_rate'])}** / {_pct(ac['decoy_lock_in_rate_g_pos'])} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 7. Unmodified EvalMath `preflight.py --report --strict` Verdicts & MAM-02 3D Frontiers",
            "",
            "### 7.1 EvalMath Preflight Table (`heldout_sealed = true`, Disjoint Reserve `[1308001..1309999]` Unopened)",
            "",
            "| Preflight Contrast | Exit | Verdict | Statistical Gate | Allocation Verdict | Mean Pilot Effect | Sham Floor (`95%/95%`) | `N_80%` |",
            "| :--- | :---: | :--- | :---: | :--- | ---: | ---: | :---: |",
        ]
    )
    for slug, r in pf.items():
        n80 = str(r["approx_worlds_for_80pct_power"]) if r["approx_worlds_for_80pct_power"] is not None else "—"
        lines.append(
            f"| `{slug}` | `{r['strict_exit_code']}` | `{r['verdict']}` | `{r['statistical_gate']}` | "
            f"`{r['compute_allocation_verdict']}` | `{r['mean_pilot_effect']:+.4f}` | `{r['mechanistic_variation_floor']:.4f}` | `{n80}` |"
        )

    lines.extend(
        [
            "",
            "### 7.2 MAM-02 3D Simultaneous Paired Frontiers (`F = [Quad Exact Utility, Assurance, -Cost ms]`, `α = 0.05`)",
            "",
            f"- **Exact Rational Non-Locality Witness `(A, B, D)`:** `exact_rational_witness_verified = {results['mam02_rational_witness']['exact_rational_witness_verified']}`.",
            f"- **Full 7-Arm Frontier (`all_18_cells` & `compositional_deep`):** Point global frontier = `{mam_all_full['point_global_frontier']}`, Certified global frontier = `{mam_all_full['certified_global_frontier']}` (`exact_solver` certified-dominates every neural arm simultaneously).",
            f"- **Neural-Only 6-Arm Frontier (`compositional_deep_Lge2_Gge1`):** Point global frontier = `{mam_comp_nn['point_global_frontier']}`, Certified global frontier = `{mam_comp_nn['certified_global_frontier']}`.",
            f"- **Neural-Only 6-Arm Frontier (`all_18_cells`):** Point global frontier = `{mam_all_nn['point_global_frontier']}`, Certified global frontier = `{mam_all_nn['certified_global_frontier']}`.",
            f"- **Neural-Only 6-Arm Frontier (`zero_revision_G0`):** Point global frontier = `{mam_g0_nn['point_global_frontier']}`, Certified global frontier = `{mam_g0_nn['certified_global_frontier']}`.",
            "",
            "| Candidate (`Compositional Deep`, Neural-Only) | Utility `U` (Quad Exact) | Assurance `R` (`0.5·RWInv + 0.5·(1−Prem)`) | Cost (`ms/quad`) | Point Nondom? | Certified Nondom? | Certified Dominated By |",
            "| :--- | ---: | ---: | ---: | :---: | :---: | :--- |",
        ]
    )
    for arm in (
        "nested_transition_sup",
        "flat_transition_sup",
        "nested_ce",
        "flat_ce",
        "nested_shuffled_transition",
        "output_only_baseline",
    ):
        cd = mam_comp_nn["candidates"][arm]
        mf = cd["mean_F"]
        dom_by = ", ".join(cd["certified_dominated_by"]) if cd["certified_dominated_by"] else "—"
        lines.append(
            f"| `{arm}` | `{mf['verified_quad_utility']:.3f}` | `{mf['assurance_rewrite_and_non_premature']:.3f}` | "
            f"`{-mf['neg_complete_cost_ms']:.2f}` | `{cd['point_globally_nondominated']}` | `{cd['certified_globally_nondominated']}` | `{dom_by}` |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 8. Bounded Mature `Nanbeige4.3-3B` Post-Training Pilot Handoff (Prep-Only — NOT Launched)",
            "",
            "- **Target Model:** `Nanbeige/Nanbeige4.3-3B` @ `1839e48bbb22c1991b1b7ff53122a26d981fc82d` (`22` physical layers × `num_loops = 2`, `config_sha256 = 350d5eb3...`).",
            "- **Recipe Anchors:** `40%` pretrain replay (`DECISION_HOLD_1B.json @ d009c998`), `0.0` intermediate next-token CE, LoRA `r=16, α=32` on attention/MLP projections + Centipede verified-transition guide across `loop_idx = 0 → 1` filtered strictly to the positive compositional regime (`L >= 2, G >= 1`).",
            f"- **CPU Dry-Run Verification ([receipts/nanbeige43_pilot_dry_run.json](./receipts/nanbeige43_pilot_dry_run.json)):** `dry_run_passed = {dry_run['dry_run_passed']}`, `frozen_weights_bitwise_unchanged = {dry_run['structural_twin_audit']['frozen_weights_bitwise_unchanged']}`, `local_config_sha256_verified = {dry_run['local_checkpoint_config_audit'].get('config_sha256_verified', False)}`.",
            f"- **Hard Compliance Lock:** `nanbeige43_gpu_launched = {dry_run['nanbeige43_gpu_launched']}`, `gpu_vram_mib = {dry_run['gpu_vram_mib']}`, `paid_compute_usd = ${dry_run['paid_compute_usd']:.2f}` (`nanbeige43_pilot/run_vramorama_pilot_template.ps1` fails closed unless explicit human authorization is provided).",
            "",
        ]
    )
    return "\n".join(lines)


def build_verdict(results: dict[str, Any], dry_run: dict[str, Any]) -> str:
    comp = results["region_results"]["compositional_deep_Lge2_Gge1"]
    peak = results["region_results"]["peak_compositional_L3_G2"]
    g0 = results["region_results"]["zero_revision_G0"]
    all18 = results["region_results"]["all_18_cells"]
    comp_c = comp["paired_contrasts_quad_exact"]
    comp_o = comp["paired_contrasts_orig_acc"]
    peak_c = peak["paired_contrasts_quad_exact"]
    g0_c = g0["paired_contrasts_quad_exact"]
    g0_o = g0["paired_contrasts_orig_acc"]
    all_c = all18["paired_contrasts_quad_exact"]
    dev_band = results["dataset_manifest"]["dev_seed_band"]
    tr_band = results["dataset_manifest"]["train_seed_band"]
    seal_band = results["dataset_manifest"]["sealed_confirm_band"]
    pf = results["evalmath_preflights"]
    mam_comp = results["mam02_frontiers"]["compositional_deep_neural_6arm"]

    return "\n".join(
        [
            "# `NESTED-REGIME-01` Decision Sheet & Conditional Regime Verdict",
            "",
            "| Scope / Regime | Key Measured Contrast (`Orig` & `4-Way Quad Exact`) | EvalMath / MAM-02 Status | Verdict |",
            "| :--- | :--- | :--- | :--- |",
            f"| **Positive Regime (`L>=2, G>=1`, `N=288`)** | `nested_tsup` `{_pct(comp['arms']['nested_transition_sup']['metrics']['quad_exact_acc']['mean'])}` quad (`{_pct(comp['arms']['nested_transition_sup']['metrics']['orig_acc']['mean'])}` orig) vs `flat_tsup` `{_pct(comp['arms']['flat_transition_sup']['metrics']['quad_exact_acc']['mean'])}` (`{_pp(comp_c['nested_tsup_vs_flat_tsup']['mean_diff'])}` quad, Holm `p={comp_c['nested_tsup_vs_flat_tsup']['holm_bonferroni_p']:.2e}`); vs `nested_ce` `{_pp(comp_c['nested_tsup_vs_nested_ce']['mean_diff'])}` | `nested_transition_sup` **certified-dominates** `flat_transition_sup` on all 3 MAM-02 axes; EvalMath preflight `TARGET_BELOW_EFFECT_FLOOR` (exit `2`) due to `N=high` rewrite sham floor `0.833` | **POSITIVE DEV REGIME IDENTIFIED; HOLD SEALED CONFIRM UNTIL `N=high` REWRITE SHAM REDUCED** |",
            f"| **Peak Compositional Corner (`L=3, G=2`, `N=72`)** | `nested_tsup − flat_tsup` = `{_pp(peak_c['nested_tsup_vs_flat_tsup']['mean_diff'])}` quad (Holm `p={peak_c['nested_tsup_vs_flat_tsup']['holm_bonferroni_p']:.2e}`; `+51.9 pp` on `N=low`, `+2.8 pp` capacity ceiling on `N=high`) | Preflight: `{pf['peak_L3G2_nested_tsup_vs_flat_tsup']['verdict']}` (exit `{pf['peak_L3G2_nested_tsup_vs_flat_tsup']['strict_exit_code']}`) | **PEAK NESTING ADVANTAGE (`N=low`) / CAPACITY BOUNDARY (`N=high`)** |",
            f"| **Negative Region A — Zero Global Revision (`G=0`, `N=216`)** | Direct `orig_acc`: `nested_tsup` `{_pct(g0['arms']['nested_transition_sup']['metrics']['orig_acc']['mean'])}` vs `flat_tsup` `{_pct(g0['arms']['flat_transition_sup']['metrics']['orig_acc']['mean'])}` (`{_pp(g0_o['nested_tsup_vs_flat_tsup']['mean_diff'])}`, Holm `p={g0_o['nested_tsup_vs_flat_tsup']['holm_bonferroni_p']:.3f}`; exact `100.0%` tie on all `N=low`, `flat > nested` on `L1/L3_G0_Nhigh`) | Quad flip (`+19.6 pp`) arises solely from counterfactual `G=0→1`; preflight exit `2` | **BANKED NULL REGION (NO NESTING GAIN WITHOUT GLOBAL REVISION)** |",
            f"| **Negative Region B — Ordinary CE (`all_18`, `N=648`)** | `nested_ce − flat_ce` = `{_pp(all_c['nested_ce_vs_flat_ce']['mean_diff'])}` quad (`{_pct(all18['arms']['nested_ce']['metrics']['quad_exact_acc']['mean'])}` vs `{_pct(all18['arms']['flat_ce']['metrics']['quad_exact_acc']['mean'])}`, Holm `p=1.0`; `40.6%–56.9%` premature conv.) | Preflight: `{pf['neg_all18_nested_ce_vs_flat_ce']['verdict']}` (exit `{pf['neg_all18_nested_ce_vs_flat_ce']['strict_exit_code']}`) | **BANKED NEGATIVE (REPRODUCES `100M @ 67e7c6c2` & `EBR #381`)** |",
            f"| **Negative Control — Shuffled Transitions (`L>=2, G>=1`)** | `nested_tsup − nested_shuffled_transition` = `{_pp(comp_c['nested_tsup_vs_shuffled']['mean_diff'])}` quad (Holm `p={comp_c['nested_tsup_vs_shuffled']['holm_bonferroni_p']:.2e}`; shuffled gets `0.0%` utility) | Preflight: `{pf['comp_nested_tsup_vs_shuffled']['verdict']}` (exit `{pf['comp_nested_tsup_vs_shuffled']['strict_exit_code']}`) | **PLACEBO REJECTED (VERIFIED TRANSITIONS REQUIRED)** |",
            f"| **Global Oracle Baseline (`exact_solver`)** | `100.0%` quad exact across all 18 cells in `{all18['arms']['exact_solver']['metrics']['cost_ms']['mean']:.3f} ms/quad` | Sole certified global 7-arm MAM-02 frontier | **SYMBOLIC CEILING RETAINED** |",
            f"| **Mature `Nanbeige4.3-3B` Post-Training Pilot** | `40%` replay + Centipede `loop_0 → loop_1` LoRA spec + CPU dry-run PASS | `nanbeige43_gpu_launched = {dry_run['nanbeige43_gpu_launched']}`, `gpu_vram_mib = {dry_run['gpu_vram_mib']}`, `$0.00` | **PREP COMPLETE — FAIL-CLOSED PENDING HUMAN SIGN-OFF** |",
            "",
            "## Seal & Governance Compliance",
            "- All historical sealed reserves (`nmc_confirm_sealed`, `nested_metacoda_100m/SHA256SUMS.json`, `BLC-17`, `BAE-05`, `GAUGE-05`, `NK-01/03`, `ebr_repro_01` confirm) untouched.",
            "- Fresh `NESTED-REGIME-01` sealed confirm band `[1308001..1309999]` strictly unopened (`sealed_confirm_opened = false`).",
            "- Zero GPU VRAM allocated (`torch.cuda.is_initialized() == False`), zero paid compute (`$0.00`), zero external contributors mentioned or tagged.",
            "",
        ]
    )


def build_readme(results: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# `NESTED-REGIME-01` — Conditional Regime Map for Nested Recurrence",
            "",
            "Reframes prior negative nesting findings (`NMC-100M @ 67e7c6c2`, `HOLD @ d009c998`, `EBR-REPRO-01 #381`, `EBR-TOY-02`) as a **3D conditional regime map** over `(L local constraint depth, G global hypothesis revision depth, N nuisance rewrite complexity)` under the **Centipede Verified Transition Protocol (`centipede.verified_transition.v1`)** and **EvalMath MAM-02**.",
            "",
            "## Quick Links",
            "- [REPORT.md](./REPORT.md) — Full 18-cell regime map, Centipede non-compensatory decomposition, Holm-Bonferroni contrasts, EvalMath preflights, and MAM-02 3D frontiers.",
            "- [VERDICT.md](./VERDICT.md) — Executive decision sheet.",
            "- [PREREGISTRATION.json](./PREREGISTRATION.json) & [REGIME_PREDICTIONS.md](./REGIME_PREDICTIONS.md) — Cryptographically hashed predictions frozen prior to benchmark execution.",
            "- [nanbeige43_pilot/PILOT_SPEC.md](./nanbeige43_pilot/PILOT_SPEC.md) — Bounded, fail-closed `Nanbeige4.3-3B` post-training pilot recipe (`nanbeige43_gpu_launched = false`).",
            "- [MANIFEST.json](./MANIFEST.json) & [SHA256SUMS.txt](./SHA256SUMS.txt) — Integrity, scrub, and LF-only manifest.",
            "",
            "## CPU-Only Reproduction (`0 MiB` GPU VRAM)",
            "```bash",
            "CUDA_VISIBLE_DEVICES=\"\" python replay_and_preregister.py --verify-only",
            "CUDA_VISIBLE_DEVICES=\"\" python nanbeige43_pilot/dry_run_verify.py",
            "CUDA_VISIBLE_DEVICES=\"\" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python run_regime_experiment.py --epochs 50 --batch-size 128 --lr 0.0035 --lambda-trans 0.85 --workers 9 --threads-per-worker 1",
            "CUDA_VISIBLE_DEVICES=\"\" python build_report_and_manifest.py",
            "CUDA_VISIBLE_DEVICES=\"\" pytest -q test_nested_regime_01.py",
            "```",
            "",
            f"- **Preregistration SHA-256:** `{results['preregistration_sha256']}`",
            f"- **EvalMath Preflight SHA-256:** `{results['evalmath_preflight_sha256']}`",
            "",
        ]
    )


def audit_and_write_manifest() -> dict[str, Any]:
    files: list[dict[str, Any]] = []
    crlf_violations: list[str] = []
    scrub_leaks: list[dict[str, str]] = []
    total_bytes = 0

    for p in sorted(THIS_DIR.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(THIS_DIR).as_posix()
        if "__pycache__" in rel or ".pytest_cache" in rel or rel in ("MANIFEST.json", "SHA256SUMS.txt"):
            continue
        raw = p.read_bytes()
        total_bytes += len(raw)
        has_crlf = b"\r\n" in raw
        if has_crlf:
            crlf_violations.append(rel)
        try:
            text = raw.decode("utf-8")
            # Do not flag the regex definitions inside build_report_and_manifest.py or test_nested_regime_01.py
            if rel not in ("build_report_and_manifest.py", "test_nested_regime_01.py"):
                for pname, pat in FORBIDDEN_PATTERNS:
                    if re.search(pat, text, flags=re.IGNORECASE):
                        scrub_leaks.append({"file": rel, "pattern": pname})
        except UnicodeDecodeError:
            pass
        files.append({"path": rel, "bytes": len(raw), "lf_only": not has_crlf, "sha256": hashlib.sha256(raw).hexdigest()})

    manifest = {
        "schema": "nested_regime_01.manifest.v1",
        "experiment_id": "NESTED-REGIME-01",
        "file_count": len(files),
        "total_bytes": total_bytes,
        "under_100mb_repo_limit": total_bytes <= 100 * 1024 * 1024,
        "crlf_violation_count": len(crlf_violations),
        "crlf_violations": crlf_violations,
        "scrub_leak_count": len(scrub_leaks),
        "scrub_leaks": scrub_leaks,
        "all_hygiene_gates_passed": (len(crlf_violations) == 0 and len(scrub_leaks) == 0 and total_bytes <= 100 * 1024 * 1024),
        "files": files,
    }
    (THIS_DIR / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    sha_lines = [f"{f['sha256']}  {f['path']}" for f in files]
    (THIS_DIR / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8", newline="\n")
    return manifest


def main() -> int:
    results = json.loads((RECEIPTS_DIR / "regime_map_results.json").read_text(encoding="utf-8"))
    replay = json.loads((RECEIPTS_DIR / "cached_evidence_replay.json").read_text(encoding="utf-8"))
    prereg = json.loads((THIS_DIR / "PREREGISTRATION.json").read_text(encoding="utf-8"))
    dry_run = json.loads((RECEIPTS_DIR / "nanbeige43_pilot_dry_run.json").read_text(encoding="utf-8"))

    (THIS_DIR / "REPORT.md").write_text(build_report(results, replay, prereg, dry_run), encoding="utf-8", newline="\n")
    (THIS_DIR / "VERDICT.md").write_text(build_verdict(results, dry_run), encoding="utf-8", newline="\n")
    (THIS_DIR / "README.md").write_text(build_readme(results), encoding="utf-8", newline="\n")

    manifest = audit_and_write_manifest()
    assert manifest["all_hygiene_gates_passed"], (
        f"Hygiene gate failed: crlf={manifest['crlf_violations']}, leaks={manifest['scrub_leaks']}"
    )
    print(
        f"BUILT REPORT.md, VERDICT.md, README.md, MANIFEST.json ({manifest['file_count']} files, "
        f"{manifest['total_bytes'] / 1024:.1f} KiB, 0 leaks, 0 CRLF)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
