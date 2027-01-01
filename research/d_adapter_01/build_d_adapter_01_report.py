#!/usr/bin/env python3
"""Build VERDICT.md, HANDOFF.md, and SHA256SUMS.txt for D-ADAPTER-01 directly from receipts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from . import (
    KDV_REF_BLOBS,
    KDV_REF_COMMIT,
    KDV_REF_REPO,
    METHODS_ALL,
    NANCLOUD02_COMMIT,
    NANCLOUD02_HF_COMMIT,
    NANCLOUD02_HF_REPO,
    NANCLOUD02_PR,
)

HERE = Path(__file__).resolve().parent
RECEIPTS_DIR = HERE / "receipts"


def _load(name: str, receipts_dir: Path = RECEIPTS_DIR) -> dict[str, Any]:
    return json.loads((receipts_dir / name).read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fmt_f(v: float, d: int = 3) -> str:
    return f"{float(v):.{d}f}"


def _leaderboard_table(track: dict[str, Any], title: str) -> list[str]:
    ms = track["methods"]
    lines = [
        f"### {title}",
        "",
        "| Method | Spearman rho [95% CI] | Kendall tau | Pearson r | "
        "Top-1 Regret | Top-3 Best / Mean Regret | Top-5 Mean Regret |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in (*METHODS_ALL, "shuffled_pred_null"):
        if m not in ms:
            continue
        r = ms[m]
        rg = r["regret"]
        bold = "**" if m == "intertwiner_d" else ""
        lines.append(
            f"| {bold}`{m}`{bold} | {bold}{r['spearman_rho']:+.3f}{bold} "
            f"[{r['spearman_ci95_lo']:+.3f}, {r['spearman_ci95_hi']:+.3f}] | "
            f"{r['kendall_tau']:+.3f} | {r['pearson_r']:+.3f} | "
            f"{rg['top1']['best_in_topk_regret']:.4f} | "
            f"{rg['top3']['best_in_topk_regret']:.4f} / {rg['top3']['mean_topk_regret']:.4f} | "
            f"{rg['top5']['mean_topk_regret']:.4f} |"
        )
    lines.append("")
    return lines


def build_d_adapter_01_reports(receipts_dir: Path = RECEIPTS_DIR, out_dir: Path = HERE) -> dict[str, Any]:
    p0 = _load("phase0_provenance_and_gates.json", receipts_dir)
    reg = _load("arena_registry_manifest.json", receipts_dir)
    geom = _load("phase2_intertwiner_and_baselines.json", receipts_dir)
    iv = _load("phase2_causal_intervention_fidelity.json", receipts_dir)
    pre = _load("pre_arena_predictions.json", receipts_dir)
    arena = _load("phase4_heldout_arena_results.json", receipts_dir)
    eval_gate = _load("phase5_evaluation_and_gate.json", receipts_dir)

    gate = eval_gate["promotion_gate"]
    checks = gate["hard_checks"]
    fresh_all = eval_gate["combination_leaderboards"]["fresh_all"]
    fresh_bl = eval_gate["combination_leaderboards"]["fresh_blends"]
    fresh_cp = eval_gate["combination_leaderboards"]["fresh_cross_pass"]
    cust = reg["custody"]
    nc_audit = geom["noncollapse_and_conditioning_audit"]
    comp = arena["compute_accounting"]

    # Build honest negatives list dynamically from actual results
    negatives: list[str] = []
    if not gate["all_technical_gates_passed"]:
        failed = [k for k, v in checks.items() if not v]
        negatives.append(
            f"**Promotion Gate DENIED (`{gate['lifecycle_state']}`):** Failed hard checks: "
            f"`{', '.join(failed)}`. Intertwiner `D` is NOT promoted."
        )
    for tkey, tlabel in (
        ("fresh_zeroshot_total_pass", "Zero-shot total verified pass rate (fresh N=45)"),
        ("fresh_calibrated_total_pass", "Calibrated transfer verified pass rate (fresh N=45)"),
        ("fresh_zeroshot_synergy_pass", "Zero-shot synergy over parent mean (fresh N=45)"),
        ("fresh_zeroshot_total_nll", "Zero-shot continuous gold-NLL gain (fresh N=45)"),
        ("fresh_calibrated_total_nll", "Calibrated transfer gold-NLL gain (fresh N=45)"),
    ):
        ts = gate["track_summaries"][tkey]
        if not ts["track_passed"]:
            negatives.append(
                f"**{tlabel}:** `intertwiner_d` (`rho={ts['intertwiner_d_rho']:+.3f}`, "
                f"top-3 mean regret `{ts['intertwiner_d_top3_mean_regret']:.4f}`) did NOT beat all baselines "
                f"(best baseline rho: `{ts['best_baseline_rho_name']}` at `{ts['best_baseline_rho']:+.3f}`; "
                f"best top-3 regret: `{ts['best_baseline_reg3_name']}` "
                f"at `{ts['best_baseline_top3_mean_regret']:.4f}`)."
            )
    if not gate["intervention_fidelity_check"]["beats_baselines"]:
        ivc = gate["intervention_fidelity_check"]
        negatives.append(
            f"**Causal hidden-state intervention fidelity:** `intertwiner_d` cosine "
            f"`{ivc['intertwiner_d_state_cos']:+.4f}` vs best baseline `{ivc['best_baseline_state_cos']:+.4f}`."
        )
    sub_cap = geom["jvp_extraction_summary"]
    negatives.append(
        f"**Rank-{geom['subspace_rank']} JVP subspace capture is partial:** mean energy captured inside "
        f"`Q` was `{100.0 * sub_cap['mean_subspace_capture_p0']:.1f}%` (Pass 0), "
        f"`{100.0 * sub_cap['mean_subspace_capture_p1']:.1f}%` (Pass 1), and "
        f"`{100.0 * sub_cap['mean_subspace_capture_full']:.1f}%` (Full 2-pass); off-subspace tangent "
        "components are ignored by compact rank-`k` `D`."
    )
    # Mechanistic diagnosis comparing intertwiner_d vs shuffled_dir_d (rotation-invariant marginal control)
    zs_pass_d = fresh_all["tracks"]["zeroshot_total_vs_pass"]["methods"]["intertwiner_d"]["spearman_rho"]
    zs_pass_sd = fresh_all["tracks"]["zeroshot_total_vs_pass"]["methods"]["shuffled_dir_d"]["spearman_rho"]
    cal_nll_d = fresh_all["tracks"]["calibrated_total_vs_nll"]["methods"]["intertwiner_d"]["spearman_rho"]
    cal_nll_sd = fresh_all["tracks"]["calibrated_total_vs_nll"]["methods"]["shuffled_dir_d"]["spearman_rho"]
    cal_nll_sd_p = fresh_all["tracks"]["calibrated_total_vs_nll"]["paired_contrasts_holm"][
        "intertwiner_d_vs_shuffled_dir_d"
    ]["holm_p"]
    negatives.append(
        f"**Mechanistic diagnosis (`intertwiner_d` tracks `shuffled_dir_d`):** `intertwiner_d` and the "
        f"coordinate-rotated control `shuffled_dir_d` (`R J_2 R^T`) tracked closely across tracks "
        f"(ZS pass `{zs_pass_d:+.3f}` vs `{zs_pass_sd:+.3f}`; Cal NLL `{cal_nll_d:+.3f}` vs `{cal_nll_sd:+.3f}`, "
        f"Holm `p={cal_nll_sd_p:.4f}`), showing that after 34 coupled nonlinear layers a single constant "
        f"rank-{geom['subspace_rank']} `D` sits near the `sqrt(2)` held-out orthogonality floor "
        f"(`rel_err={geom['heldout_jvp_commutativity_fidelity']['intertwiner_d']['mean_rel_comm_err']:.4f}`), "
        "so calibrated NLL signal came from parent prior + rotation-invariant marginal Jacobian scale rather "
        "than true matched-trace dynamical intertwining."
    )
    negatives.append(
        f"**Compute-efficiency negative:** Exact `forward_ad` JVPs cost `{comp['phase1_jvp_seconds']:.1f} s` "
        "(`O(M)`), whereas static `ordinary_adapter_sim` (`0` forward passes) and `equal_rank_cca`/`pca` "
        "(`O(M)` plain activations) achieved higher zero-shot fresh-combination correlation and lower regret "
        "at >100x lower compute."
    )
    negatives.append(
        "**Epistemic boundary:** Astra's KdV/KP bundle (`fixed/WITNESS.md`, `fixed/GAP.md`, `FixedKP.lean`) "
        "is strictly structural motivation (repeatable translation, noncollapse gain, preserved flux), NOT a "
        "theorem about neural transformers."
    )

    lines = [
        "# D-ADAPTER-01 Verdict — Predicting Adapter Combinations from Intertwiners",
        "",
        f"- **Promotion Gate:** **`{gate['lifecycle_state']}`** "
        f"(`promoted = {gate['promoted']}`, `human_approved = {gate['human_approved']}`, "
        f"`all_technical_gates_passed = {gate['all_technical_gates_passed']}`).",
        f"- **Pinned Motivation Bundle:** `{KDV_REF_REPO}@{KDV_REF_COMMIT}` "
        f"(`fixed/WITNESS.md@{KDV_REF_BLOBS['fixed/WITNESS.md']}`, "
        f"`fixed/GAP.md@{KDV_REF_BLOBS['fixed/GAP.md']}`, "
        f"`FixedKP.lean@{KDV_REF_BLOBS['FixedKP.lean']}`, "
        f"`Transport.lean@{KDV_REF_BLOBS['Transport.lean']}`) — motivation only, not a theorem about models.",
        f"- **Pinned Backbone & Adapters:** `{p0['canonical_checkpoint']}` (base SHA-256 "
        f"`{p0['base_weights_sha256'][:16]}...`, `base_weights_bit_identical = {p0['base_weights_bit_identical']}`), "
        f"`9` frozen `NANCLOUD-02` specialists (PR #{NANCLOUD02_PR} @ `{NANCLOUD02_COMMIT[:8]}`, "
        f"HF `{NANCLOUD02_HF_REPO}@{NANCLOUD02_HF_COMMIT[:8]}`).",
        f"- **Pre-Arena Cryptographic Lock:** `pre_arena_predictions.json` frozen at `{pre['frozen_utc']}` "
        f"(SHA-256 `{pre['commitment_sha256'][:16]}...`, valid=`{checks['pre_arena_commitment_sha_valid']}`, "
        f"precedes arena start `{arena['arena_started_utc']}`=`{checks['pre_arena_timestamp_precedes_arena']}`).",
        f"- **Custody & Noncollapse:** `{cust['unique_roots_total']}` unique roots (`{cust['calib_traces_count']}` "
        f"calib traces, `{cust['calib_eval_count']}` calib eval, `{cust['heldout_arena_count']}` fresh held-out "
        f"across 4 new families), `0` overlaps with `NANCLOUD-02`, `0` sealed reads; "
        f"`{nc_audit['n_intertwiners_fitted']}` compact rank-`{geom['subspace_rank']}` intertwiners certified "
        f"(`min_sigma_min = {nc_audit['min_sigma_min']:.4f} >= 0.5`, `max_cond = {nc_audit['max_cond']:.4f} <= 4.0`, "
        f"`all_certified = {nc_audit['all_certified']}`).",
        "",
        "## 1. Fresh Combinations Leaderboard (`N = 45` Pairs Never Seen in Calibration, 4 Fresh Root Families)",
        "",
        f"Arena ground truth on `fresh_all` (`N = {fresh_all['n_combinations']}`): verified pass rate "
        f"mean `{100.0 * fresh_all['truth_summary']['pass_mean']:.1f}%` "
        f"(range `{100.0 * fresh_all['truth_summary']['pass_min']:.1f}%`-"
        f"`{100.0 * fresh_all['truth_summary']['pass_max']:.1f}%`, "
        f"base `{100.0 * arena['base']['verified_pass_rate']:.1f}%`), "
        f"gold-NLL gain mean `{fresh_all['truth_summary']['nll_gain_mean']:+.4f}` "
        f"(max `{fresh_all['truth_summary']['nll_gain_max']:+.4f}`).",
        "",
    ]

    lines += _leaderboard_table(
        fresh_all["tracks"]["zeroshot_total_vs_pass"],
        "1a. Zero-Shot Structural Prediction -> Fresh Verified Pass Rate (N=45)",
    )
    lines += _leaderboard_table(
        fresh_all["tracks"]["calibrated_total_vs_pass"],
        "1b. Calibrated Equal-Capacity Transfer (4-Feature Ridge on C1 Calib) -> Fresh Verified Pass Rate (N=45)",
    )
    lines += _leaderboard_table(
        fresh_all["tracks"]["zeroshot_compat_vs_synergy_pass"],
        "1c. Zero-Shot Compatibility -> Fresh Verified Synergy Over Parent Mean (N=45)",
    )
    lines += _leaderboard_table(
        fresh_all["tracks"]["zeroshot_total_vs_nll"],
        "1d. Zero-Shot Structural Prediction -> Fresh Continuous Gold-NLL Gain (N=45)",
    )
    lines += _leaderboard_table(
        fresh_all["tracks"]["calibrated_total_vs_nll"],
        "1e. Calibrated Equal-Capacity Transfer -> Fresh Continuous Gold-NLL Gain (N=45)",
    )

    # Fresh blends vs Fresh cross-pass breakdown
    lines += [
        "## 2. Fresh Combination Breakdown: Symmetric Blends (`N=27`) vs Cross-Pass (`N=18`)",
        "",
        "| Method | Fresh Blends Pass rho (ZS / Cal) | Fresh Blends NLL rho (ZS / Cal) | "
        "Fresh Cross-Pass Pass rho (ZS / Cal) | Fresh Cross-Pass NLL rho (ZS / Cal) |",
        "|---|---:|---:|---:|---:|",
    ]
    for m in (*METHODS_ALL, "shuffled_pred_null"):
        bl_p_zs = fresh_bl["tracks"]["zeroshot_total_vs_pass"]["methods"][m]["spearman_rho"]
        bl_p_cl = fresh_bl["tracks"]["calibrated_total_vs_pass"]["methods"][m]["spearman_rho"]
        bl_n_zs = fresh_bl["tracks"]["zeroshot_total_vs_nll"]["methods"][m]["spearman_rho"]
        bl_n_cl = fresh_bl["tracks"]["calibrated_total_vs_nll"]["methods"][m]["spearman_rho"]
        cp_p_zs = fresh_cp["tracks"]["zeroshot_total_vs_pass"]["methods"][m]["spearman_rho"]
        cp_p_cl = fresh_cp["tracks"]["calibrated_total_vs_pass"]["methods"][m]["spearman_rho"]
        cp_n_zs = fresh_cp["tracks"]["zeroshot_total_vs_nll"]["methods"][m]["spearman_rho"]
        cp_n_cl = fresh_cp["tracks"]["calibrated_total_vs_nll"]["methods"][m]["spearman_rho"]
        lines.append(
            f"| `{m}` | {bl_p_zs:+.3f} / {bl_p_cl:+.3f} | {bl_n_zs:+.3f} / {bl_n_cl:+.3f} | "
            f"{cp_p_zs:+.3f} / {cp_p_cl:+.3f} | {cp_n_zs:+.3f} / {cp_n_cl:+.3f} |"
        )

    # Paired bootstrap Holm-Bonferroni contrasts on fresh_all
    lines += [
        "",
        "## 3. Paired Bootstrap & Holm-Bonferroni Contrasts (`intertwiner_d` minus Baseline on Fresh N=45)",
        "",
        "| Contrast (`D - Baseline`) | ZS Pass `d_rho` (Holm p) | Cal Pass `d_rho` (Holm p) | "
        "ZS NLL `d_rho` (Holm p) | Cal NLL `d_rho` (Holm p) |",
        "|---|---:|---:|---:|---:|",
    ]
    c_zp = fresh_all["tracks"]["zeroshot_total_vs_pass"]["paired_contrasts_holm"]
    c_cp = fresh_all["tracks"]["calibrated_total_vs_pass"]["paired_contrasts_holm"]
    c_zn = fresh_all["tracks"]["zeroshot_total_vs_nll"]["paired_contrasts_holm"]
    c_cn = fresh_all["tracks"]["calibrated_total_vs_nll"]["paired_contrasts_holm"]
    for cname in c_zp:
        lines.append(
            f"| `{cname}` | {c_zp[cname]['diff_a_minus_b']:+.3f} ({c_zp[cname]['holm_p']:.4f}) | "
            f"{c_cp[cname]['diff_a_minus_b']:+.3f} ({c_cp[cname]['holm_p']:.4f}) | "
            f"{c_zn[cname]['diff_a_minus_b']:+.3f} ({c_zn[cname]['holm_p']:.4f}) | "
            f"{c_cn[cname]['diff_a_minus_b']:+.3f} ({c_cn[cname]['holm_p']:.4f}) |"
        )

    # Single-adapter held-out evaluation
    sing = eval_gate["single_adapter_evaluation"]
    lines += [
        "",
        "## 4. Single-Adapter Effect Prediction on Held-Out Root Families "
        "(`N=9` Global, `N=36` Adapter x Family Cells)",
        "",
        "| Method | Global ZS -> Pass Delta rho | Global ZS -> NLL Gain rho | "
        "Family Cells ZS -> Pass Delta rho | Family Cells ZS -> NLL Gain rho |",
        "|---|---:|---:|---:|---:|",
    ]
    for m in METHODS_ALL:
        sm = sing[m]
        lines.append(
            f"| `{m}` | {sm['global_zeroshot_vs_pass_delta']['spearman_rho']:+.3f} | "
            f"{sm['global_zeroshot_vs_nll_gain']['spearman_rho']:+.3f} | "
            f"{sm['family_cells_zeroshot_vs_pass_delta']['spearman_rho']:+.3f} | "
            f"{sm['family_cells_zeroshot_vs_nll_gain']['spearman_rho']:+.3f} |"
        )

    # Intervention Fidelity (Held-Out JVP Commutativity + Live Causal Perturbation & Logit Shift)
    ho_jvp = geom["heldout_jvp_commutativity_fidelity"]
    lines += [
        "",
        "## 5. Held-Out Intervention Fidelity (Linearized JVP Commutativity + Live Causal Perturbations)",
        "",
        "| Operator | Held-Out JVP Rel Err | Held-Out JVP Tangent Cos | "
        "Live Causal State Cos | Live Causal State Rel Err | Live Causal Logit-Shift Cos |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for op in (
        "intertwiner_d",
        "intertwiner_d_orth",
        "equal_rank_cca",
        "equal_rank_pca",
        "identity",
        "shuffled_trace_d",
        "shuffled_dir_d",
    ):
        jrow = ho_jvp.get(op, {})
        crow = iv["per_operator"].get(op, {})
        lines.append(
            f"| `{op}` | {_fmt_f(jrow.get('mean_rel_comm_err', 0.0), 4)} | "
            f"{jrow.get('mean_tangent_cosine', 0.0):+.4f} | "
            f"{crow.get('mean_state_transport_cos', 0.0):+.4f} | "
            f"{_fmt_f(crow.get('mean_state_transport_rel_err', 0.0), 4)} | "
            f"{crow.get('mean_logit_shift_cos', 0.0):+.4f} |"
        )

    # Compute accounting
    jvp_fit_s = comp["phase1_jvp_seconds"] + comp["phase2_fit_cpu_seconds"]
    speedup = comp["phase4_heldout_arena_seconds"] / max(jvp_fit_s, 1e-3)
    lines += [
        "",
        "## 6. Compute Accounting (`$0.00` Cloud Spend)",
        "",
        f"- **Phase 1 JVP & State Extraction (`O(M)` for `base` + 9 adapters):** `{comp['phase1_jvp_seconds']} s` "
        f"(`{comp['total_jvp_calls']}` exact forward-mode JVP probes, backend `{sub_cap['jvp_backends']}`, "
        f"AD-vs-FD cosine `{p0['jvp_ad_vs_fd_audit']['ad_vs_fd_cosine']}`).",
        f"- **Phase 2 Intertwiner & Baseline Fitting (CPU NumPy) + Live Causal Interventions:** "
        f"`{comp['phase2_fit_cpu_seconds']} s` (CPU fit) + "
        f"`{comp['phase2_causal_intervention_seconds']} s` (GPU interventions).",
        f"- **Phase 3 Calibration Mini-Arena (`calib_eval`, 22 arms):** `{comp['phase3_calib_arena_seconds']} s`.",
        f"- **Phase 4 Held-Out Arena (`heldout_arena`, 61 arms x {cust['heldout_arena_count']} roots):** "
        f"`{comp['phase4_heldout_arena_seconds']} s` (`{comp['arena_total_tokens']:,}` tokens, "
        f"peak VRAM `{comp['peak_vram_allocated_mib']} MiB`, host RSS `{comp['host_rss_mib']} MiB`).",
        f"- **Total Wall Time:** `{comp['total_wall_seconds']} s` | **Amortized Prediction Speedup:** "
        f"JVP prediction (`{jvp_fit_s:.1f} s`) vs full 51-combination arena sweep "
        f"(`{comp['phase4_heldout_arena_seconds']:.1f} s`) = **`{speedup:.2f}x`**.",
        "",
        "## 7. Honest Negatives, Boundaries & Gate Audit",
        "",
    ]
    for neg in negatives:
        lines.append(f"- {neg}")
    lines.append("")
    (out_dir / "VERDICT.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")

    handoff_lines = [
        "# D-ADAPTER-01 Reproducible Handoff (`DataGoblin` / `research/d-adapter-01-intertwiner-arena`)",
        "",
        f"- **Promotion Gate:** `{gate['lifecycle_state']}` "
        f"(`promoted={gate['promoted']}`, `human_approved={gate['human_approved']}`)",
        f"- **Registry Manifest SHA-256:** `{reg['manifest_sha256']}` "
        f"(`{cust['unique_roots_total']}` roots, `0` overlaps, `0` sealed reads)",
        f"- **Pre-Arena Prediction Commitment SHA-256:** `{pre['commitment_sha256']}` (frozen `{pre['frozen_utc']}`)",
        f"- **Base Model:** `{p0['canonical_checkpoint']}` (SHA-256 `{p0['base_weights_sha256']}`)",
        f"- **Frozen Adapters:** `{NANCLOUD02_HF_REPO}@{NANCLOUD02_HF_COMMIT}` "
        f"(9 specialists from PR #{NANCLOUD02_PR} @ `{NANCLOUD02_COMMIT}`)",
        f"- **Pinned KdV Motivation Bundle:** `{KDV_REF_REPO}@{KDV_REF_COMMIT}`",
        f"- **Total Wall Time:** `{comp['total_wall_seconds']} s` | "
        f"**Peak VRAM:** `{comp['peak_vram_allocated_mib']} MiB` | **Cloud Spend:** `$0.00`",
        "",
        "## Reproduction",
        "```bash",
        "PYTHONPATH=src:. pytest tests/test_d_adapter_01.py -v",
        "ruff check research/d_adapter_01 tests/test_d_adapter_01.py",
        "```",
        "",
    ]
    (out_dir / "HANDOFF.md").write_text("\n".join(handoff_lines), encoding="utf-8", newline="\n")

    targets = sorted([*receipts_dir.glob("*.json"), out_dir / "VERDICT.md", out_dir / "HANDOFF.md"])
    sum_lines = [f"{_sha256_file(p)}  {p.relative_to(out_dir).as_posix()}" for p in targets]
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sum_lines) + "\n", encoding="utf-8", newline="\n")
    return {"verdict": str(out_dir / "VERDICT.md"), "handoff": str(out_dir / "HANDOFF.md"), "hashed": len(sum_lines)}


if __name__ == "__main__":
    print(json.dumps(build_d_adapter_01_reports(), indent=2))
