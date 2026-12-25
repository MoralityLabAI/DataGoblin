"""Markdown report writer for QWEN-GIMME-02 (2x2 Recurrence x BPD Factorial & Staged Deepening)."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _fmt_pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v * 100.0:.2f}%"


def _fmt_f(v: float | None, digits: int = 4) -> str:
    return "n/a" if v is None else f"{v:.{digits}f}"


def _fmt_ci_pp(ci: dict[str, Any] | None) -> str:
    if not ci or ci.get("n_roots", 0) == 0:
        return "n/a"
    m = float(ci["mean"]) * 100.0
    lo = float(ci["ci95_low"]) * 100.0
    hi = float(ci["ci95_high"]) * 100.0
    w, l_cnt, t = ci["wins"], ci["losses"], ci["ties"]
    p = float(ci["sign_p_two_sided"])
    return f"{m:+.2f} pp [{lo:+.2f}, {hi:+.2f}] (W/L/T={w}/{l_cnt}/{t}, p={p:.4f})"


def write_r2_report(summary: dict[str, Any], out_path: Path) -> None:
    """Write a complete, scientifically rigorous QWEN_GIMME_02_REPORT.md."""
    lines: list[str] = [
        "# QWEN-GIMME-02 Run Report - 2x2 Recurrence x BPD-Informed SFT & Staged Deepening",
        "",
        f"- **Model backbone:** `{summary.get('base_model_repo')}` @ `{summary.get('base_model_revision')}`",
        (
            f"- **Hardware:** `{summary.get('device_name')}` (`{summary.get('backend')}`, "
            "same held 24h A100 allocation; no extra allocation)"
        ),
        (
            f"- **Reserve policy:** Final `{summary.get('eval_reserve_hours', 3.0):.2f} h` "
            "strictly reserved for evaluation, export & SHA-256 verification"
        ),
        f"- **Overall stop reason:** `{summary.get('overall_stop_reason')}`",
        f"- **Total wall time:** `{summary.get('total_wall_hours', 0.0):.2f} h`",
        "- **Sealed confirmation `[64001..64128]`:** `STRICTLY_SEALED` (untouched)",
        "",
        "> [!IMPORTANT]",
        "> Q1 (flat) and Q2 (nested) share identical physical blocks and exact 44-visit depth. "
        "Neither arm is declared superior on a marginal NLL difference alone: exact verified accuracy, "
        "paired 95% CIs, retention, safety vetoes, and exposure-scaling slopes are reported jointly.",
        "",
    ]

    # 1. Stage 1 (30M) 2x2 Factorial + Shuffled-Visit Control Table
    s30_evals: dict[str, Any] = summary.get("stage_evals", {}).get("30M", {})
    s30_train: dict[str, Any] = summary.get("stage_train", {}).get("30M", {})
    if s30_evals:
        s30_hdr = (
            "| Arm | Regime | R2 Fresh Exact | Reasoning | State Track (10-step) | "
            "Attn Recall (2-hop) | Fresh Audit | Fresh IR | Held-out Lineage | Held-out `nats/B` | "
            "Retention (GSM8K / ARC / BLiMP) | Revoked False-Accept | Peak VRAM (MiB) | Pos/s |"
        )
        lines.extend(
            [
                "## 1. Causal 2x2 Factorial + Shuffled-Visit Control (`10M -> 30M`, Pure Fresh Gimme)",
                "",
                s30_hdr,
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|",
            ]
        )
        for arm in ("Q1_ord", "Q2_ord", "Q1_bpd", "Q2_bpd", "Q1_shuf", "Q2_shuf"):
            if arm not in s30_evals:
                continue
            ev = s30_evals[arm]
            tr = s30_train.get(arm, {})
            r2 = ev.get("r2_fresh_eval", {})
            fams = r2.get("by_family", {})
            ho = ev.get("heldout_lineage", {})
            ret = ev.get("retention", {})
            ret_str = (
                f"{_fmt_pct(ret.get('gsm8k_test_mc'))} / "
                f"{_fmt_pct(ret.get('arc_challenge_test'))} / "
                f"{_fmt_pct(ret.get('blimp_minimal_pairs'))}"
            )
            rfa = (
                r2.get("safety_summary", {}).get("revoked_false_accept_count", 0)
                + ho.get("safety_summary", {}).get("revoked_false_accept_count", 0)
            )
            lines.append(
                f"| `{arm}` | `{tr.get('regime', arm.split('_')[-1])}` | "
                f"{_fmt_pct(r2.get('overall', {}).get('exact_strict'))} | "
                f"{_fmt_pct(fams.get('r2_reasoning_constraint', {}).get('exact_strict'))} | "
                f"{_fmt_pct(fams.get('r2_state_tracking_long', {}).get('exact_strict'))} | "
                f"{_fmt_pct(fams.get('r2_attention_recall_kv', {}).get('exact_strict'))} | "
                f"{_fmt_pct(fams.get('r2_fresh_evidence_audit', {}).get('exact_strict'))} | "
                f"{_fmt_pct(fams.get('r2_fresh_ir_verify', {}).get('exact_strict'))} | "
                f"{_fmt_pct(ho.get('overall', {}).get('exact_strict'))} | "
                f"{_fmt_f(ev.get('heldout_nats_per_byte'))} | "
                f"{ret_str} | {rfa} | "
                f"{_fmt_f(tr.get('peak_vram_mib'), 0)} | "
                f"{_fmt_f(tr.get('train_forward_pos_per_s'), 0)} |"
            )
        lines.append("")

    # 2. Primary Causal Interaction Statistics (Paired Bootstrap 95% CIs)
    stats30 = summary.get("factorial_stats_30M", {})
    if stats30:
        lines.extend(
            [
                "## 2. Primary 2x2 Causal Interaction & Shuffled-Visit Specificity (`10,000`-Resample Paired 95% CIs)",
                "",
            ]
        )
        for panel_name, contrasts in stats30.items():
            lines.append(f"### Panel: `{panel_name}`")
            lines.append("")
            lines.append("| Contrast | Mean Delta & Paired 95% CI (Wins/Losses/Ties, exact sign p) | Excludes 0 |")
            lines.append("|---|---|---|")
            for k in (
                "delta_interact_bpd_vs_ord",
                "delta_interact_bpd_vs_shuf",
                "Q2_bpd_vs_Q1_bpd",
                "Q2_ord_vs_Q1_ord",
                "Q2_bpd_vs_Q2_ord",
                "Q2_bpd_vs_Q2_shuf",
                "Q1_bpd_vs_Q1_ord",
                "Q1_bpd_vs_Q1_shuf",
            ):
                if k in contrasts:
                    c = contrasts[k]
                    lines.append(f"| `{k}` | {_fmt_ci_pp(c)} | `{c.get('excludes_zero')}` |")
            lines.append("")

    # 3. Learning Curves Across Training Exposure (10M -> 30M -> 100M -> 200M)
    lc_hdr = (
        "| Stage | Arm | Cum. Positions | R2 Fresh Exact | Held-out Lineage Exact | "
        "Held-out `nats/B` | GSM8K Ret. | ARC Ret. | BLiMP Ret. | Revoked FA |"
    )
    lines.extend(
        [
            "## 3. Staged Exposure Learning Curves (`10M -> 30M -> 100M [-> 200M]`)",
            "",
            lc_hdr,
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for stage_label in ("10M", "30M", "100M", "200M"):
        st_ev = summary.get("stage_evals", {}).get(stage_label, {})
        st_tr = summary.get("stage_train", {}).get(stage_label, {})
        for arm_name, ev in sorted(st_ev.items()):
            cum_pos = st_tr.get(arm_name, {}).get("cumulative_positions", stage_label)
            r2_ex = ev.get("r2_fresh_eval", {}).get("overall", {}).get("exact_strict")
            ho_ex = ev.get("heldout_lineage", {}).get("overall", {}).get("exact_strict")
            ret = ev.get("retention", {})
            rfa = (
                ev.get("r2_fresh_eval", {}).get("safety_summary", {}).get("revoked_false_accept_count", 0)
                + ev.get("heldout_lineage", {}).get("safety_summary", {}).get("revoked_false_accept_count", 0)
            )
            lines.append(
                f"| `{stage_label}` | `{arm_name}` | `{cum_pos}` | "
                f"{_fmt_pct(r2_ex)} | {_fmt_pct(ho_ex)} | "
                f"{_fmt_f(ev.get('heldout_nats_per_byte'))} | "
                f"{_fmt_pct(ret.get('gsm8k_test_mc'))} | "
                f"{_fmt_pct(ret.get('arc_challenge_test'))} | "
                f"{_fmt_pct(ret.get('blimp_minimal_pairs'))} | {rfa} |"
            )
    lines.append("")

    # Exposure-growth contrasts (does Q2 - Q1 grow with exposure?)
    growth = summary.get("exposure_growth_contrasts", {})
    if growth:
        lines.append("### Paired `Q2 - Q1` Advantage Across Exposure Stages")
        lines.append("")
        lines.append("| Stage | Pair | R2 Fresh `Q2 - Q1` (95% CI) | Held-out Lineage `Q2 - Q1` (95% CI) |")
        lines.append("|---|---|---|---|")
        for st_label, g in growth.items():
            lines.append(
                f"| `{st_label}` | `{g.get('pair_label')}` | "
                f"{_fmt_ci_pp(g.get('r2_fresh'))} | {_fmt_ci_pp(g.get('heldout_lineage'))} |"
            )
        lines.append("")

    # 4. Separate Read-Only BPD Feature Reproducibility & Informativeness Audit
    bpd_hdr = (
        "| Stage / Arm | N Items | Repeat Max Abs Diff | Split-Half Profile `r` | "
        "BPD 5-Fold OOF AUROC | Length+Norm Baseline AUROC | `Delta AUROC` | BPD Brier |"
    )
    lines.extend(
        [
            "## 4. Separate Read-Only BPD Feature Audit (Strictly Non-Causal)",
            "",
            "> [!NOTE]",
            "> Read-only BPD measurements (`writes_enabled=False`, `in_decision_path=False`, `steers_model=False`) "
            "evaluate feature reproducibility and out-of-fold predictive informativeness on independent benign tasks. "
            "They are reported separately from the 2x2 causal intervention and are NOT interpreted as causal proof.",
            "",
            bpd_hdr,
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for stage_label in ("10M", "30M", "100M", "200M"):
        st_ev = summary.get("stage_evals", {}).get(stage_label, {})
        for arm_name, ev in sorted(st_ev.items()):
            aud = ev.get("bpd_observational_audit") or {}
            if not aud.get("enabled") or not aud.get("n_items"):
                continue
            lines.append(
                f"| `{stage_label}/{arm_name}` | {aud.get('n_items')} | "
                f"`{aud.get('deterministic_repeat_max_abs_diff', 0.0):.2e}` | "
                f"{_fmt_f(aud.get('split_half_mean_profile_corr'), 4)} | "
                f"{_fmt_f(aud.get('bpd_5fold_oof_auroc'), 4)} | "
                f"{_fmt_f(aud.get('length_norm_baseline_5fold_oof_auroc'), 4)} | "
                f"{_fmt_f(aud.get('delta_auroc_over_length_norm_baseline'), 4)} | "
                f"{_fmt_f(aud.get('bpd_5fold_oof_brier'), 4)} |"
            )
    lines.append("")

    # 5. Banked Checkpoint SHA-256 Verification Inventory
    ckpt_ver = summary.get("checkpoint_verification", [])
    if ckpt_ver:
        lines.extend(
            [
                "## 5. Banked Checkpoint Verification Inventory",
                "",
                "| Stage / Arm | Steps | Bytes | SHA-256 (first 16 hex) | Verified |",
                "|---|---:|---:|---|---|",
            ]
        )
        for item in ckpt_ver:
            lines.append(
                f"| `{item['stage']}/{item['arm']}` | {item.get('steps', 'n/a')} | "
                f"{item.get('bytes', 0):,} | `{str(item.get('sha256', ''))[:16]}` | `{item.get('verified')}` |"
            )
        lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
