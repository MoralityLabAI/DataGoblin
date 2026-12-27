"""Build scrubbed, publication-ready Markdown report and compact JSON index for SFT v2 Replay audit."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


def _fmt(v: float | None, digits: int = 4, pct: bool = False, signed: bool = False) -> str:
    if v is None:
        return "n/a"
    if pct:
        val = 100.0 * float(v)
        return f"{val:+.{digits}f}%" if signed else f"{val:.{digits}f}%"
    return f"{float(v):+.{digits}f}" if signed else f"{float(v):.{digits}f}"


def _scrub_text(s: str) -> str:
    s = re.sub(r"[A-Za-z]:\\[^\s\"'`,]+", "<LOCAL_PATH>", s)
    return s


def build_report(
    v2_work_dir: Path,
    v1_metrics_json: Path,
    publish_dir: Path,
) -> Path:
    final_dir = v2_work_dir / "final_7arm"
    v2_sum = json.loads((final_dir / "sft_v2_summary.json").read_text(encoding="utf-8-sig"))
    cal_log_path = v2_work_dir / "calibration_log.json"
    cal_log = json.loads(cal_log_path.read_text(encoding="utf-8-sig")) if cal_log_path.is_file() else {}
    v1_arms = json.loads(v1_metrics_json.read_text(encoding="utf-8-sig")) if v1_metrics_json.is_file() else {}

    arms_order = [
        "direct",
        "a2",
        "flat_matched",
        "nested_ce",
        "nested_generic_aux",
        "nested_bpd_metacoda",
        "nested_shuffled_credit",
    ]
    arms = v2_sum["arms"]
    hp = v2_sum["hyperparams"]
    em_summary = v2_sum["evalmath_preflight_v2"]
    em_dir = final_dir / "evalmath_preflight_v2"

    # Enrich EvalMath summary from authoritative *_report.json files
    em_enriched: dict[str, Any] = {}
    for cid, rec in sorted(em_summary.items()):
        row = dict(rec)
        rp = em_dir / f"{cid}_report.json"
        if rp.is_file():
            rep = json.loads(rp.read_text(encoding="utf-8-sig"))
            row["verdict"] = rep.get("verdict")
            row["compute_allocation_verdict"] = rep.get("compute_allocation_verdict")
            row["confirmation_authorized"] = rep.get("confirmation_authorized")
            row["recommended_confirm_units"] = rep.get("approx_worlds_for_80pct_power")
            row["mechanistic_variation_floor"] = rep.get("mechanistic_variation_floor")
            row["reasons"] = rep.get("reasons")
        em_enriched[cid] = row
    v2_sum["evalmath_preflight_v2"] = em_enriched

    # Load full per-arm selective prediction Acc@50% from cells
    sel_dec: dict[str, dict[str, Any]] = {}
    for a in arms_order:
        cp = final_dir / f"cell_v2_seed{v2_sum['seed']}_{a}.json"
        if cp.is_file():
            c = json.loads(cp.read_text(encoding="utf-8-sig"))
            sel_dec[a] = c["eval_post_sft"]["dev_decision_v2"]["behavioral_uncertainty"]

    lines: list[str] = []
    lines.append("# NMC-100M-PREREG-01 — Replay-Anchored SFT v2 & Calibrated Behavioral Audit (`100m_param` × `60M` Tokens, Seed `20261224`)")
    lines.append("")
    lines.append("- **Base Checkpoints:** Identical 7 verified `100,288,640`-param 60M pretraining checkpoints (`AlephFunk/nmc-100m-60m-seed20261224`, `shared_init_sha256=7732d985ea9d`, `corpus_sha256=976cda720083`).")
    lines.append(f"- **Replay-Anchored SFT v2 Recipe (exact matched across all 7 arms):** `n_steps={hp['n_steps']}`, `lr={hp['lr_sft']}`, `replay_weight={hp['replay_weight']}` (`{hp['sft_micro_per_step']}×{hp['sft_batch_size']}` SFT examples/step + `{hp['replay_micro_per_step']}×{hp['replay_batch_size']}×{hp['replay_seq_len']}` already-seen pretraining replay tokens/step from `packs[0:28800]`), `lambda_aux={hp['lambda_aux']}` (`0.0` for ordinary CE arms), `sft_v2_sha256={v2_sum['sft_v2_sha256'][:16]}`, `replay_sha256={v2_sum['replay_sha256'][:16]}`.")
    lines.append("- **Strict Seals & Disjointness:** `SHA256SUMS.json` 10/10 frozen preregistration files untouched; `nmc_confirm_sealed [64001..64128]` strictly SEALED & UNTOUCHED; `0` train/eval problem-key overlap across all 6 families (including unseen `S3` `(init_s, ops[0])` holdout buckets for `L in {2,3}` and unseen beyond-horizon `L in {4,5,6}`).")
    lines.append("")

    # Executive Verdict & Go/No-Go Decision
    lines.append("## Executive Verdict & `1B` Silico Go/No-Go Decision")
    lines.append("")
    lines.append("**Recommendation: HOLD / NO-GO on spending Silico H100 hours on `P1((A2)^2 B3 M1)^2 C7` as currently trained (`lambda_aux=0.10` active during SFT).**")
    lines.append("")
    lines.append("1. **Forgetting Fix Succeeded Completely (and Eliminated the v1 Aux Forgetting Discrepancy):**")
    lines.append("   - Adding `40%` already-seen pretraining replay cut `dev_panel` forgetting by **`4.3×–11.3×`** across all 7 arms (`+0.243..+0.645` in v1 → **`+0.0560..+0.0584` in v2**, virtually identical across every arm!).")
    lines.append("   - Consequently, **`nested_bpd_metacoda` (`1.0173`) and `nested_generic_aux` (`1.0174`) preserved their full `−50 mnats/B` LM lead over `a2` (`1.0673`) / `direct` (`1.0653`) and `−23 mnats/B` over `flat_matched` (`1.0401`) Post-SFT**, with `nested_bpd_metacoda` also keeping #1 Post-SFT `BLiMP` (`57.3%`, though `EWoK` dropped `53.1% → 31.2%` on `bpd_metacoda` and `shuffled_credit`).")
    lines.append("2. **Banked Negative #1 — Non-Saturated Counterfactual Decision Reasoning (`dev_decision_v2`) Reversed Against Nested + Aux:**")
    lines.append("   - Replacing ceiling-saturated `dev_gb` (100%) with 4-choice multi-constraint counterfactual triage/provenance + abstention (`dev_decision_v2`, 25% chance) cleanly separated all 7 arms off floor and ceiling (**`40.5%–56.6%` FC / `14.1%–27.1%` strict triple**).")
    lines.append("   - **`a2` was #1 (`56.6%` FC / `27.1%` strict), beating `direct` (`50.2%` / `26.6%`), `flat_matched` (`49.5%` / `26.0%`), `nested_ce` (`48.6%` / `21.9%`), `nested_bpd_metacoda` (`42.5%` / `18.2%`, `−14.1 pp` FC / `−8.9 pp` strict vs `a2`!), `nested_shuffled_credit` (`42.0%` / `17.7%`), and `nested_generic_aux` (`40.5%` / `14.1%`).**")
    lines.append("   - All three aux-supervised nested arms suffered a `−6` to `−8 pp` SFT behavioral penalty relative to `nested_ce` (`48.6%`) — consistent with intermediate stage-readout LM CE (`lambda_aux=0.10` at visits 4, 8, 12, 16) interfering with late-layer constraint integration during SFT — AND even without aux (`nested_ce`), nested ordering trailed `a2` and `flat_matched`.")
    lines.append("   - `state_tracking_v2` (`fsm_s3`, `kg_traversal`, `affine_mod5`, `belief_swap`) stayed at chance (`17.4%–19.2%` FC, `0.0%–0.5%` strict) across all 7 arms in single-pass latent inference at 100M/60M despite `L ∈ {1,2,3}` curriculum.")
    lines.append("3. **Banked Negative #2 — The v1 BPD Depth-Shift Stability Advantage Evaporated Under Replay:**")
    lines.append("   - Under replay-anchored SFT, `k4−k2` retention drift collapsed `3×–10×` across every arm (`+0.0165..+0.0360`). `nested_bpd_metacoda` (`+0.0199`) tied `nested_shuffled_credit` (`+0.0204`) and `nested_ce` (`+0.0207`) and slightly trailed `nested_generic_aux` (`+0.0165`).")
    lines.append("   - On **behavioral** depth-shift (`decision_v2` `k2 → k4`), **`flat_matched` gained `+4.0 pp` (`49.5% → 53.5%`)** and `direct` gained `+1.6 pp` (`50.2% → 51.7%`), whereas `nested_bpd_metacoda` moved only `+0.7 pp` (`42.5% → 43.2%`, still `−10.3 pp` below `flat_matched` and `a2`).")
    lines.append("4. **Banked Positive + Honest Boundary — Pre-`C7` `M₁` Behavioral Calibration Works, But Adds Zero Lift Over Softmax:**")
    lines.append("   - Replay fully preserved token-level `M₁` calibration on `nested_bpd_metacoda` (**`AUROC 0.780`, `Brier 0.145`, `ECE 0.030`, `progress r = +0.729`** vs `shuffled_credit` `AUROC 0.574`, `progress r = −0.628` and `generic_aux` `AUROC 0.487`).")
    lines.append("   - On `dev_decision_v2`, **`nested_bpd_metacoda`'s zero-parameter pre-`C7` `M₁` readout achieved `AUROC = 0.712`, `ECE = 0.058`, lifting selective accuracy `42.2% → 57.3%` at 50% coverage** — matching its own final-layer softmax (`AUROC 0.718`, `57.3%`) **7 blocks earlier** (vs `flat_matched` `0.262`, `generic_aux` `0.297`, `nested_ce` `0.430`, `shuffled_credit` `0.602`).")
    lines.append("   - **Boundary:** Combining `M₁ + softmax` did **not** beat final-layer softmax alone (`ΔAURC = +0.0115`), and `a2`'s ordinary softmax at 50% coverage (`74.0%`, `AUROC 0.775`) beat `nested_bpd_metacoda` (`57.3%`) by **`+16.7 pp`**.")
    lines.append("5. **EvalMath Preflight Gate (`0 / 17` Passed):** All `17 / 17` contrasts returned `REDESIGN_INTERVENTION` (`13` `NO_POSITIVE_PILOT_SIGNAL`, `4` `TARGET_BELOW_EFFECT_FLOOR`, `confirmation_authorized = False`).")
    lines.append("6. **Smallest Decisive Next Step Before Any `1B` Spend (0 Paid Compute):**")
    lines.append("   - Run a local ablation on the cached `100m_param` `nested_bpd_metacoda` checkpoint with **`lambda_aux_sft = 0.0`** (disabling stage-readout LM CE during SFT while keeping replay) to test whether the `−6 to −14 pp` `decision_v2` gap vs `nested_ce`/`a2` is purely an SFT aux-loss tax. Only if that local fix closes the behavioral gap against `a2` should the **4-arm `1B` Silico kit** (`silico/SILICO_PROMPT_1B_4ARM.md`: `a2,flat_matched,nested_generic_aux,nested_bpd_metacoda`) be launched.")
    lines.append("")

    # Table 1: Forgetting Fix (v1 0%-replay vs v2 replay-anchored)
    lines.append("## 1. Language Retention Fix (`v1` 0%-Replay vs `v2` 40%-Replay SFT)")
    lines.append("")
    lines.append("| Arm | `dev_panel` Pre | `v1` Post (`Δ`) | **`v2` Post (`Δ`)** | `ret` Pre | `v2` Post (`Δ`) | `BLiMP` Pre→`v2` Post | `EWoK` Pre→`v2` Post | `FG cos` Pre→`v2` Post |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for a in arms_order:
        if a not in arms:
            continue
        r = arms[a]
        v1_dp_post = None
        v1_dp_d = None
        if a in v1_arms:
            v1_pre = ((v1_arms[a].get("pre_sft") or {}).get("dev_panel_4lane") or {}).get("overall_nats_per_byte")
            v1_dp_post = ((v1_arms[a].get("post_sft") or {}).get("dev_panel_4lane") or {}).get("overall_nats_per_byte")
            if v1_pre is not None and v1_dp_post is not None:
                v1_dp_d = v1_dp_post - v1_pre
        v1_str = f"`{_fmt(v1_dp_post)}` (`{_fmt(v1_dp_d, 3, signed=True)}`)" if v1_dp_post is not None else "n/a"
        lines.append(
            f"| `{a}` | `{_fmt(r['dev_panel_pre'])}` | {v1_str} | "
            f"**`{_fmt(r['dev_panel_post'])}`** (`{_fmt(r['dev_panel_delta'], 4, signed=True)}`) | "
            f"`{_fmt(r['ret_pre'])}` | `{_fmt(r['ret_post'])}` (`{_fmt(r['ret_delta'], 4, signed=True)}`) | "
            f"`{_fmt(r['blimp_pre'], 1, pct=True)} → {_fmt(r['blimp_post'], 1, pct=True)}` | "
            f"`{_fmt(r['ewok_pre'], 1, pct=True)} → {_fmt(r['ewok_post'], 1, pct=True)}` | "
            f"`{_fmt(r['fg_cos_pre'], 3)} → {_fmt(r['fg_cos_post'], 3)}` |"
        )
    lines.append("")

    # Table 2: Non-Saturated Behavioral Capability
    lines.append("## 2. Non-Saturated Behavioral Evaluation (`nmc_dev_pilot`, 96 Independent Roots)")
    lines.append("")
    lines.append("| Arm | `decision_v2` FC Pre→Post | `decision_v2` Strict | `policy_triage` FC / Strict | `evidence_chain` FC / Strict | `state_v2` In-Hor FC / Strict | `state_v2` Beyond-Hor FC / Strict |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for a in arms_order:
        if a not in arms:
            continue
        r = arms[a]
        dbf = r["decision_v2_by_family_post"]
        lines.append(
            f"| `{a}` | `{_fmt(r['decision_v2_pre_fc'], 1, pct=True)} → {_fmt(r['decision_v2_post_fc'], 1, pct=True)}` | "
            f"`{_fmt(r['decision_v2_post_strict'], 1, pct=True)}` | "
            f"`{_fmt((dbf.get('policy_triage') or {}).get('fc'), 1, pct=True)} / {_fmt((dbf.get('policy_triage') or {}).get('strict'), 1, pct=True)}` | "
            f"`{_fmt((dbf.get('evidence_chain') or {}).get('fc'), 1, pct=True)} / {_fmt((dbf.get('evidence_chain') or {}).get('strict'), 1, pct=True)}` | "
            f"`{_fmt(r['state_v2_in_fc'], 1, pct=True)} / {_fmt(r['state_v2_in_strict'], 1, pct=True)}` | "
            f"`{_fmt(r['state_v2_beyond_fc'], 1, pct=True)} / {_fmt(r['state_v2_beyond_strict'], 1, pct=True)}` |"
        )
    lines.append("")

    # Table 3: Depth-Shift Stability & Behavioral Extrapolation
    lines.append("## 3. Depth-Shift Sweep (`k_outer = 2 → 3 → 4`): Retention Drift vs Behavioral Accuracy")
    lines.append("")
    lines.append("| Arm | `v1` Ret `k4−k2` ↓ | **`v2` Ret `k4−k2` ↓** | `v2` Ret `k3−k2` ↓ | Decision FC `k3−k2` ↑ | Decision FC `k4−k2` ↑ | Beyond-Hor FC `k3−k2` ↑ | Beyond-Hor FC `k4−k2` ↑ |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for a in arms_order:
        if a not in arms:
            continue
        r = arms[a]
        v1_k4 = ((v1_arms.get(a, {}).get("post_sft") or {}).get("depth_shift_deltas") or {}).get("retention_nats_per_byte_k4_minus_k2")
        lines.append(
            f"| `{a}` | `{_fmt(v1_k4, 4, signed=True)}` | "
            f"**`{_fmt(r['depth_ret_k4_m_k2_post'], 4, signed=True)}`** | "
            f"`{_fmt(r['depth_ret_k3_m_k2_post'], 4, signed=True)}` | "
            f"`{_fmt(r['depth_decision_fc_k3_m_k2_post'], 2, pct=True, signed=True)}` | "
            f"`{_fmt(r['depth_decision_fc_k4_m_k2_post'], 2, pct=True, signed=True)}` | "
            f"`{_fmt(r['depth_beyond_fc_k3_m_k2_post'], 2, pct=True, signed=True)}` | "
            f"`{_fmt(r['depth_beyond_fc_k4_m_k2_post'], 2, pct=True, signed=True)}` |"
        )
    lines.append("")

    # Table 4: M1 Token-Level & Behavioral Risk-Coverage vs Softmax
    lines.append("## 4. Explicit `M₁` Calibration & Behavioral Selective Prediction (`dev_decision_v2`: Pre-`C7` `M₁` vs Final Softmax)")
    lines.append("")
    lines.append("| Arm | Tok `M₁` AUROC Pre→Post | Tok `M₁` Brier / ECE / Prog r | Dec Base Acc | Softmax AUROC / AURC / Acc@50% | `M₁` AUROC / AURC / Acc@50% / ECE | `ΔAURC(Comb−SM)` ↓ |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for a in arms_order:
        if a not in arms:
            continue
        r = arms[a]
        sd = sel_dec.get(a, {})
        sm = sd.get("softmax_prob") or {}
        m1 = sd.get("metacoda_m1") or {}
        m1_cell = (
            f"`{_fmt(m1.get('auroc'), 3)} / {_fmt(m1.get('aurc'), 3)} / {_fmt(m1.get('acc_at_50'), 1, pct=True)} / {_fmt(m1.get('ece'), 3)}`"
            if m1 else "n/a"
        )
        lines.append(
            f"| `{a}` | `{_fmt(r['m1_tok_auroc_pre'], 3)} → {_fmt(r['m1_tok_auroc_post'], 3)}` | "
            f"`{_fmt(r['m1_tok_brier_post'], 3)} / {_fmt(r['m1_tok_ece_post'], 3)} / {_fmt(r['m1_tok_progress_r_post'], 3, signed=True)}` | "
            f"`{_fmt(sm.get('base_acc'), 1, pct=True)}` | "
            f"`{_fmt(sm.get('auroc'), 3)} / {_fmt(sm.get('aurc'), 3)} / {_fmt(sm.get('acc_at_50'), 1, pct=True)}` | "
            f"{m1_cell} | "
            f"`{_fmt(r['beh_dec_comb_minus_sm_aurc'], 4, signed=True)}` |"
        )
    lines.append("")

    # Table 5: EvalMath Preflight Verdicts
    lines.append("## 5. EvalMath `preflight.py --report --strict` Verdicts (`nmc_dev_pilot`, 96 Independent Roots)")
    lines.append("")
    lines.append("| Contrast | Candidate vs Baseline | Metric | Pilot Mean Diff (`SD`) | EvalMath Verdict | Allocation Verdict | Auth? |")
    lines.append("|---|---|---|---:|---|---|---|")
    for cid, rec in sorted(em_enriched.items()):
        if rec.get("skipped"):
            continue
        lines.append(
            f"| `{cid}` | `{rec['candidate']}` vs `{rec['baseline']}` | `{rec['metric']}` | "
            f"`{_fmt(rec['pilot_mean_diff'], 4, signed=True)}` (`{_fmt(rec['pilot_sd_diff'], 4)}`) | "
            f"`{rec.get('verdict')}` | `{rec.get('compute_allocation_verdict')}` | `{rec.get('confirmation_authorized')}` |"
        )
    lines.append("")

    # Publish scrubbed artifacts
    out_sub = publish_dir / "sft_v2_replay"
    out_sub.mkdir(parents=True, exist_ok=True)
    report_path = publish_dir / "RESULTS_100M_SFT_V2_REPLAY.md"
    report_path.write_text(_scrub_text("\n".join(lines) + "\n"), encoding="utf-8")

    (out_sub / "sft_v2_summary.json").write_text(
        _scrub_text(json.dumps(v2_sum, indent=2, sort_keys=True) + "\n"),
        encoding="utf-8",
    )
    if cal_log:
        (out_sub / "calibration_log.json").write_text(
            _scrub_text(json.dumps(cal_log, indent=2, sort_keys=True) + "\n"),
            encoding="utf-8",
        )
    em_dst = out_sub / "evalmath_preflight_v2"
    if em_dir.is_dir():
        em_dst.mkdir(parents=True, exist_ok=True)
        for p in sorted(em_dir.glob("*_report.json")):
            (em_dst / p.name).write_text(_scrub_text(p.read_text(encoding="utf-8-sig")), encoding="utf-8")
    return report_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2-work-dir", type=Path, required=True)
    ap.add_argument("--v1-summary-json", type=Path, required=True)
    ap.add_argument("--publish-dir", type=Path, required=True)
    args = ap.parse_args()
    out = build_report(args.v2_work_dir, args.v1_summary_json, args.publish_dir)
    print(f"Published scrubbed report -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
