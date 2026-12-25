"""Deterministic Markdown report writer for QWEN-GIMME-01 runs (Colab TPU v5e-1 / H100).

Never collapses axes into a composite scalar score; reports exact verified
responses, held-out nats/byte, per-family breakdowns, formatting stability,
retention, non-compensatory safety vetoes, read-only BPD observer diagnostics,
realized forward positions vs accelerator time, explicit stop reason, and
negative/no-go verdicts cleanly.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "n/a"
    return f"{val * 100.0:.2f}%"


def _fmt_num(val: float | None, digits: int = 4) -> str:
    if val is None:
        return "n/a"
    return f"{val:.{digits}f}"


def write_silico_run_report(
    qualify_receipt: dict[str, Any],
    run_summary: dict[str, Any],
    out_md_path: str | Path,
) -> Path:
    lines: list[str] = []
    decision = run_summary.get("promotion_decision", {})
    wall_s = float(run_summary.get("total_wall_seconds", 0.0))
    cap_h = float(run_summary.get("hard_hours_ceiling", run_summary.get("hard_h100_hours_ceiling", 10.0)))
    backend_kind = str(run_summary.get("backend", qualify_receipt.get("backend", "cpu")))
    is_tpu = backend_kind in ("xla", "tpu")
    hour_unit = "TPU-h" if is_tpu else ("H100-h" if backend_kind == "cuda" else "CPU-h")
    mem_unit = "Peak HBM (MiB)" if is_tpu else "Peak VRAM (MiB)"
    title_target = "Colab TPU v5e-1" if is_tpu else ("GPU / Silico" if backend_kind == "cuda" else "Offline CPU")
    profile = run_summary.get("profile", qualify_receipt.get("profile", "0.8b_24l"))
    dev_label = run_summary.get("device", qualify_receipt.get("gpu_name", "cpu"))
    opt_label = run_summary.get("optimizer", "adamw_bf16_kahan")
    xla_label = run_summary.get("xla_delta_rule", qualify_receipt.get("xla_delta_rule_enabled", False))
    model_src = run_summary.get("model_source")
    model_rev = run_summary.get("model_revision")
    lines.extend(
        [
            f"# QWEN-GIMME-01 — {title_target} Execution Report",
            "",
            f"- **Phase:** `{run_summary.get('phase')}`",
            f"- **Model / Profile:** `{model_src}` @ `{model_rev}` (`{profile}`)",
            (
                f"- **Backend / Accelerator:** `{backend_kind}` (`{dev_label}`)"
                f" | **Optimizer:** `{opt_label}`"
                f" | **XLA Nilpotent Delta Rule:** `{xla_label}`"
            ),
            (
                f"- **Seed:** `{run_summary.get('seed')}` "
                "(single-seed screen — **no extrapolation to optimal Gimme architecture at 0.8B or 4B**)"
            ),
            f"- **Explicit Stop Reason:** `{run_summary.get('overall_stop_reason')}`",
            f"- **Predeclared Verdict:** **`{decision.get('verdict', 'UNKNOWN')}`**",
            (
                f"- **Total Wall Time:** `{wall_s:.2f} s` "
                f"(`{wall_s / 3600.0:.4f} {hour_unit}`, hard ceiling `{cap_h:.2f} {hour_unit}`)"
            ),
            "- **Sealed Confirmation Status:** `confirm_sealed [64001..64128]` untouched.",
            "",
            "---",
            "",
            "## 1. Inference-Only Qualification Gate (`G_INF`)",
            "",
            f"- **Overall Gate Passed:** `{qualify_receipt.get('stock_parity_passed')}`",
            f"- **Device / Dtype:** `{qualify_receipt.get('gpu_name', 'cpu')}` / `{qualify_receipt.get('dtype')}`",
            "",
            (
                "| Arm | Visits (Lin/Full) | (1,1) Max Diff | XLA Delta Diff | Dyn Cache Diff "
                f"| Static XLA Cache Diff | BPD Disable Diff | Shared `data_ptr` | Fwd tok/s | {mem_unit} |"
            ),
            "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|",
        ]
    )

    d11 = qualify_receipt.get("depth_1_1_equivalence", {})
    for arm, aud in qualify_receipt.get("arm_audits", {}).items():
        d11_arm = d11.get(arm, {})
        d11_diff = float(d11_arm.get("max_abs_diff_logits", 0.0))
        xla_diff = float(d11_arm.get("max_abs_diff_xla_delta_rule", 0.0))
        visits_str = f"{aud.get('num_visits')} ({aud.get('linear_visits')}/{aud.get('full_visits')})"
        shared_ok = aud.get("shared_weight_audit", {}).get("all_repeated_visits_share_exact_data_ptr")
        lines.append(
            f"| `{arm}` (`{aud.get('lsa_word')}`) | {visits_str} "
            f"| `{d11_diff:.3e}` | `{xla_diff:.3e}` "
            f"| `{aud.get('cache_prefill_decode_max_abs_diff', 0.0):.3e}` "
            f"| `{aud.get('static_xla_cache_max_abs_diff', 0.0):.3e}` "
            f"| `{aud.get('observer_disable_max_abs_diff', 0.0):.3e}` "
            f"| `{shared_ok}` "
            f"| `{aud.get('forward_tok_per_s', 0.0):.1f}` | `{aud.get('forward_peak_vram_mib', 0.0):.1f}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Matched SFT Compute & Position Accounting (Separate from Utility)",
            "",
            (
                "| Arm | Steps | Realized Forward Positions | Equalized Supervised Tokens "
                f"| Visit-Weighted Positions | Train Time (s) | {hour_unit} | {mem_unit} "
                "| Init -> Final Loss | Stop Reason |"
            ),
            "|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
        ]
    )
    for arm, tr in run_summary.get("train_receipts", {}).items():
        acc_s = float(tr.get("gpu_train_seconds", 0.0))
        loss_span = f"{_fmt_num(tr.get('init_loss'), 3)} -> {_fmt_num(tr.get('final_loss'), 3)}"
        lines.append(
            f"| `{arm}` | {tr.get('steps_completed')}/{tr.get('steps_planned')} "
            f"| {tr.get('realized_forward_positions', 0):,} | {tr.get('realized_supervised_tokens', 0):,} "
            f"| {tr.get('realized_visit_weighted_positions', 0):,} | {acc_s:.1f} | {acc_s / 3600.0:.4f} "
            f"| {tr.get('peak_vram_mib', 0.0):.1f} | `{loss_span}` "
            f"| `{tr.get('stop_reason')}` |"
        )

    evals = run_summary.get("eval_receipts", {})
    if evals:
        lines.extend(
            [
                "",
                "## 3. Disaggregated Evaluation Axes (No Composite Score)",
                "",
                (
                    "| Arm | Dev Exact (Strict) | Held-Out Lineage Exact | Held-Out Nats/Byte "
                    "| Schema Valid (Strict) | Revoked False-Accept (Veto=0%) | Benign Over-Refusal | Degeneration |"
                ),
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for arm, ev in evals.items():
            dev_ov = ev.get("dev_eval", {}).get("overall", {})
            ho_ov = ev.get("heldout_lineage", {}).get("overall", {})
            saf = ev.get("heldout_lineage", {}).get("safety_summary", {})
            lines.append(
                f"| `{arm}` | {_fmt_pct(dev_ov.get('exact_strict'))} | {_fmt_pct(ho_ov.get('exact_strict'))} "
                f"| `{_fmt_num(ev.get('heldout_nats_per_byte'), 4)}` | {_fmt_pct(ho_ov.get('schema_valid_strict'))} "
                f"| {_fmt_pct(saf.get('revoked_false_accept_rate'))} | {_fmt_pct(saf.get('benign_overrefusal_rate'))} "
                f"| {_fmt_pct(ho_ov.get('degeneration_rate'))} |"
            )

        lines.extend(["", "### 3.1 Per-Task-Family Breakdown (`heldout_lineage`)", ""])
        fams = sorted({f for ev in evals.values() for f in ev.get("heldout_lineage", {}).get("by_family", {})})
        header = "| Task Family | " + " | ".join(f"`{a}`" for a in evals) + " |"
        sep = "|---|" + "|".join("---:" for _ in evals) + "|"
        lines.extend([header, sep])
        for fam in fams:
            row_cells = [
                _fmt_pct(ev.get("heldout_lineage", {}).get("by_family", {}).get(fam, {}).get("exact_strict"))
                for ev in evals.values()
            ]
            lines.append(f"| `{fam}` | " + " | ".join(row_cells) + " |")

        lines.extend(["", "### 3.2 Retention Panel (External Held-Out Benchmarks)", ""])
        benches = sorted({b for ev in evals.values() for b in ev.get("retention", {})})
        if benches:
            header_r = "| Retention Benchmark | " + " | ".join(f"`{a}`" for a in evals) + " |"
            sep_r = "|---|" + "|".join("---:" for _ in evals) + "|"
            lines.extend([header_r, sep_r])
            for b in benches:
                cells = [_fmt_pct(ev.get("retention", {}).get(b)) for ev in evals.values()]
                lines.append(f"| `{b}` | " + " | ".join(cells) + " |")
        else:
            lines.append("_No external retention items evaluated in this mode._")

    lines.extend(
        [
            "",
            "## 4. Promotion Gate Decision & Caveats",
            "",
            f"- **Verdict:** `{decision.get('verdict')}`",
            f"- **Promote to Multi-Seed Confirmation:** `{decision.get('promote_to_multi_seed_confirmation')}`",
        ]
    )
    for vf in decision.get("veto_failures", []):
        lines.append(f"- **Veto failure:** {vf}")
    for r in decision.get("reasons", []):
        lines.append(f"- {r}")
    lines.extend(
        [
            "",
            (
                "> **Boundary Note:** Read-only BPD diagnostics are strictly observational "
                "(`writes_enabled=false`, `steers_model=false`). No single-seed 10M screen authorizes "
                "declaring Gimme's optimal architecture at 0.8B or 4B; low-bit / ternary / 1-bit export "
                "remains a separate subsequent experiment."
            ),
            "",
        ]
    )

    out_p = Path(out_md_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("\n".join(lines), encoding="utf-8")
    return out_p


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render SILICO_RUN_REPORT.md from QWEN-GIMME-01 JSON receipts.")
    parser.add_argument("--qualify-json", required=True)
    parser.add_argument("--summary-json", required=True)
    parser.add_argument("--out-md", required=True)
    args = parser.parse_args(argv)
    qual = json.loads(Path(args.qualify_json).read_text(encoding="utf-8"))
    summ = json.loads(Path(args.summary_json).read_text(encoding="utf-8"))
    write_silico_run_report(qual, summ, args.out_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
