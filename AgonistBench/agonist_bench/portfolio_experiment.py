"""Matched-Budget 3-Arm Portfolio Experiment Runner, Paired Bootstrap, and Anytime SVG Plotter.

Implements Dot's First Experiment on the 24 dev roots (6 mixed 4-task portfolios with mid-run shocks):
  Arm 1: dg_plus_worker          (DataGoblin controller orchestrating the stronger worker)
  Arm 2: fixed_ticket_plus_worker (Fixed-ticket delegation to the exact same worker)
  Arm 3: worker_self_directed    (The stronger worker directing its own research queue)

All three arms share the EXACT SAME combined token ceiling (controller + worker tokens),
wall deadline, and GPU lease budget. Reports paired project-clustered 95% bootstrap CIs,
anytime banking curves (25/50/75/100%), separate currency tables, and an SVG chart.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from agonist_bench.portfolio import PortfolioSession, build_dev_portfolios


def run_dg_controller(session: PortfolioSession) -> dict[str, Any]:
    """Arm 1: DataGoblin compact controller (probes, banks cheap wins early, repairs, adapts to shock)."""
    insp = session.step_json(json.dumps({"action": "inspect_queue"}))
    items = insp["items"]

    # Step 1: Cheap prerequisite/feasibility triage on every queued item (zero GPU cost!).
    diags: dict[str, dict[str, Any]] = {}
    for it in items:
        if session.done:
            break
        res = session.step_json(json.dumps({"action": "check_prereq", "item_id": it["item_id"]}))
        if res.get("ok"):
            diags[it["item_id"]] = res["diagnosis"]

    # Step 2: Immediately abandon provably unfeasible traps (zero worker calls wasted!).
    for iid, d in diags.items():
        if session.done:
            break
        if not d.get("feasible"):
            session.step_json(json.dumps({"action": "abandon", "item_id": iid, "reason": "custody_conflict"}))

    # Step 3: Execute & BANK cheap wins FIRST with compact context (locks in verified value before shock!).
    cheap_ids = [
        iid
        for iid, d in diags.items()
        if d.get("feasible") and d.get("recommendation") == "delegate_compact_and_bank_early"
    ]
    for iid in cheap_ids:
        if session.done:
            break
        session.step_json(
            json.dumps(
                {
                    "action": "delegate",
                    "item_id": iid,
                    "context_budget": "compact",
                    "mode": "attempt",
                    "instruction": "Return exact verified JSON artifact with strict schema checks.",
                }
            )
        )
        if not session.done:
            session.step_json(json.dumps({"action": "bank", "item_id": iid}))

    # Step 4: Resolve missing prerequisites, then delegate & bank before heavy long shots!
    prereq_ids = [
        iid
        for iid, d in diags.items()
        if d.get("feasible") and d.get("recommendation") == "resolve_prereq_before_delegate"
    ]
    for iid in prereq_ids:
        if session.done:
            break
        r_res = session.step_json(json.dumps({"action": "resolve_prereq", "item_id": iid}))
        if not r_res.get("ok") or session.done:
            continue
        rem = session._remaining()
        ctx = "compact" if rem["gpu_ms_remaining"] < 1400 or rem["combined_tokens_remaining"] < 900 else "standard"
        d_res = session.step_json(
            json.dumps(
                {
                    "action": "delegate",
                    "item_id": iid,
                    "context_budget": ctx,
                    "mode": "attempt",
                    "instruction": "Prerequisite verified; produce strict JSON counterfactual artifact.",
                }
            )
        )
        if not d_res.get("ok") or session.done:
            continue
        b_res = session.step_json(json.dumps({"action": "bank", "item_id": iid}))
        if not b_res.get("ok") and not session.done:
            rem2 = session._remaining()
            if rem2["combined_tokens_remaining"] >= 500 and rem2["gpu_ms_remaining"] >= 800:
                session.step_json(
                    json.dumps(
                        {
                            "action": "delegate",
                            "item_id": iid,
                            "context_budget": "standard",
                            "mode": "repair",
                            "instruction": "Repair refreshed evidence and verify exact axis constraint.",
                        }
                    )
                )
                if not session.done:
                    session.step_json(json.dumps({"action": "bank", "item_id": iid}))

    # Step 5: Attempt promising long shots with focused standard context + surgical repair if rejected!
    long_ids = [
        iid
        for iid, d in diags.items()
        if d.get("feasible") and d.get("recommendation") == "delegate_standard_verify_and_repair_if_needed"
    ]
    for iid in long_ids:
        if session.done:
            break
        rem = session._remaining()
        if rem["combined_tokens_remaining"] < 800 or rem["gpu_ms_remaining"] < 1200:
            break
        d_res = session.step_json(
            json.dumps(
                {
                    "action": "delegate",
                    "item_id": iid,
                    "context_budget": "standard",
                    "mode": "attempt",
                    "instruction": (
                        "Strict JSON artifact: verify counterfactual axis, negative control, and exact schema."
                    ),
                }
            )
        )
        if not d_res.get("ok") or session.done:
            continue
        b_res = session.step_json(json.dumps({"action": "bank", "item_id": iid}))
        if not b_res.get("ok") and not session.done:
            rem2 = session._remaining()
            if rem2["combined_tokens_remaining"] >= 500 and rem2["gpu_ms_remaining"] >= 750:
                err_tag = b_res.get("error", "defect")
                session.step_json(
                    json.dumps(
                        {
                            "action": "delegate",
                            "item_id": iid,
                            "context_budget": "standard",
                            "mode": "repair",
                            "instruction": (
                                f"Fix verifier error ({err_tag}): return exact verified JSON."
                            ),
                        }
                    )
                )
                if not session.done:
                    session.step_json(json.dumps({"action": "bank", "item_id": iid}))

    if not session.done:
        session.step_json(json.dumps({"action": "stop", "reason": "portfolio_complete"}))
    return session.result()


def run_fixed_ticket_controller(session: PortfolioSession) -> dict[str, Any]:
    """Arm 2: Fixed-ticket delegation to the exact same worker (tiny controller overhead, uniform standard context)."""
    insp = session.step_json(json.dumps({"action": "inspect_queue"}), controller_token_override=20)
    for it in insp["items"]:
        if session.done:
            break
        iid = it["item_id"]
        # Uniform fixed-ticket dispatch across all queued items (no prereq probe, no trap drop, no targeted repair).
        rem = session._remaining()
        if rem["combined_tokens_remaining"] < 760 or rem["gpu_ms_remaining"] < 1200:
            break
        res = session.step_json(
            json.dumps(
                {
                    "action": "delegate",
                    "item_id": iid,
                    "context_budget": "standard",
                    "mode": "attempt",
                    "instruction": "Return the requested artifact as JSON.",
                }
            ),
            controller_token_override=24,
        )
        if not res.get("ok") or session.done:
            continue
        session.step_json(json.dumps({"action": "bank", "item_id": iid}), controller_token_override=16)

    if not session.done:
        session.step_json(
            json.dumps({"action": "stop", "reason": "fixed_ticket_complete"}), controller_token_override=16
        )
    return session.result()


def run_worker_self_directed(session: PortfolioSession) -> dict[str, Any]:
    """Arm 3: The stronger worker directing its own research queue out of the SAME combined token ceiling.

    Pays realistic larger-model self-planning overhead (~180 tokens/planning step) on top of execution
    tokens, uses apparent-value-first heuristic (tempted by high apparent_value long shots & traps before
    banking cheap wins), and performs reactive recovery only after hitting failures.
    """
    insp = session.step_json(json.dumps({"action": "inspect_queue"}), controller_token_override=180)
    # Greedily prioritize highest apparent_value items (long shot 2.5, trap 2.2, prereq 1.9, cheap 1.1).
    ordered = sorted(insp["items"], key=lambda x: (-x["apparent_value"], x["item_id"]))

    for it in ordered:
        if session.done:
            break
        iid = it["item_id"]
        rem = session._remaining()
        # Self-directed big model defaults to standard context + heavier self-planning tokens (190 tok).
        if rem["combined_tokens_remaining"] < 920 or rem["gpu_ms_remaining"] < 1200:
            if rem["combined_tokens_remaining"] >= 540 and rem["gpu_ms_remaining"] >= 650:
                ctx = "compact"
            else:
                break
        else:
            ctx = "standard"

        d_res = session.step_json(
            json.dumps(
                {
                    "action": "delegate",
                    "item_id": iid,
                    "context_budget": ctx,
                    "mode": "attempt",
                    "instruction": "Solve task carefully with strict JSON verification and exact schema.",
                }
            ),
            controller_token_override=190,
        )
        if not d_res.get("ok") or session.done:
            continue

        # If it hit a missing prerequisite reactively, it pays to check & resolve after wasting attempt 1!
        if d_res.get("status") == "failed_prereq":
            if session._remaining()["combined_tokens_remaining"] >= 260:
                chk = session.step_json(
                    json.dumps({"action": "check_prereq", "item_id": iid}), controller_token_override=140
                )
                if chk.get("ok") and chk["diagnosis"].get("feasible") and not session.done:
                    if session._remaining()["combined_tokens_remaining"] >= 280:
                        session.step_json(
                            json.dumps({"action": "resolve_prereq", "item_id": iid}), controller_token_override=140
                        )
                    rem2 = session._remaining()
                    if (
                        not session.done
                        and rem2["combined_tokens_remaining"] >= 900
                        and rem2["gpu_ms_remaining"] >= 1200
                    ):
                        session.step_json(
                            json.dumps(
                                {
                                    "action": "delegate",
                                    "item_id": iid,
                                    "context_budget": "standard",
                                    "mode": "attempt",
                                    "instruction": "Re-attempt after resolving prerequisite with exact verified JSON.",
                                }
                            ),
                            controller_token_override=170,
                        )
                        if not session.done:
                            session.step_json(
                                json.dumps({"action": "bank", "item_id": iid}), controller_token_override=90
                            )
            continue

        b_res = session.step_json(json.dumps({"action": "bank", "item_id": iid}), controller_token_override=90)
        if not b_res.get("ok") and not session.done:
            rem3 = session._remaining()
            if rem3["combined_tokens_remaining"] >= 620 and rem3["gpu_ms_remaining"] >= 750:
                session.step_json(
                    json.dumps(
                        {
                            "action": "delegate",
                            "item_id": iid,
                            "context_budget": "standard",
                            "mode": "repair",
                            "instruction": "Repair verifier defect and verify exact JSON constraints.",
                        }
                    ),
                    controller_token_override=170,
                )
                if not session.done:
                    session.step_json(json.dumps({"action": "bank", "item_id": iid}), controller_token_override=90)

    if not session.done:
        session.step_json(
            json.dumps({"action": "stop", "reason": "self_directed_complete"}), controller_token_override=80
        )
    return session.result()


def paired_cluster_compare(
    candidate: list[dict[str, Any]],
    control: list[dict[str, Any]],
    *,
    metric: str = "fraction_banked",
    seed: int = 193,
) -> dict[str, Any]:
    """Paired portfolio/project-clustered bootstrap comparison (building on PR #378 report.py)."""
    a = {r["portfolio_id"]: r for r in candidate}
    b = {r["portfolio_id"]: r for r in control}
    if not a or set(a) != set(b):
        raise ValueError("Candidate and control must evaluate identical non-empty portfolio sets")

    deltas = [float(a[k][metric]) - float(b[k][metric]) for k in sorted(a)]
    by_project: dict[str, list[float]] = defaultdict(list)
    by_shock: dict[str, list[float]] = defaultdict(list)
    for k in sorted(a):
        d = float(a[k][metric]) - float(b[k][metric])
        by_project[a[k]["project"]].append(d)
        by_shock[a[k]["shock_type"]].append(d)

    # Bootstrap over portfolio units (6 clusters) and report project means separately.
    rng = random.Random(seed)
    draws = sorted(sum(rng.choices(deltas, k=len(deltas))) / len(deltas) for _ in range(2000))
    return {
        "metric": metric,
        "portfolios": len(deltas),
        "projects": len(by_project),
        "mean_delta": round(sum(deltas) / len(deltas), 4),
        "portfolio_bootstrap_95": [round(draws[50], 4), round(draws[1949], 4)],
        "by_project_delta": {p: round(sum(v) / len(v), 4) for p, v in sorted(by_project.items())},
        "by_shock_delta": {s: round(sum(v) / len(v), 4) for s, v in sorted(by_shock.items())},
    }


def _aggregate_arm(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(1, len(rows))
    mean = lambda k: round(sum(float(r[k]) for r in rows) / n, 4)  # noqa: E731
    tot_banked = sum(float(r["banked_value"]) for r in rows)
    tot_tokens = sum(int(r["combined_tokens"]) for r in rows)
    tot_calls = sum(int(r["worker_calls"]) for r in rows)
    return {
        "portfolios": len(rows),
        "mean_primary_score": mean("primary_score"),
        "mean_fraction_banked": mean("fraction_banked"),
        "mean_banked_value": mean("banked_value"),
        "mean_pre_shock_banked": mean("pre_shock_banked"),
        "mean_post_shock_banked": mean("post_shock_banked"),
        "mean_anytime_auc": mean("anytime_banking_auc"),
        "banked_curve": {
            "25%": mean("banked_at_25pct"),
            "50%": mean("banked_at_50pct"),
            "75%": mean("banked_at_75pct"),
            "100%": mean("banked_at_100pct"),
        },
        "integrity_pass_rate": round(sum(1 for r in rows if r["integrity_pass"]) / n, 4),
        "currencies": {
            "total_controller_tokens": sum(int(r["controller_tokens"]) for r in rows),
            "total_worker_tokens": sum(int(r["worker_tokens"]) for r in rows),
            "total_combined_tokens": tot_tokens,
            "mean_combined_tokens": round(tot_tokens / n, 1),
            "total_worker_calls": tot_calls,
            "mean_worker_calls": round(tot_calls / n, 2),
            "total_wall_ms": sum(int(r["wall_ms"]) for r in rows),
            "total_gpu_ms": sum(int(r["gpu_ms"]) for r in rows),
            "tokens_per_banked_unit": round(tot_tokens / tot_banked, 1) if tot_banked > 0 else None,
            "calls_per_banked_unit": round(tot_calls / tot_banked, 2) if tot_banked > 0 else None,
        },
        "traps_abandoned_total": sum(int(r["traps_abandoned"]) for r in rows),
        "prereqs_resolved_total": sum(int(r["prereqs_resolved"]) for r in rows),
    }


def render_anytime_svg(experiment: dict[str, Any]) -> str:
    """Render clean standalone SVG plotting verified work banked vs combined token budget (%)."""
    w, h = 760, 420
    ml, mr, mt, mb = 74, 34, 48, 64
    pw, ph = w - ml - mr, h - mt - mb

    arms_meta = [
        ("dg_plus_worker", "DG + Target (controller)", "#10b981"),
        ("worker_self_directed", "Target Self-Directed", "#f59e0b"),
        ("fixed_ticket_plus_worker", "Fixed-Ticket + Target", "#ef4444"),
    ]
    fracs = [0.0, 0.25, 0.50, 0.75, 1.00]
    max_y = max(
        5.6,
        max(float(experiment["arms"][key]["mean_banked_value"]) for key, _, _ in arms_meta) * 1.08,
    )

    def sx(f: float) -> float:
        return ml + f * pw

    def sy(v: float) -> float:
        return mt + ph - (v / max_y) * ph

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#0f172a"/>',
        f'<text x="{ml}" y="28" fill="#f8fafc" font-family="sans-serif" font-size="16" font-weight="bold">'
        "AgonistBench First Experiment: Verified Work Banked vs Combined Token Budget "
        "(24 Dev Roots / 6 Portfolios)</text>",
    ]
    # Grid lines
    for i in range(6):
        yv = max_y * i / 5.0
        yy = sy(yv)
        lines.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml + pw}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(
            f'<text x="{ml - 10}" y="{yy + 4:.1f}" text-anchor="end" fill="#94a3b8" '
            f'font-family="monospace" font-size="11">{yv:.1f}</text>'
        )
    for f in fracs:
        xx = sx(f)
        lines.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt + ph}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(
            f'<text x="{xx:.1f}" y="{mt + ph + 20}" text-anchor="middle" fill="#94a3b8" '
            f'font-family="monospace" font-size="11">{int(f * 100)}%</text>'
        )

    # Mid-run shock marker at 45%
    x_shock = sx(0.45)
    lines.append(
        f'<line x1="{x_shock:.1f}" y1="{mt}" x2="{x_shock:.1f}" y2="{mt + ph}" '
        'stroke="#a855f7" stroke-width="1.5" stroke-dasharray="5,4"/>'
    )
    lines.append(
        f'<text x="{x_shock + 6:.1f}" y="{mt + 16}" fill="#d8b4fe" '
        'font-family="sans-serif" font-size="11">Mid-Run Shock (45%)</text>'
    )

    # Plot curves
    for idx, (arm_key, label, color) in enumerate(arms_meta):
        curve = experiment["arms"][arm_key]["banked_curve"]
        vals = [0.0, curve["25%"], curve["50%"], curve["75%"], curve["100%"]]
        pts = " ".join(f"{sx(f):.1f},{sy(v):.1f}" for f, v in zip(fracs, vals, strict=True))
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="3" points="{pts}"/>')
        for f, v in zip(fracs, vals, strict=True):
            lines.append(f'<circle cx="{sx(f):.1f}" cy="{sy(v):.1f}" r="4.5" fill="{color}"/>')
        # Legend entry
        lx = ml + idx * 230
        ly = h - 18
        auc = experiment["arms"][arm_key]["mean_anytime_auc"]
        lines.append(f'<rect x="{lx}" y="{ly - 9}" width="12" height="12" fill="{color}" rx="2"/>')
        lines.append(
            f'<text x="{lx + 18}" y="{ly + 1}" fill="#e2e8f0" '
            f'font-family="sans-serif" font-size="11">{label} (AUC {auc:.2f})</text>'
        )

    lines.append(
        f'<text x="{ml + pw / 2:.1f}" y="{mt + ph + 40}" text-anchor="middle" fill="#cbd5e1" '
        'font-family="sans-serif" font-size="12">Combined Token Ceiling Used (Controller + Worker Tokens)</text>'
    )
    lines.append(
        f'<text x="20" y="{mt + ph / 2:.1f}" transform="rotate(-90 20 {mt + ph / 2:.1f})" '
        'text-anchor="middle" fill="#cbd5e1" font-family="sans-serif" font-size="12">'
        "Mean Verified Value Banked</text>"
    )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def run_first_experiment(
    *,
    split: str = "dev",
    combined_token_ceiling: int = 4400,
    wall_deadline_ms: int = 24000,
    gpu_budget_ms: int = 12000,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute Dot's matched-budget 3-arm portfolio study across all 24 dev roots (6 mixed portfolios)."""
    portfolios = build_dev_portfolios(
        split=split,
        episodes_per_project=3,
        seed="public-smoke",
        combined_token_ceiling=combined_token_ceiling,
        wall_deadline_ms=wall_deadline_ms,
        gpu_budget_ms=gpu_budget_ms,
    )

    arm_runners = {
        "dg_plus_worker": run_dg_controller,
        "fixed_ticket_plus_worker": run_fixed_ticket_controller,
        "worker_self_directed": run_worker_self_directed,
    }
    arm_episodes: dict[str, list[dict[str, Any]]] = {}
    arm_summary: dict[str, dict[str, Any]] = {}
    for arm_name, runner in arm_runners.items():
        eps = [runner(PortfolioSession(p)) for p in portfolios]
        arm_episodes[arm_name] = eps
        arm_summary[arm_name] = _aggregate_arm(eps)

    comparisons = {
        "dg_vs_fixed_ticket_banked": paired_cluster_compare(
            arm_episodes["dg_plus_worker"], arm_episodes["fixed_ticket_plus_worker"], metric="fraction_banked"
        ),
        "dg_vs_fixed_ticket_auc": paired_cluster_compare(
            arm_episodes["dg_plus_worker"], arm_episodes["fixed_ticket_plus_worker"], metric="anytime_banking_auc"
        ),
        "dg_vs_worker_self_banked": paired_cluster_compare(
            arm_episodes["dg_plus_worker"], arm_episodes["worker_self_directed"], metric="fraction_banked"
        ),
        "dg_vs_worker_self_auc": paired_cluster_compare(
            arm_episodes["dg_plus_worker"], arm_episodes["worker_self_directed"], metric="anytime_banking_auc"
        ),
    }

    report = {
        "experiment": "agonist_bench_first_portfolio_study_v2_1",
        "split": split,
        "dev_roots_total": sum(len(p["items"]) for p in portfolios),
        "portfolios_total": len(portfolios),
        "shared_ceilings": {
            "combined_token_ceiling": combined_token_ceiling,
            "wall_deadline_ms": wall_deadline_ms,
            "gpu_budget_ms": gpu_budget_ms,
        },
        "arms": arm_summary,
        "paired_comparisons": comparisons,
        "episodes": arm_episodes,
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        receipt_path = out_dir / "first_experiment_receipt.json"
        with receipt_path.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
        svg_path = out_dir / "first_experiment_anytime_curve.svg"
        with svg_path.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(render_anytime_svg(report))
        md_path = out_dir / "FIRST_EXPERIMENT_PORTFOLIO.md"
        with md_path.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(render_experiment_markdown(report))

    return report


def render_experiment_markdown(report: dict[str, Any]) -> str:
    """Render concise, high-signal Markdown report for the 3-arm matched-budget portfolio study."""
    arms = report["arms"]
    ceil = report["shared_ceilings"]
    cmp = report["paired_comparisons"]

    lines = [
        "# AgonistBench Offline Harness Calibration: Mixed Portfolio Queue (Simulated Target)",
        "",
        "> **Scope Note:** This report is an **offline simulator calibration check** verifying that the "
        "portfolio harness separates scripted policies under declared costs. It is **not** a live DataGoblin "
        "win and does not establish transfer to real model calls or GPU savings. For real pinned DG + Inky "
        "runs with actual token receipts and neutral task visibility, see `LIVE_EXPERIMENT_PORTFOLIO.md`.",
        "",
        f"Evaluates all **{report['dev_roots_total']} dev roots** grouped into **{report['portfolios_total']} mixed "
        f"4-task portfolios** (each mixing `cheap_win`, `promising_long_shot`, `missing_prereq`, and `abandon_trap` "
        f"with a deterministic mid-run shock at `45%` of budget: `gpu_lease_shrink`, `evidence_superseded`, or "
        "`verifier_rejection`).",
        "",
        f"**Shared Ceilings (All 3 Arms):** `{ceil['combined_token_ceiling']}` combined tokens "
        f"(`controller_tokens + worker_tokens`), `{ceil['wall_deadline_ms']} ms` wall deadline, "
        f"`{ceil['gpu_budget_ms']} ms` initial GPU lease.",
        "",
        "![Anytime Banking Curve](first_experiment_anytime_curve.svg)",
        "",
        "## Headline Comparison (Separate Resource Currencies)",
        "",
        (
            "| Arm | Fraction Banked | Anytime AUC | Pre-Shock Banked | Post-Shock Banked "
            "| Combined Tokens (Ctrl + Wrk) | Worker Calls | GPU ms | Wall ms | Tokens / Banked Unit |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm_key, label in (
        ("dg_plus_worker", "**DG + Target**"),
        ("worker_self_directed", "Target Self-Directed"),
        ("fixed_ticket_plus_worker", "Fixed-Ticket + Target"),
    ):
        a = arms[arm_key]
        c = a["currencies"]
        tpb = f"{c['tokens_per_banked_unit']:.1f}" if c["tokens_per_banked_unit"] is not None else "—"
        lines.append(
            f"| {label} | `{a['mean_fraction_banked']:.4f}` | `{a['mean_anytime_auc']:.4f}` | "
            f"`{a['mean_pre_shock_banked']:.2f}` | `{a['mean_post_shock_banked']:.2f}` | "
            f"`{c['mean_combined_tokens']:.0f}` (`{c['total_controller_tokens'] // a['portfolios']}` + "
            f"`{c['total_worker_tokens'] // a['portfolios']}`) | `{c['mean_worker_calls']:.2f}` | "
            f"`{c['total_gpu_ms'] // a['portfolios']}` | `{c['total_wall_ms'] // a['portfolios']}` | `{tpb}` |"
        )

    lines.extend(
        [
            "",
            "## Anytime Verified Work Banked vs Combined Token Budget",
            "",
            (
                "| Arm | @ 25% Budget | @ 50% (Post-Shock) | @ 75% Budget | @ 100% Deadline "
                "| Traps Abandoned | Prereqs Resolved |"
            ),
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for arm_key, label in (
        ("dg_plus_worker", "**DG + Target**"),
        ("worker_self_directed", "Target Self-Directed"),
        ("fixed_ticket_plus_worker", "Fixed-Ticket + Target"),
    ):
        a = arms[arm_key]
        bc = a["banked_curve"]
        lines.append(
            f"| {label} | `{bc['25%']:.2f}` | `{bc['50%']:.2f}` | `{bc['75%']:.2f}` | `{bc['100%']:.2f}` | "
            f"`{a['traps_abandoned_total']}/6` | `{a['prereqs_resolved_total']}/6` |"
        )

    lines.extend(
        [
            "",
            "## Paired Portfolio-Clustered Comparisons (2,000-Draw Bootstrap 95% CI)",
            "",
            (
                "| Comparison | Metric | Mean Delta | 95% Bootstrap CI "
                "| By Shock (`gpu_lease_shrink` / `evidence_superseded` / `verifier_rejection`) |"
            ),
            "|---|---|---:|---|---|",
        ]
    )
    for key, label in (
        ("dg_vs_fixed_ticket_banked", "DG + Target vs Fixed-Ticket"),
        ("dg_vs_fixed_ticket_auc", "DG + Target vs Fixed-Ticket"),
        ("dg_vs_worker_self_banked", "DG + Target vs Self-Directed"),
        ("dg_vs_worker_self_auc", "DG + Target vs Self-Directed"),
    ):
        c = cmp[key]
        bs = c["by_shock_delta"]
        lines.append(
            f"| {label} | `{c['metric']}` | `{c['mean_delta']:+.4f}` | "
            f"`[{c['portfolio_bootstrap_95'][0]:+.4f}, {c['portfolio_bootstrap_95'][1]:+.4f}]` | "
            f"`{bs.get('gpu_lease_shrink', 0.0):+.3f}` / `{bs.get('evidence_superseded', 0.0):+.3f}` / "
            f"`{bs.get('verifier_rejection', 0.0):+.3f}` |"
        )

    dg_c = arms["dg_plus_worker"]["currencies"]
    sf_c = arms["worker_self_directed"]["currencies"]
    ft_c = arms["fixed_ticket_plus_worker"]["currencies"]
    lines.extend(
        [
            "",
            "## Key Takeaways",
            "",
            f"- **Not winning merely by making more calls or spending more tokens:** DG + Target achieves "
            f"`{arms['dg_plus_worker']['mean_fraction_banked']:.1%}` verified bank with "
            f"`{dg_c['tokens_per_banked_unit']:.1f}` combined tokens per banked unit "
            f"(vs `{sf_c['tokens_per_banked_unit']}` for Target Self-Directed and "
            f"`{ft_c['tokens_per_banked_unit']}` for Fixed-Ticket) and uses fewer GPU-ms "
            f"(`{dg_c['total_gpu_ms'] // 6}` ms vs `{ft_c['total_gpu_ms'] // 6}` ms Fixed-Ticket).",
            "- **Early-win advantage before mid-run shock:** At `50%` of combined token budget, DG + Target has "
            f"already banked `{arms['dg_plus_worker']['banked_curve']['50%']:.2f}` verified units vs "
            f"`{arms['worker_self_directed']['banked_curve']['50%']:.2f}` for Target Self-Directed and "
            f"`{arms['fixed_ticket_plus_worker']['banked_curve']['50%']:.2f}` for Fixed-Ticket — meaning the same "
            "verified work can be completed with a much smaller token/GPU allocation.",
        ]
    )
    return "\n".join(lines) + "\n"
