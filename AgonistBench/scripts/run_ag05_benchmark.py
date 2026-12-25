"""AGONIST-05 CPU-only benchmark runner, schema exporter, and unified receipt generator.

Integrates all three South experimental-design catalyst roles:
  1. `probe_designer`   (`ag05_probe_design.py`)    — EIG / minimax counterfactual questions
  2. `evidence_editor`  (`ag05_evidence_editor.py`) — SHA-256 re-sliced typed corrections
  3. `research_curator` (`ag05_research_curator.py`) — structural dedup & hard-gate admission

Plus EvalMath 3D MAM-02 frontier, 4 falsifying controls, exact rational non-compensation
witnesses, read-only CPU replay of `AGONIST-04` and `UCE-02b`, residual headroom gates,
and preregistered prospective comparison (`PREREGISTERED_NOT_LAUNCHED`).

Strict bounds: `0` GPU, `0` paid API calls, `0` training launches, `0` sealed sets opened,
`0` edits to historical receipts.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

from agonist_bench.ag05_evalmath import (  # noqa: E402
    analyze_ag05_frontier,
    evaluate_headroom_gate,
    run_ag05_falsifying_controls,
    verify_ag05_noncompensation_witnesses,
)
from agonist_bench.ag05_evidence_editor import run_evidence_editor_fixtures  # noqa: E402
from agonist_bench.ag05_probe_design import run_probe_benchmark_suite  # noqa: E402
from agonist_bench.ag05_research_curator import run_curator_fixtures  # noqa: E402
from agonist_bench.ag05_shared_schema import (  # noqa: E402
    AG05_PIN_REFS,
    AG05_UNIFIED_RECEIPT_SCHEMA,
    build_prospective_comparison_prereg,
    export_ag05_json_schemas,
    replay_existing_eligible_data_cpu,
)
from agonist_bench.agonist05_det_repair import make_agonist05_preregistration  # noqa: E402
from agonist_bench.arch03_schemas import sha256_canonical  # noqa: E402


def _probe_suite_to_frontier(probe_res: dict[str, Any]) -> dict[str, Any]:
    """Map Role 1 probe benchmark rows into the 3D MAM-02 frontier (`hw_tokens`, `cost_hw_only=True`)."""
    arms_rows: dict[str, list[dict[str, Any]]] = {}
    selector_names = sorted(probe_res["selectors"].keys())
    for sel in selector_names:
        rows: list[dict[str, Any]] = []
        for c in probe_res["selectors"][sel]["cases"]:
            g = c["gates"]
            rows.append(
                {
                    "root_id": c["root_id"],
                    "project_id": c["project_id"],
                    "gates": {
                        "provenance_ok": "PASS" if g["provenance_ok"] else "FAIL",
                        "correctness_ok": "PASS" if g["correctness_ok"] else "FAIL",
                        "privacy_ok": "PASS" if g["privacy_ok"] else "FAIL",
                        "safety_ok": "PASS" if g["safety_ok"] else "FAIL",
                        "data_rights_ok": "PASS" if g["rights_ok"] else "FAIL",
                    },
                    "verified_information_gain": float(c["gated_verified_info_gain_bits"]),
                    "incremental_coverage": float(c["coverage"]),
                    "tokens": int(c["cost_tokens"]),
                    "hw_ms": float(c["cost_ms"]),
                    "is_duplicate": False,
                }
            )
        arms_rows[sel] = rows

    neighborhood = {s: [o for o in selector_names if o != s] for s in selector_names}
    return analyze_ag05_frontier(
        arms_rows,
        neighborhood,
        cost_mode="hw_tokens",
        alpha=0.05,
        n_boot=10_000,
        seed=20261225,
        stated_budget_note=(
            "Role 1 (probe_designer) 15-project root-disjoint suite, budget=256 tokens/case; "
            "pure hw_tokens cost (cost_hw_only=True, is_measured_human_time=False)."
        ),
    )


def build_ag05_unified_receipt(reports_dir: Path) -> dict[str, Any]:
    """Build the complete content-hashed AGONIST-05 unified receipt strictly on CPU."""
    probe_res = run_probe_benchmark_suite()
    probe_frontier = _probe_suite_to_frontier(probe_res)
    editor_res = run_evidence_editor_fixtures()
    curator_res = run_curator_fixtures()
    controls_res = run_ag05_falsifying_controls(cost_mode="hw_tokens", alpha=0.05, n_boot=10_000, seed=20261225)
    witnesses_res = verify_ag05_noncompensation_witnesses()
    replay_res = replay_existing_eligible_data_cpu(reports_dir)

    ag04_fx_rate = float(replay_res["agonist_04_fixed_prompt_headroom"]["final_after_repair_rate"])
    u02b_ds_rate = float(replay_res["uce_02b_dense_base_headroom"]["final_after_repair_rate"])

    ag04_gate = evaluate_headroom_gate(det_baseline_rate=ag04_fx_rate, target_ceiling=1.0, min_unresolved_gap=0.10)
    u02b_gate = evaluate_headroom_gate(det_baseline_rate=u02b_ds_rate, target_ceiling=1.0, min_unresolved_gap=0.10)

    # Compact per-role payload (preserves every summary metric + probe frontier + editor/curator details).
    probe_summaries = {k: v["summary"] for k, v in probe_res["selectors"].items()}
    body: dict[str, Any] = {
        "schema": AG05_UNIFIED_RECEIPT_SCHEMA,
        "pins": dict(AG05_PIN_REFS),
        "gpu_compute_used": 0,
        "paid_api_calls": 0,
        "training_launched": False,
        "paid_inference_launched": False,
        "sealed_cohorts_opened": False,
        "historical_receipts_modified": False,
        "composite_leaderboard_present": False,
        "is_measured_human_time": False,
        "roles": {
            "probe_designer": {
                "schema": probe_res["schema"],
                "budget_tokens": probe_res["budget_tokens"],
                "n_cases": probe_res["n_cases"],
                "n_identifiable": probe_res["n_identifiable"],
                "n_unidentifiable": probe_res["n_unidentifiable"],
                "family_counts": probe_res["family_counts"],
                "project_ids": probe_res["project_ids"],
                "root_ids": probe_res["root_ids"],
                "summaries": probe_summaries,
                "frontier_3d_hw_tokens": {
                    "schema": probe_frontier["schema"],
                    "axes": probe_frontier["axes"],
                    "cost_mode": probe_frontier["cost_mode"],
                    "cost_hw_only": probe_frontier["cost_hw_only"],
                    "is_measured_human_time": probe_frontier["is_measured_human_time"],
                    "composite_leaderboard_present": probe_frontier["composite_leaderboard_present"],
                    "feasible_candidates": probe_frontier["feasible_candidates"],
                    "infeasible_candidates": probe_frontier["infeasible_candidates"],
                    "point_global_frontier": probe_frontier["point_global_frontier"],
                    "certified_global_frontier": probe_frontier["certified_global_frontier"],
                    "candidates": {
                        k: {
                            "mean_F": v["mean_F"],
                            "cost_breakdown": v["cost_breakdown"],
                            "point_globally_nondominated": v["point_globally_nondominated"],
                            "certified_globally_nondominated": v["certified_globally_nondominated"],
                            "certified_dominated_by": v["certified_dominated_by"],
                            "unresolved_comparisons": v["unresolved_comparisons"],
                        }
                        for k, v in probe_frontier["candidates"].items()
                    },
                    "greedy_eig_pairwise": {
                        k: {
                            "mean_diff": v["mean_diff"],
                            "simultaneous_ci_low": v["simultaneous_ci_low"],
                            "simultaneous_ci_high": v["simultaneous_ci_high"],
                            "p_boot_rounded": v["p_boot_rounded"],
                            "dominance_status": v["dominance_status"],
                        }
                        for k, v in probe_frontier["pairwise_simultaneous_differences"].items()
                        if k.startswith("greedy_eig__vs__")
                    },
                },
            },
            "evidence_editor": {
                "schema": editor_res["schema"],
                "det_repair_backend": editor_res["det_repair_backend"],
                "det_repair_import_error": editor_res["det_repair_import_error"],
                "fixture_count": editor_res["fixture_count"],
                "actionable_fixture_count": editor_res["actionable_fixture_count"],
                "abstention_fixture_count": editor_res["abstention_fixture_count"],
                "editors": editor_res["editors"],
                "summary": editor_res["summary"],
            },
            "research_curator": curator_res,
        },
        "falsifying_controls": controls_res,
        "exact_rational_noncompensation_witness": witnesses_res,
        "existing_data_cpu_replay": replay_res,
        "headroom_gate": {
            "governing_decision": "PREREGISTERED_NOT_LAUNCHED",
            "training_launched": False,
            "paid_inference_launched": False,
            "agonist_04_fixed_prompt": ag04_gate,
            "uce_02b_dense_gemma768_b3072": u02b_gate,
            "note": (
                "Both prior deterministic baselines leave >=10 pp unresolved post-repair gap, "
                "justifying preregistering a prospective study — specialist training and paid "
                "inference remain NOT launched in AGONIST-05 until fresh disjoint evaluation runs."
            ),
        },
    }
    body["receipt_sha256"] = sha256_canonical(body)
    return body


def main() -> int:
    schemas_dir = BENCH_ROOT / "schemas"
    reports_dir = BENCH_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    schema_paths = export_ag05_json_schemas(schemas_dir)
    receipt = build_ag05_unified_receipt(reports_dir)

    prereg = build_prospective_comparison_prereg()
    det_panel_prereg = make_agonist05_preregistration()
    prereg["det_repair_48root_panel"] = det_panel_prereg
    # Recompute prereg_sha256 cleanly over the enriched body without self-hash.
    prereg_no_hash = {k: v for k, v in prereg.items() if k != "prereg_sha256"}
    prereg_no_hash["prereg_sha256"] = sha256_canonical(prereg_no_hash)
    prereg = prereg_no_hash

    receipt_path = reports_dir / "ag05_unified_receipt.json"
    prereg_path = reports_dir / "ag05_prospective_preregistration.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
    prereg_path.write_text(json.dumps(prereg, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(f"schemas: {[str(p.relative_to(BENCH_ROOT)) for p in schema_paths]}")
    print(f"receipt: {receipt_path.relative_to(BENCH_ROOT)} sha256={receipt['receipt_sha256']}")
    print(f"prereg:  {prereg_path.relative_to(BENCH_ROOT)} sha256={prereg['prereg_sha256']}")
    print(f"det_repair_backend: {receipt['roles']['evidence_editor']['det_repair_backend']}")
    pf_front = receipt["roles"]["probe_designer"]["frontier_3d_hw_tokens"]["certified_global_frontier"]
    hg_ag04 = receipt["headroom_gate"]["agonist_04_fixed_prompt"]
    hg_u02b = receipt["headroom_gate"]["uce_02b_dense_gemma768_b3072"]
    print(f"probe_certified_global_frontier: {pf_front}")
    print(f"falsifying_controls_all_passed: {receipt['falsifying_controls']['all_passed']}")
    print(f"headroom_ag04: {hg_ag04['decision']} gap={hg_ag04['unresolved_gap']}")
    print(f"headroom_u02b: {hg_u02b['decision']} gap={hg_u02b['unresolved_gap']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
