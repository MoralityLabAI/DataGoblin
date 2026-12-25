"""Run AGONIST-ARCH-03 offline (0 GPU, 0 paid API calls): schemas, UCE-02 replay, frontier & fixtures."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from agonist_bench.arch03_env import (  # noqa: E402
    DeterministicReplayAdapter,
    replay_uce02_confirmation_to_episodes,
)
from agonist_bench.arch03_fixtures import (  # noqa: E402
    build_uce02b_tokmatch_design_spec,
    run_synthetic_regression_suite,
)
from agonist_bench.arch03_frontier import (  # noqa: E402
    analyze_arch03_frontier,
    render_frontier_svg,
    verify_mam02_exact_rational_witnesses,
)
from agonist_bench.arch03_mechanistic_sidecar import audit_uce02_bpd_receipt_under_arch03  # noqa: E402
from agonist_bench.arch03_schemas import (  # noqa: E402
    ARCH03_RECEIPT_SCHEMA,
    PIN_REFS,
    export_arch03_json_schemas,
)


def main() -> None:
    reports_dir = PKG_ROOT / "reports"
    schemas_dir = PKG_ROOT / "schemas"

    schema_paths = export_arch03_json_schemas(schemas_dir)
    print(f"[arch03] Exported {len(schema_paths)} JSON schemas -> {schemas_dir.name}/")

    # 1. Replay immutable UCE-02 confirmation receipts (0 model calls, historical files untouched!).
    eps_by_arm = replay_uce02_confirmation_to_episodes(reports_dir, baseline_arm_id="incumbent_neutral_sha256")
    replayer = DeterministicReplayAdapter(verifier=None)
    all_eps = [ep for eps in eps_by_arm.values() for ep in eps]
    replay_audit = replayer.replay_stream(all_eps)
    assert replay_audit["all_valid"] and replay_audit["model_calls_made"] == 0

    neighborhood = {
        "incumbent_neutral_sha256": ["tfidf", "dense_gemma768"],
        "tfidf": ["incumbent_neutral_sha256", "dense_gemma768"],
        "dense_gemma768": ["tfidf", "dense_plus_uce_annot", "dense_plus_size_match_ctrl"],
        "dense_plus_uce_annot": ["dense_gemma768", "dense_plus_size_match_ctrl"],
        "dense_plus_size_match_ctrl": ["dense_gemma768", "dense_plus_uce_annot"],
        "incumbent": ["dense_gemma768"],
    }
    frontier = analyze_arch03_frontier(
        eps_by_arm,
        neighborhood,
        cost_coord="total_tokens",
        alpha=0.05,
        n_boot=10_000,
        seed=20261225,
        stated_budget_note=(
            "Replay of opened UCE-02 confirmation (n=60, 6 projects, frozen DataOrc v3, "
            "baseline=incumbent_neutral_sha256). No arbitrary scalar leaderboard; `incumbent` "
            "(doc_id-sort leak) marked infeasible. East retrieval vs West annotation hypotheses kept separate."
        ),
    )
    rat_witness = verify_mam02_exact_rational_witnesses()
    bpd_audit = audit_uce02_bpd_receipt_under_arch03(reports_dir)

    frontier_receipt = {
        "schema": ARCH03_RECEIPT_SCHEMA,
        "pins": PIN_REFS,
        "gpu_compute_used": 0,
        "paid_api_calls": 0,
        "composite_leaderboard_present": False,
        "historical_receipts_modified": False,
        "sealed_cohorts_opened": False,
        "replay_integrity": {
            "n_arms": len(eps_by_arm),
            "n_episodes_replayed": replay_audit["n_episodes"],
            "n_valid": replay_audit["n_valid"],
            "all_valid": replay_audit["all_valid"],
            "model_calls_made": replay_audit["model_calls_made"],
            "missing_verification_cost_disclosure": (
                "Per-root verification_cost_ms not recorded in UCE-02 receipts -> stored as None (UNKNOWN)."
            ),
        },
        "exact_rational_witnesses": rat_witness,
        "mechanistic_sidecar_audit": bpd_audit,
        "frontier": frontier,
    }
    (reports_dir / "arch03_uce02_frontier_receipt.json").write_text(
        json.dumps(frontier_receipt, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    render_frontier_svg(
        frontier,
        reports_dir / "arch03_uce02_frontier.svg",
        title="AGONIST-ARCH-03: UCE-02 Replay in MAM-02 3D Frontier (n=60, 6 Projects)",
    )

    # 2. CPU-only synthetic regression fixtures.
    fixtures = run_synthetic_regression_suite()
    (reports_dir / "arch03_synthetic_fixtures_receipt.json").write_text(
        json.dumps(fixtures, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    # 3. Outstanding West-bench UCE-02b token-matched design spec (NO GPU LAUNCH!).
    design = build_uce02b_tokmatch_design_spec()
    (reports_dir / "arch03_uce02b_tokmatch_design.json").write_text(
        json.dumps(design, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    print("[arch03] DONE | replay_valid:", replay_audit["n_valid"], "/", replay_audit["n_episodes"])
    print("[arch03] Certified global frontier:", frontier["certified_global_frontier"])
    print("[arch03] Infeasible arms:", frontier["infeasible_candidates"])
    print("[arch03] Synthetic fixtures passed:", fixtures["all_passed"], len(fixtures["checks"]))
    print("[arch03] BPD sidecar verdict:", bpd_audit["verdict_arch03"])
    print("[arch03] UCE-02b design gpu_eval_launched:", design["gpu_eval_launched"])


if __name__ == "__main__":
    main()
