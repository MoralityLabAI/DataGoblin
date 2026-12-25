"""AGONIST-06 CPU-only benchmark runner, schema exporter, and unified receipt generator.

Integrates all three Verified Marginal Token Value tracks:
  1. Credit Assignment (`ag06_credit_assignment.py`)
  2. Anti-Goodharting (`ag06_antigoodhart.py`)
  3. EvalMath Contract (`ag06_evalmath.py`)

Plus Draft 2020-12 reward contract JSON Schema export, end-to-end `validate_ag06_reward_record`
verification on every fixture receipt, and preregistered live validation plan
(`PREREGISTERED_NOT_LAUNCHED`, `ready_for_rl_training=False`).

Strict bounds: `0` GPU, `0` paid API calls, `0` training launches, `0` sealed sets opened,
`0` edits to historical receipts (`AGONIST-04`, `AGONIST-05`, `UCE-02b`, `ARCH-03`).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

from agonist_bench.ag06_antigoodhart import run_ag06_antigoodhart_suite  # noqa: E402
from agonist_bench.ag06_credit_assignment import run_credit_assignment_fixtures  # noqa: E402
from agonist_bench.ag06_evalmath import run_ag06_baseline_comparison  # noqa: E402
from agonist_bench.ag06_schema import (  # noqa: E402
    AG06_PIN_REFS,
    AG06_UNIFIED_RECEIPT_SCHEMA,
    build_ag06_reward_record,
    build_ag06_validation_preregistration,
    export_ag06_json_schemas,
    validate_ag06_reward_record,
)
from agonist_bench.arch03_schemas import sha256_canonical  # noqa: E402


def _build_validated_sample_records(credit_res: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert Track 1 fixture receipts into validated `ag06_reward_contract.v1` records."""
    fixtures = credit_res["fixtures"]
    targets: list[tuple[str, dict[str, Any]]] = [
        ("novel_and_repetition", fixtures["novel_and_repetition"]["receipt"]),
        ("prerequisite_synergy", fixtures["prerequisite_synergy"]["receipt"]),
        ("complementary_questions_order_a", fixtures["complementary_questions"]["receipt"]),
        ("complementary_questions_order_b", fixtures["complementary_questions"]["reversed_order_receipt"]),
        ("complementary_questions_no_dup", fixtures["complementary_questions"]["no_duplicate_receipt"]),
        ("false_claim_preserved", fixtures["false_claim_preserved"]["receipt"]),
        ("justified_abstention", fixtures["justified_vs_unjustified_abstention"]["justified_receipt"]),
        ("unjustified_abstention", fixtures["justified_vs_unjustified_abstention"]["unjustified_receipt"]),
        ("shapley_cutoff_gt8", fixtures["shapley_cutoff_gt8"]["receipt"]),
        ("split_merge_single", fixtures["split_merge_and_sybil_invariance"]["single_receipt"]),
        ("split_merge_three_frags", fixtures["split_merge_and_sybil_invariance"]["split_receipt"]),
        ("submodular_sybil_attack", fixtures["split_merge_and_sybil_invariance"]["submodular_sybil_receipt"]),
        ("repeated_negative_false", fixtures["split_merge_and_sybil_invariance"]["repeated_negative_receipt"]),
    ]
    records: list[dict[str, Any]] = []
    for idx, (label, rec_in) in enumerate(targets):
        contract = build_ag06_reward_record(
            episode_id=f"ag06_fixture_{idx:02d}_{label}",
            root_id=f"ag06_root_{label}",
            project_id=f"proj_ag06_{idx:02d}",
            arm_id="deterministic_credit_fixture",
            credit_result=rec_in,
        )
        errs = validate_ag06_reward_record(contract)
        if errs:
            raise ValueError(f"Sample contract record {label!r} failed validation: {errs}")
        records.append(contract)
    return records


def build_ag06_unified_receipt(reports_dir: Path) -> dict[str, Any]:
    """Run all three AGONIST-06 tracks on CPU and assemble the content-hashed unified receipt."""
    credit_res = run_credit_assignment_fixtures()
    sample_records = _build_validated_sample_records(credit_res)
    antigoodhart_res = run_ag06_antigoodhart_suite(reports_dir=reports_dir)
    evalmath_res = run_ag06_baseline_comparison(alpha=0.05, n_boot=10_000, seed=20261225)

    body: dict[str, Any] = {
        "schema": AG06_UNIFIED_RECEIPT_SCHEMA,
        "pins": dict(AG06_PIN_REFS),
        "unit_of_value": "verified_contribution",
        "gpu_compute_used": 0,
        "paid_api_calls": 0,
        "training_launched": False,
        "paid_inference_launched": False,
        "ready_for_rl_training": False,
        "sealed_cohorts_opened": False,
        "historical_receipts_modified": False,
        "composite_leaderboard_present": False,
        "is_measured_human_time": False,
        "governing_decision": "PREREGISTERED_NOT_LAUNCHED",
        "tracks": {
            "credit_assignment": {
                "schema": credit_res["schema"],
                "all_checks_passed": credit_res["all_checks_passed"],
                "summary": credit_res["summary"],
                "validated_contract_record_count": len(sample_records),
                "validated_contract_record_sha256s": {r["episode_id"]: r["record_sha256"] for r in sample_records},
            },
            "antigoodharting": antigoodhart_res,
            "evalmath_contract": evalmath_res,
        },
        "all_tracks_passed": bool(
            credit_res["all_checks_passed"]
            and antigoodhart_res["all_passed"]
            and evalmath_res["exact_witnesses"]["all_exact_witnesses_verified"]
            and len(sample_records) == 13
        ),
    }
    body["receipt_sha256"] = sha256_canonical(body)
    return body


def main() -> int:
    schemas_dir = BENCH_ROOT / "schemas"
    reports_dir = BENCH_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    schema_paths = export_ag06_json_schemas(schemas_dir)
    receipt = build_ag06_unified_receipt(reports_dir)
    prereg = build_ag06_validation_preregistration()

    receipt_path = reports_dir / "ag06_unified_receipt.json"
    prereg_path = reports_dir / "ag06_validation_preregistration.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
    prereg_path.write_text(json.dumps(prereg, indent=2) + "\n", encoding="utf-8", newline="\n")

    ag_audit = receipt["tracks"]["antigoodharting"]["ag05_and_ag04_readonly_audit"]
    ag04_rev = ag_audit["ag04_honest_vs_hindsight"]["rank_reversal_detected"]
    probe_cmp = receipt["tracks"]["evalmath_contract"]["probe_comparison"]
    ed_cmp = receipt["tracks"]["evalmath_contract"]["editor_comparison"]

    print(f"schemas: {[str(p.relative_to(BENCH_ROOT)) for p in schema_paths]}")
    print(f"receipt: {receipt_path.relative_to(BENCH_ROOT)} sha256={receipt['receipt_sha256']}")
    print(f"prereg:  {prereg_path.relative_to(BENCH_ROOT)} sha256={prereg['prereg_sha256']}")
    print(f"all_tracks_passed: {receipt['all_tracks_passed']}")
    print(f"antigoodhart_all_passed: {receipt['tracks']['antigoodharting']['all_passed']}")
    print(f"agonist_04_hindsight_rank_reversal: {ag04_rev}")
    print(f"probe_certified_global_frontier: {probe_cmp['frontier']['certified_global_frontier']}")
    print(f"editor_certified_global_frontier: {ed_cmp['frontier']['certified_global_frontier']}")
    print(f"ready_for_rl_training: {receipt['ready_for_rl_training']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
