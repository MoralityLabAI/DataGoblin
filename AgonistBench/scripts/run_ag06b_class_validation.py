"""CPU-only runner for AGONIST-06b frozen-scorer equivalence-class validation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

from agonist_bench.ag06b_class_validation import run_ag06b_class_validation  # noqa: E402


def main() -> int:
    reports_dir = BENCH_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    receipt = run_ag06b_class_validation(BENCH_ROOT)
    out_path = reports_dir / "ag06b_class_validation_receipt.json"
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")

    canon = receipt["classifiers"]["canonical_credit_class_key"]
    sens = receipt["sensitivity"]
    print(f"receipt: {out_path.relative_to(BENCH_ROOT)} sha256={receipt['receipt_sha256']}")
    print(f"frozen_scorer_modified: {receipt['frozen_scorer']['frozen_scorer_modified']}")
    print(
        f"canonical: P={canon['pairwise_precision']} R={canon['pairwise_recall']} "
        f"F1={canon['pairwise_f1']} FP={canon['fp_false_merge']} FN={canon['fn_false_split']} "
        f"UNK={canon['n_unknown_adjudication']}"
    )
    print(f"false_split_3x_inflation: {sens['false_split_recreation']['claim_inflation_factor']}")
    print(f"false_split_submod_sybil: {sens['false_split_recreation']['submodular_recreated_sybil_profit']}")
    print(f"false_merge_comp_lost: {sens['false_merge_erasure']['complementary_value_lost']}")
    print(f"first_mover_l1_swing: {sens['representative_rule_sensitivity']['first_mover_l1_swing']}")
    print(f"verdict: {receipt['release_gate_verdict']['decision']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
