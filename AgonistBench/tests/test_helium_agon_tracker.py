"""Deterministic unit tests for Helium multi-bench agon tracker & Inky-Agon-Auto distillation spec."""

from __future__ import annotations

import json
import sys
from pathlib import Path

AGONIST_BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(AGONIST_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(AGONIST_BENCH_ROOT))

from agonist_bench.helium_agon_tracker import (  # noqa: E402
    build_inky_agon_adapter_distill_spec,
    scan_helium_distillfall_runs,
)


def test_helium_agon_tracker_and_distill_spec(tmp_path: Path) -> None:
    cb_dir = tmp_path / "distillfall-compactification-bench-prime"
    cb_dir.mkdir()
    (cb_dir / "hf_manifest_train.json").write_text(
        json.dumps(
            {
                "repo_id": "AlephFunk/distillfall-compactification-bench-prime",
                "manifest": {"total_rows": 147, "total_tokens": 5_460_631, "dropped_safety": 13},
            }
        ),
        encoding="utf-8",
    )
    (cb_dir / "eval_prime_confirm_summary.json").write_text(
        json.dumps({"n_total": 35, "promote_both_rate": 0.2, "mean_primary_score": 0.2073}),
        encoding="utf-8",
    )
    dpo_dir = tmp_path / "dg-dpo-pairs-v1"
    dpo_dir.mkdir()
    (dpo_dir / "hf_manifest.json").write_text(
        json.dumps(
            {
                "repo_id": "AlephFunk/dg-dpo-pairs-v1",
                "manifest": {
                    "total_pairs": 2347,
                    "compactification_bench": {"pairs": 82},
                    "prime_vs_inky_r4": {"pairs": 2265},
                    "sealed_eval_root_ids_checked": 800,
                },
            }
        ),
        encoding="utf-8",
    )

    tr = scan_helium_distillfall_runs(tmp_path)
    assert tr["runs_scanned"] == 1
    assert tr["total_manifest_tokens"] == 5_460_631
    assert tr["tokens_by_designer"]["neon_designed_compactification_bench_v2"] == 5_460_631
    assert tr["runs"][0]["eval_confirm_summary"]["promote_both_rate"] == 0.2
    assert tr["dpo_pairs_v1"]["total_pairs"] == 2347

    spec = build_inky_agon_adapter_distill_spec(tr)
    assert spec["auto_launch_sft"] is False
    assert spec["confirm_sealed"] is True
    assert spec["require_rlea01_admission"] is True
    assert len(spec["data_stages"]) == 3
