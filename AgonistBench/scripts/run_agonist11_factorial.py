"""AGONIST-11 Design-Only Gate Check & Deferred Factorial Scaffold.

Default mode (`--design-check`) performs NO simulation replay, NO NPU calls, and NO GPU calls:
  - Validates `AGONIST_11_PREREGISTRATION.json` canonical SHA-256.
  - Reports the `4 x 5 = 20` factored policy matrix and `6` host-contention regimes.
  - Reads live VRAMorama/RAM/commit/CPU gate status and reports `DEFERRED_GATES_CLOSED` or `READY`.

`--execute-replay` is intentionally locked behind live gate clearance (returns exit code 2 while
host gates are closed or until the replay runner is enabled post-clearance).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

from agonist_bench.ag11_factored_policy import (  # noqa: E402
    DEFAULT_MAX_HOST_CPU_PCT,
    HostGateSnapshot,
    decide_timing,
    factorial_policy_grid,
)
from agonist_bench.ag11_factorial_replay import run_factorial_suite  # noqa: E402
from agonist_bench.ag11_replay_fixtures import build_fixture_catalog  # noqa: E402
from agonist_bench.arch03_schemas import sha256_canonical  # noqa: E402
from agonist_bench.npu_executor import _live_ram_commit  # noqa: E402

PREREG_PATH = BENCH_ROOT / "reports" / "AGONIST_11_PREREGISTRATION.json"
REPORTS_DIR = BENCH_ROOT / "reports"


def _verify_prereg(path: Path) -> tuple[bool, dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    recorded = data.get("prereg_sha256")
    body = {k: v for k, v in data.items() if k != "prereg_sha256"}
    return recorded == sha256_canonical(body), data


def main() -> int:
    parser = argparse.ArgumentParser(description="AGONIST-11 design-only gate check scaffold.")
    parser.add_argument("--execute-replay", action="store_true", help="Refused while design-only / gates closed.")
    parser.add_argument("--cpu-pct", type=float, default=None, help="Optional live host CPU pct override.")
    parser.add_argument("--npu-busy", action="store_true", help="Signal an external exclusive NPU lease is active.")
    args = parser.parse_args()

    sha_ok, prereg = _verify_prereg(PREREG_PATH)
    grid = factorial_policy_grid()
    catalog = build_fixture_catalog()
    ram_free_mib, commit_pct = _live_ram_commit()
    d_free = round(shutil.disk_usage("D:/").free / 1e9, 2) if os.path.exists("D:/") else None

    gate = HostGateSnapshot(
        ram_free_mib=ram_free_mib,
        commit_pct=commit_pct,
        host_cpu_pct=args.cpu_pct,
        disk_d_free_gb=d_free,
        npu_busy=True if args.npu_busy else None,
        max_cpu_pct=DEFAULT_MAX_HOST_CPU_PCT,
    )
    decision = decide_timing("downshift_or_wait", gate)

    print(
        f"AG11_DESIGN_CHECK prereg_sha_ok={sha_ok} "
        f"execution_status={prereg.get('execution_status')} "
        f"factorial_cells={len(grid)} regimes={len(catalog['regimes'])} "
        f"roots={catalog['root_count']} "
        f"live_action={decision.action} blockers={list(decision.blockers)}"
    )
    if args.execute_replay:
        if not sha_ok:
            print("AG11_EXECUTION_REFUSED: preregistration SHA-256 mismatch.")
            return 1
        if not decision.all_gates_clear and decision.action == "WAIT":
            print(f"AG11_EXECUTION_REFUSED: host gates closed ({list(decision.blockers)}).")
            return 2
        import datetime
        import hashlib
        from collections import Counter

        receipt, trajs = run_factorial_suite()
        receipt["executed_utc"] = datetime.datetime.now(datetime.UTC).isoformat()
        receipt["live_gate_at_exec"] = {
            "ram_free_mib": ram_free_mib,
            "commit_pct": commit_pct,
            "host_cpu_pct": args.cpu_pct,
            "disk_d_free_gb": d_free,
            "npu_busy": args.npu_busy,
            "timing_action": decision.action,
            "selected_checkpoint": decision.checkpoint_id,
        }
        # Recompute canonical receipt sha with metadata included.
        receipt.pop("receipt_sha256", None)
        receipt["receipt_sha256"] = sha256_canonical(receipt)

        traj_path = REPORTS_DIR / "ag11_policy_trajectories.jsonl"
        traj_bytes = ("\n".join(json.dumps(t, ensure_ascii=False) for t in trajs) + "\n").encode("utf-8")
        traj_path.write_bytes(traj_bytes)
        traj_sha = hashlib.sha256(traj_bytes).hexdigest()

        manifest: dict[str, Any] = {
            "schema": "datagoblin.agonist_11.policy_dataset_manifest.v1",
            "created_utc": datetime.datetime.now(datetime.UTC).isoformat(),
            "dataset_path": "AgonistBench/reports/ag11_policy_trajectories.jsonl",
            "dataset_sha256": traj_sha,
            "dataset_bytes": len(traj_bytes),
            "total_records": len(trajs),
            "supervision_origin_counts": dict(sorted(Counter(t["supervision_origin"] for t in trajs).items())),
            "real_npu_rows": 0,
            "synthetic_replay_rows": len(trajs),
            "outcome_status_counts": dict(sorted(Counter(t["status"] for t in trajs).items())),
            "evalmath_heldout_used": False,
            "blc_reserve_used": False,
            "promoted_policy": None,
            "training_authorized": False,
            "promotion_blocked_reason": "no_training_or_promotion_until_real_npu_preferences_hold",
        }
        manifest["manifest_sha256"] = sha256_canonical(manifest)

        (REPORTS_DIR / "ag11_replay_receipt.json").write_text(
            json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        (REPORTS_DIR / "ag11_policy_dataset_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        print(
            f"AG11_REPLAY_DONE controls={receipt['controls']['all_controls_pass']} "
            f"runs={receipt['total_cell_seed_runs']} traj={len(trajs)} bytes={len(traj_bytes)}"
        )
        return 0
    return 0 if sha_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
