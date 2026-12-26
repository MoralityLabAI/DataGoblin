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
from agonist_bench.ag11_replay_fixtures import build_fixture_catalog  # noqa: E402
from agonist_bench.arch03_schemas import sha256_canonical  # noqa: E402
from agonist_bench.npu_executor import _live_ram_commit  # noqa: E402

PREREG_PATH = BENCH_ROOT / "reports" / "AGONIST_11_PREREGISTRATION.json"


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
        print("AG11_EXECUTION_REFUSED: strictly design-only until VRAMorama/RAM/CPU/NPU gates clear.")
        return 2
    return 0 if sha_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
