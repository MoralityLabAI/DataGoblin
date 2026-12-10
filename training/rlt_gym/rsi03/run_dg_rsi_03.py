"""Unified reproducible runner for RSI-RUNTIME-07 / DG-RSI-03 (full real-weight or offline fixture)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .bpd_controller import run_stage_f
from .export_streams import build_stage_d_bank
from .launcher import repo_root, run_capped
from .tasks_split import ensure_fresh_suite


def run_offline_fixture(out_dir: Path, *, seed: int = 20261201) -> dict[str, Any]:
    """Fast CPU-only offline verification of split custody, K06 disjointness, and pipeline contracts."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    root = repo_root()
    suite_info = ensure_fresh_suite(out_dir / "rlt_suite", root, seed=seed)
    summary = {
        "schema": "dg-rsi-03.offline_fixture.v1",
        "mode": "offline_fixture",
        "suite": suite_info["summary"],
        "custody_verified": (
            suite_info["summary"]["train_cal_lineage_overlap"] == 0
            and suite_info["summary"]["k06_overlap"] == 0
            and suite_info["summary"]["train_count"] == 32
            and suite_info["summary"]["cal_count"] == 64
        ),
    }
    (out_dir / "dg_rsi_03_fixture.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def run_full_campaign(
    *,
    packed_path: Path,
    native_path: Path,
    tokenizer_path: Path,
    work_dir: Path,
    threads: int = 4,
    inference_limit_mib: int = 4096,
    train_limit_mib: int = 8192,
    updates: int = 16,
    seed: int = 20261201,
) -> dict[str, Any]:
    """Execute Stages B, C, D, E, F, G, H end-to-end under explicit vramorama RAM caps."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    root = repo_root()

    stage_bc_dir = work_dir / "stage_bc"
    cap_bc = run_capped(
        [
            sys.executable, "-m", "training.rlt_gym.rsi03.resident_gym",
            "--packed", str(packed_path),
            "--tokenizer", str(tokenizer_path),
            "--work-dir", str(stage_bc_dir),
            "--threads", str(threads),
            "--seed", str(seed),
        ],
        stage_bc_dir / "cap_run",
        limit_mib=inference_limit_mib,
        priority="below_normal",
        owner="dg-rsi-03-stage-bc",
        wall_s=1800.0,
    )
    if cap_bc["exit_code"] != 0:
        raise RuntimeError(f"Stage B/C failed: {cap_bc}")

    stage_d_dir = work_dir / "stage_d"
    stage_d = build_stage_d_bank(stage_bc_dir=stage_bc_dir, out_dir=stage_d_dir, repo_root=root)

    stage_f_path = work_dir / "stage_f_bpd_controller.json"
    stage_f = run_stage_f(stage_bc_dir=stage_bc_dir, out_path=stage_f_path, seed=seed)

    stage_eg_dir = work_dir / "stage_eg"
    cap_eg = run_capped(
        [
            sys.executable, "-m", "training.rlt_gym.rsi03.student_fit",
            "--native", str(native_path),
            "--tokenizer", str(tokenizer_path),
            "--stage-bc-dir", str(stage_bc_dir),
            "--out-dir", str(stage_eg_dir),
            "--updates", str(updates),
            "--threads", str(threads),
        ],
        stage_eg_dir / "cap_run",
        limit_mib=train_limit_mib,
        priority="below_normal",
        owner="dg-rsi-03-stage-eg",
        wall_s=2400.0,
        omp_threads=threads,
    )
    if cap_eg["exit_code"] != 0:
        raise RuntimeError(f"Stage E/G failed: {cap_eg}")

    stage_h_dir = work_dir / "stage_h"
    stage_h_path = stage_h_dir / "stage_h_runtime_profiling.json"
    cap_h = run_capped(
        [
            sys.executable, "-m", "training.rlt_gym.rsi03.runtime_profile",
            "--packed", str(packed_path),
            "--out", str(stage_h_path),
            "--threads", str(threads),
        ],
        stage_h_dir / "cap_run",
        limit_mib=inference_limit_mib,
        priority="below_normal",
        owner="dg-rsi-03-stage-h",
        wall_s=900.0,
    )
    if cap_h["exit_code"] != 0:
        raise RuntimeError(f"Stage H failed: {cap_h}")

    return {
        "cap_bc": cap_bc,
        "stage_d": stage_d,
        "stage_f": stage_f,
        "cap_eg": cap_eg,
        "cap_h": cap_h,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", action="store_true", help="Run offline split/custody fixture only")
    parser.add_argument("--packed", type=Path)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--updates", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args()
    if args.fixture:
        res = run_offline_fixture(args.out, seed=args.seed)
        print(json.dumps(res, indent=2))
        return
    if not (args.packed and args.native and args.tokenizer):
        parser.error("--packed, --native, and --tokenizer are required when --fixture is not set")
    run_full_campaign(
        packed_path=args.packed,
        native_path=args.native,
        tokenizer_path=args.tokenizer,
        work_dir=args.out,
        threads=args.threads,
        updates=args.updates,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
