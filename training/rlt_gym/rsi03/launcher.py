"""CPU-only vramorama Job Object RAM-capped launcher for RSI-RUNTIME-07 / DG-RSI-03."""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def run_capped(
    command: list[str],
    out_dir: Path,
    *,
    limit_mib: int = 4096,
    priority: str = "below_normal",
    owner: str = "dg-rsi-03",
    wall_s: float = 1800.0,
    wait_s: int = 60,
    omp_threads: int = 1,
) -> dict[str, Any]:
    """Execute `command` inside vramorama's Windows Job Object RAM cap (CPU-only)."""
    if os.name != "nt":
        raise RuntimeError("Windows Job Object ramcap launcher requires win32")
    root = repo_root()
    out = Path(out_dir).resolve()
    if out.is_relative_to(root):
        raise ValueError("private run directory must live outside the git checkout")
    out.mkdir(parents=True, exist_ok=True)

    from datagoblin.hillclimb.resources import find_client

    module, module_path = find_client(root)
    if module is None:
        raise RuntimeError("vramorama client is required; refusing uncapped execution")

    resource_path = out / "resource.json"
    if resource_path.exists():
        resource_path.unlink()
    resources = module.Resources(
        ram=int(limit_mib),
        owner=owner,
        priority=priority,
        wait_secs=int(wait_s),
    )
    plan = module.plan(command, resources, report=resource_path)
    if plan.mode != "ramcap" or plan.ram_mib != int(limit_mib) or plan.vram_mib is not None:
        raise RuntimeError(f"expected CPU-only ramcap plan, got {plan}")

    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": str(omp_threads),
            "MKL_NUM_THREADS": str(omp_threads),
            "OPENBLAS_NUM_THREADS": str(omp_threads),
            "PYTHONUNBUFFERED": "1",
        }
    )
    py_paths = [str(root), str(root / "src")]
    if module_path:
        py_paths.insert(0, module_path)
    if env.get("PYTHONPATH"):
        py_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(py_paths)

    start = time.monotonic()
    code: int | None = None
    timed_out = False
    log_path = out / "console.log"
    with log_path.open("wb") as log:
        try:
            completed = subprocess.run(
                plan.argv,
                cwd=root,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=wall_s,
                check=False,
            )
            code = completed.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
    elapsed = time.monotonic() - start
    resource_report = json.loads(resource_path.read_text(encoding="utf-8")) if resource_path.is_file() else {}
    return {
        "schema": "dg-rsi-03.host_cap.v1",
        "owner": owner,
        "limit_mib": int(limit_mib),
        "priority": priority,
        "wall_limit_s": float(wall_s),
        "wall_s": round(elapsed, 3),
        "exit_code": code,
        "timeout": timed_out,
        "platform": sys.platform,
        "machine": platform.machine(),
        "logical_cpus": os.cpu_count(),
        "resource_report": resource_report,
    }
