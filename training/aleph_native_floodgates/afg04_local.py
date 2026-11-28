"""AFG-04 lease driver: cell A, receipt audit, then cell B with cell A's selections.

Each cell runs afg04_depth.py under afg03_watchdog.py in a fresh
directory. Cell B uses the learning rate cell A selected per depth and
decodes depth 14 plus the CAL-best trained depth other than 14 (lowest
CAL tariff at its selected draft length), and adds the AFG-07 quality
baseline. A completed, audited cell A from an earlier attempt under the
same root is reused, so a lease restart after a thermal pause (exit 75)
resumes at cell B. Run inside a VRAM lease:

    vramorama run --vram 11G --guard-power 300 --pause-exit 75 --restart 3 -- python afg04_local.py ...
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAUSE_EXIT = 75


def renew_lease():
    """Re-reserve this lease the moment a cell exits.

    After its first 10 + 10 minutes a lease is charged only for memory its processes hold, so between
    two cells it holds nothing and the next queued lease takes the card (AFG-04 attempt 1: cell B found
    792 MB free). Renewing inside vramorama's 15 s settle window keeps the card for the next cell.
    """
    lease, exe = os.environ.get("VRAMORAMA_LEASE"), shutil.which("vramorama")
    if not lease or not exe:
        return {"lease": lease, "renewed": False, "reason": "not running under a vramorama lease"}
    r = subprocess.run([exe, "renew", lease], capture_output=True, text=True, check=False)
    return {"lease": lease, "renewed": r.returncode == 0, "output": (r.stdout+r.stderr).strip()[-300:]}


def run_cell(a, attempt, cell, panel_sha, extra):
    out, logs = attempt/f"cell-{cell}", attempt/f"cell-{cell}-watchdog"
    runner = [a.python, str(HERE/"afg04_depth.py"), "--execute", "--cell", cell, "--checkpoint", str(a.checkpoint),
              "--checkpoint-tokens", str(a.checkpoint_tokens),
              "--data", str(a.panel), "--data-sha256", panel_sha, "--device", "cuda:0", "--threads", "2",
              "--wall-seconds", str(a.runner_wall), "--out", str(out), *extra]
    cmd = [a.python, str(HERE/"afg03_watchdog.py"), "--log-dir", str(logs), "--wall-seconds", str(a.wall),
           "--ram-gib", "12", "--min-available-gib", str(a.min_available_gib), "--min-free-vram-gib", "10.5",
           "--", *runner]
    started = time.time()
    code = subprocess.run(cmd, check=False).returncode
    renewal = renew_lease()
    result = {"cell": cell, "out": str(out), "watchdog_exit": code, "seconds": time.time()-started, "extra": extra,
              "lease_renewal": renewal}
    summary = logs/"watchdog_summary.json"
    if summary.exists():
        w = json.loads(summary.read_text(encoding="utf-8"))
        result["watchdog"] = {k: w.get(k) for k in ("status", "exit_code", "violations", "peaks", "elapsed_seconds",
                                                    "power_capped_samples")}
    progress = out/"progress.json"
    result["progress"] = json.loads(progress.read_text(encoding="utf-8")) if progress.exists() else None
    if result["progress"] and result["progress"].get("status") == "complete":
        audit = subprocess.run([a.python, str(HERE/"afg04_depth.py"), "--audit-report", str(out)],
                               capture_output=True, text=True, check=False)
        result["audit"] = {"exit": audit.returncode, "stdout": audit.stdout.strip()[-3000:],
                           "stderr": audit.stderr.strip()[-2000:]}
    return result


def complete(result):
    return bool(result and (result["progress"] or {}).get("status") == "complete" and result.get("audit", {}).get(
        "exit") == 0)


def cell_b_inputs(cell_a_out):
    s = json.loads((Path(cell_a_out)/"report.json").read_text(encoding="utf-8"))["stable"]
    trained = []
    for c in s["cells"]:
        name = c["policy"]
        if c["kind"] == "draft" and ":identity:" in name:
            depth = int(name.split(":")[0][1:])
            trained.append((c["calibration"][str(c["selected_length"])]["tariff"], depth))
    other = sorted(t for t in trained if t[1] != 14)
    depths = sorted({14, other[0][1]}) if other else [14]
    return s["lr_by_depth"], depths


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--panel", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--checkpoint-tokens", type=int, default=10_000_000)
    p.add_argument("--min-available-gib", type=float, default=1.0)
    p.add_argument("--wall", type=int, default=3600)
    p.add_argument("--runner-wall", type=int, default=3540)
    a = p.parse_args()
    a.root.mkdir(parents=True, exist_ok=True)
    state_path = a.root/"campaign_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {"attempts": []}
    attempt = a.root/time.strftime("attempt-%Y%m%dT%H%M%SZ", time.gmtime())
    attempt.mkdir(exist_ok=False)
    panel_sha = hashlib.sha256(a.panel.read_bytes()).hexdigest()
    record = {"attempt": attempt.name, "panel_sha256": panel_sha, "cells": []}
    state["attempts"].append(record)

    def save():
        state_path.write_text(json.dumps(state, indent=2, sort_keys=True)+"\n", encoding="utf-8")

    cell_a = state.get("cell_a")
    if not complete(cell_a):
        cell_a = run_cell(a, attempt, "a", panel_sha, [])
        record["cells"].append(cell_a)
        if complete(cell_a):
            state["cell_a"] = cell_a
        save()
        if not complete(cell_a):
            paused = (cell_a["progress"] or {}).get("error_type") == "ThermalPause"
            return PAUSE_EXIT if paused and cell_a["watchdog_exit"] == PAUSE_EXIT else 1
    lr_by_depth, depths = cell_b_inputs(cell_a["out"])
    state["cell_b_inputs"] = {"lr_by_depth": lr_by_depth, "decode_depths": depths}
    cell_b = run_cell(a, attempt, "b", panel_sha, ["--lr-by-depth", json.dumps(lr_by_depth),
                                                   "--decode-depths", json.dumps(depths), "--quality"])
    record["cells"].append(cell_b)
    if complete(cell_b):
        state["cell_b"] = cell_b
    save()
    print(json.dumps({"cell_a": cell_a["out"], "cell_b": cell_b["out"], "cell_b_complete": complete(cell_b),
                      "lr_by_depth": lr_by_depth, "decode_depths": depths}, sort_keys=True))
    if complete(cell_b):
        return 0
    paused = (cell_b["progress"] or {}).get("error_type") == "ThermalPause"
    return PAUSE_EXIT if paused and cell_b["watchdog_exit"] == PAUSE_EXIT else 1


if __name__ == "__main__":
    sys.exit(main())
