"""RSI-K06 native Windows resource-gated operator launcher.

Run a reviewed candidate under vramorama's process-tree Job Object RAM cap.
The outer deadline covers admission plus execution. This wrapper never
changes the kernel selection, checkpoint, or operator-owned workload.
Linux/WSL operators must provide their own process-tree memory/wall cap.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

from .rsi_confirm import SCHEMA, assess
from .rsi_handoff import pin
from .rsi_worker import checked_file, write_json

HOST_SCHEMA = "rsi-k06-host-run-v1"


def cap_ok(report, limit_mib):
    peak = report.get("peak_mib")
    return (report.get("platform") == "win32" and report.get("admitted") is True
            and report.get("limit_mib") == limit_mib and report.get("limit_hit") is False
            and report.get("exit_code") == 0 and type(peak) is int and 0 < peak <= limit_mib)


def evidence_ok(receipt):
    if (receipt.get("schema") != SCHEMA or receipt.get("fixture") is not False
            or receipt.get("phase") not in ("dev", "confirm")):
        return False
    contract = receipt["contract"]
    assessed = assess(receipt["rounds"], contract["profile"], contract["rounds"])
    return assessed["speed_gate"] and receipt.get("status") == (
        "eligible_confirmation" if receipt["phase"] == "dev" else "eligible_independent_review"
    )


def load_pinned(entry):
    return json.loads(checked_file(entry).read_text(encoding="utf-8"))


def review_pair(dev_host, confirm_host):
    """Recheck pinned artifacts and resource evidence; no installation."""
    records = []
    for entry in (dev_host, confirm_host):
        host = load_pinned(entry)
        if (host.get("schema") != HOST_SCHEMA or host.get("timeout") is not False
                or host.get("exit_code") != 0 or host.get("manifest_unchanged") is not True):
            raise ValueError("host run failed")
        resource = load_pinned(host["resource_report"])
        if not cap_ok(resource, host["limit_mib"]):
            raise ValueError("memory admission/cap evidence did not pass")
        receipt = load_pinned(host["campaign_receipt"])
        if not evidence_ok(receipt):
            raise ValueError("campaign gate did not pass")
        records.append((host, resource, receipt))
    dev, confirm = records[0][2], records[1][2]
    if (dev["phase"] != "dev" or confirm["phase"] != "confirm"
            or dev["contract"] != confirm["contract"]
            or confirm["dev_receipt_sha256"] != records[0][0]["campaign_receipt"]["sha256"]
            or set(dev["root_hashes"]) & set(confirm["root_hashes"])
            or records[0][0]["limit_mib"] != records[1][0]["limit_mib"]
            or records[0][0]["priority"] != records[1][0]["priority"]
            or records[0][0]["wall_limit_s"] != records[1][0]["wall_limit_s"]
            or records[0][0]["host"] != records[1][0]["host"]):
        raise ValueError("host or confirmation contract mismatch")
    return {
        "schema": "rsi-k06-host-review-v1", "status": "eligible_independent_review",
        "contract": dev["contract"], "dev_host": dev_host, "confirm_host": confirm_host,
        "dev_median_speedup": dev["median_speedup"], "confirm_median_speedup": confirm["median_speedup"],
        "confirmation_minimum_speedup": confirm["minimum_speedup"],
        "dev_peak_commit_mib": records[0][1]["peak_mib"], "confirm_peak_commit_mib": records[1][1]["peak_mib"],
    }


def run(args):
    if os.name != "nt":
        raise RuntimeError("native Windows Job Object launcher only; WSL requires an external tree-wide cap")
    from datagoblin.hillclimb.resources import find_client

    manifest = checked_file({"path": str(args.manifest), "sha256": args.manifest_sha256})
    spec = json.loads(manifest.read_text(encoding="utf-8"))
    if spec.get("phase") not in ("dev", "confirm") or spec.get("rounds") not in (4, 6, 8):
        raise ValueError("invalid real campaign manifest")
    if (not math.isfinite(args.wall_s) or not math.isfinite(spec["budget_s"])
            or not 0 < spec["budget_s"] <= args.wall_s <= 7200
            or not 0 <= args.wait_s <= 600 or not 2048 <= args.limit_mib <= 8192):
        raise ValueError("invalid explicit resource bounds")
    root = Path(__file__).resolve().parents[2]
    out = args.out.resolve()
    if out.is_relative_to(root) or out.exists():
        raise ValueError("fresh private run directory outside the checkout required")
    module, module_path = find_client(root)
    if module is None:
        raise RuntimeError("vramorama is required; refusing uncapped execution")
    out.mkdir(mode=0o700, parents=True)
    campaign_path = out / "campaign.json"
    resource_path = out / "resource.json"
    command = [sys.executable, "-m", "Agonist.cpu_runner.rsi_confirm",
               "--manifest", str(manifest), "--out", str(campaign_path)]
    resources = module.Resources(ram=args.limit_mib, owner="rsi-k06", priority=args.priority, wait_secs=args.wait_s)
    plan = module.plan(command, resources, report=resource_path)
    if plan.mode != "ramcap" or plan.ram_mib != args.limit_mib or plan.vram_mib is not None:
        raise RuntimeError("expected CPU-only RAM-capped plan")
    env = os.environ.copy()
    env.update({"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1"})
    if module_path:
        env["PYTHONPATH"] = os.pathsep.join([module_path, env.get("PYTHONPATH", "")])
    start = time.monotonic()
    code, timed_out = None, False
    # Killing the ramcap parent closes its kill-on-close Windows Job Object.
    with (out / "console.log").open("xb") as log:
        try:
            completed = subprocess.run(plan.argv, cwd=root, env=env, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT, timeout=args.wall_s, check=False)
            code = completed.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
    elapsed = time.monotonic() - start
    manifest_after = pin(manifest)
    report = json.loads(resource_path.read_text()) if resource_path.is_file() else {}
    campaign = json.loads(campaign_path.read_text()) if campaign_path.is_file() else {}
    record = {
        "schema": HOST_SCHEMA, "phase": spec["phase"], "limit_mib": args.limit_mib,
        "priority": args.priority, "wall_limit_s": args.wall_s, "wall_s": elapsed,
        "wait_s": args.wait_s, "exit_code": code, "timeout": timed_out,
        "manifest": {"path": str(manifest), "sha256": args.manifest_sha256},
        "manifest_unchanged": manifest_after["sha256"] == args.manifest_sha256,
        "host": {"platform": sys.platform, "machine": platform.machine(), "processor": platform.processor(),
                 "logical_cpus": os.cpu_count()},
        "resource_report": pin(resource_path) if resource_path.is_file() else None,
        "campaign_receipt": pin(campaign_path) if campaign_path.is_file() else None,
        "resource_gate": cap_ok(report, args.limit_mib),
        "campaign_gate": bool(campaign and evidence_ok(campaign)),
    }
    record["eligible"] = bool(not timed_out and code == 0 and record["manifest_unchanged"]
                              and record["resource_gate"] and record["campaign_gate"])
    write_json(out / "host.json", record)
    print(f"host evidence: {out / 'host.json'}; eligible={record['eligible']}")
    if not record["eligible"]:
        raise SystemExit(1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("run")
    a.add_argument("--manifest", type=Path, required=True)
    a.add_argument("--manifest-sha256", required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--limit-mib", type=int, required=True)
    a.add_argument("--wall-s", type=float, required=True)
    a.add_argument("--wait-s", type=int, default=0)
    a.add_argument("--priority", choices=("below_normal", "normal"), default="below_normal")
    b = sub.add_parser("review")
    for phase in ("dev", "confirm"):
        b.add_argument(f"--{phase}-host", type=Path, required=True)
        b.add_argument(f"--{phase}-sha256", required=True)
    b.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.command == "run":
        run(args)
    else:
        result = review_pair({"path": str(args.dev_host), "sha256": args.dev_sha256},
                             {"path": str(args.confirm_host), "sha256": args.confirm_sha256})
        write_json(args.out, result)
        print(result["status"])


if __name__ == "__main__":
    main()
