"""Prepare private, pinned real-weight RSI manifests; never execute candidates.

Stage development and confirmation workloads before selecting a candidate.
Keep the confirmation plan and cases under independent operator custody.
This tool performs hashing and validation only: no model load, build, or
endpoint call. Real experiments require the operator's hard resource cap.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

from .rsi_confirm import prepare, roots_and_shape, validate_custody
from .rsi_runtime import file_sha256, parse_profile
from .rsi_worker import check_packed_header, checked_file, digest, write_json

GEOMETRY = SimpleNamespace(width=2048, vocab=49152, heads=16, kv=4, context=2048, num_physical_blocks=14)


def pin(path):
    path = path.resolve(strict=True)
    if not path.is_file():
        raise ValueError("expected file")
    return {"path": str(path), "sha256": file_sha256(path)}


def stage(args):
    """Freeze the two case files, root custody, binaries, and common run contract."""
    out = args.out.resolve()
    if out.exists():
        raise ValueError("fresh private output directory required")
    if out.is_relative_to(Path.cwd().resolve()):
        raise ValueError("private handoff directory must be outside the checkout")
    if args.threads_cap > min(16, os.cpu_count() or 1):
        raise ValueError("thread cap exceeds available CPUs")
    profile = parse_profile(args.profile)
    if profile.threads > args.threads_cap:
        raise ValueError("profile exceeds declared thread cap")
    packed = pin(args.packed)
    source = digest(args.source_sha256)
    check_packed_header(Path(packed["path"]), GEOMETRY, source, 3, 2)
    dev, confirm = pin(args.dev_cases), pin(args.confirm_cases)
    dev_cases = json.loads(Path(dev["path"]).read_text())
    confirm_cases = json.loads(Path(confirm["path"]).read_text())
    dev_roots, dev_shapes = roots_and_shape(dev_cases)
    confirm_roots, confirm_shapes = roots_and_shape(confirm_cases)
    if dev_shapes != confirm_shapes:
        raise ValueError("dev and confirm workload shapes differ")
    train = json.loads(args.train_roots.read_text()) if args.train_roots else []
    custody = {"train": sorted({digest(x) for x in train}), "dev": dev_roots, "confirm": confirm_roots}
    validate_custody(custody, dev_roots, "dev")
    validate_custody(custody, confirm_roots, "confirm")
    libraries = {"control": pin(args.control_library), "candidate": pin(args.candidate_library)}
    # All invalid inputs above are rejected before creating private output files.
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    custody_path = out / "custody.json"
    write_json(custody_path, custody)
    spec = {
        "phase": "dev", "candidate": args.candidate, "source_commit": args.source_commit,
        "host_tag": args.host_tag, "profile": vars(profile), "source_sha256": source,
        "packed": packed, "libraries": libraries, "cases": dev, "custody": pin(custody_path),
        "rounds": args.rounds, "timeout_s": args.timeout_s, "budget_s": args.budget_s,
    }
    # Reuse the production gate, including binary/checkpoint file identities.
    _, _, _, _, contract, _ = prepare(spec)
    dev_manifest = out / "dev.json"
    write_json(dev_manifest, spec)
    plan = {"schema": "rsi-confirm-plan-v1", "dev_manifest": pin(dev_manifest),
            "confirm_cases": confirm, "contract": contract}
    write_json(out / "confirm-plan.json", plan)
    print(f"Development manifest: {dev_manifest}")
    print("Keep confirm-plan.json and confirmation cases with the independent operator.")


def finalize(plan_path, expected_plan_sha, dev_receipt, out):
    """Create the confirm manifest only after recomputing the frozen dev gate."""
    if out.exists():
        raise ValueError("fresh confirmation manifest required")
    plan = json.loads(checked_file({"path": str(plan_path), "sha256": expected_plan_sha}).read_text())
    if plan["schema"] != "rsi-confirm-plan-v1":
        raise ValueError("unknown confirmation plan")
    spec = json.loads(checked_file(plan["dev_manifest"]).read_text())
    _, _, _, _, contract, _ = prepare(spec)
    if contract != plan["contract"]:
        raise ValueError("staged contract changed")
    confirm = {**spec, "phase": "confirm", "cases": plan["confirm_cases"], "dev_receipt": pin(dev_receipt)}
    _, _, _, _, final_contract, _ = prepare(confirm)
    if final_contract != contract:
        raise ValueError("confirmation contract changed")
    write_json(out, confirm)
    print(f"Confirmation manifest: {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("stage")
    for flag in ("packed", "control-library", "candidate-library", "dev-cases", "confirm-cases", "out"):
        a.add_argument(f"--{flag}", type=Path, required=True)
    a.add_argument("--train-roots", type=Path)
    a.add_argument("--source-sha256", required=True)
    a.add_argument("--source-commit", required=True)
    a.add_argument("--host-tag", required=True)
    a.add_argument("--candidate", choices=("k02", "k04", "k05"), required=True)
    a.add_argument("--profile", required=True)
    a.add_argument("--threads-cap", type=int, default=4, choices=range(1, 17))
    a.add_argument("--rounds", type=int, choices=(4, 6, 8), default=4)
    a.add_argument("--timeout-s", type=float, default=300)
    a.add_argument("--budget-s", type=float, default=2400)
    b = sub.add_parser("finalize")
    b.add_argument("--plan", type=Path, required=True)
    b.add_argument("--plan-sha256", required=True)
    b.add_argument("--dev-receipt", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.command == "stage":
        stage(args)
    else:
        finalize(args.plan, args.plan_sha256, args.dev_receipt, args.out)


if __name__ == "__main__":
    main()
