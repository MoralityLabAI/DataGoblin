"""Operator-approved hosted investigations with local GDK evidence and verification."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from datagoblin.hillclimb.curate import curate
from datagoblin.hillclimb.resources import ResourceManager
from datagoblin.hillclimb.service import Service

from .hosted_adapter import MAX_TURNS, MODEL, adapter, hosted_transport
from .hosted_custody import freeze, validate
from .rollout_audit import MAX_RECEIPT, canonical, export, read_bytes, sha, train_config

ROOT = Path(__file__).resolve().parents[3]
AUDIT = "ldt_acquisition_transfer_audit"
CONTEXT = 12288


def investigate(binary: Path, config: Path, state: Path, port: int, token: str, *, recovery: bool,
                resources: ResourceManager | None = None) -> int:
    env = os.environ.copy()
    env.pop("TINKER_API_KEY", None)
    env.update(DATAGOBLIN_LDT_LOOPBACK_TOKEN=token, CUDA_VISIBLE_DEVICES="-1", TOKIO_WORKER_THREADS="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", RUST_LOG="off")
    instruction = "Use only worker evidence. After verification or abstention, finish immediately."
    if recovery:
        instruction += (" This is a prospective recovery challenge. First submit a provisional one-representative"
                        " cover with empty access and suffix. Use the worker's verdict, then investigate and repair.")
    command = [str(binary), "ldt", "--root", str(ROOT), "--python", sys.executable, "--ldt-config", str(config),
               "--state-dir", str(state), "--receipts", str(state / "receipts.jsonl"), "--approve", "ledger",
               "--skill", "ldt-investigate", "--args", instruction, "--tool-mode", "native", "--context", str(CONTEXT),
               "--max-turns", str(MAX_TURNS), "--max-tokens", "768", "--timeout-secs", "90",
               "--base-url", f"http://127.0.0.1:{port}/v1", "--model", MODEL]
    if resources is not None:
        command, plan = resources.wrap("ldt_hosted_capture", {"ram": "1G", "wait_secs": 30}, command,
                                       run_dir=state, owner=f"datagoblin-{state.name}", timeout=720)
        if not plan["managed"] or plan["mode"] != "ramcap":
            raise ValueError("local CPU resource cap unavailable")
        if resources.path:
            env["PYTHONPATH"] = os.pathsep.join((resources.path, env.get("PYTHONPATH", "")))
    result = subprocess.run(command, env=env, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, timeout=720, check=False)
    return result.returncode


def capture(manifest: Path, approval: str, binary: Path) -> dict:
    panel = validate(manifest, approval)
    binary = binary.resolve(strict=True)
    resources = ResourceManager(ROOT)
    if not resources.available:
        raise ValueError("GDK resource wrapper required")
    complete = hosted_transport()
    campaign = manifest.parent / "hosted-capture"
    campaign.mkdir(mode=0o700, exist_ok=True)
    contract = {"manifest_sha256": approval, "approved_scope": "hosted_train_capture_only", "model": MODEL,
                "context": CONTEXT, "train_roots": [r["task_id"] for r in panel], "training_ready": False}
    contract_file = campaign / "approval.json"
    if not contract_file.exists():
        freeze(contract_file, contract)
    if contract_file.read_bytes() != canonical(contract).encode():
        raise ValueError("capture approval contract mismatch")
    for index, row in enumerate(panel):
        state = campaign / row["task_id"]
        try:
            state.mkdir(mode=0o700)
        except FileExistsError:
            # A claimed slot may already have submitted a request. Never replay it automatically.
            continue
        cfg = train_config(manifest.parent, row)
        snapshot = state / "config.json"
        if freeze(snapshot, cfg) != row["config_sha256"]:
            raise ValueError("capture snapshot changed")
        calls = successful = 0

        def counted(payload: dict) -> dict:
            nonlocal calls, successful
            calls += 1
            result = complete(payload)
            successful += 1
            return result

        with adapter(counted, limit=MAX_TURNS) as (port, token):
            try:
                code = investigate(binary, snapshot, state, port, token, recovery=index < 2, resources=resources)
            except subprocess.TimeoutExpired:
                code = "timeout"
        raw = state / "receipts.jsonl"
        receipt_hash = sha(read_bytes(raw, MAX_RECEIPT)) if raw.is_file() else None
        freeze(state / "attempt.json", {"exit": code, "provider_calls": calls, "provider_successes": successful,
                                       "receipt_sha256": receipt_hash, "recovery_challenge": index < 2})
        if not successful:
            raise RuntimeError("no successful hosted response for a claimed slot; inspect local attempt")
    return {"claimed_slots": sum((campaign / r["task_id"]).is_dir() for r in panel),
            "recorded_attempts": sum((campaign / r["task_id"] / "attempt.json").is_file() for r in panel)}


def audit_and_curate(manifest: Path, approval: str, out: Path) -> dict:
    panel = validate(manifest, approval)
    campaign = manifest.parent / "hosted-capture"
    contract = json.loads((campaign / "approval.json").read_bytes())
    if contract["manifest_sha256"] != approval or contract["train_roots"] != [r["task_id"] for r in panel]:
        raise ValueError("wrong capture contract")
    packets = []
    for row in panel:
        state = campaign / row["task_id"]
        attempt = json.loads((state / "attempt.json").read_bytes())
        raw = read_bytes(state / "receipts.jsonl", MAX_RECEIPT)
        if not attempt["provider_successes"] or sha(raw) != attempt["receipt_sha256"] or len(raw.splitlines()) != 1:
            raise ValueError("incomplete or changed live receipt")
        receipt = json.loads(raw)
        outcome = receipt.get("ldtOutcome") or {}
        if (receipt.get("servedModel") != MODEL or receipt.get("profile") != "ldt" or receipt.get("approve") != "ledger"
                or (outcome.get("task_id"), outcome.get("version")) != (row["task_id"], row["version"])):
            raise ValueError("live GDK receipt binding mismatch")
        packets.append(raw.rstrip(b"\r\n") + b"\n")
    out.mkdir(mode=0o700)
    receipts = out / "receipts.jsonl"
    receipts.write_bytes(b"".join(packets))
    receipts.chmod(0o400)
    service = Service(root=ROOT, state_dir=out / "ledger", max_tier="offline")
    if not service.resources.available:
        raise ValueError("GDK resource wrapper required")
    move = service.propose_move("research_loop", "Compare exact acquisition and exports on eight live hosted receipts.",
                                [AUDIT])
    run = service.call(AUDIT, {"move_id": move["move_id"], "custody": str(manifest.resolve()),
                              "receipts": str(receipts.resolve()), "repeats": 1})
    service.decide(move["move_id"], note=f"Private parity audit exit: {run['status']}")
    summary_path = ROOT / run["out_dir"] / "summary.json"
    if not summary_path.is_file():
        return {"audit": run["status"], "curation": "blocked", "training_ready": False}
    result = json.loads(summary_path.read_bytes())
    reference = result["runs"][0]["manifest"]
    recovery = reference["counts"].get("repair_accepted", 0)
    if (run["status"] != "ok" or result["status"] != "pass" or not result["byte_digest_parity"]
            or not result["nonvacuous_cover_selection"] or not result["nonempty_acquisition_export"]):
        return {"audit": result["status"], "verified_repairs": recovery, "curation": "blocked", "training_ready": False}
    dest = out / "candidates"
    actual = export(manifest, receipts, dest, max_rows=128, include_repairs=True,
                    include_acquisition=True, max_acquisition_rows=256)
    if actual != reference or any(sha((dest / name).read_bytes()) != h
                                  for name, h in result["runs"][0]["output_sha256"].items()):
        raise ValueError("standalone export differs from audited export")
    curated = curate([dest / p for p in ("sft.jsonl", "repair_candidates.jsonl", "acquisition_candidates.jsonl")],
                     out / "curated", max_per_root=4)
    return {"audit": "pass", "verified_repairs": recovery, "admitted": curated["admitted"],
            "training_ready": False, "approval": "pending_independent_training_approval"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    live = commands.add_parser("capture")
    live.add_argument("--binary", type=Path, required=True)
    live.add_argument("--approve-hosted", required=True, help="operator-approved frozen manifest SHA-256")
    replay = commands.add_parser("audit-curate")
    replay.add_argument("--out", type=Path, required=True)
    replay.add_argument("--manifest-sha256", required=True)
    for cmd in (live, replay):
        cmd.add_argument("--custody", required=True, type=Path)
    args = parser.parse_args()
    if args.action == "capture":
        print(json.dumps(capture(args.custody.resolve(), args.approve_hosted, args.binary)))
    else:
        print(json.dumps(audit_and_curate(args.custody.resolve(), args.manifest_sha256, args.out.resolve())))


if __name__ == "__main__":
    main()
