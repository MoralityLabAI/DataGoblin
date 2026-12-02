"""Operator-local FILT-LDT-18 replay and Baby Goblin schedule freeze. No model calls."""
from __future__ import annotations

import argparse
import json
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path

from datagoblin.hillclimb.curate import curate

from .hosted_adapter import MODEL
from .hosted_capture import CONTEXT
from .hosted_custody import validate
from .rollout_audit import (
    MAX_CALLS,
    MAX_INPUT,
    MAX_OUTPUT,
    MAX_RECEIPT,
    MAX_ROW,
    MAX_TEXT,
    PROOF_TOOLS,
    AuditError,
    canonical,
    clean_args,
    export,
    inventory,
    read_bytes,
    refusal_reason,
    replay_receipt,
    sha,
    stable,
    train_config,
)
from .server import REFUSAL, Service, handle
from .service import Investigation
from .student_comparison import REPAIR, SEEDS, freeze_schedules

FILES = ("sft.jsonl", "repair_candidates.jsonl", "acquisition_candidates.jsonl")
EXPORTS = {*FILES, "acquisition_audit.json", "manifest.json"}
WIRE_ERROR = "error: " + json.dumps(REFUSAL, separators=(",", ":"))


def pinned(path, limit, expected):
    data = read_bytes(path, limit)
    if sha(data) != expected:
        raise AuditError("input_pin_mismatch")
    return data


def capture_inputs(custody, custody_sha, panel):
    directory = custody.parent / "hosted-capture"
    expected = {"manifest_sha256": custody_sha, "approved_scope": "hosted_train_capture_only", "model": MODEL,
                "context": CONTEXT, "train_roots": [r["task_id"] for r in panel], "training_ready": False}
    if read_bytes(directory / "approval.json", MAX_TEXT) != canonical(expected).encode():
        raise AuditError("capture_approval_mismatch")
    packets = []
    for row in panel:
        state = directory / row["task_id"]
        pinned(state / "config.json", MAX_RECEIPT, row["config_sha256"])
        attempt = json.loads(read_bytes(state / "attempt.json", MAX_TEXT))
        raw = pinned(state / "receipts.jsonl", MAX_RECEIPT, attempt["receipt_sha256"])
        if (len(raw.splitlines()) != 1 or type(attempt["provider_successes"]) is not int
                or not 1 <= attempt["provider_successes"] <= attempt["provider_calls"] or attempt["exit"] != 0):
            raise AuditError("capture_attempt_binding")
        receipt = json.loads(raw)
        claim = receipt["ldtOutcome"]
        if (receipt.get("app") != "data-goblin" or receipt.get("toolMode") != "native"
                or receipt.get("profile") != "ldt" or receipt.get("approve") != "ledger"
                or receipt.get("servedModel") != MODEL or receipt.get("error") is not None
                or any(claim.get(k) != row[k] for k in ("task_id", "version", "split"))):
            raise AuditError("capture_receipt_binding")
        packets.append(raw.rstrip(b"\r\n") + b"\n")
    return b"".join(packets)


def trace(receipt, config, *, wire):
    """Two independent fresh workers: incumbent MCP observations and typed direct observations."""
    counts, proof_reasons, detail = Counter(), Counter(), []
    calls = receipt["toolCalls"]
    if not isinstance(calls, list) or not 1 <= len(calls) <= MAX_CALLS:
        raise AuditError("call_limit")
    with tempfile.TemporaryDirectory(prefix="ldt18-") as tmp:
        worker = Service(Investigation(config, Path(tmp)))
        allowed = {tool["name"] for tool in worker.tools()}
        seen = set()
        for call in calls:
            cid, name, args = call["id"], call["name"], call["arguments"]
            if not isinstance(cid, str) or not 0 < len(cid) <= 256 or cid in seen or type(call["ok"]) is not bool:
                raise AuditError("call_identity")
            seen.add(cid)
            if name == "load_skill" and args == {"name": "ldt-investigate"} and call["ok"]:
                continue
            if name not in allowed:
                raise AuditError("unknown_tool")
            clean_args(name, args)
            text = call["result"]
            if not isinstance(text, str) or len(text) > MAX_TEXT or text.endswith("... [truncated]"):
                raise AuditError("truncated_result")
            if wire:
                res = handle(worker, {"id": cid, "method": "tools/call", "params": {"name": name, "arguments": args}})
                result, ok = res["result"]["structuredContent"], not res["result"]["isError"]
            else:
                try:
                    result, ok = worker.call(name, args), True
                except (ValueError, TypeError, KeyError, IndexError, AttributeError, OSError, sqlite3.Error) as exc:
                    cause = refusal_reason(exc)
                    category = "malformed_arguments" if cause == "invalid_cover_shape" else cause
                    detail.append({"tool": name, "cause": cause, "category": category})
                    counts[category] += 1
                    result, ok = REFUSAL, False
            if ok != call["ok"] or (not ok and (result != REFUSAL or text != WIRE_ERROR)):
                raise AuditError("call_outcome_mismatch")
            if ok and canonical(stable(result)) != canonical(stable(json.loads(text))):
                raise AuditError("observation_mismatch")
            if ok and name == "ldt_reuse" and result.get("verified") is True:
                raise AuditError("memory_reuse_requires_packet")
            if ok and name in PROOF_TOOLS and result.get("verified") is False:
                counts["rejected_hypotheses"] += 1
                proof_reasons[result.get("reason", "unspecified")] += 1
        end = stable(worker.inv.status())
        if canonical(end) != canonical(stable(receipt["ldtOutcome"])) or end["state"] not in {"verified", "abstained"}:
            raise AuditError("terminal_mismatch")
    return end, counts, proof_reasons, detail


def compare(receipts, panel, custody, custody_sha):
    _, groups, actual_sha = inventory(custody)
    if actual_sha != custody_sha:
        raise AuditError("custody_changed")
    strict, recovery, outcomes, counts, reasons = (Counter() for _ in range(5))
    repairs, profiles = [], Counter()
    for packet, entry in zip(receipts.splitlines(), panel, strict=True):
        r = json.loads(packet)
        root, collision = groups[(entry["task_id"], entry["version"])]
        if entry["split"] != "train" or collision:
            raise AuditError("split_collision")
        cfg = train_config(custody.parent, entry)
        incumbent = trace(r, cfg, wire=True)[0]
        observed, local_counts, local_reasons, detail = trace(r, cfg, wire=False)
        if canonical(incumbent) != canonical(observed):
            raise AuditError("terminal_parity")
        outcomes[observed["state"]] += 1
        counts.update(local_counts)
        reasons.update(local_reasons)
        try:
            incumbent_row = replay_receipt(r, cfg, root, custody_sha, include_repairs=True)
            strict_reason = "accepted"
        except AuditError as exc:
            incumbent_row, strict_reason = None, str(exc)
        strict[strict_reason] += 1
        try:
            row = replay_receipt(r, cfg, root, custody_sha, include_repairs=True, recover_refusals=True)
            disposition = "accepted" if row["evidence_class"] != REPAIR else "repair_accepted"
        except AuditError as exc:
            row, disposition = None, str(exc)
        recovery[disposition] += 1
        if incumbent_row is not None and incumbent_row != row:
            raise AuditError("changed_strict_candidate")
        if incumbent_row is None and row is not None:
            if strict_reason != "failed_call" or row["evidence_class"] != REPAIR or not detail:
                raise AuditError("unsupported_recovery")
            repairs.append(row)
        tools = Counter(event["tool"] for event in detail)
        causes = Counter(event["cause"] for event in detail)
        profiles[canonical({"strict": strict_reason, "recovery": disposition, "terminal": observed["state"],
                            "failed_tools": tools, "refusal_reasons": causes, "proof_rejections": local_reasons})] += 1
    return repairs, {"strict": dict(strict), "recovery": dict(recovery), "terminal_outcomes": dict(outcomes),
                     "paired_terminal_matches": len(panel), "call_and_proof_counts": {
                         key: counts[key] for key in ("malformed_arguments", "budget_violation",
                                                      "tool_execution_error", "rejected_hypotheses")},
                     "verifier_rejections": dict(reasons), "history_profiles": [
                         {**json.loads(profile), "count": profiles[profile]} for profile in sorted(profiles)]}


def prepare(custody, custody_sha, baseline, summary_sha, admitted_sha, tokenizer, out):
    panel = validate(custody, custody_sha)
    matches = list((baseline / "ledger").glob("moves/*/*-ldt_acquisition_transfer_audit/out/summary.json"))
    if len(matches) != 1:
        raise AuditError("missing_unique_prior_audit")
    summary = json.loads(pinned(matches[0], MAX_INPUT, summary_sha))
    packets = capture_inputs(custody, custody_sha, panel)
    if (summary["status"] != "pass" or summary["fixture"] is not None
            or not all(summary[k] is True for k in ("byte_digest_parity", "nonvacuous_cover_selection",
                                                    "nonempty_acquisition_export"))
            or summary["input_sha256"] != {"custody": custody_sha, "receipts": sha(packets)}
            or read_bytes(baseline / "receipts.jsonl", MAX_INPUT) != packets):
        raise AuditError("prior_audit_binding")
    original = pinned(baseline / "curated/admitted.jsonl", MAX_OUTPUT, admitted_sha)
    out.mkdir(mode=0o700, exist_ok=False)
    # Materialize exactly the bound bytes so a concurrent change of the historical file cannot affect replay.
    frozen = out / "receipts.jsonl"
    frozen.write_bytes(packets)
    dest = out / "strict"
    manifest = export(custody, frozen, dest, include_repairs=True, include_acquisition=True)
    hashes = {n: sha(read_bytes(dest / n, MAX_OUTPUT)) for n in EXPORTS}
    if ({r["arm"] for r in summary["runs"]} != {"legacy", "scan", "lazy"} or
            any(r["manifest"] != manifest or r["output_sha256"] != hashes for r in summary["runs"])):
        raise AuditError("historical_export_parity")
    curate([dest / n for n in FILES], out / "original")
    rows = [json.loads(line) for line in original.splitlines()]
    if read_bytes(out / "original/admitted.jsonl", MAX_OUTPUT) != original or len(rows) != 20:
        raise AuditError("historical_curation_parity")
    repairs, report = compare(packets, panel, custody, custody_sha)
    if {**report["strict"], "read": len(panel)} != manifest["counts"]:
        raise AuditError("strict_reason_parity")
    repair_file = out / "recovered.jsonl"
    encoded = [(canonical(r) + "\n").encode() for r in repairs]
    if any(len(x) > MAX_ROW for x in encoded) or sum(map(len, encoded)) > MAX_OUTPUT:
        raise AuditError("recovery_export_limit")
    repair_file.write_bytes(b"".join(encoded))
    pool = out / "pool"
    curated = curate([*(dest / n for n in FILES), repair_file], pool, max_per_root=4)
    data = read_bytes(pool / "admitted.jsonl", MAX_OUTPUT)
    if not data.startswith(original) or curated["rejected"] or curated["admitted"]["rows"] != 20 + len(repairs):
        raise AuditError("pool_parity")
    schedules = out / "schedules"
    schedules.mkdir()
    plan, pins = freeze_schedules([json.loads(line) for line in data.splitlines()], schedules, tokenizer, custody_sha)
    # A public aggregate only publishes known reason codes and integer counts, never free-form receipt text.
    expected_reason = "certificate rejected; acquire more evidence"
    if set(report["verifier_rejections"]) - {expected_reason}:
        raise AuditError("unreviewed_public_reason")
    aggregate = {"experiment": "FILT-LDT-18", "baseline_commit": "3e9e224", "scope": "historical hosted train panel",
                 "replay": report, "strict_export_digests_matched": len(hashes), "original_candidates": len(rows),
                 "repair_examples": dict(Counter(r["repair_kind"] for r in repairs)),
                 "pooled_candidates": curated["admitted"]["rows"], "pool_roots": curated["admitted"]["roots"],
                 "comparison": plan, "student_updates_executed": 0, "hosted_calls": 0,
                 "confirmation_configurations_opened": 0, "training_ready": False}
    public = (json.dumps(aggregate, indent=2, sort_keys=True) + "\n").encode()
    (out / "aggregate.json").write_bytes(public)
    bindings = {"schema": "ldt.student-comparison-freeze.v1", "custody_sha256": custody_sha,
                "source_audit_sha256": summary_sha, "source_candidates_sha256": admitted_sha,
                "receipts_sha256": sha(packets), "pool_sha256": sha(data), "repairs_sha256": sha(b"".join(encoded)),
                "aggregate_sha256": sha(public), "schedule_sha256": pins, "training_ready": False}
    bindings["implementation_sha256"] = {
        name: sha(Path(__file__).with_name(name).read_bytes())
        for name in ("student_comparison.py", "recovery_gym.py", "rollout_audit.py", "server.py")}
    freeze = out / "freeze.json"
    freeze.write_bytes((canonical(bindings) + "\n").encode())
    for path in [freeze, frozen, repair_file, pool / "admitted.jsonl", out / "aggregate.json",
                 *(schedules / filename for filename in pins)]:
        path.chmod(0o400)
    return aggregate


def verify_freeze(directory, expected):
    """Read-only preflight against a digest held separately by the operator."""
    binding = json.loads(pinned(directory / "freeze.json", MAX_TEXT * 4, expected))
    if binding["schema"] != "ldt.student-comparison-freeze.v1" or binding["training_ready"] is not False:
        raise AuditError("freeze_contract")
    for name, key in (("aggregate.json", "aggregate_sha256"), ("pool/admitted.jsonl", "pool_sha256"),
                      ("recovered.jsonl", "repairs_sha256"), ("receipts.jsonl", "receipts_sha256")):
        pinned(directory / name, MAX_INPUT, binding[key])
    names = {f"{seed}-{arm}.jsonl" for seed in SEEDS for arm in ("uniform", "filtration")}
    if set(binding["schedule_sha256"]) != names:
        raise AuditError("schedule_inventory")
    for name in names:
        pinned(directory / "schedules" / name, MAX_OUTPUT, binding["schedule_sha256"][name])
    for name in ("student_comparison.py", "recovery_gym.py", "rollout_audit.py", "server.py"):
        pinned(Path(__file__).with_name(name), MAX_OUTPUT, binding["implementation_sha256"][name])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    check = sub.add_parser("verify")
    check.add_argument("--directory", required=True, type=Path)
    check.add_argument("--freeze-sha", required=True)
    p = sub.add_parser("prepare")
    for name in ("custody", "baseline", "tokenizer", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("custody-sha", "summary-sha", "admitted-sha"):
        p.add_argument("--" + name, required=True)
    args = parser.parse_args()
    if args.operation == "verify":
        verify_freeze(args.directory, args.freeze_sha)
        print("Frozen private schedules verified.")
        return
    result = prepare(**{k: v for k, v in vars(args).items() if k != "operation"})
    verify_freeze(args.out, sha((args.out / "freeze.json").read_bytes()))
    print(json.dumps({k: result[k] for k in ("experiment", "pooled_candidates", "training_ready")}))


if __name__ == "__main__":
    main()
