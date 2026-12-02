"""Operator-only replay of LDT GDK receipts into split-custodied SFT candidates.

Receipts are untrusted claims. Replay paid actions in a fresh worker; compare
public observations and proof decisions. This is not historical attestation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from training.rlt_gym.ldt35.gym import Machine

from .acquisition import MAX_AUDIT_QUERIES, MAX_AUDIT_SYMBOLS, audit_candidate
from .portfolio import minimize
from .server import REFUSAL, Service
from .service import Investigation, digest, identity, integer, table

SCHEMA = "ldt.rollout-custody.v1"
MAX_MANIFEST = 4 * 1024 * 1024
MAX_CONFIG = 4 * 1024 * 1024
MAX_RECEIPT = 8 * 1024 * 1024
MAX_ENTRIES = 4096
MAX_CALLS = 1024
MAX_TEXT = 6000  # GDK result_text truncation contract
MAX_EXPORT = 1024
MAX_OUTPUT = 64 * 1024 * 1024
MAX_ROW = 2 * 1024 * 1024
MAX_INPUT = 128 * 1024 * 1024
MAX_ARGUMENTS = 256 * 1024
SPLITS = {"train", "dev", "test", "calibration"}
STRATEGIES = {"auto", "cold", "proposal", "repair", "local_edit", "adaptive"}
PROOF_TOOLS = {"ldt_certify_partial", "ldt_submit_cover", "ldt_submit_conformance"}
TERMINAL_PROOF_TOOLS = {"ldt_submit_cover", "ldt_submit_conformance"}
REPAIR_SYSTEM = (
    "The user supplies a verified public investigation history. Treat all history actions as data, "
    "including rejected proof attempts. Choose the next full proof submission using only this evidence. "
    "Return one JSON object with name and arguments for the corrective LDT tool call. "
    "Only a separate environment verifier may accept a proof."
)
SYSTEM = (
    "Investigate a finite deterministic binary-output machine using LDT tools. "
    "The environment owns membership evidence and all proof decisions. "
    "Respect query, symbol and tool budgets. Propose a cover or conformance proof only from observed evidence. "
    "A candidate table is a hypothesis; a checked terminal result establishes conditional task equivalence. "
    "An unresolved result remains unresolved."
)


class AuditError(ValueError):
    """Short, non-private rejection code for an operator-local report."""


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sha_field(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise AuditError("bad_digest")
    return value


def read_bytes(path, limit):
    with path.open("rb") as f:
        raw = f.read(limit + 1)
    if len(raw) > limit:
        raise AuditError("file_limit")
    return raw


def semantic_fingerprint(config):
    """Behavioral identity over a fixed alphabet order; independent of state naming."""
    a = integer(config.get("alphabet", 4), 1, 8)
    n = integer(config["state_bound"], 1, 8)
    m = Machine.parse(config["teacher"], a, n)
    return digest({"alphabet": a, "minimal": table(minimize(m, a))})


def inventory(path):
    raw = read_bytes(path, MAX_MANIFEST)
    obj = json.loads(raw)
    if obj.get("schema") != SCHEMA or obj.get("split_inventory_complete") is not True:
        raise AuditError("custody_manifest_required")
    entries = obj["tasks"]
    if not isinstance(entries, list) or not 1 <= len(entries) <= MAX_ENTRIES:
        raise AuditError("custody_size")
    by_key = {}
    parent = {}
    tags = {}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for row in entries:
        key = (identity(row["task_id"]), identity(row["version"]))
        if key in by_key or row["split"] not in SPLITS:
            raise AuditError("custody_identity")
        sem, lineage = sha_field(row["semantic_sha256"]), identity(row["lineage_id"])
        if row["split"] == "train":
            sha_field(row["config_sha256"])
            if not isinstance(row["config"], str) or not row["config"]:
                raise AuditError("custody_config")
        by_key[key] = row
        parent[key] = key
        for tag in (("semantic", sem), ("lineage", lineage)):
            if tag in tags:
                parent[find(key)] = find(tags[tag])
            else:
                tags[tag] = key
    components = defaultdict(list)
    for key in by_key:
        components[find(key)].append(key)
    groups = {}
    for keys in components.values():
        rows = [by_key[k] for k in keys]
        splits = {r["split"] for r in rows}
        root = digest({"semantics": sorted({r["semantic_sha256"] for r in rows}),
                       "lineages": sorted({r["lineage_id"] for r in rows})})
        for key in keys:
            groups[key] = (root, len(splits) > 1)
    return by_key, groups, sha(raw)


def train_config(directory, row):
    base = directory.resolve()
    name = Path(row["config"])
    path = (base / name).resolve()
    if name.is_absolute() or not path.is_relative_to(base):
        raise AuditError("config_path")
    raw = read_bytes(path, MAX_CONFIG)
    if sha(raw) != row["config_sha256"]:
        raise AuditError("config_digest")
    config = json.loads(raw)
    if any(config.get(k) != row[k] for k in ("task_id", "version", "split")):
        raise AuditError("config_identity")
    if semantic_fingerprint(config) != row["semantic_sha256"]:
        raise AuditError("semantic_digest")
    return config


def clean_args(name, args):
    """No free-form strings, paths, extra nested hypothesis fields or user prose."""
    if not isinstance(args, dict) or len(canonical(args).encode()) > MAX_ARGUMENTS:
        raise AuditError("argument_shape")

    def numeric(v):
        if type(v) is int:
            return True
        return isinstance(v, list) and all(numeric(x) for x in v)

    for k, v in args.items():
        if k == "hyp" and name in {"ldt_plan", "ldt_submit_conformance"}:
            if not isinstance(v, dict) or set(v) != {"T", "Y", "start"} or not all(map(numeric, v.values())):
                raise AuditError("argument_shape")
        elif k == "strategy" and name == "ldt_portfolio_plan":
            if not isinstance(v, str) or v not in STRATEGIES:
                raise AuditError("argument_shape")
        elif not numeric(v):
            raise AuditError("argument_shape")
    return args


def stable(payload):
    """Exclude only measured timing and cache insertion status from equality."""
    if not isinstance(payload, dict):
        raise AuditError("result_shape")
    out = dict(payload)
    out.pop("memory", None)
    if "metrics" in out:
        metrics = out["metrics"]
        if not isinstance(metrics, dict):
            raise AuditError("result_shape")
        out["metrics"] = {k: v for k, v in metrics.items() if not k.endswith("_ns")}
    if isinstance(out.get("outcome"), dict):
        out["outcome"] = stable(out["outcome"])
    return out


def public_payload(payload):
    out = stable(payload)
    # Public IDs and version strings are compared during audit but unnecessary
    # in training examples. Retain counters and checked hypotheses/results.
    for key in ("task_id", "version", "split"):
        out.pop(key, None)
    return out


def refusal_reason(exc):
    """Classify a local exception, never infer its cause from the generic MCP wire refusal."""
    if not isinstance(exc, ValueError):
        return "tool_execution_error"
    reason = str(exc)
    if reason == "cover requires distinct representatives and empty access/suffix":
        return "invalid_cover_shape"
    if reason in {"tool budget exhausted", "membership budget exhausted; batch was not executed"}:
        return "budget_violation"
    if reason in {"invalid argument keys", "invalid batch size", "invalid integer or limit"}:
        return "malformed_arguments"
    return "tool_execution_error"


def replay_refusal(svc, name, args, text):
    if text != "error: " + json.dumps(REFUSAL, separators=(",", ":")):
        raise AuditError("refusal_observation_mismatch")
    before = stable(svc.inv.status())
    if before["state"] != "open":
        raise AuditError("terminal_refusal")
    try:
        svc.call(name, args)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, OSError, sqlite3.Error) as exc:
        reason = refusal_reason(exc)
        if reason != "invalid_cover_shape" or name not in {"ldt_submit_cover", "ldt_certify_partial"}:
            raise AuditError(reason) from exc
    else:
        raise AuditError("refusal_not_reproduced")
    before["remaining_tool_calls"] -= 1
    if canonical(before) != canonical(stable(svc.inv.status())):
        raise AuditError("refusal_state_change")
    return {"name": name, "arguments": args}


def replay_receipt(receipt, config, root, custody_sha, *, include_repairs=False, recover_refusals=False):
    if (receipt.get("profile") != "ldt" or receipt.get("approve") != "ledger"
            or receipt.get("error") is not None):
        raise AuditError("ineligible_receipt")
    claimed = receipt.get("ldtOutcome")
    if not isinstance(claimed, dict) or claimed.get("state") != "verified":
        raise AuditError("no_terminal_proof")
    if config.get("split") != "train":
        raise AuditError("non_train")
    calls = receipt.get("toolCalls")
    if not isinstance(calls, list) or not 1 <= len(calls) <= MAX_CALLS:
        raise AuditError("call_limit")
    with tempfile.TemporaryDirectory(prefix="ldt-rollout-replay-") as tmp:
        inv = Investigation(config, Path(tmp))
        svc = Service(inv)
        allowed = {t["name"] for t in svc.tools()}
        initial = public_payload(inv.status())
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": canonical({"task": "recover_and_certify", "contract": initial})}]
        ids = set()
        events = []
        rejected = []
        refused = []
        repair_example = None
        for call in calls:
            if not isinstance(call, dict) or not (call.get("ok") is True or
                    (recover_refusals and include_repairs and call.get("ok") is False)):
                raise AuditError("failed_call")
            call_id, name, args = call.get("id"), call.get("name"), call.get("arguments")
            if not isinstance(call_id, str) or not call_id or len(call_id) > 256 or call_id in ids:
                raise AuditError("call_identity")
            ids.add(call_id)
            if name == "load_skill":
                if args != {"name": "ldt-investigate"} or call["ok"] is not True:
                    raise AuditError("unknown_skill")
                continue  # replace skill prose with the fixed system prompt
            if not isinstance(name, str) or name not in allowed:
                raise AuditError("unknown_tool")
            args = clean_args(name, args)
            text = call.get("result")
            if not isinstance(text, str) or len(text) > MAX_TEXT or text.endswith("... [truncated]"):
                raise AuditError("truncated_result")
            if call["ok"] is False:
                failed = replay_refusal(svc, name, args, text)
                refused.append(failed)
                events.append({"action": failed, "observation": {"refused": True, "reason": "invalid_cover_shape"}})
                continue
            expected = json.loads(text)
            if name == "ldt_reuse" and expected.get("verified") is True:
                raise AuditError("memory_reuse_requires_packet")
            actual = svc.call(name, args)
            if canonical(stable(actual)) != canonical(stable(expected)):
                raise AuditError("observation_mismatch")
            action = {"name": name, "arguments": args}
            if name in PROOF_TOOLS and actual.get("verified") is not True:
                if not include_repairs or actual.get("verified") is not False:
                    raise AuditError("rejected_submission")
                rejected.append(action)
            corrected_shape = any(f["name"] == name and f["arguments"] != args for f in refused)
            if (include_repairs and (rejected or corrected_shape) and name in TERMINAL_PROOF_TOOLS
                    and actual.get("verified") is True):
                # Freeze the context before the accepted call. The result of that
                # call and all later observations are excluded from its input.
                # All earlier actions (including rejections) are user-side data;
                # ordinary causal-LM trainers need no special loss-mask support.
                repair_example = {
                    "messages": [
                        {"role": "system", "content": REPAIR_SYSTEM},
                        {"role": "user", "content": canonical({
                            "contract": initial, "history": events, "task": "submit_corrective_proof",
                        })},
                        {"role": "assistant", "content": canonical(action)},
                    ],
                    "rejected_proofs": len(rejected),
                    "repair_kind": ("retry_same_submission" if rejected and action == rejected[-1] else
                                    "changed_submission" if rejected else "corrected_cover_arguments"),
                }
                if refused:
                    repair_example["replayed_argument_refusals"] = len(refused)
            if include_repairs:
                events.append({"action": action, "observation": public_payload(actual)})
            tid = f"call_{len(messages)}"
            messages.extend([{"role": "assistant", "content": "", "tool_calls": [
                {"id": tid, "type": "function", "function": {"name": name, "arguments": canonical(args)}}]},
                {"role": "tool", "tool_call_id": tid, "content": canonical(public_payload(actual))}])
        final = inv.status()
        if inv.state != "verified" or canonical(stable(final)) != canonical(stable(claimed)):
            raise AuditError("terminal_mismatch")
        messages.append({"role": "assistant", "content": canonical({"verified": True,
                         "proof_type": inv.outcome["proof_type"], "queries": final["queries"],
                         "symbols": final["symbols"], "scope": "conditional task equivalence"})})
        common = {"root": root, "family_id": "ldt.semantic-contract", "split": "train",
                  "source": "ldt.receipt-replay", "custody_sha256": custody_sha, "training_ready": False}
        if rejected or refused:
            if repair_example is None:
                raise AuditError("no_verified_repair")
            return {**common, **repair_example, "evidence_class": "replayed_verified_repair_action",
                    "action_format": "single_json_tool_call",
                    "id": digest({"root": root, "messages": repair_example["messages"]})}
        return {**common, "id": digest({"root": root, "messages": messages}),
                "evidence_class": "replayed_verified_tool_trajectory", "messages": messages}


def export(custody_path, receipts_path, out, *, max_rows=128, include_repairs=False,
           include_acquisition=False, max_acquisition_rows=256):
    integer(max_rows, 1, MAX_EXPORT)
    integer(max_acquisition_rows, 1, MAX_EXPORT)
    entries, groups, custody_sha = inventory(custody_path)
    # Validate every train-side digest, including roots absent from the receipts.
    # Never open an evaluation config. Non-train fingerprints are operator attestations.
    for row in entries.values():
        if row["split"] == "train":
            train_config(custody_path.parent, row)
    stats = Counter()
    accepted = []
    repairs = []
    roots = set()
    repair_roots = set()
    acquisition_rows = []
    acquisition_roots = set()
    acquisition_seen = set()
    acquisition_stats = Counter()
    acquisition_reports = []
    acquisition_bytes = 0
    acquisition_report_bytes = 0
    acquisition_queries = acquisition_symbols = 0
    seen = set()
    input_bytes = output_bytes = 0
    # Read bounded records, not a potentially enormous untrusted JSONL file.
    with receipts_path.open("rb") as stream:
        for _ in range(MAX_ENTRIES):
            raw = stream.readline(MAX_RECEIPT + 1)
            if not raw:
                break
            if len(raw) > MAX_RECEIPT:
                raise AuditError("receipt_line_limit")
            input_bytes += len(raw)
            if input_bytes > MAX_INPUT:
                raise AuditError("receipt_total_limit")
            stats["read"] += 1
            try:
                r = json.loads(raw)
                claim = r.get("ldtOutcome") or {}
                key = (claim.get("task_id"), claim.get("version"))
                if key not in entries:
                    raise AuditError("unknown_contract")
                row = entries[key]
                if row["split"] != "train":
                    raise AuditError("non_train")
                root, collision = groups[key]
                if collision:
                    raise AuditError("split_collision")
                cfg = train_config(custody_path.parent, row)
                candidate = replay_receipt(r, cfg, root, custody_sha, include_repairs=include_repairs)
                if candidate["id"] in seen:
                    raise AuditError("duplicate")
                if len(accepted) + len(repairs) >= max_rows:
                    raise AuditError("export_cap")
                encoded = (canonical(candidate) + "\n").encode()
                if len(encoded) > MAX_ROW or output_bytes + len(encoded) > MAX_OUTPUT:
                    raise AuditError("export_byte_cap")
                seen.add(candidate["id"])
                output_bytes += len(encoded)
                if candidate["evidence_class"] == "replayed_verified_repair_action":
                    repair_roots.add(candidate["root"])
                    repairs.append(encoded)
                    stats["repair_accepted"] += 1
                else:
                    roots.add(candidate["root"])
                    accepted.append(encoded)
                    stats["accepted"] += 1
                if include_acquisition:
                    # Fresh replay and custody have already succeeded. Any
                    # invariant mismatch aborts the requested export, rather
                    # than quietly publishing an unsupported acquisition label.
                    try:
                        report, rows = audit_candidate(
                            candidate, cfg, remaining_queries=MAX_AUDIT_QUERIES - acquisition_queries,
                            remaining_symbols=MAX_AUDIT_SYMBOLS - acquisition_symbols,
                        )
                    except (ValueError, KeyError, TypeError, AttributeError, IndexError, RecursionError) as exc:
                        raise RuntimeError("acquisition audit invariant failed") from exc
                    acquisition_queries += report.get("audit_membership_calls", 0) + report.get("prospective_words", 0)
                    acquisition_symbols += (report.get("audit_membership_symbols", 0)
                                            + report.get("prospective_symbols", 0))
                    acquisition_stats[report["status"]] += 1
                    report = {"trace_id": candidate["id"], "root": candidate["root"], **report}
                    report_size = len(canonical(report).encode()) + 1
                    if acquisition_report_bytes + report_size > MAX_OUTPUT:
                        acquisition_stats["report_byte_cap"] += 1
                        continue
                    acquisition_report_bytes += report_size
                    acquisition_reports.append(report)
                    for example in rows:
                        if example["id"] in acquisition_seen:
                            acquisition_stats["duplicate"] += 1
                            continue
                        content = (canonical(example) + "\n").encode()
                        if (len(acquisition_rows) >= max_acquisition_rows or len(content) > MAX_ROW
                                or acquisition_bytes + len(content) > MAX_OUTPUT):
                            acquisition_stats["export_cap"] += 1
                            continue
                        acquisition_seen.add(example["id"])
                        acquisition_roots.add(example["root"])
                        acquisition_rows.append(content)
                        acquisition_bytes += len(content)
                        acquisition_stats["accepted"] += 1
            except AuditError as exc:
                stats[str(exc)] += 1
            except (ValueError, KeyError, TypeError, AttributeError, IndexError,
                    OSError, sqlite3.Error, RecursionError):
                stats["invalid_receipt_or_contract"] += 1
        else:
            if stream.read(1):
                raise AuditError("receipt_count_limit")
    out.mkdir(parents=True, exist_ok=False)
    data = b"".join(accepted)
    (out / "sft.jsonl").write_bytes(data)
    result = {"schema": "ldt.rollout-audit.v1", "custody_sha256": custody_sha,
              "counts": dict(sorted(stats.items())), "candidate_rows": len(accepted),
              "candidate_roots": len(roots), "sft_sha256": sha(data),
              "training_ready": False, "promotion_eligible": False,
              "evidence": "fresh private replay; not historical model attestation"}
    if include_repairs:
        repair_data = b"".join(repairs)
        (out / "repair_candidates.jsonl").write_bytes(repair_data)
        result.update(repair_candidate_rows=len(repairs), repair_candidate_roots=len(repair_roots),
                      repair_sha256=sha(repair_data), total_candidate_roots=len(roots | repair_roots),
                      repair_supervision="single independently accepted corrective action; history is user data")
    if include_acquisition:
        acq_data = b"".join(acquisition_rows)
        (out / "acquisition_candidates.jsonl").write_bytes(acq_data)
        report_data = (canonical({"schema": "ldt.acquisition-audit.v1", "reports": acquisition_reports})
                       + "\n").encode()
        (out / "acquisition_audit.json").write_bytes(report_data)
        result.update(acquisition_candidate_rows=len(acquisition_rows),
                      acquisition_candidate_roots=len(acquisition_roots),
                      acquisition_counts=dict(sorted(acquisition_stats.items())), acquisition_sha256=sha(acq_data),
                      acquisition_membership_calls=acquisition_queries,
                      acquisition_membership_symbols=acquisition_symbols,
                      acquisition_audit_sha256=sha(report_data),
                      acquisition_supervision="prospective query selection under an explicitly supplied proof proposal")
    (out / "manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--custody", type=Path, required=True)
    parser.add_argument("--receipts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-rows", type=int, default=128)
    parser.add_argument("--include-repairs", action="store_true")
    parser.add_argument("--include-acquisition", action="store_true")
    parser.add_argument("--max-acquisition-rows", type=int, default=256)
    args = parser.parse_args()
    result = export(args.custody, args.receipts, args.out, max_rows=args.max_rows,
                    include_repairs=args.include_repairs, include_acquisition=args.include_acquisition,
                    max_acquisition_rows=args.max_acquisition_rows)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
