"""FILT-LDT-16: end-to-end exact acquisition and receipt-export parity."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import tempfile
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from . import acquisition
from .acquisition_bench import MODES, capture
from .acquisition_screen import select_batch
from .acquisition_screen_bench import legacy
from .joint_bench import task
from .rollout_audit import MAX_INPUT, MAX_MANIFEST, SCHEMA, canonical, export, semantic_fingerprint, sha
from .server import Service
from .service import Investigation

ARMS = ("legacy", "scan", "lazy")
OUTPUTS = ("sft.jsonl", "repair_candidates.jsonl", "acquisition_candidates.jsonl",
           "acquisition_audit.json", "manifest.json")
NEGATIVE = ("duplicate", "observation_mismatch", "non_train", "split_collision")


def fixture_receipt(config, path, mode):
    """Guaranteed nontrivial cover; capture through the real worker."""
    inv = Investigation(config, path)
    svc = Service(inv)
    calls = []

    def call(name, args):
        result = svc.call(name, args)
        calls.append({"id": str(len(calls)), "name": name, "arguments": args,
                      "ok": True, "result": json.dumps(result)})
        return result

    proof = {"representatives": [[], [1]], "suffixes": [[]]}
    call("ldt_status", {})
    call("ldt_query", {"words": [[], [1]]})
    if mode == "repair":
        if call("ldt_submit_cover", proof)["verified"]:
            raise RuntimeError("incomplete cover accepted")
    if mode == "padding":
        call("ldt_query", {"words": [[0, 0, 0], [1, 1, 1]]})
    call("ldt_query", {"words": [[0], [1, 0], [1, 1]]})
    if not call("ldt_submit_cover", proof)["verified"]:
        raise RuntimeError("complete fixture cover rejected")
    return {"profile": "ldt", "approve": "ledger", "error": None,
            "toolCalls": calls, "ldtOutcome": inv.status()}


def public_fixture(directory, count):
    """Create train receipts plus explicit negative custody/replay controls."""
    if not 1 <= count <= 32:
        raise ValueError("public fixture count outside [1,32]")
    directory.mkdir()
    entries = []
    records = []

    def entry(config, lineage):
        name = config["task_id"] + ".json"
        row = {"task_id": config["task_id"], "version": config["version"], "split": config["split"],
               "lineage_id": lineage, "semantic_sha256": semantic_fingerprint(config)}
        if config["split"] == "train":
            raw = canonical(config).encode()
            (directory / name).write_bytes(raw)
            row.update(config=name, config_sha256=sha(raw))
        entries.append(row)

    parity = {"task_id": "filt16-cover", "version": "1", "split": "train", "alphabet": 2,
              "state_bound": 2, "teacher": {"T": [[0, 1], [1, 0]], "Y": [0, 1], "start": 0},
              "query_budget": 256, "tool_budget": 1024}
    constant = {**parity, "teacher": {"T": [[0, 0]], "Y": [0], "start": 0}}
    seen = {semantic_fingerprint(parity), semantic_fingerprint(constant)}
    entry(parity, "cover")
    for mode in MODES:
        records.append(fixture_receipt(parity, directory / f"cover-{mode}", mode))

    generated = 1
    for seed in range(47001, 49049):
        if generated >= count:
            break
        config = {**task(seed), "task_id": f"filt16-{seed}", "split": "train",
                  "query_budget": 256, "tool_budget": 1024}
        fingerprint = semantic_fingerprint(config)
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        entry(config, f"root-{seed}")
        for mode in MODES:
            records.append(capture(config, directory / f"{seed}-{mode}", mode, seed))
        generated += 1
    if generated != count:
        raise RuntimeError("insufficient distinct fixture languages")
    positives = sum(r["ldtOutcome"]["state"] == "verified" for r in records)

    # Do not open non-train configurations in the auditor. The two constant
    # entries deliberately collide semantically; the train entry is rejected.
    for label, split in (("collision", "train"), ("holdout", "dev")):
        cfg = {**constant, "task_id": f"filt16-{label}", "split": split}
        entry(cfg, label)
        records.append({"ldtOutcome": {"task_id": cfg["task_id"], "version": cfg["version"]}})
    records.append(copy.deepcopy(records[0]))
    bad = copy.deepcopy(records[0])
    query = next(c for c in bad["toolCalls"] if c["name"] == "ldt_query")
    payload = json.loads(query["result"])
    payload["rows"][0]["reply"] = 1 - payload["rows"][0]["reply"]
    query["result"] = json.dumps(payload)
    records.append(bad)

    custody, receipts = directory / "custody.json", directory / "receipts.jsonl"
    custody.write_text(canonical({"schema": SCHEMA, "split_inventory_complete": True, "tasks": entries}),
                       encoding="utf-8")
    receipts.write_text("".join(canonical(r) + "\n" for r in records), encoding="utf-8")
    return custody, receipts, {"train_fixture_languages": count, "verified_captures": positives,
                               "receipts": len(records), "negative_controls": list(NEGATIVE)}


def one_arm(custody, receipts, out, arm, max_rows, max_acquisition_rows):
    """Use the same audited export; substitute only the batch-selector implementation."""
    counts = Counter()
    trace = hashlib.sha256()
    original_next = acquisition.next_batch

    def selector(scores, **kwargs):
        start = time.process_time_ns()
        if arm == "legacy":
            batch, work = legacy(scores, **kwargs)
        else:
            batch, work = select_batch(scores, method=arm, **kwargs)
        counts["selector_cpu_ns"] += time.process_time_ns() - start
        counts.update(work)
        counts["selector_calls"] += 1
        counts["nonempty_selector_calls"] += int(bool(batch))
        counts["selected_words"] += len(batch)
        return batch, work

    def traced_next(proof, ledger, contract):
        result = original_next(proof, ledger, contract)
        record = [proof, sorted(ledger.items()), contract, result]
        trace.update(canonical(record).encode() + b"\n")
        counts["next_batch_calls"] += 1
        counts[f"status_{result[0]}"] += 1
        return result

    start_cpu, start_wall = time.process_time_ns(), time.perf_counter_ns()
    with patch.object(acquisition, "select_batch", selector), patch.object(acquisition, "next_batch", traced_next):
        manifest = export(custody, receipts, out, max_rows=max_rows, include_repairs=True,
                          include_acquisition=True, max_acquisition_rows=max_acquisition_rows)
    cpu_ns, wall_ns = time.process_time_ns() - start_cpu, time.perf_counter_ns() - start_wall
    hashes = {name: sha((out / name).read_bytes()) for name in OUTPUTS}
    if manifest["training_ready"] or manifest["promotion_eligible"]:
        raise RuntimeError("audit incorrectly promoted an export")
    return {"arm": arm, "cpu_ns": cpu_ns, "wall_ns": wall_ns, "counts": dict(counts),
            "trace_sha256": trace.hexdigest(), "output_sha256": hashes, "manifest": manifest}


def qualify(custody, receipts, directory, repeats=1, max_rows=128, max_acquisition_rows=256,
            fixture=None):
    """Repeat three serial arms on immutable inputs; compare every exported byte by digest."""
    if not 1 <= repeats <= 3:
        raise ValueError("repeats outside [1,3]")
    # Apply the existing auditor's byte limits to the preflight digest too.
    def file_digest(path, limit):
        digest = hashlib.sha256()
        total = 0
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(65536), b""):
                total += len(block)
                if total > limit:
                    raise ValueError("audit input byte cap")
                digest.update(block)
        return digest.hexdigest()

    def input_digests():
        return {"custody": file_digest(custody, MAX_MANIFEST), "receipts": file_digest(receipts, MAX_INPUT)}

    inputs = input_digests()
    rows = []
    for i in range(repeats):
        order = ARMS[i:] + ARMS[:i]
        for arm in order:
            row = one_arm(custody, receipts, directory / f"{i}-{arm}", arm, max_rows, max_acquisition_rows)
            rows.append({"repeat": i, **row})
    if inputs != input_digests():
        raise RuntimeError("audit inputs changed during qualification")
    reference = rows[0]
    keys = ("trace_sha256", "output_sha256", "manifest")
    parity = all(all(row[k] == reference[k] for k in keys) for row in rows)
    coverage = all(row["counts"].get("nonempty_selector_calls", 0) > 0 for row in rows)
    manifest = reference["manifest"]
    eligible = manifest["acquisition_candidate_rows"] > 0
    negatives = None if fixture is None else all(manifest["counts"].get(k, 0) > 0 for k in NEGATIVE)
    status = "pass" if parity and coverage and eligible and negatives is not False else (
        "fail" if not parity or negatives is False else "inconclusive")
    return {"schema": "ldt.acquisition-transfer.v1", "status": status, "fixture": fixture,
            "scope": "public development" if fixture is not None else "operator-local audited receipts",
            "input_sha256": inputs, "repeats": repeats, "byte_digest_parity": parity,
            "nonvacuous_cover_selection": coverage, "nonempty_acquisition_export": eligible,
            "negative_controls_pass": negatives, "runs": rows,
            "training_ready": False, "promotion_eligible": False}


def benchmark(count=8, repeats=1, custody=None, receipts=None, max_rows=128, max_acquisition_rows=256):
    if (custody is None) != (receipts is None):
        raise ValueError("custody and receipts must be supplied together")
    with tempfile.TemporaryDirectory(prefix="ldt-transfer-") as tmp:
        directory = Path(tmp)
        fixture = None
        if custody is None:
            custody, receipts, fixture = public_fixture(directory / "fixture", count)
        return qualify(custody, receipts, directory, repeats, max_rows, max_acquisition_rows, fixture)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, choices=range(1, 33), default=8)
    parser.add_argument("--repeats", type=int, choices=range(1, 4), default=1)
    parser.add_argument("--custody", type=Path)
    parser.add_argument("--receipts", type=Path)
    parser.add_argument("--max-rows", type=int, choices=range(1, 1025), default=128)
    parser.add_argument("--max-acquisition-rows", type=int, choices=range(1, 1025), default=256)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output directory must be fresh")
    if (args.custody is None) != (args.receipts is None):
        parser.error("custody and receipts must be supplied together")
    result = benchmark(args.count, args.repeats, args.custody, args.receipts,
                       args.max_rows, args.max_acquisition_rows)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    # The private report stays operator-local. The console has only aggregate status.
    print(json.dumps({k: result[k] for k in ("schema", "status", "byte_digest_parity",
                     "nonvacuous_cover_selection", "nonempty_acquisition_export", "negative_controls_pass")}))
    return 0 if result["status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
