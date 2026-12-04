"""Replay a source-pinned CATLOOP verifier and export train-only candidates.

The caller supplies an inspected LoopedTransformers checkout and its verifier
SHA-256. The importer rejects proposed success flags as evidence and reruns every
task. Public fixture outputs remain labelled structural-oracle demonstrations.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from collections import Counter, defaultdict
from pathlib import Path
from types import ModuleType
from typing import Any

from datagoblin.hillclimb.curate import curate

SCHEMA = "datagoblin.catloop.ingest.v1"
MAX_FILE_BYTES = 100 * 1024**2
MAX_RECORDS = 20000


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def load_verifier(root: Path, expected_sha256: str, version: str = "legacy") -> ModuleType:
    paths = {"legacy": "gym.py", "tail": "tail_gym.py"}
    if version not in paths:
        raise ValueError("unknown CATLOOP verifier")
    path = root.resolve() / "research" / "catloop" / paths[version]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError("CATLOOP verifier source does not match the reviewed SHA-256")
    spec = importlib.util.spec_from_file_location("_reviewed_catloop_verifier", path)
    if spec is None or spec.loader is None:
        raise ValueError("cannot load reviewed verifier")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def replay(records: list[dict[str, Any]], verifier: ModuleType, expected_sha256: str) -> dict[str, Any]:
    if len(records) > MAX_RECORDS:
        raise ValueError("trajectory count bound")
    roots: dict[str, set[str]] = defaultdict(set)
    for record in records:
        root, split = record.get("root_id"), record.get("split")
        if isinstance(root, str) and isinstance(split, str):
            roots[root].add(split)
    collisions = {root for root, splits in roots.items() if len(splits) > 1}
    admitted, rejected, failures = [], [], []
    seen_roots: set[str] = set()
    for line, record in enumerate(records, 1):
        reason = None
        replayed = {"passed": False, "reason": "invalid_record"}
        try:
            if record.get("schema") != "catloop.trajectory.v1":
                raise ValueError("trajectory_schema")
            if record.get("verifier_source_sha256") != expected_sha256:
                raise ValueError("verifier_pin_mismatch")
            if record.get("record_sha256") != digest({k: v for k, v in record.items() if k != "record_sha256"}):
                raise ValueError("record_hash_mismatch")
            task = record["task"]
            if any(record[k] != task[k] for k in ("root_id", "split", "family")):
                raise ValueError("custody_mismatch")
            replayed = verifier.verify(task, record["proposal"])
            if not replayed["passed"]:
                raise ValueError("independent_verifier_rejected")
            if record["root_id"] in collisions:
                raise ValueError("root_split_collision")
            if record["split"] != "train":
                raise ValueError("non_train_split")
            if record["root_id"] in seen_roots:
                raise ValueError("duplicate_root")
            if record.get("origin") not in {"structural_oracle", "inkling_model", "tiny_student"}:
                raise ValueError("unknown_candidate_origin")
        except (ValueError, KeyError, TypeError) as exc:
            reason = str(exc)
        if reason:
            rejected.append({"line": line, "root_id": record.get("root_id"), "split": record.get("split"),
                             "reason": reason, "replayed": replayed, "record_sha256": record.get("record_sha256")})
            if not replayed["passed"]:
                failures.append({"root_id": record.get("root_id"), "split": record.get("split"),
                                 "task": record.get("task"), "proposal": record.get("proposal"),
                                 "failure_reason": reason, "replayed": replayed, "training_ready": False})
            continue
        seen_roots.add(record["root_id"])
        admitted.append({
            "schema": "datagoblin.catloop.candidate.v1", "root": record["root_id"], "split": "train",
            "family": record["family"], "origin": record["origin"], "training_ready": False,
            "messages": [
                {"role": "system", "content": "Return a JSON action for the typed CATLOOP task."},
                {"role": "user", "content": canonical(record["task"])},
                {"role": "assistant", "content": canonical(record["proposal"])},
            ],
            "verification": replayed,
            "provenance": {"trajectory_sha256": record["record_sha256"],
                           "task_sha256": record["task"]["task_sha256"],
                           "verifier_source_sha256": expected_sha256,
                           "verified_by": SCHEMA, "source_rights": "project_generated_synthetic"},
        })
    return {"candidates": admitted, "rejected": rejected, "failures": failures,
            "summary": {"schema": SCHEMA, "input_records": len(records), "admitted_train_roots": len(admitted),
                        "rejected": dict(sorted(Counter(row["reason"] for row in rejected).items())),
                        "failed_attempts_retained": len(failures), "verifier_source_sha256": expected_sha256,
                        "training_ready": False, "baby_goblin_fit_executed": False}}


def ingest(source: Path, root: Path, expected_sha256: str, out: Path,
           version: str = "legacy") -> dict[str, Any]:
    if source.stat().st_size > MAX_FILE_BYTES:
        raise ValueError("trajectory byte bound")
    verifier = load_verifier(root, expected_sha256, version)
    records = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    if any(not isinstance(record, dict) for record in records):
        raise ValueError("trajectory rows must be objects")
    result = replay(records, verifier, expected_sha256)
    out.mkdir(parents=True, exist_ok=False)
    for key, filename in (("candidates", "candidates.jsonl"), ("rejected", "rejected.jsonl"),
                          ("failures", "failure_attempts.jsonl")):
        (out / filename).write_text("".join(canonical(row) + "\n" for row in result[key]), encoding="utf-8")
    curated = curate([out / "candidates.jsonl"], out / "curated", max_per_root=1)
    result["summary"]["curated"] = curated["admitted"]
    result["summary"]["input_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    (out / "manifest.json").write_text(json.dumps(result["summary"], indent=2, sort_keys=True) + "\n")
    return result["summary"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--catloop-root", type=Path, required=True)
    parser.add_argument("--verifier-sha256", required=True)
    parser.add_argument("--verifier", choices=("legacy", "tail"), default="legacy")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    result = ingest(args.input, args.catloop_root, args.verifier_sha256, args.out, args.verifier)
    print(canonical(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
