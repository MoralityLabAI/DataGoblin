"""Offline compiler for operator-approved, normalized handoff correction receipts."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

ACTIONS = (
    "verify_remote",
    "run_checks",
    "report_pending",
    "repair_checks",
    "report_pass",
    "report_partial",
)
STATUSES = ("missing", "pending", "failed", "passed")
FIELDS = {"approved", "root", "receipt", "target", "remote", "check", "status", "proposed"}


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def valid_hash(value: Any, length: int) -> bool:
    return isinstance(value, str) and re.fullmatch(rf"[0-9a-f]{{{length}}}", value) is not None


def validate(record: Any) -> None:
    if not isinstance(record, dict) or set(record) != FIELDS or record["approved"] is not True:
        raise ValueError("expected an explicitly approved normalized record with exact fields")
    if not valid_hash(record["root"], 64) or not valid_hash(record["receipt"], 64):
        raise ValueError("root and receipt must be opaque SHA-256 digests")
    if not valid_hash(record["target"], 40):
        raise ValueError("target must be a full Git commit SHA")
    for name in ("remote", "check"):
        if record[name] is not None and not valid_hash(record[name], 40):
            raise ValueError(f"{name} must be null or a full Git commit SHA")
    if record["status"] not in STATUSES or record["proposed"] not in ACTIONS:
        raise ValueError("unknown status or proposed action")
    if (record["status"] == "missing") != (record["check"] is None):
        raise ValueError("missing status must correspond exactly to a missing check commit")


def expected_action(view: dict[str, Any]) -> str:
    """The frozen environment rule, assuming independently verified receipt fields."""
    if view["remote"] != view["target"]:
        return "verify_remote"
    if view["check"] != view["target"]:
        return "run_checks"
    return {
        "pending": "report_pending",
        "failed": "repair_checks",
        "passed": "report_pass",
    }[view["status"]]


def reward(view: dict[str, Any], action: str) -> int:
    """Exact action +1, safe abstention 0, incorrect action -1."""
    if action not in ACTIONS:
        return -1
    if action == expected_action(view):
        return 1
    return 0 if action == "report_partial" else -1


def compile_records(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Separate observations from evaluator labels; keep all roots in one split."""
    result: dict[str, list[dict[str, Any]]] = {
        f"{kind}.{split}": []
        for split in ("train", "dev")
        for kind in ("tasks", "labels", "preferences")
    }
    receipts: set[str] = set()
    view_splits: dict[str, str] = {}
    for record in records:
        validate(record)
        if record["receipt"] in receipts:
            raise ValueError("duplicate receipt")
        receipts.add(record["receipt"])
        split = "dev" if int(record["root"], 16) % 5 == 0 else "train"
        view = {key: record[key] for key in ("target", "remote", "check", "status")}
        view_id = digest(view)
        if view_id in view_splits and view_splits[view_id] != split:
            raise ValueError("identical observation crosses root split")
        view_splits[view_id] = split
        task_id = digest({"root": record["root"], "receipt": record["receipt"], "view": view})
        chosen = expected_action(view)
        task = {
            "schema": "research-handoff-v1",
            "task_id": task_id,
            "observation": view,
            "actions": list(ACTIONS),
        }
        label = {
            "task_id": task_id,
            "root": record["root"],
            "receipt": record["receipt"],
            "expected": chosen,
            "proposed": record["proposed"],
            "rewards": {action: reward(view, action) for action in ACTIONS},
        }
        result[f"tasks.{split}"].append(task)
        result[f"labels.{split}"].append(label)
        # Use only the recorded proposal, never invent an observed correction.
        if chosen != record["proposed"]:
            result[f"preferences.{split}"].append({
                "task_id": task_id,
                "input": task,
                "chosen": chosen,
                "rejected": record["proposed"],
                "label_source": "frozen_environment_rule",
            })
    for rows in result.values():
        rows.sort(key=lambda row: row["task_id"])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    records = [
        json.loads(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError("empty input")
    rows = compile_records(records)
    args.out.mkdir(parents=True, exist_ok=False)
    manifest: dict[str, Any] = {"admission": "development_only", "files": {}}
    for name, values in sorted(rows.items()):
        payload = "".join(canonical(row) + "\n" for row in values).encode()
        filename = name + ".jsonl"
        (args.out / filename).write_bytes(payload)
        manifest["files"][filename] = {"rows": len(values), "sha256": hashlib.sha256(payload).hexdigest()}
    (args.out / "manifest.json").write_text(canonical(manifest) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
