"""Verify BLC-09B train-only permutation traces independently of BPD."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any
from zipfile import ZipFile

from datagoblin.serialization import canonical_json

SCHEMA = "datagoblin.blc09b.train.v1"
SOURCE_COMMIT = "6a7eca333f635c79b0f25f74d51c46c2fab9ea38"
TRAIN_ROOTS = range(202612053100, 202612053164)
DEPTHS = (4, 8)
ARMS = {"forward", "inverse_search", "inverse_indexed"}
NODES = set(range(8))
MEMBERS = {"manifest.json", "sft.jsonl"}
MAX_MEMBER_BYTES = 8 * 1024 * 1024


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _digest(value: Any) -> str:
    return _sha(canonical_json(value).encode())


def _load(data: str | bytes) -> Any:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        output = dict(pairs)
        if len(output) != len(pairs):
            raise ValueError("duplicate JSON key")
        return output

    return json.loads(data, object_pairs_hook=unique)


def _open_bundle(source: Path) -> dict[str, bytes]:
    with ZipFile(source) as archive:
        entries = archive.infolist()
        if len(entries) != len(MEMBERS) or {entry.filename for entry in entries} != MEMBERS:
            raise ValueError("unexpected bundle members")
        if any(entry.file_size > MAX_MEMBER_BYTES for entry in entries):
            raise ValueError("oversized train bundle member")
        return {name: archive.read(name) for name in sorted(MEMBERS)}


def _node(value: Any) -> int:
    if type(value) is not int or value not in NODES:
        raise ValueError("invalid permutation node")
    return value


def _trace(task: dict[str, Any]) -> list[int]:
    graph = task["rows"]
    state = [_node(task["node"])]
    inverse = task["direction"] == "inverse"
    for row in reversed(graph) if inverse else graph:
        # Build a keyed relation for the inverse arm independently of the orientation generator.
        lookup = dict(zip(row, range(8), strict=True)) if inverse else row
        state.append(lookup[state[-1]])
    return state


def _prompt(task: dict[str, Any]) -> str:
    request = {key: task[key] for key in ("direction", "rows", "node")}
    method = (
        "Undo rows in reverse order: replace the node with the index where the row equals node."
        if task["direction"] == "inverse"
        else "Apply rows in order: replace the node with row[node]."
    )
    return (
        "Each row is a zero-indexed permutation of 0..7. "
        + method
        + ' Use only the necessary lookups in your scratchpad. Return only JSON {"answer": integer}.\n'
        + json.dumps(request, separators=(",", ":"))
    )


def _verify(row: dict[str, Any]) -> None:
    arm, task = row["arm"], row["task"]
    if (
        row["split"] != "train"
        or row["source"] != "exact_solver"
        or row["source_commit"] != SOURCE_COMMIT
        or type(row["root"]) is not int
        or row["root"] not in TRAIN_ROOTS
        or arm not in ARMS
        or task.keys() != {"direction", "rows", "node"}
        or (task["direction"] == "inverse") != (arm == "inverse_search")
        or task["direction"] not in ("forward", "inverse")
    ):
        raise ValueError("invalid source, arm or train custody")
    graph = task["rows"]
    if row["depth"] not in DEPTHS or len(graph) != row["depth"]:
        raise ValueError("invalid depth")
    if any(len(p) != 8 or {_node(x) for x in p} != NODES for p in graph):
        raise ValueError("invalid permutation")
    inverted = [[dict(zip(p, range(8), strict=True))[x] for x in range(8)] for p in reversed(graph)]
    hashes = _digest(graph), _digest(inverted)
    if arm == "inverse_indexed":
        hashes = hashes[::-1]
    if (
        hashes != (row["graph_hash"], row["inverse_hash"])
        or hashes[0] == hashes[1]
        or any(int(h, 16) % 10 >= 8 for h in hashes)
        or row["id"] != _digest([SCHEMA, hashes[0], arm])
    ):
        raise ValueError("invalid graph orientation or split bucket")
    trace = _trace(task)
    if [_node(x) for x in row["witness"]] != trace:
        raise ValueError("incorrect intermediate trajectory")
    user, assistant = row["messages"]
    answer = _load(assistant["content"])
    if (
        user != {"role": "user", "content": _prompt(task)}
        or assistant["role"] != "assistant"
        or not isinstance(answer, dict)
        or answer.keys() != {"answer"}
        or _node(answer["answer"]) != trace[-1]
    ):
        raise ValueError("incorrect prompt or answer")
    if any(type(row.get(key)) is not int or row[key] <= 0 for key in ("prompt_tokens", "target_tokens")):
        raise ValueError("missing token count")


def ingest(source: Path, out: Path) -> dict[str, Any]:
    raw = _open_bundle(source)
    manifest = _load(raw["manifest.json"])
    for key, value in {
        "schema_version": SCHEMA,
        "bpd_base_commit": SOURCE_COMMIT,
        "source_repository": "MoralityLabAI/BPD",
        "source": "exact_solver",
        "model_inference_calls": 0,
        "train_only": True,
        "development_rows_exported": 0,
        "cross_split_graph_overlap": 0,
    }.items():
        if type(manifest[key]) is not type(value) or manifest[key] != value:
            raise ValueError(f"invalid manifest field: {key}")
    if manifest["files_sha256"] != {"sft.jsonl": _sha(raw["sft.jsonl"])}:
        raise ValueError("train payload hash mismatch")
    rows = [_load(line) for line in raw["sft.jsonl"].splitlines()]
    groups: dict[tuple[int, int], dict[str, dict[str, Any]]] = defaultdict(dict)
    seen: set[str] = set()
    for row in rows:
        _verify(row)
        current = groups[row["root"], row["depth"]]
        if row["arm"] in current:
            raise ValueError("duplicate arm")
        current[row["arm"]] = row
    if groups.keys() != {(root, depth) for root in TRAIN_ROOTS for depth in DEPTHS}:
        raise ValueError("incomplete train roots and depths")
    for group in groups.values():
        if group.keys() != ARMS:
            raise ValueError("incomplete train arm group")
        forward, search, indexed = (group[a] for a in ("forward", "inverse_search", "inverse_indexed"))
        orientations = {(r["graph_hash"], r["inverse_hash"]) for r in group.values()}
        if len(orientations) != 1:
            raise ValueError("arm group uses different graphs")
        pair = set(orientations.pop())
        if seen & pair or search["witness"] != indexed["witness"] or search["witness"] != forward["witness"][::-1]:
            raise ValueError("reused graph or unmatched forward and reverse witnesses")
        seen |= pair
    counts = dict(
        training_roots=len(TRAIN_ROOTS),
        training_graphs=len(groups),
        training_oriented_hashes=len(seen),
        verified_sft_rows=len(rows),
    )
    if any(manifest[key] != value for key, value in counts.items()):
        raise ValueError("manifest and replay counts disagree")
    receipt = dict(
        counts,
        schema="datagoblin.blc09b.intake.v1",
        source_manifest_sha256=_sha(raw["manifest.json"]),
        files_sha256=manifest["files_sha256"],
        independently_replayed=True,
    )
    out.mkdir(parents=True, exist_ok=False)
    for name, data in raw.items():
        (out / name).write_bytes(data)
    (out / "intake_receipt.json").write_text(canonical_json(receipt) + "\n", encoding="utf-8")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(ingest(args.source, args.out), indent=2))


if __name__ == "__main__":
    main()
