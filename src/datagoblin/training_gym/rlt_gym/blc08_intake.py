"""Independently verify and stage BLC-08 train-only boundary trajectories and repairs."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any
from zipfile import ZipFile

from datagoblin.serialization import canonical_json

SCHEMA = "datagoblin.blc08.train.v1"
MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
TRAIN_ROOTS = range(202612052800, 202612052808)
ROW_FILES = ("cases", "provider", "trajectories", "repairs", "state_repairs")
MEMBERS = {"manifest.json", *(f"{name}.jsonl" for name in ROW_FILES)}
MAX_MEMBER_BYTES = 8 * 1024 * 1024
NODES = set(range(8))
USAGE = {"prompt_tokens", "completion_tokens", "total_tokens"}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _digest(value: Any) -> str:
    return _sha(canonical_json(value).encode())


def _hash(value: Any, minimum_bucket: int = 0, maximum_bucket: int = 9) -> bool:
    return (
        isinstance(value, str)
        and re.fullmatch("[0-9a-f]{64}", value) is not None
        and minimum_bucket <= int(value, 16) % 10 <= maximum_bucket
    )


def _load(data: str | bytes) -> Any:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        if len({key for key, _ in pairs}) != len(pairs):
            raise ValueError("duplicate JSON key")
        return dict(pairs)

    return json.loads(data, object_pairs_hook=unique)


def _archive(source: Path) -> dict[str, bytes]:
    if source.is_dir():
        files = [source / name for name in sorted(MEMBERS)]
        if any(not path.is_file() or path.stat().st_size > MAX_MEMBER_BYTES for path in files):
            raise ValueError("missing or oversized member")
        return {path.name: path.read_bytes() for path in files}
    with ZipFile(source) as archive:
        if sorted(archive.namelist()) != sorted(MEMBERS):
            raise ValueError("unexpected archive members")
        if any(info.file_size > MAX_MEMBER_BYTES for info in archive.infolist()):
            raise ValueError("oversized member")
        return {name: archive.read(name) for name in sorted(MEMBERS)}


def _node(value: Any) -> int:
    if type(value) is not int or value not in NODES:
        raise ValueError("invalid node")
    return value


def _answer(content: str) -> int:
    result = _load(content)
    if not isinstance(result, dict) or result.keys() != {"answer"}:
        raise ValueError("invalid structured answer")
    return _node(result["answer"])


def _walk(task: dict[str, Any]) -> int:
    node = _node(task["node"])
    rows = task["rows"]
    if task["direction"] == "inverse":
        for row in reversed(rows):
            node = row.index(node)
    else:
        for row in rows:
            node = row[node]
    return node


def _expected_prompt(task: dict[str, Any]) -> str:
    # Preserve the exact key order sent to Inkling by BLC-08.
    request = {key: task[key] for key in ("direction", "node", "rows")}
    method = ("Undo rows in reverse order: replace the node with the index where the row equals node."
              if task["direction"] == "inverse" else "Apply rows in order: replace the node with row[node].")
    return (
        "Each row is a zero-indexed permutation of 0..7. " + method
        + ' Use only the necessary lookups in your scratchpad. Return only JSON {"answer": integer}.\n'
        + json.dumps(request, separators=(",", ":"))
    )


def _cases(rows: list[dict[str, Any]], dev: set[str]) -> dict[str, dict[str, Any]]:
    cases = {}
    seen = set()
    for case in rows:
        graph, key, root = case["graph"], case["graph_hash"], case["root"]
        depth = len(graph)
        if (
            key in cases or key in dev or not _hash(key, maximum_bucket=7) or key != _digest(graph)
            or root not in TRAIN_ROOTS or depth != case["depth"]
            or depth not in (8, 16) or (root, depth) in seen
        ):
            raise ValueError("invalid TRAIN graph custody")
        _node(case["start"])
        if any(len(row) != 8 or {_node(node) for node in row} != NODES for row in graph):
            raise ValueError("invalid permutation row")
        cases[key] = case
        seen.add((root, depth))
    if len(cases) != 2 * len(TRAIN_ROOTS):
        raise ValueError("incomplete TRAIN case registry")
    return cases


def _provider(
    rows: list[dict[str, Any]], cases: dict[str, dict[str, Any]], config: dict[str, Any]
) -> tuple[dict[str, dict[str, Any]], dict[str, list[str]], dict[str, int]]:
    calls = {}
    by_graph = defaultdict(list)
    gold = {}
    for row in rows:
        key = row["graph_hash"]
        case = cases[key]
        arm = row["arm"]
        if arm not in ("chunk", "train_inverse"):
            raise ValueError("unexpected TRAIN arm")
        inverse = arm == "train_inverse"
        chunk = case["depth"] if inverse else 4
        previous = by_graph[key] if not inverse else []
        offset = chunk * len(previous)
        task = row["task"]
        start = _answer(calls[previous[-1]]["content"]) if offset else case["start"]
        cell_id = _digest([config, key, arm, 2048])
        receipt_id = _digest([cell_id, offset // chunk])
        direction = "inverse" if inverse else "forward"
        if (
            row["cell_id"] != cell_id or row["id"] != receipt_id or receipt_id in calls
            or row["root"] != case["root"] or row["offset"] != offset or offset >= case["depth"]
            or task != dict(direction=direction, node=start, rows=case["graph"][offset : offset + chunk])
            or row["cap"] != 2048 // (case["depth"] // chunk) or row["source"] != "inkling"
            or row["model"] != MODEL or row["finish"] != "stop" or not _hash(row["provider_body_sha256"])
        ):
            raise ValueError("invalid provider lineage")
        usage = row["usage"]
        if (
            usage.keys() != USAGE or any(type(value) is not int or value < 0 for value in usage.values())
            or usage["completion_tokens"] > row["cap"]
            or usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"]
        ):
            raise ValueError("invalid provider usage")
        _answer(row["content"])
        gold[receipt_id] = _walk(task)
        if not inverse:
            by_graph[key].append(receipt_id)
        calls[receipt_id] = row
    return calls, by_graph, gold


def _verify_labels(
    rows: dict[str, list[dict[str, Any]]], cases: dict[str, dict[str, Any]],
    calls: dict[str, dict[str, Any]], by_graph: dict[str, list[str]], gold: dict[str, int]
) -> list[dict[str, Any]]:
    wrong = {key for key, call in calls.items() if _answer(call["content"]) != gold[key]}
    actual_repairs = set()
    for repair in rows["repairs"]:
        key = repair["id"]
        call = calls[key]
        if (
            key in actual_repairs or key not in wrong
            or (repair["split"], repair["root"], repair["graph_hash"]) != ("train", call["root"], call["graph_hash"])
            or repair["rejected_source"] != "inkling" or repair["chosen_source"] != "exact_solver"
            or repair["rejected"] != call["content"] or _answer(repair["chosen"]) != gold[key]
            or repair["prompt"] != _expected_prompt(call["task"])
        ):
            raise ValueError("invalid repair pair")
        actual_repairs.add(key)
    if actual_repairs != wrong:
        raise ValueError("missing repair pairs")

    expected = {key for key, ids in by_graph.items() if 4 * len(ids) == cases[key]["depth"] and wrong.isdisjoint(ids)}
    verified = set()
    sft = []
    for trajectory in rows["trajectories"]:
        key = trajectory["graph_hash"]
        ids = by_graph[key]
        if (
            key in verified or key not in expected or trajectory["provider_ids"] != ids
            or trajectory["id"] != calls[ids[0]]["cell_id"] or trajectory["root"] != cases[key]["root"]
            or (trajectory["split"], trajectory["source"]) != ("train", "inkling")
        ):
            raise ValueError("invalid or incomplete trajectory")
        verified.add(key)
        for receipt_id in ids:
            call = calls[receipt_id]
            sft.append(dict(
                id=receipt_id, group=trajectory["id"], root_id=f'train:{call["root"]}', split="train",
                graph_sha256=key, provenance=dict(
                    source="inkling", provider_model=MODEL, provider_body_sha256=call["provider_body_sha256"],
                    verifier="DataGoblin independent permutation traversal",
                ),
                messages=[dict(role="user", content=_expected_prompt(call["task"])),
                          dict(role="assistant", content=call["content"])],
            ))
    if verified != expected:
        raise ValueError("missing verified trajectories")
    return sft


def _state_repairs(
    rows: list[dict[str, Any]], cases: dict[str, dict[str, Any]], calls: dict[str, dict[str, Any]],
    trajectories: list[dict[str, Any]], config: dict[str, Any] | None,
) -> None:
    if config is None:
        if rows:
            raise ValueError("state repairs require a corruption checkpoint")
        return
    if (config["panel"], config["backend"], config["model"]) != ("train_corruption", "inkling", MODEL):
        raise ValueError("invalid corruption checkpoint")
    suffixes = {row["graph_hash"]: row["provider_ids"][-1] for row in trajectories}
    seen = set()
    for row in rows:
        key = row["graph_hash"]
        case = cases[key]
        gold_boundary = _walk(dict(direction="forward", node=case["start"], rows=case["graph"][:-4]))
        wrong_boundary = (gold_boundary + 1 + case["root"] % 7) % 8
        corrected = dict(direction="forward", node=gold_boundary, rows=case["graph"][-4:])
        propagated = dict(corrected, node=wrong_boundary)
        true_end = _walk(corrected)
        false_end = _walk(propagated)
        cap = 2048 // (case["depth"] // 4)
        lineage_id = _digest([_digest([config, key]), 0])
        suffix = calls[suffixes[key]]
        if (
            key in seen or row["id"] != lineage_id or row["root"] != case["root"]
            or (row["split"], row["kind"]) != ("train", "induced_boundary_corruption")
            or row["rejected_source"] != "inkling" or row["chosen_source"] != "exact_solver"
            or row["provider_model"] != MODEL or not _hash(row["provider_body_sha256"])
            or row["cap"] != cap or row["correct_suffix_receipt"] != suffix["id"]
            or suffix["cap"] != cap or suffix["task"] != corrected or _answer(suffix["content"]) != true_end
            or row["repaired_task"] != corrected or row["corrupted_task"] != propagated
            or row["repaired_prompt"] != _expected_prompt(corrected)
            or row["corrupted_prompt"] != _expected_prompt(propagated)
            or _answer(row["rejected"]) != false_end or _answer(row["chosen"]) != true_end or false_end == true_end
        ):
            raise ValueError("invalid induced boundary repair")
        usage = row["provider_usage"]
        if (
            usage.keys() != USAGE or any(type(value) is not int or value < 0 for value in usage.values())
            or usage["completion_tokens"] > cap
            or usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"]
        ):
            raise ValueError("invalid corruption provider usage")
        seen.add(key)


def ingest(source: Path, out: Path) -> dict[str, Any]:
    """Stage only independently verified labels with train-partition custody."""
    raw = _archive(source)
    manifest = _load(raw["manifest.json"])
    config = manifest["train_config"]
    dev = manifest["development_graph_hashes"]
    if (
        manifest["schema_version"] != SCHEMA or manifest["model"] != MODEL
        or manifest["source_repository"] != "MoralityLabAI/BPD" or manifest["train_only"] is not True
        or manifest["development_rows_exported"] != 0 or manifest["cross_split_graph_overlap"] != 0
        or manifest["train_seed"] != TRAIN_ROOTS.start or manifest["train_roots"] != len(TRAIN_ROOTS)
        or manifest["chunk"] != 4 or config["panel"] != "train" or config["backend"] != "inkling"
        or config["model"] != MODEL or config["arms"] != ["chunk", "train_inverse"] or config["depths"] != [8, 16]
        or config["roots"] != len(TRAIN_ROOTS) or config["caps"] != [2048]
        or len(dev) != 64 or len(set(dev)) != 64 or not all(_hash(key, minimum_bucket=8) for key in dev)
    ):
        raise ValueError("invalid manifest or split")
    if any(_sha(raw[name]) != manifest["files_sha256"][name] for name in MEMBERS - {"manifest.json"}):
        raise ValueError("file hash mismatch")
    rows = {name: [_load(line) for line in raw[f"{name}.jsonl"].splitlines()] for name in ROW_FILES}
    if {name: len(records) for name, records in rows.items()} != manifest["counts"]:
        raise ValueError("manifest row-count mismatch")
    cases = _cases(rows["cases"], set(dev))
    calls, by_graph, gold = _provider(rows["provider"], cases, config)
    sft = _verify_labels(rows, cases, calls, by_graph, gold)
    _state_repairs(rows["state_repairs"], cases, calls, rows["trajectories"], manifest["corruption_config"])
    receipt = dict(
        schema="datagoblin.blc08.intake.v1", independently_replayed=True, cross_split_graph_overlap=0,
        source_manifest_sha256=_sha(raw["manifest.json"]), files_sha256=manifest["files_sha256"],
        train_graphs=len(cases), verified_trajectories=len(rows["trajectories"]),
        verified_inkling_sft_rows=len(sft), verified_solver_labeled_repairs=len(rows["repairs"]),
        verified_parseable_model_calls=len(calls),
        verified_induced_boundary_repairs=len(rows["state_repairs"]),
    )
    out.mkdir(parents=True, exist_ok=False)
    for name, data in raw.items():
        (out / name).write_bytes(data)
    (out / "sft.jsonl").write_text("".join(canonical_json(row) + "\n" for row in sft), encoding="utf-8")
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
