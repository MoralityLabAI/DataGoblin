"""Independently verify and stage BPD's train-only BLC-07 chat corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from datagoblin.serialization import canonical_json

SCHEMA = "datagoblin.blc07.train.v1"
BASE = "2ba574731231666630a6053fffea644c95ccef1f"
MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
MEMBERS = ("manifest.json", "sft.jsonl", "repairs.jsonl")
MAX_MEMBER_BYTES = 16 * 1024 * 1024
ARMS = {
    "forward": "forward",
    "causal": "forward",
    "nuisance": "forward",
    "patch": "patch",
    "reverse": "reverse",
    "meet_yes": "meet",
    "meet_no": "meet",
}
NODES = set(range(8))


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _split_hash(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None and int(value, 16) % 10 < 8


def _read(source: Path) -> dict[str, bytes]:
    if source.is_dir():
        files = [source / name for name in MEMBERS]
        if any(not f.is_file() or f.stat().st_size > MAX_MEMBER_BYTES for f in files):
            raise ValueError("missing or oversized TRAIN member")
        return {file.name: file.read_bytes() for file in files}
    with zipfile.ZipFile(source) as archive:
        if sorted(archive.namelist()) != sorted(MEMBERS):
            raise ValueError("unexpected archive members")
        if any(info.file_size > MAX_MEMBER_BYTES for info in archive.infolist()):
            raise ValueError("oversized TRAIN member")
        return {name: archive.read(name) for name in MEMBERS}


def _load_json(text: str | bytes) -> Any:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        output: dict[str, Any] = {}
        for key, value in pairs:
            if key in output:
                raise ValueError("duplicate JSON key")
            output[key] = value
        return output

    return json.loads(text, object_pairs_hook=unique)


def _node(value: Any) -> int:
    if type(value) is not int or value not in NODES:
        raise ValueError("invalid permutation node")
    return value


def _solve(task: dict[str, Any]) -> dict[str, Any]:
    graph = task["graph"]
    if not isinstance(graph, list) or not 2 <= len(graph) <= 4:
        raise ValueError("TRAIN depth must be 2 through 4")
    for row in graph:
        if not isinstance(row, list) or len(row) != 8 or {_node(x) for x in row} != NODES:
            raise ValueError("invalid permutation row")

    def walk(rows: list[list[int]], node: Any, inverse: bool = False) -> list[int]:
        history = [_node(node)]
        for row in rows:
            history.append(row.index(history[-1]) if inverse else row[history[-1]])
        return history

    kind = task["task"]
    if kind == "forward":
        seq = walk(graph, task["start"])
        return {"answer": seq[-1], "trace": seq[1:]}
    if kind == "reverse":
        seq = walk(graph[::-1], task["target"], inverse=True)
        return {"start": seq[-1], "trace": seq[1:]}
    boundary = task["boundary"]
    if type(boundary) is not int or not 1 <= boundary <= len(graph):
        raise ValueError("invalid boundary")
    if kind == "patch":
        _node(task["start"])
        return {"answer": walk(graph[boundary:], task["donor"])[-1]}
    if kind != "meet":
        raise ValueError("unknown task")
    fwd = walk(graph[:boundary], task["start"])[-1]
    bwd = walk(graph[boundary:][::-1], task["target"], inverse=True)[-1]
    return {"forward": fwd, "backward": bwd, "match": fwd == bwd}


def _shape(output: Any, expected: dict[str, Any]) -> None:
    if not isinstance(output, dict) or output.keys() != expected.keys():
        raise ValueError("response schema mismatch")
    for key, value in expected.items():
        actual = output[key]
        if type(actual) is not type(value):
            raise ValueError("response type mismatch")
        if isinstance(value, list):
            if len(actual) != len(value):
                raise ValueError("response trace length mismatch")
            for node in actual:
                _node(node)
        elif type(value) is int:
            _node(actual)


def _counts(row: dict[str, Any], names: tuple[str, ...]) -> None:
    if any(type(row.get(k)) is not int or row[k] <= 0 for k in names):
        raise ValueError("missing token counts")


def _verify_sft(row: dict[str, Any]) -> dict[str, Any]:
    group = row["group"]
    root, *tail = group.rsplit(":", 1)
    if row["split"] != "train" or row["root_id"] != root or re.fullmatch(r"train:\d+:\d+", group) is None:
        raise ValueError("training custody mismatch")
    if len(tail) != 1 or row["id"] != _sha(canonical_json([group, row["arm"]]).encode()):
        raise ValueError("record ID mismatch")
    family = row["graph_family_sha256"]
    task = row["task"]
    expected = _solve(task)
    graph = _sha(canonical_json(task["graph"]).encode())
    if (
        task["task"] != ARMS.get(row["arm"])
        or row["graph_sha256"] != graph
        or len(family) != 3
        or len(set(family)) != 3
        or not all(_split_hash(h) for h in family)
        or not {row["base_graph_sha256"], graph} <= set(family)
        or (row["arm"] in ("causal", "nuisance")) == (graph == row["base_graph_sha256"])
    ):
        raise ValueError("arm or graph lineage mismatch")
    if task["task"] == "meet" and expected["match"] != (row["arm"] == "meet_yes"):
        raise ValueError("compatibility label mismatch")
    provenance = row["provenance"]
    if provenance["bpd_base_commit"] != BASE or provenance["source"] not in ("inkling", "exact_solver"):
        raise ValueError("invalid source provenance")
    if provenance["provider_model"] not in (None, MODEL):
        raise ValueError("unexpected inference model")
    if (
        provenance["provider_model"] == MODEL
        and re.fullmatch("[0-9a-f]{64}", provenance["provider_receipt_sha256"] or "") is None
    ):
        raise ValueError("missing provider receipt hash")
    if provenance["source"] == "inkling" and provenance["provider_model"] != MODEL:
        raise ValueError("Inkling label lacks provider provenance")
    _counts(row, ("prompt_tokens", "chosen_tokens"))
    user, assistant = row["messages"]
    if (user["role"], assistant["role"]) != ("user", "assistant"):
        raise ValueError("invalid chat message roles")
    prompt_task = _load_json(user["content"].rsplit("\n", 1)[-1])
    chosen = _load_json(assistant["content"])
    _shape(chosen, expected)
    if prompt_task != task or chosen != expected:
        raise ValueError("offline replay disagrees with prompt or answer")
    return expected


def _verify_family(group: dict[str, tuple[dict[str, Any], dict[str, Any]]]) -> None:
    forward, forward_y = group["forward"]
    causal, causal_y = group["causal"]
    nuisance, nuisance_y = group["nuisance"]
    reverse, reverse_y = group["reverse"]
    patch, patch_y = group["patch"]
    meet_yes, _ = group["meet_yes"]
    meet_no, _ = group["meet_no"]
    start, target = forward["start"], forward_y["answer"]
    if (
        any(q["start"] != start for q in (causal, nuisance, patch, meet_yes, meet_no))
        or reverse["target"] != target
        or reverse_y["start"] != start
        or causal_y["answer"] == target
        or nuisance_y["answer"] != target
        or patch_y["answer"] != causal_y["answer"]
        or meet_yes["target"] != target
        or not (patch["boundary"] == meet_yes["boundary"] == meet_no["boundary"])
    ):
        raise ValueError("inconsistent intervention, inverse, or meet family")
    affected_rows = []
    for edited in (causal, nuisance):
        if len(edited["graph"]) != len(forward["graph"]):
            raise ValueError("edit changed depth")
        changes = [
            (i, j)
            for i, (base, altered) in enumerate(zip(forward["graph"], edited["graph"], strict=True))
            for j, (left, right) in enumerate(zip(base, altered, strict=True))
            if left != right
        ]
        if len(changes) != 2 or changes[0][0] != changes[1][0]:
            raise ValueError("edit must swap two entries on the same row")
        affected_rows.append(changes[0][0])
    boundary = patch["boundary"]
    if affected_rows != [boundary - 1, boundary - 1] or patch["donor"] != causal_y["trace"][boundary - 1]:
        raise ValueError("boundary substitution does not use the causal donor")


def ingest(source: Path, out: Path) -> dict[str, Any]:
    """Stage verified chat and repair records, leaving input bytes intact."""
    raw = _read(source)
    manifest = _load_json(raw["manifest.json"])
    if (
        manifest["schema_version"] != SCHEMA
        or manifest["bpd_base_commit"] != BASE
        or manifest["source_repository"] != "MoralityLabAI/BPD"
        or manifest["train_only"] is not True
        or manifest["development_rows_exported"] != 0
        or manifest["cross_split_graph_overlap"] != 0
    ):
        raise ValueError("source manifest fails TRAIN custody")
    if any(_sha(raw[name]) != manifest["files_sha256"][name] for name in MEMBERS[1:]):
        raise ValueError("source file hash mismatch")
    sft = [_load_json(line) for line in raw["sft.jsonl"].splitlines()]
    repairs = [_load_json(line) for line in raw["repairs.jsonl"].splitlines()]
    by_id = {}
    families: dict[str, set[str]] = {}
    arms: dict[str, dict[str, str]] = defaultdict(dict)
    cases: dict[str, dict[str, tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(dict)
    bases: dict[str, str] = {}
    for row in sft:
        expected = _verify_sft(row)
        group = row["group"]
        graph_family = set(row["graph_family_sha256"])
        if row["id"] in by_id or families.setdefault(group, graph_family) != graph_family:
            raise ValueError("duplicate row or inconsistent family")
        if bases.setdefault(group, row["base_graph_sha256"]) != row["base_graph_sha256"]:
            raise ValueError("inconsistent base graph")
        by_id[row["id"]] = (row, expected)
        arms[group][row["arm"]] = row["graph_sha256"]
        cases[group][row["arm"]] = (row["task"], expected)
    all_graphs = set().union(*families.values())
    if len(all_graphs) != 3 * len(families) or any(
        set(group) != ARMS.keys() or set(group.values()) != families[key] for key, group in arms.items()
    ):
        raise ValueError("incomplete or overlapping graph families")
    for group in cases.values():
        _verify_family(group)
    roots = {row["root_id"] for row in sft}
    model_rows = sum(row["provenance"]["source"] == "inkling" for row in sft)
    counts = {
        "training_roots": len(roots),
        "training_graph_hashes": len(all_graphs),
        "verified_sft_rows": len(sft),
        "verified_model_rows": model_rows,
        "verified_repairs": len(repairs),
    }
    if not sft or any(value != manifest[key] for key, value in counts.items()):
        raise ValueError("empty corpus or manifest count mismatch")
    repaired_ids = set()
    for repair in repairs:
        target, expected = by_id[repair["id"]]
        shared = target.keys() - {"messages", "task"}
        if repair["id"] in repaired_ids or any(repair[k] != target[k] for k in shared):
            raise ValueError("duplicate or mismatched repair provenance")
        if target["provenance"]["source"] != "exact_solver" or target["provenance"]["provider_model"] != MODEL:
            raise ValueError("repair must bind an Inkling rejection to a verified solver correction")
        prompt, chosen = (msg["content"] for msg in target["messages"])
        if (repair["prompt"], repair["chosen"]) != (prompt, chosen):
            raise ValueError("repair prompt or chosen output changed")
        _counts(repair, ("rejected_tokens",))
        rejected = _load_json(repair["rejected"])
        _shape(rejected, expected)
        wrong = [key for key in expected if rejected[key] != expected[key]]
        if not wrong or set(wrong) != set(repair["wrong_fields"]):
            raise ValueError("unverified rejected response")
        repaired_ids.add(repair["id"])
    receipt = dict(
        counts,
        schema="datagoblin.blc07.intake.v1",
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
