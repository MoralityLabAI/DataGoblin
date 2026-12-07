"""TF-11: exact indexed matrix representation, matched routing curricula, offline."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from datagoblin.hashing import sha256_file, sha256_json
from datagoblin.serialization import canonical_json

from .tasks import reference_answer, verify
from .tf08_budget import (
    CONTEXT,
    EPOCHS,
    MAX_PRESENTATIONS,
    ByteFixture,
    LocalTokenizer,
    render,
    schedule,
    write_jsonl,
)
from .tf09_topology import choose, coverage
from .tf10_routing import (
    N,
    canonical,
    generate,
    group_id,
    independent_check,
    read_custody,
    simple_paths,
    weight_id,
    weighted_coverage,
)

FORMAT = "tf11.indexed-matrix-path.v1"
HEADER = (
    "Directed graph on nodes 0 through 6. Rows are sources; columns are destinations. "
    "00 means no edge. Other entries are positive edge costs. Find a minimum total cost "
    "simple path from 0 to 1. Return node indices separated by single spaces, no other text.\n"
)


def encode_prompt(task):
    """Return public text and an evaluator-only index-to-native-name map."""
    w = task["input"]
    if len(w["nodes"]) != N or len(set(w["nodes"])) != N:
        raise ValueError("expected seven distinct vertices")
    names = [w["start"], w["goal"], *(v for v in w["nodes"] if v not in (w["start"], w["goal"]))]
    if len(set(names)) != N or set(names) != set(w["nodes"]):
        raise ValueError("invalid terminals")
    idx = {v: i for i, v in enumerate(names)}
    matrix = [[0] * N for _ in range(N)]
    for a, b, c in w["edges"]:
        i, j = idx[a], idx[b]
        if i == j or matrix[i][j] or type(c) is not int or not 1 <= c <= 99:
            raise ValueError("invalid fixed-width edge")
        matrix[i][j] = c
    epoch = task["evidence_epoch"]
    if type(epoch) is not int or not 0 <= epoch <= 999:
        raise ValueError("epoch outside fixed-width field")
    lines = [" ".join(f"{c:02d}" for c in row) for row in matrix]
    return HEADER + f"EPOCH {epoch:03d}\n" + "\n".join(lines) + "\nANSWER:\n", names


def decode_prompt(text):
    """Strict decoder of the model-visible format, independent of native names."""
    if not isinstance(text, str) or not text.startswith(HEADER):
        raise ValueError("invalid header")
    lines = text[len(HEADER):].split("\n")
    if len(lines) != N + 3 or lines[-2:] != ["ANSWER:", ""]:
        raise ValueError("invalid matrix shape")
    if not re.fullmatch(r"EPOCH [0-9]{3}", lines[0]):
        raise ValueError("invalid epoch")
    edges = []
    for i, line in enumerate(lines[1:N + 1]):
        if not re.fullmatch(r"[0-9]{2}(?: [0-9]{2}){6}", line):
            raise ValueError("invalid matrix row")
        for j, token in enumerate(line.split(" ")):
            cost = int(token)
            if i == j and cost:
                raise ValueError("nonzero diagonal")
            if cost:
                edges.append([i, j, cost])
    return {"nodes": list(range(N)), "start": 0, "goal": 1, "edges": edges}, int(lines[0][6:])


def native_world(indexed, names):
    if len(names) != N or len(set(names)) != N:
        raise ValueError("invalid private name map")
    return {
        "nodes": list(names), "start": names[indexed["start"]], "goal": names[indexed["goal"]],
        "edges": [[names[a], names[b], c] for a, b, c in indexed["edges"]],
    }


def same_world(a, b):
    return (
        set(a["nodes"]) == set(b["nodes"]) and a["start"] == b["start"] and a["goal"] == b["goal"]
        and sorted(a["edges"]) == sorted(b["edges"])
    )


def encode_answer(candidate, names):
    if set(candidate) != {"path"} or not isinstance(candidate["path"], list):
        raise ValueError("invalid native answer")
    idx = {name: i for i, name in enumerate(names)}
    return " ".join(str(idx[v]) for v in candidate["path"])


def decode_answer(text, names):
    if len(names) != N or len(set(names)) != N:
        raise ValueError("invalid private name map")
    if not isinstance(text, str) or not re.fullmatch(r"[0-6](?: [0-6]){1,6}", text):
        raise ValueError("invalid compact path syntax")
    indices = list(map(int, text.split(" ")))
    if indices[0] != 0 or indices[-1] != 1 or len(set(indices)) != len(indices):
        raise ValueError("invalid simple terminal path")
    return {"path": [names[i] for i in indices]}


def audit(task):
    prompt, names = encode_prompt(task)
    indexed, epoch = decode_prompt(prompt)
    w = task["input"]
    if epoch != task["evidence_epoch"] or not same_world(w, native_world(indexed, names)):
        raise ValueError("graph round-trip mismatch")
    keys = canonical(w)
    if canonical(indexed) != keys:
        raise ValueError("compact topology changed")
    native = simple_paths(w)
    decoded = simple_paths(indexed)
    restored = sorted((c, tuple(names[i] for i in p)) for c, p in decoded)
    if native != restored:
        raise ValueError("compact path set changed")
    optimum = native[0][0]
    for cost, path in native:
        candidate = {"path": list(path)}
        text = encode_answer(candidate, names)
        if decode_answer(text, names) != candidate:
            raise ValueError("path round-trip mismatch")
        passed = verify(task, candidate)["passed"]
        if passed != (cost == optimum) or passed != independent_check(w, candidate, optimum):
            raise ValueError("native verifier disagreement")
    ref = reference_answer(task)
    target = encode_answer(ref, names)
    if not verify(task, decode_answer(target, names))["passed"]:
        raise ValueError("reference failed")
    return {
        "root": task["lineage_id"], "task_digest": task["task_digest"], "split": task["split"],
        "topology_id": group_id(keys[0]), "weighted_id": weight_id(keys[1]),
        "prompt_sha256": sha256_json(prompt), "target_sha256": sha256_json(target),
        "path_count": len(native), "optimal_path_count": sum(c == optimum for c, _ in native),
        "prompt_bytes": len(prompt.encode("utf-8")), "response_bytes": len(target.encode("utf-8")),
    }


def compact_row(task, codec):
    prompt, names = encode_prompt(task)
    target = encode_answer(reference_answer(task), names)
    receipt = verify(task, decode_answer(target, names))
    if not receipt["passed"]:
        raise ValueError("native verifier failed compact target")
    prefix = codec.encode(prompt)
    response = [*codec.encode(target), codec.eos]
    ids = prefix + response
    if not prefix or len(response) < 2 or any(
        type(i) is not int or not 0 <= i < codec.identity["vocab"] for i in ids
    ):
        raise ValueError("invalid tokenization")
    if len(ids) > CONTEXT:
        return None
    return {
        "root": task["lineage_id"], "family": task["family"], "split": task["split"],
        "task_digest": task["task_digest"], "input": {"text": prompt}, "target": target,
        "input_ids": ids, "labels": [*([-100] * len(prefix)), *response],
        "prompt_tokens": len(prefix), "response_tokens": len(response), "nonpadding_tokens": len(ids),
        "verification": receipt, "rights": task["provenance"]["rights"],
        "format": FORMAT, "training_ready": False,
    }


def attach_keys(row, task):
    topo, weighted = canonical(task["input"])
    return {
        **row, "topology_id": group_id(topo), "topology_mask": topo[1],
        "weighted_key": weighted[1], "weighted_id": weight_id(weighted),
    }


def compare_rows(rows):
    train = [r for r in rows if r["split"] == "train"]
    dev = [r for r in rows if r["split"] == "calibration"]
    uniform, novelty, singletons, work = choose(train)
    orders = schedule(uniform, novelty)
    u, v = {r["root"] for r in uniform}, {r["root"] for r in novelty}
    shapes = Counter((r["prompt_tokens"], r["response_tokens"]) for r in train)
    summary = {
        "eligible_train": len(train), "calibration_rows": len(dev),
        "distinct_prompt_lengths": len({r["prompt_tokens"] for r in train}),
        "distinct_response_lengths": len({r["response_tokens"] for r in train}),
        "length_strata": len(shapes), "singleton_roots": singletons,
        "matched_slots": len(uniform), "shared_roots": len(u & v), "different_roots_per_arm": len(u - v),
        "nonpadding_per_arm": EPOCHS * sum(r["nonpadding_tokens"] for r in uniform),
        "supervised_per_arm": EPOCHS * sum(r["response_tokens"] for r in uniform),
        "all_train_nonpadding": sum(r["nonpadding_tokens"] for r in train),
        "all_train_response": sum(r["response_tokens"] for r in train),
        "public_coverage": {"uniform": coverage(train, uniform), "novelty": coverage(train, novelty)},
        "weighted_coverage": {
            "uniform": weighted_coverage(train, uniform), "novelty": weighted_coverage(train, novelty),
        },
        "selector_distance_comparisons": work,
    }
    return summary, uniform, novelty, orders


def stage(codec, out, n=96, denied_topologies=(), denied_problems=(), custody_sha=None):
    if out.exists():
        raise FileExistsError(out)
    if codec.identity["kind"] != "byte_fixture" and not custody_sha:
        raise ValueError("local tokenizer requires pinned operator custody")
    tasks, rejected = generate(n, denied_topologies, denied_problems)
    counts = Counter(t["split"] for t in tasks)
    audits, original, compact, dropped = [], [], [], Counter()
    for task in tasks:
        audits.append(audit(task))
        a, b = render(task, codec), compact_row(task, codec)
        if a is None or b is None:
            dropped[f"{task['split']}/original_over_context"] += int(a is None)
            dropped[f"{task['split']}/compact_over_context"] += int(b is None)
            # Use the intersection for the paired representation audit.
            continue
        original.append(attach_keys(a, task))
        compact.append(attach_keys(b, task))
    if len({r["topology_id"] for r in audits}) != len(audits):
        raise ValueError("topology custody violation")
    baseline, _, _, _ = compare_rows(original)
    proposed, uniform, novelty, orders = compare_rows(compact)
    task_by_root = {t["lineage_id"]: t for t in tasks}
    dev = [r for r in compact if r["split"] == "calibration"]
    out.mkdir(parents=True)
    write_jsonl(out / "uniform.candidates.jsonl", uniform)
    write_jsonl(out / "novelty.candidates.jsonl", novelty)
    write_jsonl(out / "calibration.public.jsonl", (
        {k: r[k] for k in ("root", "family", "task_digest", "input", "topology_id")} for r in dev
    ))
    write_jsonl(out / "calibration.verifier.jsonl", (
        {
            "root": r["root"], "native_task": task_by_root[r["root"]],
            "names": encode_prompt(task_by_root[r["root"]])[1],
            "compact_target": r["target"], "verification": r["verification"],
        } for r in dev
    ))
    write_jsonl(out / "roundtrip_audit.jsonl", audits)
    (out / "schedule.json").write_text(canonical_json(orders) + "\n", encoding="utf-8")
    # Prospective engineering gate, not a training or learning claim.
    passed = (
        counts == {"train": n, "calibration": n} and proposed["calibration_rows"] == n
        and proposed["matched_slots"] * 20 >= n * 9
        and proposed["matched_slots"] > baseline["matched_slots"]
        and proposed["different_roots_per_arm"] >= 8
        and proposed["all_train_nonpadding"] < baseline["all_train_nonpadding"]
    )
    receipt = {
        "schema": "TF-11/v1", "scope": "public paired routing representation audit",
        "format": FORMAT, "tokenizer": codec.identity, "context": CONTEXT, "epochs": EPOCHS,
        "presentation_cap": MAX_PRESENTATIONS, "tasks": dict(counts), "rejected": rejected,
        "suite_sha256": sha256_json(tasks), "dropped": dict(dropped), "graph_roundtrips": len(audits),
        "simple_path_roundtrips": sum(r["path_count"] for r in audits),
        "optimal_path_checks": sum(r["optimal_path_count"] for r in audits),
        "distinct_topologies": len({r["topology_id"] for r in audits}),
        "original": baseline, "compact": proposed, "custody_manifest_sha256": custody_sha,
        "decision": "COMPACT_STAGING_GATE_PASSED" if passed else "COMPACT_STAGING_GATE_FAILED",
        "files": {p.name: sha256_file(p) for p in sorted(out.iterdir())},
        "source_sha256": {
            name: sha256_file(Path(__file__).parent / name)
            for name in ("tf11_compact.py", "tf10_routing.py", "tf09_topology.py", "tf08_budget.py", "tasks.py")
        },
        "training_ready": False, "checkpoint_training_authorized": False, "model_calls": 0,
    }
    (out / "manifest.json").write_text(canonical_json(receipt) + "\n", encoding="utf-8")
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--per-split", type=int, default=96)
    p.add_argument("--fixture", action="store_true")
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--tokenizer-sha256")
    p.add_argument("--eos-id", type=int)
    p.add_argument("--custody", type=Path)
    p.add_argument("--custody-sha256")
    a = p.parse_args()
    supplied = [a.tokenizer, a.tokenizer_sha256, a.eos_id, a.custody, a.custody_sha256]
    if a.fixture:
        if any(x is not None for x in supplied):
            p.error("fixture cannot use operator inputs")
        codec, topologies, problems = ByteFixture(), set(), set()
    else:
        if any(x is None for x in supplied):
            p.error("pinned local tokenizer, EOS and topology custody required")
        codec = LocalTokenizer(a.tokenizer, a.tokenizer_sha256, a.eos_id)
        topologies, problems = read_custody(a.custody, a.custody_sha256)
    result = stage(codec, a.out, a.per_split, topologies, problems, a.custody_sha256)
    print("TF11_SUMMARY " + canonical_json(result))


if __name__ == "__main__":
    main()
