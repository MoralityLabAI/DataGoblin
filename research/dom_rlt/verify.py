"""Independently verify the frozen corpus and compare historical CPU replays."""

import argparse
import hashlib
import json
import math
import struct
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
HISTORY = HERE / "history"
PAIR_FILE = HISTORY / "followup" / "train_pairs.jsonl"
ARCHIVE_SHA256 = "861a0e6711454cf48e2689bf2b5018467b0a2356c6d131e62f9763cd7eed6f63"
PAIR_SHA256 = "c8fa4bdf5904fb91f867b202516ec46d9f15f2a84d0c89f6d3bc4bfd92c4b898"
ARMS = ("terminal", "stepwise", "marginal", "static", "conditional", "shuffled")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def walk(world, actions, state=None):
    """Execute by a finite transition table, independent of NumPy and the archived trainer."""
    marks = world["switch_marks"]
    transitions = {
        (node, mode, (relation - mode) % 2): (target, (mode + marks[target]) % 2)
        for relation, permutation in enumerate(world["permutations"])
        for node, target in enumerate(permutation)
        for mode in range(2)
    }
    node, mode = (world["start"], 0) if state is None else state
    trace = []
    for action in actions:
        node, mode = transitions[node, mode, action]
        trace.append((node, mode))
    return trace


def root_digest(world):
    values = [*world["permutations"][0], *world["permutations"][1], *world["switch_marks"], world["start"]]
    return hashlib.sha256(struct.pack("<25q", *values)).hexdigest()


def verify_corpus():
    require(digest(PAIR_FILE) == PAIR_SHA256, "corpus digest differs from the archived bytes")
    rows = []
    ids = set()
    roots = {}
    by_depth = Counter()
    for line in PAIR_FILE.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        world = row["world"]
        perms = world["permutations"]
        require(len(perms) == 2 and all(sorted(p) == list(range(8)) for p in perms), "invalid permutation")
        require(
            len(world["switch_marks"]) == 8 and set(world["switch_marks"]) <= {0, 1}
            and world["start"] in range(8),
            "invalid world",
        )
        root = root_digest(world)
        depth = row["depth"]
        key = f"{root}:{depth}"
        require(row["id"] == key and row["root_sha256"] == root and key not in ids, "wrong or duplicate pair ID")
        require(
            row["split"] == "train" and row["source"] == "DOM-RLT-02"
            and row["data_seed"] in {21101, 22301, 23901} and depth in {4, 6},
            "invalid training provenance",
        )
        require(roots.setdefault(root, row["data_seed"]) == row["data_seed"], "root has conflicting lineage")
        require(row["query_actions"] == [0, 1] and len(row["branches"]) == 2, "wrong pair or query structure")
        for branch in row["branches"]:
            actions = branch["actions"]
            require(len(actions) == depth and set(actions) <= {0, 1}, "invalid history")
            trace = walk(world, actions + row["query_actions"])
            require(trace[depth - 1] == (row["current_node"], branch["mode"]), "invalid prefix label")
            require(trace[-1][0] == branch["future_node"], "invalid query outcome")
        left, right = row["branches"]
        require(left["mode"] != right["mode"] and left["future_node"] != right["future_node"], "no disambiguation")
        rows.append(row)
        ids.add(key)
        by_depth[depth] += 1
    require(len(rows) == 1314 and len(roots) == 714 and by_depth == {4: 600, 6: 714}, "wrong corpus coverage")
    return rows


def compare(expected, actual, location="", max_errors=None):
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and expected.keys() == actual.keys(), f"{location}: different fields")
        for key in expected:
            if key != "fit_seconds":
                compare(expected[key], actual[key], f"{location}.{key}", max_errors)
        return
    if isinstance(expected, list):
        require(isinstance(actual, list) and len(expected) == len(actual), f"{location}: wrong list length")
        for i, (left, right) in enumerate(zip(expected, actual, strict=True)):
            compare(left, right, f"{location}[{i}]", max_errors)
        return
    if isinstance(expected, float) and location.endswith("aux_ce"):
        require(isinstance(actual, float) and math.isfinite(actual), f"{location}: invalid loss")
        error = abs(expected - actual)
        if max_errors is not None:
            max_errors["aux_ce"] = max(max_errors["aux_ce"], error)
        require(error <= 2e-5, f"{location}: auxiliary CE drift {error}")
        return
    if isinstance(expected, float) and (
        "entropy_bits" in location or "node_only_bayes_accuracy" in location or "ambiguous_history_fraction" in location
    ):
        require(isinstance(actual, float) and math.isclose(expected, actual, rel_tol=0, abs_tol=1e-12),
                f"{location}: oracle statistic drift")
        return
    require(type(expected) is type(actual) and expected == actual, f"{location}: {expected!r} != {actual!r}")


def verify_replays(replay01, replay02):
    summary = {}
    studies = [
        ("DOM-RLT-01", HISTORY, replay01, (101, 127, 157), (None,)),
        ("DOM-RLT-02", HISTORY / "followup", replay02, (211, 223, 239), (30, 90, 240)),
    ]
    for name, folder, actual, seeds, steps in studies:
        original = read(folder / "results.json")
        replay = read(actual)
        max_errors = {"aux_ce": 0.0}
        compare(original, replay, name, max_errors)
        ids = Counter((row["seed"], row["arm"], row.get("step")) for row in replay["runs"])
        require(ids == Counter((s, a, t) for s in seeds for a in ARMS for t in steps), f"{name}: wrong fit coverage")
        summary[name] = {
            "fits": len(seeds) * len(ARMS),
            "checkpoint_rows": len(ids),
            "max_aux_ce_drift": max_errors["aux_ce"],
            "fit_seconds": sum(row["fit_seconds"] for row in replay["runs"] if row.get("step") == steps[-1]),
            "archive_result_sha256": digest(folder / "results.json"),
            "replay_result_sha256": digest(actual),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay01", type=Path)
    parser.add_argument("--replay02", type=Path)
    parser.add_argument("--diagnostic", type=Path)
    args = parser.parse_args()
    if bool(args.replay01) != bool(args.replay02):
        parser.error("provide both independent replays")
    for folder in [HISTORY, HISTORY / "followup"]:
        for line in (folder / "frozen_design.sha256").read_text(encoding="ascii").splitlines():
            sha, name = line.split()
            require(digest(folder / name) == sha, f"{folder.name}/{name}: design digest mismatch")
    rows = verify_corpus()
    receipt = {
        "archive_sha256": ARCHIVE_SHA256,
        "corpus": {
            "sha256": PAIR_SHA256,
            "rows": len(rows),
            "roots": len({row["root_sha256"] for row in rows}),
            "by_depth": dict(sorted(Counter(row["depth"] for row in rows).items())),
        },
    }
    compare(read(HISTORY / "followup" / "pairs_receipt.json"), {
        **receipt["corpus"], "by_depth": {str(k): v for k, v in receipt["corpus"]["by_depth"].items()},
    }, "pairs_receipt")
    if args.replay01:
        receipt["replays"] = verify_replays(args.replay01, args.replay02)
    if args.diagnostic:
        compare(read(HISTORY / "followup" / "diagnostic.json"), read(args.diagnostic), "diagnostic")
        receipt["diagnostic_reproduced"] = True
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
