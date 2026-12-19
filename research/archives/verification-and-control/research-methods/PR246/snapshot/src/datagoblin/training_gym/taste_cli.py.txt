"""Offline export, grading and verifier-assisted random/optimal baselines."""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict
from pathlib import Path

from .taste_gym import SPLITS, VERSION, episodes


def read_predictions(path):
    records = {}
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get("id"), str):
                raise ValueError("each prediction requires a string id")
            if row["id"] in records:
                raise ValueError("duplicate prediction ID")
            records[row["id"]] = row.get("action")
    return records


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["task"]].append(row)
    def aggregate(items):
        n = len(items)
        return {
            "n": n,
            "mean_reward": sum(x["reward"] for x in items) / n,
            "mean_regret": sum(x["regret"] for x in items) / n,
            "valid_rate": sum(x["valid"] for x in items) / n,
        }
    return {
        "schema": VERSION, "overall": aggregate(rows),
        "by_task": {k: aggregate(v) for k, v in sorted(grouped.items())},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["export", "labels", "score", "baseline"])
    parser.add_argument("--split", choices=SPLITS, default="dev")
    parser.add_argument("--count", type=int, default=32, help="episodes per task per difficulty")
    parser.add_argument("--difficulty", type=int, choices=[1, 2, 3])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args(argv)
    root = os.environ.get("DG_TASTE_ROOT")
    if not root:
        parser.error("set DG_TASTE_ROOT in the evaluator environment")
    if args.count < 1:
        parser.error("count must be positive")
    if args.mode == "labels" and args.split != "train":
        parser.error("label export is train-only")
    if args.mode == "score" and args.predictions is None:
        parser.error("--predictions is required for scoring")
    if args.predictions is not None and args.predictions.resolve() == args.output.resolve():
        parser.error("output must differ from predictions")
    predictions = read_predictions(args.predictions) if args.mode == "score" else {}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    worlds = episodes(root, args.split, args.count, args.difficulty)
    if args.mode in ("export", "labels"):
        with args.output.open("x", encoding="utf-8") as handle:
            for ep in worlds:
                row = ep.public()
                if args.mode == "labels":
                    row = {"observation": row, "action": list(ep.oracle())}
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        return
    rows, oracle_rows = [], []
    used = set()
    for ep in worlds:
        public = ep.public()
        uid = public["id"]
        used.add(uid)
        if args.mode == "baseline":
            # Random over valid actions is verifier-assisted and is not a blind model baseline.
            action = random.Random(uid + ":uniform").choice(list(ep.utilities))
            oracle_rows.append({"task": public["task"], **ep.grade(ep.oracle())})
        else:
            action = predictions.get(uid)
        rows.append({"task": public["task"], "difficulty": public["difficulty"], "id": uid,
                     **ep.grade(action)})
    if set(predictions) - used:
        raise ValueError("prediction IDs outside the evaluated world set")
    result = summarize(rows)
    result["missing_predictions"] = len(used - set(predictions)) if args.mode == "score" else 0
    result["split"] = args.split
    result["rows"] = rows
    if args.mode == "baseline":
        result["oracle"] = summarize(oracle_rows)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
