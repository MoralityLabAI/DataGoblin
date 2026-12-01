"""Offline public exports, checked rollout labels and private grading for DG-TASTE-02."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .taste_deep import generate, solve_public


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("export", "labels", "score", "diagnostic"))
    parser.add_argument("--split", choices=("train", "dev", "test"), default="dev")
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--difficulty", type=int, choices=(4, 5, 6))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args(argv)
    root = os.environ.get("DG_TASTE_ROOT")
    if not root or args.count < 1:
        parser.error("set evaluator-only DG_TASTE_ROOT and positive count")
    if args.mode == "labels" and args.split != "train":
        parser.error("labels are train-only")
    if args.mode == "diagnostic" and args.split == "test":
        parser.error("diagnostic solver is for train/dev only")
    if args.mode == "score" and args.predictions is None:
        parser.error("predictions required")
    predictions = {}
    if args.mode == "score":
        with args.predictions.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                uid = row["id"]
                if uid in predictions:
                    raise ValueError("duplicate prediction")
                predictions[uid] = row
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Refuse to overwrite. Output scoring receipts remain under evaluator custody.
    with args.output.open("x", encoding="utf-8") as handle:
        for task in range(1, 13):
            for difficulty in (4, 5, 6) if args.difficulty is None else (args.difficulty,):
                for i in range(args.count):
                    ep = generate(root, args.split, task, i, difficulty)
                    public = ep.public()
                    uid = public["id"]
                    if args.mode == "export":
                        row = public
                    elif args.mode in ("diagnostic", "labels"):
                        result = solve_public(public)
                        grade = ep.grade(result)
                        if not grade["joint_pass"]:
                            raise ValueError(f"reference did not pass: {uid}")
                        row = {"id": uid, "observation": public, "response": result, "grade": grade}
                    else:
                        row = {"id": uid, "task": task, "difficulty": difficulty,
                               "grade": ep.grade(predictions.pop(uid, None))}
                    handle.write(json.dumps(row, sort_keys=True) + "\n")
        if predictions:
            raise ValueError("prediction IDs outside the evaluated set; output incomplete")


if __name__ == "__main__":
    main()
