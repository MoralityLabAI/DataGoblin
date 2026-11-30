"""Offline export and private scoring for DG-TASTE-04."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .taste_open import generate, solve_public


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("export", "labels", "score", "diagnostic"))
    parser.add_argument("--split", choices=("train", "dev", "test"), default="dev")
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--difficulty", type=int, choices=(10, 11, 12))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args(argv)
    root = os.environ.get("DG_TASTE_ROOT")
    if not root or args.count < 1:
        parser.error("set evaluator-only DG_TASTE_ROOT and a positive count")
    if args.mode == "labels" and args.split != "train":
        parser.error("labels are train-only")
    if args.mode == "diagnostic" and args.split == "test":
        parser.error("diagnostic mode is for train/dev only")
    if args.mode == "score" and args.predictions is None:
        parser.error("predictions required")
    predictions = {}
    if args.mode == "score":
        with args.predictions.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                uid = row["id"]
                if uid in predictions:
                    raise ValueError("duplicate prediction ID")
                predictions[uid] = row
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation. On failure, remove only the newly created incomplete file.
    with args.output.open("x", encoding="utf-8") as handle:
        try:
            for task in range(1, 13):
                for difficulty in (10, 11, 12) if args.difficulty is None else (args.difficulty,):
                    for i in range(args.count):
                        ep = generate(root, args.split, task, i, difficulty)
                        public = ep.public()
                        uid = public["id"]
                        if args.mode == "export":
                            row = public
                        elif args.mode in ("labels", "diagnostic"):
                            response = solve_public(public)
                            grade = ep.grade(response)
                            if not grade["joint_pass"]:
                                raise ValueError("reference failed joint qualification")
                            row = {"id": uid, "observation": public, "response": response}
                            if args.mode == "diagnostic":
                                row["grade"] = grade
                        else:
                            row = {"id": uid, "task": task, "difficulty": difficulty,
                                   "grade": ep.grade(predictions.pop(uid, None))}
                        handle.write(json.dumps(row, sort_keys=True) + "\n")
            if predictions:
                raise ValueError("unexpected prediction IDs")
        except Exception:
            handle.close()
            args.output.unlink()
            raise


if __name__ == "__main__":
    main()
