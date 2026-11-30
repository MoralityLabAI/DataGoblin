"""CPU-only prospective diagnostic and train transcript exporter."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .taste_prospective import generate, trial


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("export", "labels", "diagnostic", "replay"))
    parser.add_argument("--split", choices=("train", "dev", "test"), default="dev")
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--difficulty", type=int, choices=(13, 14, 15))
    parser.add_argument("--arm", choices=("expanded", "core", "random", "no_query"), default="expanded")
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    root = os.environ.get("DG_TASTE_ROOT")
    if not root or args.count < 1:
        parser.error("set evaluator-only DG_TASTE_ROOT and positive count")
    if args.mode == "labels" and args.split != "train":
        parser.error("train-only labels")
    if args.mode == "diagnostic" and args.split == "test":
        parser.error("diagnostic mode is for train/dev only")
    predictions = {}
    if args.mode == "replay":
        if not args.predictions:
            parser.error("replay requires predictions")
        for line in args.predictions.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["id"] in predictions:
                raise ValueError("duplicate prediction id")
            predictions[row["id"]] = row["requests"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        try:
            for task in range(1, 13):
                for d in (13, 14, 15) if args.difficulty is None else (args.difficulty,):
                    for i in range(args.count):
                        ep = generate(root, args.split, task, i, d)
                        uid = ep.public["id"]
                        if args.mode == "export":
                            row = ep.public
                        elif args.mode == "replay":
                            session = ep.session()
                            try:
                                requests = predictions.pop(uid)
                                if not isinstance(requests, list) or not requests:
                                    raise ValueError("missing requests")
                                for request in requests:
                                    result = session.submit(request)
                                if not session.done:
                                    raise ValueError("unfinished episode")
                            except (ValueError, TypeError, KeyError):
                                result = {"valid": False, "work_verified": False}
                            row = {"id": uid, "task": task, "difficulty": d, "grade": result}
                        else:
                            row, grade = trial(ep, args.arm)
                            if args.mode == "diagnostic":
                                row["grade"] = grade
                        handle.write(json.dumps(row, sort_keys=True) + "\n")
            if predictions:
                raise ValueError("unexpected prediction ids")
        except Exception:
            handle.close()
            args.output.unlink()
            raise


if __name__ == "__main__":
    main()
