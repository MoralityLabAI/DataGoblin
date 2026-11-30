"""DG-TASTE-08 train-only labels, live stdio evaluator and paired benchmark."""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics as stats
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import taste_criticism as c


def worker(key):
    root, split, task, level, index = key
    ep = c.generate(root, split, task, index, level)
    results = {}
    for arm in c.ARMS:
        rec, grade = c.trial(ep, arm)
        results[arm] = {**grade, "bytes": len(json.dumps(rec).encode())}
    return {"task": task, "level": level, "index": index, "results": results}


def summarize(rows):
    report = {}
    for arm in c.ARMS:
        rr = [r["results"][arm] for r in rows]
        metrics = ("brier", "selective_loss", "coverage", "penalized_loss", "spent", "registered", "alarm", "bytes")
        report[arm] = {k: stats.mean(x[k] for x in rr) for k in metrics}
        report[arm]["verified"] = sum(x["work_verified"] for x in rr)
        report[arm]["by_class"] = {
            k: {"n": len(g), "brier": stats.mean(x["brier"] for x in g), "alarm": stats.mean(x["alarm"] for x in g)}
            for k in ("core", "compound", "constructed", "heldout_search")
            if (g := [x for x in rr if x["category"] == k])
        }
        report[arm]["best_new_theory"] = sum(x["best_model"] >= 0 for x in rr)
        report[arm]["adopted_new_theory"] = sum(x["adopt"] >= 0 for x in rr)
    contrasts = {}
    for arm in c.ARMS[1:]:
        key = "selective_loss" if arm in ("selective", "base_selective") else "brier"
        baseline = "base_selective" if arm == "selective" else "base"
        delta = [r["results"][arm][key]-r["results"][baseline][key] for r in rows]
        rng = random.Random(808)
        boot = sorted(stats.mean(rng.choices(delta, k=len(delta))) for _ in range(4000))
        contrasts[arm] = {"metric": key, "baseline": baseline, "mean": stats.mean(delta),
                          "ci95_percentile": [boot[100], boot[3899]]}
    return {"summary": report, "contrasts": contrasts, "rows": rows}


def serve(ep, out, source=sys.stdin, sink=sys.stdout):
    """One evaluator process per session; never send the final private grade to the policy."""
    session = c.Session(ep)

    def emit(row):
        print(json.dumps(row, sort_keys=True), file=sink, flush=True)

    emit({"observation": session.observation()})
    for line in source:
        try:
            req = json.loads(line)
            grade = session.submit(req)
        except (ValueError, TypeError, KeyError, IndexError):
            emit({"accepted": False})
            continue
        if session.done:
            json.dump({"id": ep.public["id"], "grade": grade, "transcript": session.transcript}, out)
            out.write("\n")
            out.flush()
            emit({"accepted": True, "done": True})
            return
        emit({"accepted": True, "observation": session.observation(), "result": grade})
    raise ValueError("session ended without accepted finish")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("labels", "export", "bench", "serve"))
    parser.add_argument("--split", choices=("train", "dev", "test"), default="dev")
    parser.add_argument("--difficulty", type=int, choices=(16, 17, 18))
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--task", type=int, choices=range(1, 13), default=1)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--arm", choices=c.ARMS, default="gated")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    root = os.environ.get("DG_TASTE_ROOT")
    if not root or args.count < 1 or args.index < 0:
        parser.error("set evaluator-only root, positive count and nonnegative index")
    if args.mode == "labels" and args.split != "train":
        parser.error("train-only labels")
    if args.mode == "bench" and args.split == "test":
        parser.error("public reference benchmark is train/dev only")
    levels = (16, 17, 18) if args.difficulty is None else (args.difficulty,)
    keys = [(root, args.split, t, d, i) for d in levels for t in range(1, 13) for i in range(args.count)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        try:
            if args.mode == "serve":
                serve(c.generate(root, args.split, args.task, args.index, args.difficulty or 16), handle)
            elif args.mode == "bench":
                if args.workers == 1:
                    rows = list(map(worker, keys))
                else:
                    with ProcessPoolExecutor(max_workers=args.workers) as pool:
                        rows = list(pool.map(worker, keys))
                json.dump(summarize(rows), handle, indent=2, sort_keys=True)
                handle.write("\n")
            else:
                for key in keys:
                    root, split, task, level, index = key
                    ep = c.generate(root, split, task, index, level)
                    row = ep.public if args.mode == "export" else c.trial(ep, args.arm)[0]
                    handle.write(json.dumps(row, sort_keys=True)+"\n")
        except Exception:
            handle.close()
            args.output.unlink()
            raise


if __name__ == "__main__":
    main()
