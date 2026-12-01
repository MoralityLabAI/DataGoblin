"""Stratified paired evaluation of robust acquisition on common procedural worlds."""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics as stats
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import taste_robust as robust


def worker(key):
    root, task, level, index = key
    ep = robust.generate(root, "dev", task, index, level)
    result = {}
    for arm in robust.ARMS:
        start = time.perf_counter()
        record, grade = robust.trial(ep, arm)
        result[arm] = {**grade, "seconds": time.perf_counter()-start, "bytes": len(json.dumps(record).encode())}
    return {"task": task, "level": level, "index": index, "budget": ep.public["budget"], "results": result}


def summarize(rows):
    out = {}
    for arm in robust.ARMS:
        grades = [r["results"][arm] for r in rows]
        keys = ("holdout_brier", "expected_brier_regret", "spent", "queries", "mean_panel_width",
                "extension_posterior", "base_alarm", "seconds", "bytes")
        out[arm] = {k: stats.mean(x[k] for x in grades) for k in keys}
        out[arm]["verified"] = sum(x["work_verified"] for x in grades)
        out[arm]["exact_spend"] = sum(x["spent"] == r["budget"] for x, r in zip(grades, rows, strict=True))
        out[arm]["by_class"] = {
            cl: {"n": len(g), "brier": stats.mean(x["holdout_brier"] for x in g),
                 "regret": stats.mean(x["expected_brier_regret"] for x in g),
                 "extension_posterior": stats.mean(x["extension_posterior"] for x in g)}
            for cl in ("core", "compound", "extension", "outside")
            if (g := [x for x in grades if x["true_class"] == cl])
        }
    contrasts = {}
    for arm in ("base", "expanded", "random", "adaptive"):
        delta = [r["results"]["robust"]["holdout_brier"]-r["results"][arm]["holdout_brier"] for r in rows]
        rng = random.Random(710)
        draws = sorted(stats.mean(rng.choices(delta, k=len(delta))) for _ in range(4000))
        contrasts[arm] = {"mean": stats.mean(delta), "ci95_percentile": [draws[100], draws[3899]],
                          "wins": sum(x < 0 for x in delta)}
    return {"summary": out, "contrasts": contrasts}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--difficulty", type=int, choices=(13, 14, 15))
    parser.add_argument("--task-start", type=int, choices=range(1, 13), default=1)
    parser.add_argument("--task-end", type=int, choices=range(1, 13), default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    root = os.environ.get("DG_TASTE_ROOT")
    if not root or args.count < 1 or args.task_start > args.task_end:
        parser.error("set evaluator-only DG_TASTE_ROOT, positive count, and valid task range")
    levels = (13, 14, 15) if args.difficulty is None else (args.difficulty,)
    keys = [(root, task, level, i) for level in levels for task in range(args.task_start, args.task_end+1)
            for i in range(args.count)]
    start = time.perf_counter()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        try:
            if args.workers == 1:
                rows = list(map(worker, keys))
            else:
                with ProcessPoolExecutor(max_workers=args.workers) as pool:
                    rows = list(pool.map(worker, keys))
            report = {**summarize(rows), "rows": rows, "seconds": time.perf_counter()-start}
            json.dump(report, handle, indent=2, sort_keys=True)
            handle.write("\n")
        except Exception:
            handle.close()
            args.output.unlink()
            raise


if __name__ == "__main__":
    main()
