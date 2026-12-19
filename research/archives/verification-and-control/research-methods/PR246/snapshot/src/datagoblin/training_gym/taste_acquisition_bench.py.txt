"""Paired public-policy benchmark; outputs belong in evaluator custody."""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import taste_acquisition as acquisition


def worker(key):
    root, task, level, index = key
    ep = acquisition.generate(root, "dev", task, index, level)
    results = {}
    for arm in acquisition.ARMS:
        start = time.perf_counter()
        record, grade = acquisition.trial(ep, arm)
        results[arm] = {**grade, "seconds": time.perf_counter() - start,
                        "bytes": len(json.dumps(record).encode())}
    return {"task": task, "level": level, "index": index,
            "budget": ep.public["budget"], "results": results}


def summarize(rows):
    summary = {}
    metrics = ("holdout_brier", "expected_brier_regret", "spent", "queries", "initial_model_risk",
               "final_model_risk", "model_risk_reduction", "seconds", "bytes")
    for arm in acquisition.ARMS:
        rr = [r["results"][arm] for r in rows]
        summary[arm] = {k: statistics.mean(x[k] for x in rr) for k in metrics}
        summary[arm]["verified"] = sum(x["work_verified"] for x in rr)
        summary[arm]["exact_spend"] = sum(x["spent"] == r["budget"] for x, r in zip(rr, rows, strict=True))
        summary[arm]["by_class"] = {
            cl: {"n": len(group), "brier": statistics.mean(x["holdout_brier"] for x in group),
                 "regret": statistics.mean(x["expected_brier_regret"] for x in group)}
            for cl in ("core", "compound", "outside") if (group := [x for x in rr if x["true_class"] == cl])
        }
    contrasts = {}
    for arm in ("random", "disagreement", "information"):
        delta = [r["results"]["target"]["holdout_brier"] - r["results"][arm]["holdout_brier"] for r in rows]
        rng = random.Random(9406)
        means = sorted(statistics.mean(rng.choices(delta, k=len(delta))) for _ in range(4000))
        contrasts[arm] = {"mean": statistics.mean(delta), "ci95_percentile": [means[100], means[3899]],
                          "target_wins": sum(x < 0 for x in delta)}
    return {"summary": summary, "contrasts": contrasts}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=2, help="episodes per context and level")
    parser.add_argument("--workers", type=int, default=1, choices=(1, 2, 3, 4))
    parser.add_argument("--difficulty", type=int, choices=(13, 14, 15))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    root = os.environ.get("DG_TASTE_ROOT")
    if not root or args.count < 1:
        parser.error("set evaluator-only DG_TASTE_ROOT and positive count")
    levels = (13, 14, 15) if args.difficulty is None else (args.difficulty,)
    keys = [(root, task, level, i) for level in levels for task in range(1, 13) for i in range(args.count)]
    start = time.perf_counter()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        try:
            if args.workers == 1:
                rows = list(map(worker, keys))
            else:
                with ProcessPoolExecutor(max_workers=args.workers) as pool:
                    rows = list(pool.map(worker, keys))
            result = {**summarize(rows), "rows": rows, "seconds": time.perf_counter() - start}
            json.dump(result, handle, indent=2, sort_keys=True)
            handle.write("\n")
        except Exception:
            handle.close()
            args.output.unlink()
            raise


if __name__ == "__main__":
    main()
