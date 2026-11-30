"""Paired gate benchmark, train-only decision labels, and public checkpoint export."""
from __future__ import annotations

import argparse
import json
import os
import statistics as stats
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

from . import taste_gate as g
from .taste_gate_fit import FEATURES, evaluate, fit


def worker(key):
    root, split, task, index, difficulty = key
    return g.paired(g.generate(root, split, task, index, difficulty), split)


def keys(root, split, levels, count):
    return [(root, split, task, i, d) for d in levels for task in range(1, 13) for i in range(count)]


def collect(items, workers):
    if workers == 1:
        return list(map(worker, items))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(worker, items))


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def bench(roots, levels, count, workers, activation_paths=None):
    datasets = {split: collect(keys(root, split, levels, count), workers) for split, root in roots.items()}
    ids = [{r["id"] for r in datasets[s]} for s in ("train", "dev", "test")]
    if any(ids[i] & ids[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("split overlap")

    def run(data):
        gate = fit(data["train"], data["dev"])
        null = fit(data["train"], data["dev"], shuffle=True)
        return {"fit": asdict(gate), "dev": evaluate(data["dev"], gate, null, "dev"),
                "test": evaluate(data["test"], gate, null)}

    report = {"schema": g.VERSION, "feature_names": FEATURES, "levels": levels,
              "sizes": {s: len(rows) for s, rows in datasets.items()},
              "label_stats": {s: {"positive_rate": stats.mean(r["label"] for r in rows),
                                   "mean_gross_gain": stats.mean(r["gross_gain"] for r in rows),
                                   "mean_description_cost": stats.mean(r["description_cost"] for r in rows)}
                              for s, rows in datasets.items()},
              "public_features": run(datasets)}
    if activation_paths:
        records = {s: read_jsonl(p) for s, p in zip(("train", "dev", "test"), activation_paths, strict=True)}
        if len({r.get("producer_sha") for rs in records.values() for r in rs}) != 1:
            raise ValueError("activation producer differs across splits")
        report["augmented_features"] = run({s: g.attach_activations(rows, records[s])
                                            for s, rows in datasets.items()})
        report["shuffled_activations"] = run({s: g.attach_activations(rows, records[s], True)
                                              for s, rows in datasets.items()})
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("bench", "labels", "checkpoints"))
    parser.add_argument("--split", choices=("train", "dev", "test"), default="train")
    parser.add_argument("--levels", type=int, nargs="+", choices=(16, 17, 18), default=[16])
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--activation-files", nargs=3, metavar=("TRAIN", "DEV", "TEST"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.count < 1 or len(set(args.levels)) != len(args.levels):
        parser.error("positive count and distinct levels required")
    if args.mode == "labels" and args.split != "train":
        parser.error("train-only labels")
    if args.activation_files and args.mode != "bench":
        parser.error("activation files require bench")
    splits = ("train", "dev", "test") if args.mode == "bench" else (args.split,)
    roots = {s: os.environ.get("DG_TASTE09_" + s.upper() + "_ROOT") for s in splits}
    if not all(roots.values()) or len(set(roots.values())) != len(roots):
        parser.error("provide distinct evaluator-only DG_TASTE09_{TRAIN,DEV,TEST}_ROOT values")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        try:
            if args.mode == "bench":
                json.dump(bench(roots, args.levels, args.count, args.workers, args.activation_files),
                          handle, indent=2, sort_keys=True)
                handle.write("\n")
            else:
                for root, split, task, index, level in keys(roots[args.split], args.split, args.levels, args.count):
                    ep = g.generate(root, split, task, index, level)
                    row = (g.checkpoint(g.prefix(ep), split) if args.mode == "checkpoints"
                           else g.paired(ep, split, include_work=True))
                    handle.write(json.dumps(row, sort_keys=True)+"\n")
        except Exception:
            handle.close()
            args.output.unlink()
            raise


if __name__ == "__main__":
    main()
