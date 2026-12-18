"""Isolate prompt-length/readout cost on a random-weight large-vocab fixture."""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from . import native_backend as nb
from .engine import AlephCPU, Config, schedule
from .fg_x5_compact import CompactSession
from .fg_x5_last_prefill import LastReadoutSession


def run(args):
    torch.set_num_threads(1)
    torch.manual_seed(810)
    rng = np.random.default_rng(810)
    order_rng = random.Random(810)
    cfg = Config(width=64, vocab=args.vocab, heads=4, kv=2, core_ff=128, context=256)
    model = nb.NativeModelHandle(AlephCPU(cfg).eval().requires_grad_(False),
                                 dtype=args.dtype, pack_mode="prepacked16")
    basis = rng.normal(size=(64, 4))*.1
    rows = []
    try:
        with nb.NativePool(args.threads, "os_default") as pool:
            word = schedule(2, 1)
            for n in (1, 32, 33, 128, 240):
                prompt = rng.integers(0, cfg.vocab, size=n).tolist()
                for rep in range(args.repeats+1):
                    arms = [("all_rows", CompactSession), ("last_row", LastReadoutSession)]
                    order_rng.shuffle(arms)
                    results = {}
                    for arm, cls in arms:
                        with cls(model, pool, n+3, word, basis=basis, isa=args.isa) as session:
                            start = time.perf_counter()
                            token, state = session.prefill_compact(prompt)
                            elapsed = time.perf_counter()-start
                            # Additional known suffix on the freshly populated cache.
                            ids, projected = session.compact([token, 1])
                            results[arm] = (token, state, ids, projected, elapsed)
                    a, b = results["all_rows"], results["last_row"]
                    parity = a[0] == b[0] and a[2] == b[2]
                    projection_error = max(float(np.max(np.abs(a[1]-b[1]))),
                                           float(np.max(np.abs(a[3]-b[3]))))
                    if rep == 0:
                        if not parity or projection_error > 1e-9:
                            raise RuntimeError("warmup parity failed")
                        continue
                    rows.append({
                        "prompt_tokens": n, "repeat": rep, "greedy_parity": parity,
                        "projection_max_abs": projection_error,
                        "all_seconds": a[4], "last_seconds": b[4],
                        "all_head_rows": n, "last_head_rows": 1,
                    })
    finally:
        model.close()
    summary = {}
    for n in (1, 32, 33, 128, 240):
        group = [x for x in rows if x["prompt_tokens"] == n]
        parity = all(x["greedy_parity"] and x["projection_max_abs"] <= 1e-9 for x in group)
        summary[str(n)] = {
            "parity": parity,
            "median_all_ms": 1000*statistics.median(x["all_seconds"] for x in group),
            "median_last_ms": 1000*statistics.median(x["last_seconds"] for x in group),
            "median_paired_speedup": (
                statistics.median(x["all_seconds"]/x["last_seconds"] for x in group) if parity else None
            ),
        }
    receipt = {
        "scope": "random-weight width-64 fixture; large vocabulary isolates readout cost",
        "dtype": args.dtype, "vocab": args.vocab, "isa": args.isa,
        "threads": args.threads, "summary": summary, "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(receipt, f, indent=2, allow_nan=False)
    print(json.dumps(summary, indent=2))
    return 0 if all(x["parity"] for x in summary.values()) else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dtype", choices=("fp32", "q4"), default="q4")
    p.add_argument("--vocab", type=int, choices=(128, 8192, 49152), default=49152)
    p.add_argument("--isa", choices=("auto", "scalar"), default="auto")
    p.add_argument("--threads", type=int, choices=(1, 2, 4), default=2)
    p.add_argument("--repeats", type=int, choices=(2, 3, 4, 5), default=3)
    p.add_argument("--out", required=True, type=Path)
    raise SystemExit(run(p.parse_args()))


if __name__ == "__main__":
    main()
