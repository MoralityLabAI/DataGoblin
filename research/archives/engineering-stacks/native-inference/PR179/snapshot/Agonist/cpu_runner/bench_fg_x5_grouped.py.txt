"""Large-vocab grouped readout: controlled first-rejection positions."""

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
from .fg_x5_grouped import GroupedSession, verify_full
from .fg_x5_last_prefill import LastReadoutSession
from .speculation import ordinary_greedy


def run(args):
    torch.set_num_threads(1)
    torch.manual_seed(1211)
    rng = np.random.default_rng(1211)
    order_rng = random.Random(1211)
    cfg = Config(width=64, vocab=args.vocab, heads=4, kv=2, core_ff=128, context=128)
    model = nb.NativeModelHandle(AlephCPU(cfg).eval().requires_grad_(False),
                                 dtype=args.dtype, pack_mode="prepacked16")
    basis = rng.normal(size=(64, 4))*.1
    rows = []
    try:
        with nb.NativePool(args.threads, "os_default") as pool:
            word = schedule(2, 1)
            for root in range(args.roots):
                prompt = rng.integers(0, cfg.vocab, size=48).tolist()
                gold, _ = ordinary_greedy(model, pool, word, prompt, 10, isa=args.isa)
                for position in (1, 3, 5, 9):
                    block = gold[:9]
                    if position < len(block):
                        block[position] = (block[position]+1) % cfg.vocab
                    for rep in range(args.repeats+1):
                        groups = [0, 1, 2, 4, 8, 32]
                        order_rng.shuffle(groups)
                        results = {}
                        for g in groups:
                            cls = LastReadoutSession if g == 0 else GroupedSession
                            kw = {} if g == 0 else {"group": g}
                            with cls(model, pool, 64, word, basis=basis, isa=args.isa, **kw) as session:
                                initial, _ = session.prefill_compact(prompt)
                                start = time.perf_counter()
                                result = verify_full(session, block) if g == 0 else session.verify(block)
                                elapsed = time.perf_counter()-start
                                # Confirm continuation from the committed cache.
                                ids, proj = session.compact([result[1]])
                                results[g] = (result, elapsed, initial, ids, proj)
                        base, base_s, initial, base_ids, base_proj = results[0]
                        for g, (candidate, elapsed, first, ids, proj) in results.items():
                            error = max(float(np.max(np.abs(base[2]-candidate[2]))),
                                        float(np.max(np.abs(base_proj-proj))))
                            expected_head = 9 if g == 0 else min(9, g*((position+g-1)//g))
                            parity = (
                                initial == first == gold[0]
                                and base[0] == candidate[0] == position
                                and base[1] == candidate[1] == gold[position]
                                and ids == base_ids and error <= 1e-9
                                and candidate[3] == expected_head
                            )
                            if rep == 0 and not parity:
                                raise RuntimeError(f"warmup parity failed: {root}/{position}/{g}")
                            if rep:
                                rows.append({
                                    "root": root, "repeat": rep, "accepted_rows": position, "group": g,
                                    "head_rows": candidate[3], "backbone_rows": 9,
                                    "parity": parity, "projection_max_abs": error,
                                    "seconds": elapsed, "baseline_seconds": base_s,
                                })
    finally:
        model.close()
    summary = {}
    for position in (1, 3, 5, 9):
        summary[str(position)] = {}
        for g in (0, 1, 2, 4, 8, 32):
            cell = [r for r in rows if r["accepted_rows"] == position and r["group"] == g]
            parity = all(r["parity"] for r in cell)
            summary[str(position)][str(g)] = {
                "parity": parity, "head_rows": cell[0]["head_rows"],
                "median_ms": 1000*statistics.median(r["seconds"] for r in cell),
                "median_paired_speedup": (
                    statistics.median(r["baseline_seconds"]/r["seconds"] for r in cell) if parity else None
                ),
            }
    receipt = {
        "scope": "random-weight engineering fixture; forced rejections, not language quality",
        "dtype": args.dtype, "vocab": args.vocab, "isa": args.isa, "threads": args.threads,
        "summary": summary, "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(receipt, f, indent=2, allow_nan=False)
    print(json.dumps(summary, indent=2))
    return 0 if all(r["parity"] for r in rows) else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dtype", choices=("fp32", "q4"), default="q4")
    p.add_argument("--vocab", type=int, choices=(128, 8192, 49152), default=49152)
    p.add_argument("--isa", choices=("auto", "scalar"), default="auto")
    p.add_argument("--threads", type=int, choices=(1, 2, 4), default=2)
    p.add_argument("--repeats", type=int, choices=(2, 3, 4, 5), default=3)
    p.add_argument("--roots", type=int, choices=(1, 2, 3, 4), default=2)
    p.add_argument("--out", required=True, type=Path)
    raise SystemExit(run(p.parse_args()))


if __name__ == "__main__":
    main()
