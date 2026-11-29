"""FG-X5.8: host-level break-even qualification and conservative request routing.

All calibration decisions use disjoint roots. Oracle proposals are a diagnostic
ceiling only and are never eligible for deployment or routing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

import psutil
import torch

from Agonist.bpd_infer.fg_x5 import prompt_panel

from . import native_backend as nb
from .engine import Config, schedule
from .fg_x5_context import (
    calibrate,
    fit_table,
    fixture_panel,
    periodic,
    profile,
    proposal,
    summarize,
    train_fixture,
)
from .serve import load_model
from .speculation import TemporalSession, greedy_speculate, lookup_draft, ordinary_greedy

MODES = ("ordinary", "compact_adaptive", "compact_lookup")
ORACLE_BLOCKS = (2, 3, 5, 9, 17, 32)
MIN_ROOTS = 4
MARGIN = 1.03


def bucket(prompt_length):
    if prompt_length <= 16:
        return "short"
    if prompt_length <= 40:
        return "medium"
    return "long"


def conservative_ratio(pairs, seed=7301, draws=500):
    """One-sided lower 95% paired-root bootstrap ratio of summed times."""
    if not pairs or any(a <= 0 or b <= 0 for a, b in pairs):
        raise ValueError("invalid timing pairs")
    rng = random.Random(seed)
    ratios = []
    for _ in range(draws):
        sample = rng.choices(pairs, k=len(pairs))
        ratios.append(sum(a for a, _ in sample)/sum(b for _, b in sample))
    ratios.sort()
    return ratios[int(.05*draws)]


def fit_router(cal_rows, min_roots=MIN_ROOTS, margin=MARGIN):
    """Only measured causal arms may be selected; unknown buckets stay serial."""
    times = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    parity = defaultdict(lambda: defaultdict(lambda: True))
    for row in cal_rows:
        if row["arm"] not in MODES:
            continue
        b, root, arm = row["bucket"], row["root"], row["arm"]
        times[b][root][arm] += row["total_s"]
        parity[b][arm] &= row["parity"]
    route, detail = {}, {}
    for b, roots in times.items():
        eligible = {}
        for arm in MODES[1:]:
            # Require complete paired observations for this bucket.
            pairs = [(r["ordinary"], r[arm]) for r in roots.values()
                     if "ordinary" in r and arm in r]
            if len(pairs) == len(roots) and len(pairs) >= min_roots and parity[b][arm] and parity[b]["ordinary"]:
                eligible[arm] = conservative_ratio(pairs)
        best = max(eligible, key=eligible.get) if eligible else "ordinary"
        if best != "ordinary" and eligible[best] < margin:
            best = "ordinary"
        route[b] = best
        detail[b] = {"roots": len(roots), "lower_95_speedup": eligible, "selected": best}
    return route, detail


def select_route(route, prompt_length):
    return route.get(bucket(prompt_length), "ordinary")


def run_arm(model, pool, word, prompt, steps, mode, table, scores, serial_cost, reference=None):
    if mode == "ordinary":
        return ordinary_greedy(model, pool, word, prompt, steps)
    if mode.startswith("oracle_"):
        if reference is None:
            raise ValueError("oracle requires diagnostic reference")
        block = int(mode.split("_")[1])

        def draft(history, limit):
            i = len(history)-len(prompt)
            return reference[i:i+limit]

    elif mode == "compact_lookup":
        block, draft = 9, lookup_draft
    elif mode == "compact_adaptive":
        block = 9

        def draft(history, limit):
            return proposal(table, history, limit, "adaptive", scores, serial_cost)[0]

    else:
        raise ValueError(mode)
    with TemporalSession(model, pool, len(prompt)+steps, word) as session:
        return greedy_speculate(session, prompt, steps, block_size=block, draft=draft, compact=True)


def paired_fixture_panel():
    """Match cal context-length buckets to held roots; keep test roots unchanged."""
    panel = fixture_panel()
    for row in panel:
        if row["split"] == "cal":
            index = int(row["root"].rsplit("-", 1)[1])
            n = (8, 24, 64)[index % 3]
            row["length"] = n
            row["ids"] = [*row["ids"][:4], *periodic(row["family"], row["phase"], n)]
    return panel


def telemetry():
    vm = psutil.virtual_memory()
    freq = psutil.cpu_freq()
    return {"rss_mib": psutil.Process().memory_info().rss/2**20,
            "available_mib": vm.available/2**20,
            "cpu_pct": psutil.cpu_percent(interval=None),
            "cpu_mhz": None if freq is None else freq.current}


def run(args):
    torch.set_num_threads(1)
    external = bool(args.checkpoint or args.packed_cache)
    if external:
        if not (args.packed_cache and args.sha256 and args.prompts):
            raise ValueError("real mode requires source SHA, packed path and token panel")
        cfg = Config.aleph_1b()
        panel = prompt_panel(args, cfg.vocab)
    else:
        cfg = Config(width=64, vocab=128, heads=4, kv=2, core_ff=128, context=128)
        panel = paired_fixture_panel()
    if any(len(r["ids"])+args.steps > cfg.context for r in panel):
        raise ValueError("context bound")
    if psutil.virtual_memory().available < args.min_free_mib*2**20:
        raise MemoryError("host RAM floor")
    training = None
    if external:
        model = load_model(args.checkpoint, args.sha256, args.packed_cache, cfg, args.dtype, "prepacked16")
    else:
        net, training = train_fixture(cfg)
        model = nb.NativeModelHandle(net, dtype=args.dtype, pack_mode="prepacked16")
        del net
    word = schedule(2, 1)
    rng = random.Random(1401)
    rows, cal_rows = [], []
    competence = defaultdict(list)
    route_counts = Counter()
    try:
        with nb.NativePool(args.threads, "os_default") as pool:
            def guard():
                if psutil.virtual_memory().available < args.min_free_mib*2**20:
                    raise MemoryError("host RAM floor")
            records = {}
            for split in ("fit", "cal"):
                records[split] = []
                for row in panel:
                    if row["split"] == split:
                        guard()
                        out, _ = ordinary_greedy(model, pool, word, row["ids"], args.steps)
                        records[split].append((row["ids"], out))
            table = fit_table(records["fit"])
            costs = profile(model, pool, word, records["cal"])
            scores = calibrate(table, records["cal"], costs)
            # Warm all candidate paths before recording measurements.
            warm = next(r["ids"] for r in panel if r["split"] == "cal")
            for mode in MODES:
                run_arm(model, pool, word, warm, args.steps, mode, table, scores, costs[0])
            for row in panel:
                if row["split"] != "cal":
                    continue
                guard()
                prompt = row["ids"]
                ref, _ = ordinary_greedy(model, pool, word, prompt, args.steps)
                for repeat in range(args.repeats):
                    order = list(MODES)
                    rng.shuffle(order)
                    for arm in order:
                        guard()
                        start = time.perf_counter()
                        out, stat = run_arm(model, pool, word, prompt, args.steps, arm, table, scores, costs[0])
                        total = time.perf_counter()-start
                        cal_rows.append({"root": row["root"], "bucket": bucket(len(prompt)), "arm": arm,
                                         "repeat": repeat, "parity": out == ref, "total_s": total,
                                         "stats": stat})
            route, router_detail = fit_router(cal_rows)
            arms = [*MODES, "host_gate", *(f"oracle_{k}" for k in ORACLE_BLOCKS if k <= args.steps)]
            for row in panel:
                if row["split"] != "test":
                    continue
                guard()
                prompt = row["ids"]
                family = row.get("family", "operator")
                ref, _ = ordinary_greedy(model, pool, word, prompt, args.steps)
                if not external:
                    gold = periodic(family, row["phase"]+row["length"], args.steps)
                    competence[family].append(sum(x == y for x, y in zip(ref, gold, strict=True))/args.steps)
                for repeat in range(args.repeats):
                    order = list(arms)
                    rng.shuffle(order)
                    for arm in order:
                        guard()
                        before = telemetry()
                        start = time.perf_counter()
                        chosen = select_route(route, len(prompt)) if arm == "host_gate" else arm
                        if arm == "host_gate":
                            route_counts[chosen] += 1
                        out, stat = run_arm(model, pool, word, prompt, args.steps, chosen, table, scores, costs[0],
                                            reference=ref if chosen.startswith("oracle_") else None)
                        elapsed = time.perf_counter()-start
                        rows.append({"root": row["root"], "family": family, "bucket": bucket(len(prompt)),
                                     "prompt_len": len(prompt), "arm": arm, "chosen": chosen,
                                     "repeat": repeat, "tokens": len(out), "parity": out == ref,
                                     "total_s": elapsed, "stats": stat, "host_before": before,
                                     "host_after": telemetry()})
    finally:
        model.close()
    summary = summarize(rows)
    accuracy = {k: statistics.mean(v) for k, v in competence.items()}
    # No best-of-test policy selection. The oracle curve is a diagnostic upper
    # envelope for fixed block sizes; measured overhead means it is not a theorem.
    oracle = {k: v for k, v in summary.items() if k.startswith("oracle_")}
    result = {"schema": "fg-x5.host.v1", "fixture": not external, "source_sha256": args.sha256,
              "dtype": args.dtype, "threads": args.threads, "training": training,
              "competence": accuracy, "steps": args.steps, "repeats": args.repeats,
              "panel_sha256": hashlib.sha256(json.dumps(panel, sort_keys=True).encode()).hexdigest(),
              "route": route, "router_detail": router_detail, "route_counts": dict(route_counts),
              "selection_margin": MARGIN, "minimum_calibration_roots": MIN_ROOTS,
              "oracle_is_non_deployable": True, "oracle_curve": oracle,
              "summary": summary, "cal_rows": cal_rows, "rows": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps({k: v for k, v in result.items() if k not in ("cal_rows", "rows")}, indent=2))
    return 0 if all(v["parity"] for v in summary.values()) and all(r["parity"] for r in cal_rows) else 2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--packed-cache", type=Path)
    p.add_argument("--sha256")
    p.add_argument("--prompts", type=Path)
    p.add_argument("--dtype", choices=("fp32", "bf16", "q8", "q4"), default="q4")
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--min-free-mib", type=int, default=1024)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not 12 <= args.steps <= 128 or not 1 <= args.threads <= 16 or not 1 <= args.repeats <= 5:
        p.error("invalid budget")
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
