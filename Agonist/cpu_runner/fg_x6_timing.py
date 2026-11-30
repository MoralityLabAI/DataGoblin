"""FG-X6.5: local ordinary-baseline brackets and timing-order sensitivity.

All anchor requests use the same root, output budget, native pool and
frozen target reference as their neighboring trials. The original paired
baseline remains a separate primary measurement.
"""
from __future__ import annotations

import math
import statistics
import time
from collections import defaultdict

import psutil

from .fg_x5_host import conservative_ratio

ANCHOR_STRIDE = 4
DRIFT_WARNING = 1.25


def groups(rows, repeats, rng, *, balanced=False):
    """Shuffle roots within each repeat, rather than measuring entire families consecutively."""
    rows = list(rows)
    if balanced:
        for rep in range(repeats):
            order = list(rows)
            rng.shuffle(order)
            yield from ((row, rep) for row in order)
    else:
        for row in rows:
            yield from ((row, rep) for rep in range(repeats))


def timed_call(call):
    """Capture host load outside the measured request duration."""
    psutil.cpu_percent(interval=None)
    free_before = psutil.virtual_memory().available
    cpu_start = time.process_time()
    start = time.perf_counter()
    row = call()
    end = time.perf_counter()
    cpu_elapsed = time.process_time()-cpu_start
    row["timing"] = {
        "mid_s": (start+end)/2,
        "worker_cpu_s": cpu_elapsed,
        "host_busy_pct": psutil.cpu_percent(interval=None),
        "available_before_mib": free_before/2**20,
        "available_after_mib": psutil.virtual_memory().available/2**20,
    }
    return row


def anchor_ok(row):
    return (row["arm"] == "ordinary" and row["chosen"] == "ordinary"
            and row["status"] == "complete" and row["parity"]
            and row["output_sha256"] == row["reference_sha256"]
            and math.isfinite(row["total_s"]) and row["total_s"] > 0)


def interpolate(left, right, row):
    """Geometric interpolation of same-root ordinary request duration.

    This is a sensitivity estimate under smoothly changing multiplicative
    timing conditions, not a measured counterfactual or a causal correction.
    """
    for anchor in (left, right):
        if not anchor_ok(anchor):
            raise ValueError("invalid ordinary timing anchor")
        for key in ("root", "repeat", "threads", "steps", "isa", "reference_sha256"):
            if anchor[key] != row[key]:
                raise ValueError(f"anchor custody mismatch: {key}")
    t0, t1 = left["timing"]["mid_s"], right["timing"]["mid_s"]
    t = row["timing"]["mid_s"]
    a, b = left["total_s"], right["total_s"]
    if not all(math.isfinite(x) for x in (t0, t, t1)) or not t0 < t < t1:
        raise ValueError("trial is not bracketed by ordinary anchors")
    w = (t-t0)/(t1-t0)
    baseline = math.exp((1-w)*math.log(a)+w*math.log(b))
    spread = max(a, b)/min(a, b)
    return {"baseline_s": baseline, "left_s": a, "right_s": b, "weight": w,
            "anchor_spread": spread, "drift_warning": spread >= DRIFT_WARNING,
            "left_anchor": left["anchor_index"], "right_anchor": right["anchor_index"]}


def bracket_group(order, measure, on_row, on_anchor, on_bracket, *, stride=ANCHOR_STRIDE):
    """Persist trial rows immediately; emit estimates only after both anchors exist."""
    if not order or stride < 1:
        raise ValueError("invalid anchor schedule")
    if len(order) != len(set(order)):
        raise ValueError("duplicate tournament arm")
    index = 0

    def anchor():
        nonlocal index
        row = measure("ordinary")
        row["anchor_index"] = index
        index += 1
        on_anchor(row)
        if not anchor_ok(row):
            raise RuntimeError("ordinary timing anchor failed frozen-target parity")
        return row

    rows = []
    left = anchor()
    for start in range(0, len(order), stride):
        batch = []
        for arm in order[start:start+stride]:
            row = measure(arm)
            on_row(row)
            batch.append(row)
            rows.append(row)
        right = anchor()
        for row in batch:
            # Failed trial rows remain in raw receipts; no speed claim follows.
            if row["status"] != "complete" or not row["parity"]:
                continue
            data = interpolate(left, right, row)
            row["bracket"] = data
            on_bracket({k: row[k] for k in ("root", "repeat", "threads", "steps", "isa", "arm")}
                       | {"timing": row["timing"], "trial_s": row["total_s"], **data})
        left = right
    return rows


def anchor_summary(rows, expected):
    """Same denominator and root bootstrap as the original paired comparison."""
    results = {}
    by_arm = defaultdict(list)
    for row in rows:
        by_arm[row["arm"]].append(row)
    baseline = {(r["root"], r["repeat"]) for r in by_arm["ordinary"]}
    for arm, planned in expected.items():
        cells = by_arm[arm]
        keys = {(r["root"], r["repeat"]) for r in cells}
        ok = (len(cells) == len(keys) == len(baseline) == planned and planned > 0
              and keys == baseline and all(r["parity"] and "bracket" in r for r in cells)
              and all(r["parity"] and "bracket" in r for r in by_arm["ordinary"]))
        if not ok:
            results[arm] = {"eligible": False, "planned": planned, "observed": len(cells)}
            continue
        roots = defaultdict(lambda: [0., 0.])
        for r in cells:
            pair = roots[r["root"]]
            pair[0] += r["bracket"]["baseline_s"]
            pair[1] += r["total_s"]
        pairs = list(roots.values())
        spreads = [r["bracket"]["anchor_spread"] for r in cells]
        results[arm] = {
            "eligible": True, "planned": planned, "observed": len(cells),
            "estimated_speedup": sum(a for a, _ in pairs)/sum(b for _, b in pairs),
            "lower_95_speedup": conservative_ratio(pairs),
            "median_pair_speedup": statistics.median(
                r["bracket"]["baseline_s"]/r["total_s"] for r in cells),
            "root_wins": sum(a > b for a, b in pairs), "root_count": len(pairs),
            "median_anchor_spread": statistics.median(spreads),
            "max_anchor_spread": max(spreads),
            "drift_warning_cells": sum(r["bracket"]["drift_warning"] for r in cells),
            "diagnostic_oracle": arm.startswith("oracle_"),
        }
    return results
