"""Calibration-only grouping policy for the existing grouped Rust verifier."""

from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict

GROUPS = (1, 2, 4, 8, 32)
FULL = 32
MIN_ROOTS = 4
MARGIN = 1.03


def cell_for(n, predicted, conditioned=True):
    if not 1 <= n <= 32 or not math.isfinite(predicted):
        raise ValueError("invalid proposal")
    if not conditioned:
        return str(n)
    frac = 1.0 if n == 1 else min(1.0, max(0.0, predicted/(n-1)))
    band = "low" if frac < .5 else "mid" if frac < .85 else "high"
    return f"{n}:{band}"


def conservative_ratio(pairs, seed=1412, draws=500):
    """One-sided paired-root bootstrap; rounds within a root stay together."""
    if not pairs or any(not math.isfinite(a+b) or min(a, b) <= 0 for a, b in pairs):
        raise ValueError("invalid timing pairs")
    rng = random.Random(seed)
    ratios = []
    for _ in range(draws):
        sample = rng.choices(pairs, k=len(pairs))
        ratios.append(sum(a for a, _ in sample)/sum(b for _, b in sample))
    return sorted(ratios)[int(.05*draws)]


def fit_router(rows, *, conditioned=True, min_roots=MIN_ROOTS, margin=MARGIN):
    """Require complete pairs and veto any parity failure in a cell."""
    cells = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        key = cell_for(row["n"], row["predicted"], conditioned)
        pair = (row["root"], row["round"])
        group = row["group"]
        if group not in GROUPS or group in cells[key][pair]:
            raise ValueError("duplicate or unsupported group")
        if not math.isfinite(row["seconds"]) or row["seconds"] <= 0:
            raise ValueError("invalid calibration latency")
        cells[key][pair][group] = row
    routes, detail = {}, {}
    for key, rounds in sorted(cells.items()):
        n = next(iter(next(iter(rounds.values())).values()))["n"]
        roots = sorted({root for root, _ in rounds})
        eligible = {}
        for g in GROUPS[:-1]:
            if g >= n or len(roots) < min_roots:
                continue
            if not all(
                FULL in arms and g in arms and arms[FULL]["parity"] and arms[g]["parity"]
                for arms in rounds.values()
            ):
                continue
            totals = defaultdict(lambda: [0., 0.])
            for (root, _), arms in rounds.items():
                totals[root][0] += arms[FULL]["seconds"]
                totals[root][1] += arms[g]["seconds"]
            eligible[g] = conservative_ratio([tuple(totals[root]) for root in roots])
        best = max(eligible, key=lambda g: (eligible[g], g)) if eligible else FULL
        if best != FULL and eligible[best] < margin:
            best = FULL
        routes[key] = best
        detail[key] = {
            "roots": len(roots), "rounds": len(rounds), "eligible_lower_95": eligible,
            "selected": best,
        }
    return routes, detail


def select_group(routes, n, predicted, conditioned=True):
    return routes.get(cell_for(n, predicted, conditioned), FULL)


def summarize_groups(rows):
    cells = defaultdict(list)
    for row in rows:
        cells[row["group"]].append(row)
    return {
        str(g): {
            "rounds": len(rs), "median_seconds": statistics.median(r["seconds"] for r in rs),
            "all_parity": all(r["parity"] for r in rs),
            "committed_rows": sum(r["accepted"] for r in rs),
            "head_rows": sum(r["head_rows"] for r in rs),
        } for g, rs in sorted(cells.items())
    }
