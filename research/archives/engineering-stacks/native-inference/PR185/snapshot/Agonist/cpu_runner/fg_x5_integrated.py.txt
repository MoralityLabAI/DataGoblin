"""Matched frontier study for the source-bound FG-X5 host worker."""

from __future__ import annotations

import math
import statistics
import time

from . import fg_x5_compact as compact
from . import fg_x5_group_runtime as routing
from . import fg_x5_grouped as grouped
from . import fg_x5_rerank as rr
from .fg_x5_last_prefill import LastReadoutSession
from .fg_x5_native import FrontierSession
from .fg_x5_packed import PackedRanker

ARMS = (
    "rr_context", "rr_supervised", "rr_pca", "rr_random", "rr_shuffled_basis",
    "rr_packed", "rr_compact", "rr_last", "rr_group_1", "rr_group_4", "rr_group_32",
    "rr_route_length", "rr_route_confidence",
)


def fit(panel, traces):
    records = {}
    for split in ("fit", "cal"):
        roots = [r for r in panel if r["split"] == split]
        records[split] = [
            (row["root"], row["ids"], ids, states.detach().cpu().numpy().copy())
            for row, (states, ids) in zip(roots, traces[split], strict=True)
        ]
    bank, rankers, rank, examples = rr.fit_rankers(
        [(prompt, ids, states) for _, prompt, ids, states in records["fit"]],
    )
    return {
        "bank": bank, "rankers": rankers, "rank": rank, "examples": examples,
        "cal": records["cal"],
    }


def calibrate(model, pool, word, steps, isa, fitted, refs, guard):
    start = time.perf_counter()
    bank, rankers = fitted["bank"], fitted["rankers"]
    records = []
    for root, prompt, ids, states in fitted["cal"]:
        if ids[:steps] != refs[root][0]:
            raise RuntimeError(f"teacher continuation changed across budgets: {root}")
        records.append((root, prompt, ids[:steps], states[:steps]))

    def tapped_factory(capacity):
        return FrontierSession(model, pool, capacity, word, isa=isa)

    def grouped_factory(capacity):
        return grouped.GroupedSession(
            model, pool, capacity, word, isa=isa, basis=rankers["supervised"].basis, group=32,
        )

    triples = [(prompt, ids, states) for _, prompt, ids, states in records]
    samples = []
    for record in triples:
        guard()
        samples.append(rr.profile_tapped(tapped_factory, [record]))
    costs = {k: statistics.median([row[k] for row in samples]) for k in samples[0]}
    thresholds, grids = {}, {}
    for name, scorer in rankers.items():
        guard()
        thresholds[name], grids[name] = rr.select_threshold(bank, scorer, triples, costs)
    groups = routing.profile_groups(
        grouped_factory, [(root, prompt, ids) for root, prompt, ids, _ in records],
        bank, rankers["supervised"], costs, thresholds["supervised"], guard,
    )
    receipt = {
        "status": "complete", "seconds": time.perf_counter()-start, "costs": costs,
        "cal_roots": [root for root, _, _, _ in records],
        "thresholds": {k: None if math.isinf(v) else v for k, v in thresholds.items()},
        "threshold_grids": grids, "groups": groups,
    }
    return {"costs": costs, "thresholds": thresholds, "groups": groups, "receipt": receipt}


def run_arm(model, pool, word, prompt, steps, isa, arm, fitted, cal):
    bank, rankers = fitted["bank"], fitted["rankers"]
    costs, thresholds = cal["costs"], cal["thresholds"]
    name = arm.removeprefix("rr_")
    capacity = len(prompt)+steps
    if name in rankers:
        with FrontierSession(model, pool, capacity, word, isa=isa) as session:
            out, stats, _ = rr.decode(session, prompt, steps, bank, rankers[name], costs, thresholds[name])
    elif name == "packed":
        scorer = PackedRanker(rankers["supervised"])
        with FrontierSession(model, pool, capacity, word, isa=isa) as session:
            out, stats, _ = rr.decode(session, prompt, steps, bank, scorer, costs, thresholds["supervised"])
        stats.update(cache_hits=scorer.hits, cache_misses=scorer.misses)
    else:
        scorer = compact.ProjectedRanker(rankers["supervised"])
        basis, threshold = rankers["supervised"].basis, thresholds["supervised"]
        if name in ("compact", "last"):
            cls = compact.CompactSession if name == "compact" else LastReadoutSession
            with cls(model, pool, capacity, word, basis=basis, isa=isa) as session:
                out, stats, _ = compact.decode(session, prompt, steps, bank, scorer, costs, threshold)
            stats["head_rows"] = stats["target_rows"]
        elif name.startswith("group_"):
            size = int(name.removeprefix("group_"))
            with grouped.GroupedSession(
                model, pool, capacity, word, basis=basis, isa=isa, group=size,
            ) as session:
                out, stats, _ = grouped.decode(session, prompt, steps, bank, scorer, costs, threshold)
        elif name in ("route_length", "route_confidence"):
            conditioned = name.endswith("confidence")
            routes = cal["groups"]["confidence_routes" if conditioned else "length_routes"]
            with grouped.GroupedSession(
                model, pool, capacity, word, basis=basis, isa=isa, group=32,
            ) as session:
                out, stats, _ = routing.decode(
                    session, prompt, steps, bank, scorer, costs, threshold, routes, conditioned,
                )
        else:
            raise ValueError(arm)
        stats.update(cache_hits=scorer.hits, cache_misses=scorer.misses)
    return out, stats, arm
