"""Measure matched native groups on calibration histories; route causally."""

from __future__ import annotations

import random
import time
from collections import Counter

import numpy as np

from . import fg_x5_rerank as rr
from .fg_x5_compact import ProjectedRanker
from .fg_x5_group_route import FULL, GROUPS, fit_router, select_group, summarize_groups


def same_result(a, b):
    return (
        a[0] == b[0] and a[1] == b[1]
        and np.allclose(a[2], b[2], atol=1e-9, rtol=1e-9)
    )


def profile_groups(factory, records, bank, ranker, costs, threshold, guard, seed=1412):
    """Pair actual proposals on calibration roots; commit group-32 reference."""
    rng = random.Random(seed)
    rows = []
    for root, prompt, reference in records:
        guard()
        scorer = ProjectedRanker(ranker)
        with factory(len(prompt)+len(reference)) as session:
            token, state = session.prefill_compact(prompt)
            out = []
            round_id = 0
            while len(out) < len(reference)-1:
                guard()
                limit = min(rr.H, len(reference)-len(out)-2)
                path, _, predicted = rr.choose_scored(
                    bank, scorer, [*prompt, *out, token], limit, state, costs, threshold,
                )
                block = [token, *path]
                old = session.length
                if len(block) > 1:
                    order = list(GROUPS)
                    rng.shuffle(order)
                    trials = {}
                    for g in order:
                        session.group = g
                        t = time.perf_counter()
                        result = session.verify(block)
                        elapsed = time.perf_counter()-t
                        trials[g] = (result, elapsed)
                        session.rewind(old)
                    ref = trials[FULL][0]
                    for g, (result, elapsed) in trials.items():
                        rows.append({
                            "root": root, "round": round_id, "n": len(block), "predicted": predicted,
                            "group": g, "seconds": elapsed, "parity": bool(same_result(ref, result)),
                            "accepted": result[0], "head_rows": result[3],
                        })
                session.group = FULL
                committed = session.verify(block)
                if len(block) > 1 and not same_result(ref, committed):
                    raise RuntimeError("calibration replay changed full-group reference")
                n, token, state, _ = committed
                out.extend(block[:n])
                round_id += 1
            if [*out, token] != reference:
                raise RuntimeError(f"full-group calibration greedy parity failed on {root}")
    conditioned, detail = fit_router(rows, conditioned=True)
    length, length_detail = fit_router(rows, conditioned=False)
    return {
        "confidence_routes": conditioned, "confidence_detail": detail,
        "length_routes": length, "length_detail": length_detail,
        "profile": summarize_groups(rows), "rows": rows,
    }


def decode(session, prompt, steps, bank, scorer, costs, threshold, routes, conditioned):
    start = time.perf_counter()
    token, state = session.prefill_compact(prompt)
    prefill = time.perf_counter()-start
    start = time.perf_counter()
    out, sources, groups = [], Counter(), Counter()
    proposed = matched = rounds = target_rows = head_rows = 0
    draft_s = verify_s = 0.
    while len(out) < steps:
        if len(out)+1 == steps:
            out.append(token)
            break
        limit = min(rr.H, steps-len(out)-2)
        t = time.perf_counter()
        path, source, predicted = rr.choose_scored(
            bank, scorer, [*prompt, *out, token], limit, state, costs, threshold,
        )
        block = [token, *path]
        g = select_group(routes, len(block), predicted, conditioned)
        session.group = g
        draft_s += time.perf_counter()-t
        sources[source] += 1
        groups[g] += 1
        t = time.perf_counter()
        n, token, state, read_rows = session.verify(block)
        verify_s += time.perf_counter()-t
        out.extend(block[:n])
        proposed += len(path)
        matched += n-1
        rounds += 1
        target_rows += len(block)
        head_rows += read_rows
    return out, {
        "prefill_seconds": prefill, "decode_seconds": time.perf_counter()-start,
        "draft_seconds": draft_s, "verification_seconds": verify_s,
        "proposed_guesses": proposed, "accepted_guesses": matched, "rounds": rounds,
        "target_rows": target_rows, "head_rows": head_rows,
        "group_counts": {str(k): v for k, v in sorted(groups.items())},
    }, sources
