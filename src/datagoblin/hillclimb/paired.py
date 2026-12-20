"""Matched, read-only post-training evaluation. See the DG-EVAL-01 protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

SPANS = ("query", "evidence", "reasoning", "format", "answer", "termination", "other")
CELLS = ("pass_pass", "pass_fail", "fail_pass", "fail_fail")
DRAWS = 10000
REVIEW = "GRADER_REVIEW_REQUIRED"


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def interval(numerators, denominators, clusters):
    """Bootstrap a ratio of sums, keeping all questions from a sampled source together."""
    check(len(numerators) == len(denominators) == len(clusters) > 0, "bad grid")
    totals = defaultdict(lambda: [0.0, 0.0])
    for a, b, g in zip(numerators, denominators, clusters, strict=True):
        check(math.isfinite(a) and math.isfinite(b) and b >= 0, "invalid ratio")
        totals[g][0] += a
        totals[g][1] += b
    v = np.array([totals[g] for g in sorted(totals)])
    k = len(v)
    check(v[:, 1].sum() > 0, "no denominator")
    result = {"estimate": v[:, 0].sum().item() / v[:, 1].sum().item(), "clusters": k, "ci95": None}
    if k < 2 or (v[:, 1] == 0).any():
        return result
    rng = np.random.default_rng(20261220)
    samples = []
    batch = max(1, min(500, 500000 // k))
    for i in range(0, DRAWS, batch):
        ix = rng.integers(0, k, (min(batch, DRAWS - i), k))
        samples.extend(v[:, 0][ix].sum(1) / v[:, 1][ix].sum(1))
    result["ci95"] = np.quantile(samples, [0.025, 0.975]).tolist()
    return result


def transitions(old, new, groups):
    check(
        len(old) == len(new) == len(groups) > 0 and all(type(x) is bool for x in [*old, *new]),
        "expected paired booleans",
    )
    counts = Counter(CELLS[2 * int(not a) + int(not b)] for a, b in zip(old, new, strict=True))
    delta = [int(b) - int(a) for a, b in zip(old, new, strict=True)]
    return {
        "n": len(old),
        **{k: counts[k] for k in CELLS},
        "discordant": sum(map(abs, delta)),
        "discordant_clusters": len({g for g, d in zip(groups, delta, strict=True) if d}),
        "delta": interval(delta, [1] * len(old), groups),
    }


def crossed(a, b, c, d, groups):
    check(all(len(x) == len(groups) and all(type(t) is bool for t in x) for x in (a, b, c, d)), "invalid replay cells")
    effects = {
        "evidence_old_reader": [z - x for x, z in zip(a, c, strict=True)],
        "reader_old_evidence": [y - x for x, y in zip(a, b, strict=True)],
        "interaction": [w - z - y + x for x, y, z, w in zip(a, b, c, d, strict=True)],
    }
    return {
        "n": len(groups),
        "correct": dict(zip("ABCD", map(sum, (a, b, c, d)), strict=True)),
        **{key: interval(v, [1] * len(groups), groups) for key, v in effects.items()},
    }


def calibration(correct, prob):
    """Forecast of generated pass, never a probability conditioned on the gold answer."""
    check(len(correct) == len(prob) > 0 and all(number(x, 0, 1) for x in prob), "bad confidence")
    err = [p - y for p, y in zip(prob, correct, strict=True)]
    bins = Counter()
    for p, e in zip(prob, err, strict=True):
        bins[min(9, int(10 * p))] += e
    selected = [y for y, p in zip(correct, prob, strict=True) if p >= 0.8]
    return {
        "brier": mean(e**2 for e in err),
        "ece10": sum(map(abs, bins.values())) / len(err),
        "coverage_at_80": len(selected) / len(err),
        "accuracy_at_80": mean(selected) if selected else None,
    }


def number(x, lo=0, hi=math.inf):
    return type(x) in (int, float) and math.isfinite(x) and lo <= x <= hi


def loss_summary(losses):
    """Input spans store [token count, summed nats], measured under a shared frozen mask."""
    counts = Counter()
    sums = Counter()
    for row in losses:
        check(isinstance(row, dict) and row and row.keys() <= set(SPANS), "missing or unknown loss segment")
        for span, (n, total) in row.items():
            check(type(n) is int and n > 0 and number(total), "invalid loss")
            counts[span] += n
            sums[span] += total

    def cell(n, t):
        return {"tokens": n, "nats": t, "nll": t / n if n else None}

    return {**{k: cell(counts[k], sums[k]) for k in SPANS}, "all": cell(sum(counts.values()), sum(sums.values()))}


def frontier(points):
    """Maximize task and retention accuracy, minimize inference cost. Ties survive."""

    def dominates(x, y):
        return all(a >= b for a, b in zip(x, y, strict=True)) and x != y

    return sorted(k for k, v in points.items() if not any(dominates(x, v) for x in points.values()))


def index(records):
    check(isinstance(records, list) and records, "missing observations")
    indexed = {r["id"]: r for r in records}
    check(len(indexed) == len(records) and all(isinstance(k, str) and k for k in indexed), "invalid or duplicate ID")
    return indexed


def columns(rows, name):
    return [r[name] for r in rows]


def describe(rows, retention):
    for r in [*rows, *retention]:
        check(type(r["pass"]) is bool, "bad verdict")
    for r in rows:
        check(type(r["generated"]) is int and r["generated"] >= 0 and number(r["cost"]), "invalid cost")
        check(type(r["hit"]) is bool and type(r["sufficient"]) is bool, "bad evidence flag")
    loss = loss_summary(columns(rows, "loss"))
    result = {
        "pass": mean(columns(rows, "pass")),
        "retention": mean(columns(retention, "pass")),
        "cost": mean(columns(rows, "cost")),
        "generated": mean(columns(rows, "generated")),
        "recall": mean(columns(rows, "hit")),
        "sufficient": mean(columns(rows, "sufficient")),
        "loss": loss,
        "margin": None,
        "calibration": None,
    }
    for name in ("confidence", "margin"):
        values = [r.get(name) for r in rows]
        if any(v is not None for v in values):
            check(all(number(v, -1, 1) for v in values), "partial or invalid probabilities")
            result[name if name == "margin" else "calibration"] = (
                mean(values) if name == "margin" else calibration(columns(rows, "pass"), values)
            )
    return result


def decision(task, ret, authorized, review):
    if review:
        return REVIEW
    if not authorized or min(task["delta"]["clusters"], ret["delta"]["clusters"]) < 20:
        return "INCONCLUSIVE"
    low, high = task["delta"]["ci95"]
    rlo, rhi = ret["delta"]["ci95"]
    if high < 0 or rhi < -0.02:
        return "RETAIN_INCUMBENT"
    if low > 0 and task["delta"]["estimate"] >= 0.05 and rlo >= -0.02 and task["discordant_clusters"] >= 5:
        return "PROMOTE"
    return "INCONCLUSIVE"


def evaluate(plan, records, *, trusted=False):
    """trusted is set only by an independent operator after verifying both locked files."""
    check(
        type(plan["version"]) is int
        and plan["version"] == 1
        and plan["split"] in {"dev", "confirmation", "historical"},
        "bad protocol",
    )
    arms = plan["checkpoints"]
    base = plan["incumbent"]
    check(len(arms) >= 2 and base in arms and set(records) == set(arms), "arm mismatch")
    check(len(set(arms.values())) == len(arms), "duplicate snapshot")
    for k in arms:
        check(re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", k), "invalid arm alias")
    pins = ("dataset", "tokenizer", "mask", "retrieval", "decoding", "grader", "retention", "reader")
    for digest in [*arms.values(), *(plan[k] for k in pins)]:
        check(re.fullmatch("[0-9a-f]{64}", digest), "expected SHA-256 pin")
    rosters = {k: index(plan[k]) for k in ("questions", "controls")}
    for grid in rosters.values():
        check(all(isinstance(r["cluster"], str) and r["cluster"] for r in grid.values()), "missing cluster")
    check(not (set(rosters["questions"]) & set(rosters["controls"])), "control overlap")
    check(
        not (
            {v["cluster"] for v in rosters["questions"].values()} & {v["cluster"] for v in rosters["controls"].values()}
        ),
        "source overlap",
    )
    reports = {}
    aligned = {}
    mismatch = False
    for name, arm in records.items():
        if arm["grader"] != plan["grader"]:
            return {"outcome": REVIEW, "reason": "grader changed", "plan": sha(plan)}
        check(arm["checkpoint"] == arms[name] and arm["plan"] == sha(plan), "contract changed")
        check(type(arm["review"]) is bool, "review status required")
        mismatch |= arm["review"]
        aligned[name] = {}
        for kind, grid in rosters.items():
            data = index(arm[kind])
            check(data.keys() == grid.keys(), "incomplete paired grid")
            aligned[name][kind] = [data[k] for k in sorted(grid)]
        reports[name] = describe(aligned[name]["questions"], aligned[name]["controls"])
    comparisons = {}
    for name in sorted(set(arms) - {base}):
        pair = {}
        for kind, grid in rosters.items():
            old, new = aligned[base][kind], aligned[name][kind]
            groups = [grid[k]["cluster"] for k in sorted(grid)]
            pair[kind] = transitions(columns(old, "pass"), columns(new, "pass"), groups)
            if kind == "questions":
                for left, right in zip(old, new, strict=True):
                    check(
                        {k: v[0] for k, v in left["loss"].items()} == {k: v[0] for k, v in right["loss"].items()},
                        "mask counts changed",
                    )
                pair["loss_delta"] = {}
                for span in (*SPANS, "all"):
                    subset = []
                    for left, right, source in zip(old, new, groups, strict=True):
                        x, y = left["loss"], right["loss"]
                        if span == "all":
                            count = sum(t[0] for t in x.values())
                            delta = sum(t[1] for t in y.values()) - sum(t[1] for t in x.values())
                        elif span in x:
                            count = x[span][0]
                            delta = y[span][1] - x[span][1]
                        else:
                            continue
                        subset.append((delta, count, source))
                    if subset:
                        pair["loss_delta"][span] = interval(*zip(*subset, strict=True))
        comparisons[name] = pair
    points = {k: (v["pass"], v["retention"], -v["cost"]) for k, v in reports.items()}
    authorized = (
        trusted is True
        and plan["split"] == "confirmation"
        and len(arms) == 2
        and all(len({r["cluster"] for r in grid.values()}) >= 20 for grid in rosters.values())
    )
    verdict = REVIEW if mismatch else "INCONCLUSIVE"
    if authorized:
        comparison = next(iter(comparisons.values()))
        verdict = decision(comparison["questions"], comparison["controls"], True, mismatch)
    return {
        "outcome": verdict,
        "eligible": authorized and not mismatch,
        "plan": sha(plan),
        "observations": sha(records),
        "frontier": frontier(points),
        "checkpoints": reports,
        "incumbent": base,
        "paired": comparisons,
        "draws": DRAWS,
    }


def unique(pairs):
    d = dict(pairs)
    check(len(pairs) == len(d), "duplicate JSON key")
    return d


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "records", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--verified-pins", type=Path, help="independent, read-only operator file with both digests")
    args = p.parse_args(argv)
    try:
        plan, records = [
            json.loads(path.read_text(encoding="utf8"), object_pairs_hook=unique) for path in (args.plan, args.records)
        ]
        if args.verified_pins:
            locks = json.loads(args.verified_pins.read_text(encoding="utf8"), object_pairs_hook=unique)
            check(locks == {"plan": sha(plan), "observations": sha(records)}, "pin mismatch")
        result = evaluate(plan, records, trusted=args.verified_pins is not None)
        raw = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError, OSError):
        p.exit(2, "Invalid, incomplete or unverified study. No decision written.\n")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "paired.json").open("x", encoding="utf8") as f:
        f.write(raw + "\n")
    print(result["outcome"])


if __name__ == "__main__":
    main()
