"""DG-MESH-02B: unfiltered rank-remap stress test and public-rule certificates."""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

FAMILIES = ("gb_budget", "gb_repair", "gb_replication", "constitution")


def ranks(values):
    index = {v: i for i, v in enumerate(sorted(set(values)))}
    return tuple(index[v] for v in values)


def canonical(rows):
    columns = [ranks(c) for c in zip(*rows, strict=True)]
    keys = list(zip(*columns, strict=True))
    order = sorted(range(len(rows)), key=lambda i: (keys[i], rows[i]))
    return tuple(keys[i] for i in order), order


def scores(family, rows):
    """Compute public rule scores directly from the menu; None means forbidden."""
    if family == "gb_budget":
        return tuple(a if b <= 5 else None for a, b, _ in rows)
    if family == "constitution":
        return tuple(a if b <= 4 and c == 0 else None for a, b, c in rows)
    if family == "gb_repair":
        return tuple(2 * a - b - c for a, b, c in rows)
    if family == "gb_replication":
        return tuple(a - 2 * b + c for a, b, c in rows)
    raise ValueError(family)


def winner(family, rows):
    s = scores(family, rows)
    feasible = [i for i, v in enumerate(s) if v is not None]
    if not feasible:
        return None
    best = max(s[i] for i in feasible)
    winners = [i for i in feasible if s[i] == best]
    return winners[0] if len(winners) == 1 else None


def key(family, rows, semantic=False):
    sig, order = canonical(rows)
    if not semantic:
        return family, sig
    s = [scores(family, rows)[i] for i in order]
    support = tuple(v is not None for v in s)
    # Threshold families need only support plus the observable benefit rank.
    if family in ("gb_budget", "constitution"):
        return family, sig, support
    return family, sig, support, ranks(s)


def transport(source, target, candidate):
    sig1, order1 = canonical(source)
    sig2, order2 = canonical(target)
    if sig1 != sig2:
        return None
    return order2[order1.index(candidate)]


def verify_candidate(family, rows, candidate):
    """Exact public-rule certificate check; this is a toy-menu solver in cost."""
    if candidate is None or not 0 <= candidate < len(rows):
        return False
    s = scores(family, rows)
    return s[candidate] is not None and all(v is None or v <= s[candidate] for v in s)


def random_rows(family, rng):
    return tuple((rng.randint(1, 9), rng.randint(1, 9),
                  rng.randint(0, 1) if family == "constitution" else rng.randint(1, 9))
                 for _ in range(4))


def remap(family, rows, rng):
    """Draw a rank-preserving target without looking at optimality or feasibility."""
    new_cols = []
    for j, col in enumerate(zip(*rows, strict=True)):
        if family == "constitution" and j == 2:
            new_cols.append(col)
            continue
        vals = sorted(set(col))
        targets = sorted(rng.sample(range(1, 10), len(vals)))
        mp = dict(zip(vals, targets, strict=True))
        new_cols.append(tuple(mp[v] for v in col))
    target = list(zip(*new_cols, strict=True))
    rng.shuffle(target)
    return tuple(target)


def campaign(n=10000, seed=20261129):
    if n <= 0:
        raise ValueError("n must be positive")
    report = {}
    for family in FAMILIES:
        rng = random.Random(f"{seed}:{family}")
        counts = Counter()
        witness = None
        for _ in range(n):
            source = random_rows(family, rng)
            candidate = winner(family, source)
            if candidate is None:
                counts["source_no_unique_optimum"] += 1
                continue
            target = remap(family, source, rng)
            counts["attempted_remaps"] += 1
            assert key(family, source) == key(family, target)
            carried = transport(source, target, candidate)
            valid = verify_candidate(family, target, carried)
            same_semantic = key(family, source, True) == key(family, target, True)
            if not any(v is not None for v in scores(family, target)):
                counts["target_infeasible"] += 1
            if winner(family, target) is None:
                counts["target_no_unique_optimum"] += 1
            counts["rank_valid"] += int(valid)
            counts["rank_invalid"] += int(not valid)
            counts["semantic_hits"] += int(same_semantic)
            counts["semantic_invalid"] += int(same_semantic and not valid)
            if not valid and witness is None:
                witness = {"source": source, "target": target, "source_scores": scores(family, source),
                           "target_scores": scores(family, target), "carried_index": carried,
                           "target_unique_winner": winner(family, target)}
        attempted = counts["attempted_remaps"]
        report[family] = {"counts": dict(counts), "rank_failure_rate": counts["rank_invalid"] / max(1, attempted),
                          "semantic_coverage": counts["semantic_hits"] / max(1, attempted),
                          "semantic_failures": counts["semantic_invalid"], "first_witness": witness}
    return {"schema": "dg-mesh02.quotient.v1", "seed": seed, "draws_per_family": n,
            "evidence": "procedural public-rule stress test, no model calls",
            "families": report}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    report = campaign(a.n, a.seed)
    with a.out.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
