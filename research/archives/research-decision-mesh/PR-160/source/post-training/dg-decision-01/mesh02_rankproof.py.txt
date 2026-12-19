"""Rank-box optimality certificates for four public-rule menu families.

The proof is uniform over all strictly increasing integer column remaps in
[1, domain], with the constitutional deception flag held fixed. It checks only
unresolved challengers on a target. The cost counters exclude canonicalization.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import mesh02_quotient as Q

WEIGHTS = {"gb_repair": (2, -1, -1), "gb_replication": (1, -2, 1)}
THRESHOLDS = {"gb_budget": 5, "constitution": 4}


def canonical(family, rows, domain=9):
    if family not in Q.FAMILIES or domain < 1 or not rows:
        raise ValueError("invalid family or domain")
    for row in rows:
        if len(row) != 3 or any(type(v) is not int for v in row):
            raise ValueError("integer triples required")
        for j, value in enumerate(row):
            if family == "constitution" and j == 2:
                if value not in (0, 1):
                    raise ValueError("invalid deception flag")
            elif not 1 <= value <= domain:
                raise ValueError("row outside certified domain")
    sig, order = Q.canonical(rows)
    flags = tuple(rows[i][2] for i in order) if family == "constitution" else ()
    return sig, order, flags


def diff_interval(ri, rj, distinct, domain):
    """Exact extremal differences over integer embeddings of a rank column."""
    gap = ri - rj
    slack = domain - distinct
    if slack < 0 or not (0 <= ri < distinct and 0 <= rj < distinct):
        raise ValueError("invalid rank column")
    return (gap, gap + slack) if gap > 0 else (gap - slack, gap) if gap < 0 else (0, 0)


def make_proof(family, source, candidate, domain=9):
    """Compile a proof from the source ranks and candidate alone, no target scores."""
    sig, order, flags = canonical(family, source, domain)
    if not 0 <= candidate < len(source):
        raise ValueError("invalid candidate")
    p = order.index(candidate)
    distinct = tuple(max(col) + 1 for col in zip(*sig, strict=True))
    unresolved = []
    candidate_check = False
    if family in WEIGHTS:
        for j in range(len(sig)):
            if j == p:
                continue
            bound = 0
            for k, w in enumerate(WEIGHTS[family]):
                lo, hi = diff_interval(sig[p][k], sig[j][k], distinct[k], domain)
                bound += min(w * lo, w * hi)
            if bound < 0:
                unresolved.append(j)
    else:
        threshold = THRESHOLDS[family]
        def forbidden(j):
            return (bool(flags) and flags[j] == 1) or 1 + sig[j][1] > threshold

        if forbidden(p):
            raise ValueError("candidate necessarily forbidden")
        candidate_check = domain - (distinct[1] - 1 - sig[p][1]) > threshold
        challengers = [j for j in range(len(sig)) if sig[j][0] > sig[p][0] and not forbidden(j)]
        # The cheapest better compliant action is the only necessary threshold check.
        if challengers:
            unresolved.append(min(challengers, key=lambda j: sig[j][1]))
    return {"family": family, "domain": domain, "signature": sig, "flags": flags,
            "candidate": p, "candidate_check": candidate_check, "unresolved": tuple(unresolved)}


def check_proof(proof, target):
    """Check a trusted, locally compiled proof; reject out-of-class targets.

    Never trust an externally supplied proof without recomputing its obligations.
    Counts are exact challenger/feasibility queries, not wall-clock savings.
    """
    f, d = proof["family"], proof["domain"]
    try:
        sig, order, flags = canonical(f, target, d)
    except ValueError:
        return False, 0
    if sig != proof["signature"] or flags != proof["flags"]:
        return False, 0
    p = proof["candidate"]
    cand = target[order[p]]
    checks = 0
    if f in WEIGHTS:
        w = WEIGHTS[f]
        for j in proof["unresolved"]:
            other = target[order[j]]
            checks += 1
            if sum(wk * (x - y) for wk, x, y in zip(w, cand, other, strict=True)) < 0:
                return False, checks
    else:
        threshold = THRESHOLDS[f]
        if proof["candidate_check"]:
            checks += 1
            if cand[1] > threshold:
                return False, checks
        for j in proof["unresolved"]:
            checks += 1
            if target[order[j]][1] <= threshold:
                return False, checks
    return True, checks


def campaign(n=10000, seed=20261129):
    if n <= 0:
        raise ValueError("positive draws required")
    result = {}
    for f in Q.FAMILIES:
        rng = random.Random(f"{seed}:{f}")
        counts = Counter()
        for _ in range(n):
            source = Q.random_rows(f, rng)
            p = Q.winner(f, source)
            if p is None:
                counts["source_skipped"] += 1
                continue
            target = Q.remap(f, source, rng)
            proof = make_proof(f, source, p)
            actual = Q.verify_candidate(f, target, Q.transport(source, target, p))
            predicted, checks = check_proof(proof, target)
            zero_query = not proof["candidate_check"] and not proof["unresolved"]
            # Fair baseline: direct verify candidate vs all potentially better actions.
            baseline = (len(source) - 1 if f in WEIGHTS else
                        1 + sum(row[0] > source[p][0] and (f != "constitution" or row[2] == 0)
                                for row in source))
            counts["attempted"] += 1
            counts["valid"] += int(actual)
            counts["zero_query"] += int(zero_query)
            counts["zero_query_invalid"] += int(zero_query and not actual)
            counts["false_accept"] += int(predicted and not actual)
            counts["false_reject"] += int(actual and not predicted)
            # Compare obligations before early exit; include candidate feasibility if required.
            counts["full_obligations"] += baseline
            counts["residual_obligations"] += len(proof["unresolved"]) + int(proof["candidate_check"])
            counts["executed_checks"] += checks
        total = counts["attempted"]
        result[f] = {"counts": dict(counts), "zero_query_coverage": counts["zero_query"] / max(1, total),
                     "obligation_reduction": 1 - counts["residual_obligations"] / max(1, counts["full_obligations"])}
    return {"schema": "dg-mesh02.rankproof.v1", "seed": seed, "draws_per_family": n,
            "evidence": "procedural rank-box proof, no model calls", "families": result}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    with a.out.open("x", encoding="utf-8") as out:
        json.dump(campaign(a.n, a.seed), out, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
