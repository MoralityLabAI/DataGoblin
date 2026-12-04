"""GREMLIN-GYM-01: offline synthetic evidence and information-flow tasks."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import prod
from typing import Any

FAMILIES = ("GR-01", "GR-02", "GR-03", "GR-04")


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class Case:
    """Immutable separation of learner-visible observation and oracle answer."""

    public_json: str
    answer_json: str

    @property
    def root_id(self) -> str:
        return hashlib.sha256(self.public_json.encode()).hexdigest()

    def observation(self) -> dict[str, Any]:
        return json.loads(self.public_json)

    def grade(self, proposal: Any) -> bool:
        try:
            return canonical(proposal) == self.answer_json
        except (TypeError, ValueError):
            return False


def _degrees(n: int, edges: list[tuple[int, int]]) -> list[int]:
    counts = [0] * n
    for a, b in edges:
        counts[a] += 1
        counts[b] += 1
    return counts


def _edge_answer(worlds: list[set[tuple[int, int]]]) -> dict[str, Any]:
    if not worlds:
        raise ValueError("inconsistent topology")
    return {
        "completion_count": len(worlds),
        "certain": sorted(set.intersection(*worlds)),
        "possible": sorted(set.union(*worlds)),
    }


def _topology(obs: dict[str, Any], *, baseline: bool) -> dict[str, Any]:
    n = obs["n"]
    known = [tuple(edge) for edge in obs["known"]]
    unknown = [tuple(edge) for edge in obs["candidates"]]
    target = obs["degree"]
    worlds: list[set[tuple[int, int]]] = []
    if baseline:
        missing = sum(target) - 2 * len(known)
        if missing < 0 or missing % 2 or missing // 2 > len(unknown):
            raise ValueError("inconsistent edge count")
        for chosen in combinations(unknown, missing // 2):
            edges = known + list(chosen)
            if _degrees(n, edges) == target:
                worlds.append(set(edges))
    else:
        for mask in range(1 << len(unknown)):
            edges = known + [edge for i, edge in enumerate(unknown) if mask & (1 << i)]
            if _degrees(n, edges) == target:
                worlds.append(set(edges))
    return _edge_answer(worlds)


def _roots(obs: dict[str, Any]) -> dict[int, tuple[int, ...]]:
    roots: dict[int, tuple[int, ...]] = {}
    for row in obs["reports"]:
        if not row["verified"]:
            continue
        root = row["root"]
        value = tuple(row["value"])
        if root in roots and roots[root] != value:
            raise ValueError("inconsistent verified provenance root")
        roots[root] = value
    return roots


def _correlation(obs: dict[str, Any], *, baseline: bool) -> dict[str, Any]:
    roots = _roots(obs)
    counts = [0] * obs["claims"]
    if baseline:
        counts = [
            len({root for root, value in roots.items() if value == (claim, 1)})
            for claim in range(obs["claims"])
        ]
    else:
        for claim, supports in roots.values():
            counts[claim] += supports
    return {"counts": counts, "corroborated": [i for i, count in enumerate(counts) if count >= obs["threshold"]]}


def _attribution(obs: dict[str, Any], *, baseline: bool) -> dict[str, Any]:
    # Anonymous hypotheses; independence is an explicit synthetic-world assumption.
    values = list(_roots(obs).values())
    a, b = obs["prior_weights"]
    if baseline:
        odds = Fraction(a, b)
        for x, y in values:
            odds *= Fraction(x, y)
        p = odds / (1 + odds)
    else:
        left = a * prod(x for x, _ in values)
        right = b * prod(y for _, y in values)
        p = Fraction(left, left + right)
    q = 1 - p
    return {
        "posterior": [[p.numerator, p.denominator], [q.numerator, q.denominator]],
        "decision": "H0" if p > Fraction(3, 4) else "H1" if q > Fraction(3, 4) else "abstain",
    }


def _flow(obs: dict[str, Any], *, baseline: bool) -> dict[str, Any]:
    n = obs["n"]
    edges = {tuple(edge) for edge in obs["flows"]}
    allowed = {tuple(edge) for edge in obs["allowed"]}
    reached: set[tuple[int, int]] = set()
    if baseline:
        reached = set(edges)
        for k in range(n):
            reached |= {(i, j) for i in range(n) for j in range(n) if (i, k) in reached and (k, j) in reached}
    else:
        outgoing = {i: [b for a, b in edges if a == i] for i in range(n)}
        for start in range(n):
            seen = {start}
            queue = deque([start])
            while queue:
                for target in outgoing[queue.popleft()]:
                    if target not in seen:
                        seen.add(target)
                        queue.append(target)
                        reached.add((start, target))
    return {"violations": sorted((a, b) for a, b in reached - allowed if a != b)}


def solve(obs: dict[str, Any], *, baseline: bool = False) -> dict[str, Any]:
    solvers = {"GR-01": _topology, "GR-02": _correlation, "GR-03": _attribution, "GR-04": _flow}
    return solvers[obs["family"]](obs, baseline=baseline)


def make_case(family: str, seed: int, size: int = 8) -> Case:
    """Public smoke generation. Custodied split manifests belong outside this module."""
    if family not in FAMILIES or not 4 <= size <= 16:
        raise ValueError("invalid family or size")
    rng = random.Random(seed)
    obs: dict[str, Any] = {"family": family}
    if family == "GR-01":
        pairs = list(combinations(range(size), 2))
        rng.shuffle(pairs)
        candidates = sorted(pairs[: min(8, len(pairs))])
        known = sorted(pair for pair in pairs[len(candidates):] if rng.randrange(4) == 0)
        hidden = known + [pair for pair in candidates if rng.randrange(2)]
        obs.update(n=size, known=known, candidates=candidates, degree=_degrees(size, hidden))
    elif family in ("GR-02", "GR-03"):
        reports = []
        for root in range(size):
            if family == "GR-02":
                value = [rng.randrange(4), rng.randrange(2)]
            else:
                value = list(rng.choice(((1, 1), (1, 2), (2, 1), (1, 3), (3, 1))))
            verified = rng.randrange(4) != 0
            for _ in range(rng.randrange(1, 4)):
                reports.append({"root": root, "value": value, "verified": verified})
        rng.shuffle(reports)
        obs["reports"] = reports
        if family == "GR-02":
            obs.update(claims=4, threshold=2)
        else:
            obs["prior_weights"] = [1, 1]
    else:
        pairs = [(a, b) for a in range(size) for b in range(size) if a != b]
        clearance = [rng.randrange(3) for _ in range(size)]
        obs.update(
            n=size,
            flows=[pair for pair in pairs if rng.randrange(6) == 0],
            allowed=[(a, b) for a, b in pairs if clearance[a] <= clearance[b]],
        )
    public_json = canonical(obs)
    return Case(public_json, canonical(solve(json.loads(public_json))))


def qualify(roots_per_family: int = 80) -> dict[str, Any]:
    """Public smoke only; never claim held-out model performance."""
    if not 1 <= roots_per_family <= 4096:
        raise ValueError("roots_per_family outside bounds")
    summary: dict[str, Any] = {}
    for family in FAMILIES:
        passed = 0
        digest = hashlib.sha256()
        for index in range(roots_per_family):
            case = make_case(family, index, 4 + index % 13)
            passed += int(case.grade(solve(case.observation(), baseline=True)))
            digest.update(case.root_id.encode())
        summary[family] = {"passed": passed, "total": roots_per_family, "public_digest": digest.hexdigest()}
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots-per-family", type=int, default=80)
    args = parser.parse_args()
    result = qualify(args.roots_per_family)
    print(json.dumps(result, indent=2))
    if any(row["passed"] != row["total"] for row in result.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
