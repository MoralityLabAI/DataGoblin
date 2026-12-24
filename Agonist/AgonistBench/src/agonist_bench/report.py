"""Paired, project-clustered comparisons; token and GPU costs are not interchangeable."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Any

_COSTS = ("total_tokens", "gpu_ms", "wall_ms", "usd_micros")


def _cost(rows: list[dict[str, Any]], key: str) -> int | None:
    values = [row.get(key) for row in rows]
    return sum(values) if all(type(v) is int and v >= 0 for v in values) else None


def compare(candidate: list[dict[str, Any]], control: list[dict[str, Any]], seed: int = 193) -> dict[str, Any]:
    def index(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        indexed = {}
        for r in rows:
            if r["root"] in indexed or r.get("infra_error") or r.get("fixture"):
                raise ValueError("duplicate root, fixture, or unresolved infrastructure error")
            if not math.isfinite(r["fraction"]) or not 0 <= r["fraction"] <= 1:
                raise ValueError("quality must be a fraction")
            indexed[r["root"]] = r
        return indexed

    a, b = index(candidate), index(control)
    if not a or set(a) != set(b):
        raise ValueError("compare identical, non-empty roots")
    groups: dict[str, list[float]] = defaultdict(list)
    per_family: dict[str, list[float]] = defaultdict(list)
    for k in sorted(a):
        left, right = a[k], b[k]
        if (left["project"], left["family"]) != (right["project"], right["family"]):
            raise ValueError("paired metadata differs")
        delta = left["fraction"] - right["fraction"]
        groups[left["project"]].append(delta)
        per_family[left["family"]].append(delta)
    means = [sum(g) / len(g) for g in groups.values()]
    rng = random.Random(seed)
    lohi = None
    if len(means) > 1:
        draws = sorted(sum(rng.choices(means, k=len(means))) / len(means) for _ in range(2000))
        lohi = [draws[50], draws[1949]]
    return {
        "roots": len(a),
        "projects": len(means),
        "delta_project_mean": sum(means) / len(means),
        "cluster_bootstrap_95": lohi,
        "family_delta": {k: sum(v) / len(v) for k, v in per_family.items()},
        "candidate_cost": {k: _cost(candidate, k) for k in _COSTS},
        "control_cost": {k: _cost(control, k) for k in _COSTS},
    }
