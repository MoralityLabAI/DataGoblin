"""Pinned MP-01 cross-repository parity test, no network or model calls."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import runpy
from fractions import Fraction
from pathlib import Path

from .posttrain_critic import require

EVALMATH_REVISION = "7c9214f128f81e02a4193d3129100fcac4cf80cf"
SOURCE_BLOB = "3bc767ffc6e3d407147bc8f44124995a7085197b"


def independent_options(prior, experiments, budget, price):
    """Exhaustive finite decision tree using unnormalized rational masses."""
    def solve(masses, remaining):
        total = sum(masses)
        result = {"stop": max(masses)}
        for name, cost, likelihood in experiments:
            if cost > remaining:
                continue
            outcomes = set().union(*(row.keys() for row in likelihood))
            value = -price * cost * total
            for outcome in outcomes:
                child = tuple(m * row.get(outcome, Fraction(0))
                              for m, row in zip(masses, likelihood, strict=True))
                if sum(child):
                    value += max(solve(child, remaining - cost).values())
            result[name] = value
        return result

    return solve(prior, budget)


def compare(source_path):
    path = Path(source_path)
    source = path.read_bytes()
    git_blob = hashlib.sha1(f"blob {len(source)}\0".encode() + source).hexdigest()
    require(git_blob == SOURCE_BLOB, "EvalMath source blob mismatch")
    mp = runpy.run_path(str(path))
    prior, experiments = mp["four_state_examples"]()
    first = independent_options(prior, experiments, 1, Fraction(0))
    require(first["split"] == Fraction(1, 2) and first["reveal"] == Fraction(11, 20),
            "MP-01 counterexample mismatch")
    fixtures = [(prior, experiments, 1, Fraction(0))]
    rng = random.Random(20261128014)
    for _ in range(32):
        weights = [rng.randint(1, 5) for _ in range(3)]
        total = sum(weights)
        p = tuple(Fraction(w, total) for w in weights)
        es = []
        for j in range(3):
            probs = [Fraction(rng.randrange(1, 8), 8) for _ in weights]
            es.append((f"e{j}", rng.randint(1, 2), tuple({0: 1 - q, 1: q} for q in probs)))
        fixtures.append((p, tuple(es), rng.randint(0, 3), Fraction(rng.randrange(3), 20)))
    actions = 0
    for prior, experiments, budget, price in fixtures:
        values = independent_options(prior, experiments, budget, price)
        best, action = mp["optimal_choice"](prior, experiments, budget, price)
        require(best == max(values.values()) == values[action], "MP-01 Bellman parity failure")
        actions += len(values)
    return {
        "schema": "dg.posttrain.mp01_parity.v1",
        "source_revision": EVALMATH_REVISION, "source_blob": SOURCE_BLOB,
        "fixtures": len(fixtures), "action_checks": actions,
        "scope": "finite predictive decision models; repeated observations conditionally independent",
        "training_admission": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(compare(args.source), sort_keys=True))


if __name__ == "__main__":
    main()
