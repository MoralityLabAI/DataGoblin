"""Check the public selection campaign's budget and pairing invariants."""

import argparse
import json
from itertools import product

ARMS = {"endpoint": 1, "early": 2, "middle": 2, "late": 2, "random": 2,
        "hardest": 2, "easiest": 2, "full": 4, "sham_middle": 2}
STAGES = ("cold", "warm120", "warm480", "endpoint480")
METRICS = ("heldout", "heldout_all", "shift", "shift_all")


def audit(report, batches, seeds):
    assert report["status"] == "public_dev_only"
    assert (report["train_roots"], report["test_roots"]) == (192, 64)
    rows = report["rows"]
    indexed = {(r["seed"], r["stage"], r["arm"], r["regime"]): r for r in rows}
    expected = set(product(range(seeds), STAGES, ARMS, ("context", "labels")))
    assert set(indexed) == expected and len(rows) == len(expected)
    bases = {(r["seed"], r["stage"]): r for r in report["baselines"]}
    assert len(report["baselines"]) == len(bases) == seeds * len(STAGES)
    assert set(bases) == set(product(range(seeds), STAGES))
    for seed, stage, arm, regime in expected:
        r = indexed[seed, stage, arm, regime]
        steps = batches if regime == "context" else batches * 4 // ARMS[arm]
        assert r["examples"] == steps * 64
        assert r["input_symbols"] == 5 * r["examples"]
        assert r["recurrent_visits"] == 4 * r["examples"]
        assert r["labels"] == ARMS[arm] * r["examples"]
        assert all(0 <= r[m] <= 1 for m in METRICS)
        if arm == "full":
            other = indexed[seed, stage, arm, "labels" if regime == "context" else "context"]
            assert all(r[m] == other[m] for m in METRICS)
    assert all(0 <= r[m] <= 1 for r in bases.values() for m in METRICS)
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report")
    parser.add_argument("--batches", type=int, default=80)
    parser.add_argument("--seeds", type=int, default=4)
    args = parser.parse_args()
    with open(args.report, encoding="utf-8") as handle:
        report = json.load(handle)
    print(f"PASS: {audit(report, args.batches, args.seeds)} rows; budgets, pairing and range checks")


if __name__ == "__main__":
    main()
