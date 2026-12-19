"""Synthetic receipt tests; estimates are not Inky results."""
import copy

import pytest

from Agonist import genesis_analysis as ga


def row(root, arm, domain, correct, tokens=10):
    return {"root": root, "arm": arm, "domain": domain, "band": "short",
            "correct": correct, "input_tokens": 100, "output_tokens": tokens}


def test_paired_clusters_and_missing_pairs():
    rows = [row("r1", "a", "graph", True), row("r1", "b", "graph", False),
            row("r1", "a", "array", False), row("r1", "b", "array", True),
            row("r2", "a", "array", True), row("r2", "b", "array", False)]
    result = ga.compare(rows, ("root", "domain"), {"a": 1, "b": -1}, "correct", 100)
    assert result["mean_delta"] == 0.5
    assert result["independent_roots"] == 2
    assert result["paired_observations"] == 3
    assert result["bootstrap_95"] is None
    incomplete = ga.compare(rows[:-1], ("root", "domain"), {"a": 1, "b": -1}, "correct", 100)
    assert incomplete["status"] == "incomplete_pairing"
    assert "mean_delta" not in incomplete


def test_difference_in_differences():
    rows = [{"root": "r", "arm": arm, "correct": outcome}
            for arm, outcome in (("replay:before", False), ("replay:after", True),
                                 ("filler:before", True), ("filler:after", True))]
    weights = ga.SPECS["04"][3]["replay_vs_filler_change"]
    assert ga.compare(rows, ("root",), weights, "correct", 100)["mean_delta"] == 1


def test_bootstrap_deterministic_and_small_sample_gate():
    assert ga.interval([1, 1, 1, 1], 100)["bootstrap_95"] == [1, 1]
    assert ga.interval([0, 1, -1, 0], 100) == ga.interval([0, 1, -1, 0], 100)
    assert ga.interval([1, 0, 1], 100)["bootstrap_95"] is None


def test_transfer_report():
    rows = [row(str(i), arm, domain, arm != "base")
            for i in range(4)
            for domain in ("graph", "register")
            for arm in ("base", "array", "graph", "mixed")]
    result = ga.analyze("08", {"status": "complete", "records": rows}, 100)
    assert result["root_count"] == 4
    assert result["record_count"] == 32
    entry = next(x for x in result["contrasts"]
                 if x["contrast"] == "mixed_vs_base" and not x["stratum"] and x["metric"] == "correct")
    assert entry["independent_roots"] == 4 and entry["paired_observations"] == 8
    assert entry["mean_delta"] == 1
    assert not result["confirmation"]
    with pytest.raises(ValueError, match="duplicate"):
        ga.analyze("08", {"status": "complete", "records": [*rows, rows[0]]}, 100)
    changed = copy.deepcopy(rows)
    del changed[0]["domain"]
    with pytest.raises(ValueError, match="missing pairing"):
        ga.analyze("08", {"status": "complete", "records": changed}, 100)


def test_incomplete_run_has_no_inferred_metrics():
    r = ga.analyze("01", {"status": "insufficient_verified_teacher_rows"}, 100)
    assert r["run_status"] == "insufficient_verified_teacher_rows"
    assert r["contrasts"] == []


def test_invalid_metric():
    with pytest.raises(ValueError, match="invalid metric"):
        ga.compare([{"root": "r", "arm": "a", "correct": float("nan")},
                    {"root": "r", "arm": "b", "correct": 0}],
                   ("root",), {"a": 1, "b": -1}, "correct", 100)
