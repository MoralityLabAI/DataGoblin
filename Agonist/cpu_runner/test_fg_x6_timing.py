"""Synthetic timing drift, fail-closed anchor custody and complete root accounting."""
import random

import pytest

pytest.importorskip("torch")
pytest.importorskip("psutil")

from Agonist.cpu_runner.fg_x6_timing import anchor_summary, bracket_group, groups, interpolate  # noqa: E402
from Agonist.cpu_runner.fg_x6_worker import fit_route  # noqa: E402


def row(root, rep, arm, t, seconds, *, parity=True):
    return {
        "root": root, "repeat": rep, "arm": arm, "chosen": arm, "threads": 2,
        "steps": 32, "isa": "auto", "status": "complete", "parity": parity,
        "output_sha256": "x" if parity else "bad", "reference_sha256": "x",
        "bucket": "short", "total_s": seconds, "timing": {"mid_s": t},
    }


def test_bracket_interpolation_and_failure():
    left = row("a", 0, "ordinary", 0, 2) | {"anchor_index": 0}
    right = row("a", 0, "ordinary", 2, 8) | {"anchor_index": 1}
    trial = row("a", 0, "long_adaptive", 1, 2)
    data = interpolate(left, right, trial)
    assert data["baseline_s"] == pytest.approx(4)
    assert data["drift_warning"] and data["anchor_spread"] == 4
    with pytest.raises(ValueError, match="custody"):
        interpolate(left, right | {"root": "b"}, trial)
    with pytest.raises(ValueError, match="bracketed"):
        interpolate(left, right, trial | {"timing": {"mid_s": 3}})
    with pytest.raises(ValueError, match="invalid ordinary"):
        interpolate(left | {"parity": False}, right, trial)


def test_bracket_group_persists_and_denominators():
    cells, anchors, brackets = [], [], []
    i = 0

    def run(arm):
        nonlocal i
        i += 1
        return row("a", 0, arm, i, 2. if arm == "ordinary" else 1.)

    result = bracket_group(
        ["ordinary", "long_adaptive", "host_gate"], run, cells.append, anchors.append, brackets.append, stride=2)
    assert len(result) == len(cells) == len(brackets) == 3
    assert len(anchors) == 3
    summary = anchor_summary(result, dict.fromkeys(("ordinary", "long_adaptive", "host_gate"), 1))
    assert summary["host_gate"]["estimated_speedup"] == 2
    assert not anchor_summary(result[:-1], {"host_gate": 1})["host_gate"]["eligible"]

    def fail(arm):
        return row("a", 0, arm, 1, 2., parity=False)

    saved = []
    with pytest.raises(RuntimeError, match="anchor failed"):
        bracket_group(["ordinary"], fail, cells.append, saved.append, brackets.append)
    assert len(saved) == 1


def test_balanced_roots_and_conservative_routing():
    roots = [{"root": str(i)} for i in range(8)]
    schedule = list(groups(roots, 2, random.Random(21), balanced=True))
    assert schedule == list(groups(roots, 2, random.Random(21), balanced=True))
    assert {r["root"] for r, rep in schedule if rep == 0} == {r["root"] for r in roots}
    assert [rep for _, rep in schedule] == [0]*8+[1]*8
    rows = []
    for i in range(4):
        rows.extend([
            row(str(i), 0, "ordinary", 1, 2.) | {"bracket": {"baseline_s": 1.}},
            row(str(i), 0, "long_adaptive", 2, 1.) | {"bracket": {"baseline_s": .95}},
        ])
    assert fit_route(rows, ["long_adaptive"])[0]["short"] == "long_adaptive"
    route, detail = fit_route(rows, ["long_adaptive"], anchored=True)
    assert route["short"] == "ordinary"
    assert detail["short"]["raw_lower_95"]["long_adaptive"] == 2.
    assert detail["short"]["anchored_lower_95"]["long_adaptive"] == pytest.approx(.95)
