"""TF-12 independent target-shift and whole-record schedule controls."""
from copy import deepcopy

import pytest

from datagoblin.training_gym.rlt_gym.tf12_native import (
    boundary_counts,
    expected_pack,
    record,
    records_for,
    whole_batches,
)


def row(root="a"):
    return {
        "root": root, "family": "graph_route", "split": "train",
        "verification": {"passed": True}, "input_ids": [2, 3, 4, 5, 6, 0],
        "labels": [-100, -100, 4, 5, 6, 0], "prompt_tokens": 2,
        "response_tokens": 4, "nonpadding_tokens": 6,
    }


def test_record_shift_and_eos():
    r = record(row(), 1)
    assert r["target_mask"] == [False, False, True, True, True, True]
    p = expected_pack([r], 8)
    assert p["input_ids"] == [2, 3, 4, 5, 6, 0, 0, 0]
    assert p["labels_at_query"] == [-100, 4, 5, 6, 0, -100, -100, -100]
    assert p["segment_ids"] == [0, 0, 0, 0, 0, 0, -1, -1]
    assert p["position_ids"] == [0, 1, 2, 3, 4, 5, 0, 0]
    assert p["nonpadding"] == 6


def test_fail_closed_record():
    for patch in (
        {"split": "calibration"},
        {"verification": {"passed": False}},
        {"labels": [2, -100, 4, 5, 6, 0]},
        {"labels": [-100, -100, -100, 5, 6, 0]},
        {"prompt_tokens": 0},
        {"response_tokens": 3},
        {"nonpadding_tokens": 7},
    ):
        with pytest.raises(ValueError):
            record({**row(), **patch}, 1)
    for i in (0, 5, True):
        with pytest.raises(ValueError):
            record(row(), i)


def test_boundary_control():
    a, b = record(row("a"), 1), record(row("b"), 1)
    rows = [a, b]
    assert boundary_counts(rows, 8) == {
        "record_cuts": 1, "lost_supervised_targets": 1, "records_cut": 1,
    }
    assert whole_batches(rows, 8) == [[a], [b]]
    packs = [expected_pack(batch, 8) for batch in whole_batches(rows, 8)]
    assert sum(p["nonpadding"] for p in packs) == 12
    assert sum(x != -100 for p in packs for x in p["labels_at_query"]) == 8
    assert boundary_counts(rows, 12)["record_cuts"] == 0
    p = expected_pack(rows, 12)
    assert p["labels_at_query"][5] == -100
    assert p["position_ids"][6] == 0
    assert p["segment_ids"][6] == 1
    with pytest.raises(ValueError):
        whole_batches(rows, 5)


def test_epoch_and_exposure_contract():
    rows = [row("a"), row("b")]
    records = records_for(rows, [[0, 1], [1, 0]])
    assert [(r["root"], r["presentation"]) for r in records] == [
        ("a", 1), ("b", 1), ("b", 2), ("a", 2),
    ]
    assert rows == [row("a"), row("b")]
    with pytest.raises(ValueError):
        records_for(rows, [[0, 0]])
    with pytest.raises(ValueError):
        records_for(rows, [[0, 1]] * 5)


def test_whole_pack_rejects_invalid_geometry():
    r = record(row(), 1)
    bad = deepcopy(r)
    bad["target_mask"][0] = True
    with pytest.raises(ValueError):
        expected_pack([bad], 8)
    with pytest.raises(ValueError):
        expected_pack([r], 5)
