"""Synthetic receipt fixtures; these do not execute Lean."""

import copy

import pytest

from datagoblin.training_gym.goedel_rlt_intake import audit, digest


def fixture():
    rev = "a" * 40
    verifier = "b" * 64
    cohort = {
        "source_revision": rev,
        "verifier_sha256": verifier,
        "rights_receipt_sha256": "c" * 64,
        "train_roots": ["root1"],
        "reserved_roots": ["held1"],
    }
    row = {
        "trajectory_id": "t1",
        "root": "root1",
        "source_revision": rev,
        "statement": "theorem example : True",
        "events": [
            {"before": "⊢ True", "candidate": "bad"},
            {"before": "⊢ True", "candidate": "trivial"},
        ],
    }
    receipts = [
        {
            "trajectory_id": "t1",
            "visit": i,
            "source_revision": rev,
            "verifier_sha256": verifier,
            "theorem_sha256": digest(row["statement"]),
            "before_sha256": digest(event["before"]),
            "candidate_sha256": digest(event["candidate"]),
            "outcome": outcome,
            "next_state": state,
        }
        for i, (event, outcome, state) in enumerate(
            zip(row["events"], ["reject", "closed"], ["⊢ True", ""], strict=True)
        )
    ]
    return row, receipts, cohort


def test_counts_are_quarantine_only():
    row, receipts, cohort = fixture()
    report = audit([row], receipts, cohort)
    assert report["counts"] == {
        "closed_trajectory_candidates": 1,
        "rejected_steps": 1,
        "repair_candidates": 1,
        "verified_transition_candidates": 1,
    }
    assert report["eligible_roots"] == 1
    assert not report["training_ready"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("candidate_sha256", "wrong"),
        ("theorem_sha256", "wrong"),
        ("source_revision", "wrong"),
        ("verifier_sha256", "wrong"),
        ("before_sha256", "wrong"),
        ("outcome", "timeout"),
        ("next_state", "still open"),
    ],
)
def test_tampered_closure(field, value):
    row, receipts, cohort = fixture()
    receipts[1][field] = value
    with pytest.raises(ValueError):
        audit([row], receipts, cohort)


def test_no_receipt_no_label():
    row, receipts, cohort = fixture()
    with pytest.raises(ValueError, match="missing independent receipt"):
        audit([row], receipts[:1], cohort)


def test_reserved_quarantine():
    row, receipts, cohort = fixture()
    row["root"] = "held1"
    report = audit([row], receipts, cohort)
    assert report["eligible_roots"] == 0
    assert report["counts"] == {"quarantined_trajectories": 1}


def test_cross_root_duplicate_rejected():
    row, receipts, cohort = fixture()
    duplicate = copy.deepcopy(row)
    duplicate.update(root="held1", trajectory_id="t2")
    with pytest.raises(ValueError, match="distinct roots"):
        audit([row, duplicate], receipts, cohort)


def test_unclosed_trajectory_does_not_supply_training_counts():
    row, receipts, cohort = fixture()
    row["events"].pop()
    report = audit([row], receipts[:1], cohort)
    assert report["counts"] == {"unclosed_trajectories": 1}


def test_duplicate_receipt_rejected():
    row, receipts, cohort = fixture()
    with pytest.raises(ValueError, match="duplicate receipt"):
        audit([row], receipts + [receipts[0]], cohort)


def test_overlap_rejected():
    row, receipts, cohort = fixture()
    cohort["reserved_roots"].append("root1")
    with pytest.raises(ValueError, match="cohort overlap"):
        audit([row], receipts, cohort)
