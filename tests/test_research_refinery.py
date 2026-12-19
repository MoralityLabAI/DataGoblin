import itertools
import json
import sys

import pytest

from datagoblin.datasets import research_refinery as refinery

TARGET = "a" * 40
STALE = "b" * 40


def record(i=1, root=1, **updates):
    value = {
        "approved": True,
        "root": f"{root:064x}",
        "receipt": f"{i:064x}",
        "target": TARGET,
        "remote": TARGET,
        "check": TARGET,
        "status": "passed",
        "proposed": "report_partial",
    }
    value.update(updates)
    return value


def test_complete_truth_table():
    # Independent explicit oracle for every reachable normalized state.
    outcomes = {
        (None, None): ("verify_remote",),
        (None, STALE): ("verify_remote",) * 3,
        (None, TARGET): ("verify_remote",) * 3,
        (STALE, None): ("verify_remote",),
        (STALE, STALE): ("verify_remote",) * 3,
        (STALE, TARGET): ("verify_remote",) * 3,
        (TARGET, None): ("run_checks",),
        (TARGET, STALE): ("run_checks",) * 3,
        (TARGET, TARGET): ("report_pending", "repair_checks", "report_pass"),
    }
    comparisons = 0
    for remote, check in itertools.product((None, STALE, TARGET), repeat=2):
        statuses = ("missing",) if check is None else ("pending", "failed", "passed")
        for status, expected in zip(statuses, outcomes[(remote, check)], strict=True):
            view = record(remote=remote, check=check, status=status)
            refinery.validate(view)
            assert refinery.expected_action(view) == expected
            for action in refinery.ACTIONS:
                score = 1 if action == expected else 0 if action == "report_partial" else -1
                assert refinery.reward(view, action) == score
                comparisons += 1
    assert comparisons == 126


@pytest.mark.parametrize(
    "updates",
    [
        {"approved": False},
        {"raw_transcript": "private"},
        {"target": "abc"},
        {"remote": "invalid"},
        {"status": "passed", "check": None},
        {"status": "missing"},
        {"receipt": "invalid"},
        {"proposed": "fabricated action"},
    ],
)
def test_reject_unapproved_or_malformed(updates):
    with pytest.raises(ValueError):
        refinery.compile_records([record(**updates)])


def test_split_and_no_outcome_in_observation():
    rows = [
        record(1, 1),
        record(2, 1, status="pending"),
        record(3, 5, status="failed"),
        record(4, 5, remote=STALE, proposed="verify_remote"),
    ]
    compiled = refinery.compile_records(rows)
    assert compiled == refinery.compile_records(list(reversed(rows)))
    assert len(compiled["tasks.train"]) == len(compiled["tasks.dev"]) == 2
    assert len(compiled["preferences.train"]) == 2
    assert len(compiled["preferences.dev"]) == 1
    for split in ("train", "dev"):
        for task in compiled[f"tasks.{split}"]:
            assert set(task) == {"schema", "task_id", "observation", "actions"}
            assert set(task["observation"]) == {"target", "remote", "check", "status"}
        assert {r["task_id"] for r in compiled[f"labels.{split}"]} == {
            r["task_id"] for r in compiled[f"tasks.{split}"]
        }


def test_duplicate_receipt_and_cross_split_duplicate_view():
    with pytest.raises(ValueError, match="duplicate receipt"):
        refinery.compile_records([record(), record()])
    with pytest.raises(ValueError, match="crosses root split"):
        refinery.compile_records([record(1, 1), record(2, 5)])


def test_cli_deterministic(tmp_path, monkeypatch):
    input_path = tmp_path / "input.jsonl"
    input_path.write_text(json.dumps(record()) + "\n", encoding="utf-8")
    for name in ("one", "two"):
        monkeypatch.setattr(
            sys, "argv", ["refinery", "--input", str(input_path), "--out", str(tmp_path / name)]
        )
        refinery.main()
    for path in (tmp_path / "one").iterdir():
        assert path.read_bytes() == (tmp_path / "two" / path.name).read_bytes()
    manifest = json.loads((tmp_path / "one" / "manifest.json").read_text())
    assert manifest["admission"] == "development_only"
    assert manifest["files"]["tasks.train.jsonl"]["rows"] == 1
