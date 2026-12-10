from __future__ import annotations

import json
from pathlib import Path

import pytest

from datagoblin.goblinbench_v5.engine import Budget, Episode, evaluate, replay
from datagoblin.goblinbench_v5.fixtures import REPAIRS, run_fixture
from datagoblin.goblinbench_v5.tasks import FAMILIES, SOURCE_CONTEXT, SPLITS, make_task, oracle, source_digest
from datagoblin.goblinbench_v5.worker import validate


@pytest.mark.parametrize("family", FAMILIES)
def test_reference_workflows_are_executed_and_replay(family: str, tmp_path: Path) -> None:
    episode = run_fixture(family, 31, "dev", tmp_path / family)
    assert episode.score()["task_success"]
    assert episode.score()["controller_kind"] == "scripted_fixture"
    assert episode.score()["private_checks"] == {"passed": 16, "total": 16, "status": "executed"}
    assert replay(tmp_path / family)["replayed"]


def test_root_membership_cannot_be_changed_by_split_label() -> None:
    groups = {
        split: {make_task(family, seed, split).root_id for family in FAMILIES for seed in range(10)} for split in SPLITS
    }
    for split, roots in groups.items():
        assert all(not roots & other for name, other in groups.items() if name != split)


def _report(episode: Episode, verdict: str = "verified") -> dict:
    return {
        "check_id": episode.checks[-1]["check_id"],
        "source_sha256": source_digest(episode.files["candidate.py"]),
        "verdict": verdict,
        "findings": "Results are bound to the executed candidate.",
        "limitations": ["public_procedural_workflow"],
        "source_url": SOURCE_CONTEXT[episode.task.family]["url"],
    }


def test_public_case_memorization_cannot_pass_private_checks() -> None:
    task = make_task("root_statistics", 13, "dev")
    episode = Episode(task)
    for path in ("README.md", "candidate.py"):
        episode.call("read_file", {"path": path})
    episode.call("run_checks")
    source = "def solve(data):\n"
    for case in task.public_cases:
        source += f"    if data == {case!r}:\n        return {oracle(task.family, case)!r}\n"
    source += "    return None\n"
    episode.call("write_file", {"path": "candidate.py", "content": source})
    check = episode.call("run_checks")
    assert check["passed"] == check["total"]
    answer = episode.call("submit_report", _report(episode))
    assert answer["accepted"] and "private_checks" not in answer
    assert episode.score()["workflow_complete"] and not episode.score()["task_success"]


def test_stale_source_and_false_success_are_rejected() -> None:
    episode = Episode(make_task("checkpoint_identity", 1, "dev"))
    episode.call("run_checks")
    assert "error" in episode.call("submit_report", _report(episode))
    episode.call("write_file", {"path": "candidate.py", "content": REPAIRS[episode.task.family]})
    assert episode.call("submit_report", _report(episode))["error"] == "stale_source_check"
    episode.call("run_checks")
    assert episode.call("submit_report", _report(episode))["accepted"]
    assert not episode.score()["workflow_complete"]  # Required research context was never read.
    assert episode.score()["failed_checks_retained"] == 1


def test_negative_report_is_kept_without_success_credit() -> None:
    episode = Episode(make_task("checkpoint_identity", 1, "dev"))
    episode.call("run_checks")
    assert episode.call("submit_report", _report(episode, "partial"))["accepted"]
    assert episode.score()["report_accepted"] and not episode.score()["task_success"]


@pytest.mark.parametrize(
    "source",
    [
        "import os\ndef solve(data):\n    return 1\n",
        "def solve(data):\n    return data.__class__\n",
        "def solve(data):\n    return open('/etc/passwd')\n",
        "def solve(data):\n    while True:\n        pass\n",
        "def solve(data):\n    return solve(data)\n",
        "def solve(data):\n    sum = 2\n    return sum\n",
    ],
)
def test_worker_rejects_system_access_and_unbounded_language(source: str) -> None:
    with pytest.raises(ValueError):
        validate(source)


def test_worker_resource_limit_stops_large_allocations() -> None:
    result = evaluate("def solve(data):\n    return [0] * 1000000000\n", "root_statistics", [[]])
    assert result["passed"] == 0 and result["wall_seconds"] < 6


def test_private_files_tests_and_budget_are_environment_owned() -> None:
    episode = Episode(make_task("lora_update", 0, "dev"), budget=Budget(tool_calls=3))
    assert episode.call("read_file", {"path": "../tasks.py"})["error"] == "public_file_only"
    assert episode.call("write_file", {"path": "public_cases.json", "content": "[]"})["error"] == "candidate_only"
    episode.call("list_files")
    assert episode.call("run_checks")["error"] == "budget_exhausted"
    assert not episode.finish()["task_success"]


def test_replay_rejects_forged_scores_and_mutated_actions(tmp_path: Path) -> None:
    directory = tmp_path / "run"
    run_fixture("split_custody", 4, "train", directory)
    path = directory / "score.json"
    score = json.loads(path.read_text())
    score["failed_calls"] = 999
    path.write_text(json.dumps(score))
    with pytest.raises(ValueError, match="score_mismatch"):
        replay(directory)
    score["failed_calls"] = 0
    path.write_text(json.dumps(score))
    trace = directory / "trace.jsonl"
    rows = [json.loads(x) for x in trace.read_text().splitlines()]
    rows[0]["arguments"]["path"] = "candidate.py"
    trace.write_text("\n".join(json.dumps(x) for x in rows) + "\n")
    with pytest.raises(ValueError, match="trace_hash_mismatch"):
        replay(directory)


def test_empty_failed_episode_is_replayable_and_closed(tmp_path: Path) -> None:
    episode = Episode(make_task("lora_update", 0, "dev"), out=tmp_path / "empty")
    episode.terminal_reason = "provider_error"
    episode.finish()
    assert replay(tmp_path / "empty")["replayed"]
    assert episode.call("list_files")["error"] == "episode_closed"


def test_unusual_numeric_outputs_and_malformed_actions_are_recorded(tmp_path: Path) -> None:
    result = evaluate(
        "def solve(data):\n    return int('9' * 4000)\n",
        "budget_allocation",
        [{"budget": 1, "items": [{"cost": 1, "value": 1}]}],
    )
    assert result["passed"] == 0
    episode = Episode(make_task("lora_update", 0, "dev"), out=tmp_path / "invalid")
    assert "error" in episode.call("list_files", float("nan"))
    assert "error" in episode.call("list_files", [])
    assert "error" in episode.call("write_file", {"path": "candidate.py", "content": "\ud800"})
    assert len(episode.trace) == 3
    episode.finish()
    assert replay(tmp_path / "invalid")["replayed"]


def test_gdk_offline_recipes_use_the_existing_research_lane(tmp_path: Path) -> None:
    from datagoblin.hillclimb.lanes import Registry
    from datagoblin.hillclimb.service import Service

    registry = Registry.load()
    expected = {"gb5_stage", "gb5_selfcheck", "gb5_replay", "gb5_export"}
    assert expected <= set(registry.lanes["research_loop"].recipes)
    assert all(registry.recipes[name].tier == "offline" for name in expected)
    assert all(not registry.recipes[name].produces for name in expected)
    service = Service(root=Path(__file__).resolve().parents[2], state_dir=tmp_path / "state", max_tier="offline")
    move = service.call(
        "propose_move", {"lane": "research_loop", "hypothesis": "Check GB5 staging.", "plan": ["gb5_stage"]}
    )
    run = service.call(
        "run_recipe",
        {"move_id": move["move_id"], "recipe": "gb5_stage", "params": {"split": "dev", "roots_per_family": 1}},
    )
    assert run["status"] == "ok", run["stderr_tail"]
    manifest = json.loads((Path(run["out_dir"]) / "manifest.json").read_text())
    assert manifest["root_count"] == 8
    assert not run["produces_lane_metric"]
