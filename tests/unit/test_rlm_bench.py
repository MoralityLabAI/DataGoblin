from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from datagoblin.hillclimb import Registry, bench, rlm_bench
from datagoblin.hillclimb.curate import curate
from datagoblin.hillclimb.ledger import canonical

Row = dict[str, Any]


def receipt(answer: str, *, child: bool = True) -> Row:
    nodes = [{"id": 0, "failed_cells": 0, "error": None, "messages": [{"role": "assistant", "content": answer}]}]
    if child:
        nodes.append({"id": 1, "failed_cells": 0, "error": None, "messages": [{"content": "private reply"}]})
    return {"answer": answer, "nodes": nodes, "error": None, "model": "driver", "children": int(child), "tools": []}


def test_grade_requires_clean_execution_and_strict_actions() -> None:
    gold = [{"type": "next_lane", "gold": {"eligible": ["a", "b"]}},
            {"type": "proposal_legality", "gold": {"reason": "ok", "legal": True}}]
    answer = '{"0":{"lane":"b"},"1":{"legal":true,"reason":"ok"}}'
    assert rlm_bench.grade(gold, receipt(answer))["reward"] == 1
    assert rlm_bench.grade(gold, receipt(answer.replace("true", "1")))["reward"] == 0.5
    assert rlm_bench.grade(gold, receipt(answer.replace('"b"', '"b","extra":0')))["reward"] == 0.5
    for malformed in ("", "null", "[]", '{"0":{},"0":' + answer[5:], '{"0":{"lane":"a"}}'):
        assert not rlm_bench.grade(gold, receipt(malformed))["valid_format"]
    failed = receipt(answer)
    failed["nodes"][1]["failed_cells"] = 1
    score = rlm_bench.grade(gold, failed)
    assert score["correct"] == [True, True] and score["reward"] == 0 and not score["clean"]
    failed["nodes"].pop()
    assert not rlm_bench.grade(gold, failed)["clean"]
    assert rlm_bench.grade(gold, {"error": "timeout"})["reward"] == 0


@pytest.mark.parametrize(("split", "fixture"), [("train", False), ("dev", False), ("test", False), ("train", True)])
def test_paired_rollouts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, split: str, fixture: bool) -> None:
    tasks, gold = bench.make_tasks(split, 0, 3, Registry.load())
    target = canonical({str(i): bench.target_for(g["type"], g["gold"]) for i, g in enumerate(gold)})
    calls: list[str] = []
    observed = set()

    def mock_invoke(_: Any, prompt: str, path: Path, arm: str) -> Row:
        text = path.read_text(encoding="utf-8")
        observed.add((prompt, text))
        assert "gold" not in text and "view_sha256" not in text and "task_id" not in text
        assert [json.loads(line)["view"] for line in text.splitlines()] == [t["view"] for t in tasks]
        correct = arm == "recursive" and arm not in calls
        calls.append(arm)
        return receipt(target if correct else "{}", child=arm == "recursive")

    monkeypatch.setattr(rlm_bench, "invoke", mock_invoke)
    out = tmp_path / "paired"
    args = rlm_bench.parser().parse_args([
        "--binary", "unused", "--base-url", "http://127.0.0.1:1/v1", "--model", "test-driver",
        "--split", split, "--width", "3", "--groups", "1", "--samples", "2", "--out", str(out),
        *(["--fixture"] if fixture else []),
    ])
    summary = rlm_bench.compare(args)
    assert len(observed) == 1 and len(calls) == 6
    assert summary["recursive_vs_direct"] == {"wins": 1, "ties": 1, "losses": 0}
    assert summary["arms"]["recursive"]["mean_reward"] == 0.5
    log = [json.loads(line) for line in (out / "rollouts.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["centered_reward"] for r in log if r["arm"] == "recursive"] == [0.5, -0.5]
    assert len({r["root"] for r in log}) == 1
    candidates = out / "candidates.jsonl"
    if split == "train" and not fixture:
        row = json.loads(candidates.read_text(encoding="utf-8"))
        assert summary["candidates"] == 1 and row["root"] == log[0]["root"]
        assert not row["training_ready"] and "private reply" not in str(row["messages"])
        assert curate([candidates], tmp_path / "checked")["admitted"]["rows"] == 1
    else:
        assert summary["candidates"] == 0 and not candidates.exists()
    with pytest.raises(FileExistsError):
        rlm_bench.compare(args)


def test_reminders_are_opt_in_and_limited_to_train(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prompts: list[str] = []

    def mock_invoke(_: Any, prompt: str, path: Path, arm: str) -> Row:
        prompts.append(prompt)
        return receipt("untrusted free text", child=arm == "recursive")

    monkeypatch.setattr(rlm_bench, "invoke", mock_invoke)
    train = tmp_path / "train"
    args = rlm_bench.parser().parse_args([
        "--binary", "unused", "--base-url", "http://127.0.0.1:1/v1", "--model", "driver",
        "--split", "train", "--groups", "2", "--width", "1", "--out", str(train),
    ])
    before = rlm_bench.compare(args)
    assert before["missed_groups"] == {"format": [0, 1]} and not before["applied_lessons"]
    assert all("Review checklist" not in prompt for prompt in prompts)
    args.split = "dev"
    args.lessons_from = train
    args.out = tmp_path / "dev"
    prompts.clear()
    after = rlm_bench.compare(args)
    assert after["applied_lessons"] == ["format"] and not after["missed_groups"]
    assert all("Review checklist" in p and "untrusted free text" not in p for p in prompts)
    registry = Registry.load()
    with pytest.raises(ValueError, match="train run"):
        rlm_bench.lessons(args.out, args.model, registry)
    with pytest.raises(ValueError, match="train run"):
        rlm_bench.lessons(train, "different-model", registry)
    (train / "rollouts.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="train run"):
        rlm_bench.lessons(train, args.model, registry)
