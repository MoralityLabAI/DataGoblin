from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pytest

from datagoblin.hillclimb import Registry, bench, rlm_bench
from datagoblin.hillclimb import posttrain as pt
from datagoblin.hillclimb.ledger import canonical


def test_router_learns_and_exposes_capacity_shift(tmp_path: Path) -> None:
    args = argparse.Namespace(command="demo", out=tmp_path / "demo", penalty=0.04)
    report = pt.experiment(args)
    assert report["simulation"] and not report["language_model_updated"]
    assert report["dev"]["workspace"]["reward"] == report["dev"]["router"]["reward"] == 1
    assert report["dev"]["router"]["calls"] < report["dev"]["workspace"]["calls"]
    assert report["capacity_shift"]["4"]["router"]["reward"] < 1
    assert report["choices"]["8"] == "direct" and report["choices"]["12"] == "workspace"
    with pytest.raises(FileExistsError):
        pt.experiment(args)
    with pytest.raises(ValueError, match="width"):
        pt.choose({}, 20)


def test_cost_and_gain_move_the_policy_in_opposite_directions() -> None:
    packet = pt.Packet(6, (0.2, 0.6, 1.0), (1, 3, 6))
    assert pt.choose(pt.fit([packet], 0), 6) == 2
    assert pt.choose(pt.fit([packet], 0.15), 6) == 1
    assert pt.choose(pt.fit([packet], 0.5), 6) == 0
    with pytest.raises(ValueError):
        pt.fit([packet], float("nan"))


def paired(out: Path, split: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _, targets = bench.make_tasks(split, 7, 2, Registry.load())
    correct = canonical({str(i): bench.target_for(t["type"], t["gold"]) for i, t in enumerate(targets)})

    def invoke(args: Any, prompt: str, path: Path, arm: str) -> dict[str, Any]:
        delegated = arm == "recursive"
        return {"schema": "datagoblin.rlm.v1", "model": "local", "direct": arm == "direct",
                "limits": {"depth": int(arm != "workspace")}, "tool_mode": "native", "error": None,
                "turns": 1 if arm == "direct" else 3, "children": int(delegated), "tools": [],
                "answer": "{}" if arm == "direct" else correct,
                "nodes": [{"id": i, "messages": [], "failed_cells": int(i == 1), "error": None}
                          for i in range(1 + int(delegated))]}

    monkeypatch.setattr(rlm_bench, "invoke", invoke)
    args = rlm_bench.parser().parse_args([
        "--binary", "unused", "--model", "local", "--base-url", "http://127.0.0.1:1/v1",
        "--seed", "7", "--groups", "1", "--samples", "2", "--width", "2", "--split", split, "--out", str(out),
    ])
    rlm_bench.compare(args)


def test_regrade_and_split_custody(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    train, dev = tmp_path / "train", tmp_path / "dev"
    paired(train, "train", monkeypatch)
    paired(dev, "dev", monkeypatch)
    args = argparse.Namespace(command="fit", train=[train], dev=[dev], penalty=0.04, out=tmp_path / "fit")
    report = pt.experiment(args)
    assert report["choices"] == {"2": "workspace"}
    assert report["dev"]["recursive"]["reward"] == 0
    policy = json.loads((args.out / "policy.json").read_text())
    assert len(policy["train_sources"]) == 1 and policy["train_sources"] != report["dev_sources"]
    assert report["policy_sha256"] == pt.digest(policy)
    with pytest.raises(ValueError, match="non-fixture"):
        pt.replay(dev, "train", set())
    used: set[str] = set()
    pt.replay(train, "train", used)
    with pytest.raises(ValueError, match="duplicate"):
        pt.replay(train, "train", used)

    log, summary = train / "rollouts.jsonl", train / "summary.json"
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    meta = json.loads(summary.read_text())
    rows[0]["reward"] = 1
    log.write_text("".join(canonical(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="intact"):
        pt.replay(train, "train", set())
    meta["rollouts_sha256"] = bench.sha256_file(log)
    summary.write_text(json.dumps(meta))
    assert pt.replay(train, "train", set())[0][0].rewards == (0, 1, 0)
    log.write_text("".join(canonical(row) + "\n" for row in rows[:-1]))
    meta["rollouts_sha256"] = bench.sha256_file(log)
    summary.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="incomplete"):
        pt.replay(train, "train", set())
    meta["fixture"] = True
    summary.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="non-fixture"):
        pt.replay(train, "train", set())
