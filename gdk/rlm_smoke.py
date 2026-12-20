"""Scripted end-to-end checks of tree isolation, budgets, and paired scoring."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ci_smoke import SEEN, Endpoint, call, tool_results

from datagoblin.hillclimb import Registry, bench, rlm_bench


def cell(**kwargs: Any) -> dict[str, Any]:
    return call("cell", kwargs)


def check(binary: str, url: str, work: Path) -> None:
    data = work / "context.txt"
    data.write_text("left 3\nleft 8\nright 21\nright 34\n" + "ø" * 1700 + "tail", encoding="utf-8")

    def run(replies: list[Any], *options: str, fail: bool = False) -> dict[str, Any]:
        SEEN.clear()
        Endpoint.replies = replies.copy()
        result = subprocess.run(
            [binary, "rlm", "--base-url", url, "--model", "scripted", "--prompt", "Sum both sides",
             "--context-file", str(data), "--timeout-secs", "10", *options],
            capture_output=True, text=True, timeout=15, check=False,
        )
        assert result.returncode == int(fail), (result.stdout[-1000:], result.stderr)
        assert not Endpoint.replies, result.stdout[-1500:]
        receipt: dict[str, Any] = json.loads(result.stdout)
        assert len(SEEN) == receipt["turns"] == len(replies)
        return receipt

    direct = run(["66"], "--direct")
    assert direct["answer"] == "66" and not SEEN[0].get("tools")
    assert "right 34" in str(SEEN[0]["messages"])
    recursive = run([
        cell(contains="right", save="half"),
        cell(source="half", question="Sum the selected numbers", save="subtotal"),
        cell(), "55",
        cell(source="subtotal"), cell(contains="left"), "66",
    ], "--max-turns", "7")
    assert all([t["function"]["name"] for t in req["tools"]] == ["cell"] for req in SEEN)
    assert "right 34" not in str(SEEN[0]) and "tail" not in str(SEEN[0]["messages"][-1])
    assert "Sum both sides" not in str(SEEN[2]) and "right 34" not in str(SEEN[2])
    assert "left 3" not in str(SEEN[3]) and "right 34" in str(SEEN[3])
    observations = tool_results(SEEN[-1]["messages"])
    assert [r["text"] for r in observations] == ["right 21\nright 34", "55", "55", "left 3\nleft 8"]
    assert recursive["answer"] == direct["answer"] and recursive["children"] == 1
    assert recursive["input_tokens"] == 700 and recursive["output_tokens"] == 70
    child, root = recursive["nodes"]
    assert child["parent"] == root["id"] == 0 and child["parent_call"] == "call_2"
    assert child["depth"] == 1 and not child["failed_cells"] and not root["failed_cells"]
    pages = run([cell(start=4, save="long"), cell(source="long", offset=1700), "tail"])
    first, second = tool_results(SEEN[-1]["messages"])
    assert first["truncated"] and len(first["text"]) == 1600 and second["text"] == "tail"
    assert pages["cells"] == 2 and pages["children"] == 0
    for limit in ("--max-depth", "--max-children"):
        denied = run([cell(question="delegate"), "stopped"], limit, "0")
        assert denied["nodes"][0]["failed_cells"] == 1 and denied["children"] == 0
    bad = run([cell(save="context"), cell(source="missing"), cell(code="ignored"), "stopped"])
    assert bad["nodes"][0]["failed_cells"] == 3
    capped = run([cell(), cell()], "--max-turns", "2", fail=True)
    assert "turn limit" in capped["error"] and capped["answer"] is None
    recovered = run([cell(question="Read the first row"), cell(count=1), "66"], "--max-turns", "3")
    child, root = recovered["nodes"]
    assert "turn limit" in child["error"] and root["failed_cells"] == 1
    assert recovered["answer"] == "66" and recovered["error"] is None
    assert not rlm_bench.grade([{"type": "next_lane", "gold": {"eligible": []}}], recovered)["clean"]
    nested = run([cell(question="Check"), cell(question="Read"), cell(count=1), "3", "3", "3"],
                 "--max-depth", "2", "--max-turns", "6")
    assert [(n["id"], n["parent"], n["depth"]) for n in nested["nodes"]] == [(2, 1, 2), (1, 0, 1), (0, None, 0)]
    assert "question" not in SEEN[2]["tools"][0]["function"]["parameters"]["properties"]
    text = run(['<tool_call>{"name":"cell","arguments":{"count":1}}</tool_call>', "3"], "--tool-mode", "text")
    assert text["answer"] == "3" and text["cells"] == 1 and not SEEN[0].get("tools")
    assert "<tool_response>" in str(SEEN[1]) and "left 3" in str(SEEN[1])

    # The test endpoint deliberately knows the synthetic answer. The experiment
    # must label this as fixture evidence and refuse to export it even on train.
    _, gold = bench.make_tasks("train", 0, 2, Registry.load())
    targets = {str(i): bench.target_for(g["type"], g["gold"]) for i, g in enumerate(gold)}
    final = json.dumps(targets)
    Endpoint.replies = [
        final, cell(), final, cell(start=1, question="Check the last record"),
        cell(), json.dumps(targets["1"]), cell(count=1), final,
    ]
    out = work / "trial"
    args = rlm_bench.parser().parse_args([
        "--binary", binary, "--base-url", url, "--model", "scripted", "--split", "train", "--fixture",
        "--groups", "1", "--width", "2", "--out", str(out),
    ])
    summary = rlm_bench.compare(args)
    assert summary["fixture"] and not Endpoint.replies
    assert all(arm["mean_reward"] == 1 for arm in summary["arms"].values())
    assert [arm["turns"] for arm in summary["arms"].values()] == [1, 2, 5]
    assert summary["candidates"] == 0 and not (out / "candidates.jsonl").exists()

    # A child can return the right value after a failed cell. Root success alone
    # would admit this trace. Require the verifier to notice the child's failure.
    faulty = run([cell(start=1, question="Check the last record"), cell(source="missing"),
                  json.dumps(targets["1"]), final])
    child, root = faulty["nodes"]
    assert not root["failed_cells"] and child["failed_cells"] == 1
    assert child["error"] is None and root["error"] is None
    score = rlm_bench.grade(gold, faulty)
    assert all(score["correct"]) and not score["clean"] and score["reward"] == 0
    row = {"receipt": faulty, "split": "train", "fixture": False, "arm": "recursive", **score}
    assert rlm_bench.candidate(row) is None
    print(json.dumps({"scripted": True, "answer": recursive["answer"], "turns": recursive["turns"],
                      "cells": recursive["cells"], "children": recursive["children"],
                      "failed_child_case": score, "failed_child_exported": False}))


def main() -> None:
    Endpoint.mode = "rlm"
    with ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as server, tempfile.TemporaryDirectory() as tmp:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            check(sys.argv[1], f"http://127.0.0.1:{server.server_port}/v1", Path(tmp))
        finally:
            server.shutdown()


if __name__ == "__main__":
    main()
