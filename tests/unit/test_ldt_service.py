"""Tests use exposed, tiny fixtures. These are not confirmation roots."""
import io
import itertools
import json
import sqlite3

import pytest

from datagoblin.ldt.server import Service, handle, serve
from datagoblin.ldt.service import Investigation

TEACHER = {"T": [[0, 1], [1, 0]], "Y": [0, 1], "start": 0}
COVER = {"representatives": [[], [1]], "suffixes": [[]]}


def config(**overrides):
    return {"task_id": "smoke-parity", "version": "v1", "split": "train", "teacher": TEACHER,
            "state_bound": 2, "alphabet": 2, **overrides}


def complete(inv):
    inv.query([[], [1], [0], [1, 0], [1, 1]])
    return inv.submit_cover(**COVER)


def test_public_and_atomic_budget(tmp_path):
    inv = Investigation(config(query_budget=2, symbol_budget=1), tmp_path)
    status = inv.status()
    assert "teacher" not in status and "binding" not in status and status["proposal"] is None
    assert inv.query([[], []])["queries"] == 1
    with pytest.raises(ValueError, match="budget"):
        inv.query([[0], [1]])
    assert inv.status()["queries"] == 1
    with pytest.raises(ValueError):
        inv.query([[True]])
    inv.query([[1]])
    assert inv.status()["symbols"] == 1


def test_partial_and_full(tmp_path):
    inv = Investigation(config(), tmp_path)
    assert not inv.certify_partial(**COVER)["verified"]
    inv.query([[], [1]])
    p = inv.certify_partial(**COVER)
    assert p["verified"] and p["known_cells"] == 1
    assert inv.execute([[0]])["rows"][0]["output"] is None
    assert inv.execute([[1]])["rows"][0]["output"] == 1
    assert inv.cover_plan(**COVER)["words"]
    assert not inv.submit_cover(**COVER)["verified"]
    inv.query([[0], [1, 0], [1, 1]])
    result = inv.submit_cover(**COVER)
    assert result["verified"] and result["memory"]["saved"]
    for n in range(5):
        for w in itertools.product(range(2), repeat=n):
            assert inv.execute([list(w)])["rows"][0]["output"] == sum(w) % 2
    with pytest.raises(ValueError):
        inv.query([[]])


def test_conformance_planner_and_counterexample(tmp_path):
    inv = Investigation(config(), tmp_path)
    wrong = {"T": [[0, 0]], "Y": [0], "start": 0}
    inv.query([[1]])
    assert inv.plan(wrong)["status"] == "counterexample"
    assert not inv.submit_conformance(TEACHER)["verified"]
    while (p := inv.plan(TEACHER))["status"] == "needs_evidence":
        inv.query(p["words"])
    assert p["status"] == "ready"
    assert inv.submit_conformance(TEACHER)["verified"]


def test_replay_and_invalidation(tmp_path):
    assert complete(Investigation(config(), tmp_path))["verified"]
    fresh = Investigation(config(), tmp_path)
    assert fresh.reuse()["reused"] and fresh.status()["queries"] == 0
    assert fresh.metrics["replay_queries"] == 5
    assert not Investigation(config(version="v2"), tmp_path).reuse()["verified"]
    other = {"T": [[0, 1], [1, 0]], "Y": [1, 0], "start": 0}
    assert not Investigation(config(teacher=other), tmp_path).reuse()["verified"]
    assert not Investigation(config(split="dev"), tmp_path).reuse()["verified"]
    with sqlite3.connect(tmp_path / "skills.sqlite3") as db:
        packet = json.loads(db.execute("SELECT packet FROM skills").fetchone()[0])
        packet["ledger"][0][1] ^= 1
        db.execute("UPDATE skills SET packet=?", (json.dumps(packet),))
    with pytest.raises(ValueError, match="replay"):
        Investigation(config(), tmp_path).reuse()


def test_mcp_and_readonly(tmp_path):
    path = tmp_path / "read-only"
    service = Service(Investigation(config(), path, read_only=True))
    assert {t["name"] for t in service.tools()} == {"ldt_status", "ldt_evidence"}
    assert not path.exists()
    response = handle(service, {"id": 1, "method": "tools/call", "params": {
        "name": "ldt_query", "arguments": {"words": [[]]}}})
    assert response["result"]["isError"]
    assert not path.exists()
    inv = Investigation(config(tool_budget=1), tmp_path / "rw")
    worker = Service(inv)
    with pytest.raises(ValueError):
        worker.call("ldt_query", {"words": [[]], "teacher": TEACHER})
    assert worker.call("ldt_query", {"words": [[]]})["queries"] == 1
    with pytest.raises(ValueError, match="budget"):
        worker.call("ldt_query", {"words": [[1]]})
    data = io.BytesIO(b'{"id":1,"method":"initialize"}\n{"id":2,"method":"tools/list"}\n')
    output = io.BytesIO()
    serve(worker, data, output)
    frames = [json.loads(x) for x in output.getvalue().splitlines()]
    assert frames[0]["result"]["serverInfo"]["name"] == "datagoblin-ldt"
    assert any(t["name"] == "ldt_submit_cover" for t in frames[1]["result"]["tools"])


def test_bad_contract_and_abstention(tmp_path):
    with pytest.raises(ValueError):
        Investigation(config(split="test"), tmp_path)
    with pytest.raises(ValueError):
        Investigation(config(state_bound=1), tmp_path)
    inv = Investigation(config(), tmp_path)
    with pytest.raises(ValueError):
        inv.execute([[]])
    assert not inv.abstain()["verified"]
    with pytest.raises(ValueError):
        inv.reuse()


def test_stdio_worker(tmp_path):
    import subprocess
    import sys

    cfg = tmp_path / "private.json"
    cfg.write_text(json.dumps(config()), encoding="utf-8")
    frames = [
        {"id": 1, "method": "initialize"},
        {"id": 2, "method": "tools/list"},
        {"id": 3, "method": "tools/call", "params": {"name": "ldt_query", "arguments": {
            "words": [[], [1], [0], [1, 0], [1, 1]]}}},
        {"id": 4, "method": "tools/call", "params": {"name": "ldt_submit_cover", "arguments": COVER}},
        {"id": 5, "method": "tools/call", "params": {"name": "ldt_execute", "arguments": {"words": [[1, 1]]}}},
    ]
    proc = subprocess.run([sys.executable, "-m", "datagoblin.ldt.server", "--config", str(cfg),
                           "--state-dir", str(tmp_path / "state")], input="\n".join(map(json.dumps, frames)) + "\n",
                          text=True, capture_output=True, timeout=10, check=True)
    replies = [json.loads(x) for x in proc.stdout.splitlines()]
    assert len(replies) == 5
    assert replies[3]["result"]["structuredContent"]["verified"]
    assert replies[4]["result"]["structuredContent"]["rows"][0]["output"] == 0
