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


def run_planner(inv):
    """Drive only the public planner and ledger interface, never the teacher."""
    service = Service(inv)
    for _ in range(128):
        before = (len(inv.ledger), inv.symbols)
        plan = service.call("ldt_learn_plan", {"limit": 16})
        assert (len(inv.ledger), inv.symbols) == before
        if plan["status"] == "needs_evidence":
            assert plan["words"] and len(plan["words"]) <= 16
            service.call("ldt_query", {"words": plan["words"]})
        elif plan["status"] == "ready":
            if plan["proof_type"] == "cover":
                return service.call("ldt_submit_cover", {
                    "representatives": plan["representatives"], "suffixes": plan["suffixes"],
                })
            return service.call("ldt_submit_conformance", {"hyp": plan["hypothesis"]})
        else:
            return service.call("ldt_abstain", {})
    raise AssertionError("planner exceeded test loop limit")


def test_planner_learns_without_proposal(tmp_path):
    inv = Investigation(config(), tmp_path)
    assert run_planner(inv)["verified"]
    assert inv.metrics["planner_calls"] > 0 and inv.metrics["planner_ns"] > 0
    assert inv.execute([[1, 0, 1], [1]])["rows"] == [
        {"word": [1, 0, 1], "certified": True, "output": 0},
        {"word": [1], "certified": True, "output": 1},
    ]


def test_planner_refines_and_handles_loose_bound(tmp_path):
    # Three-state cyclic teacher; adjacent states initially have identical
    # labels. With a bound of four, a full cover is impossible.
    teacher = {"T": [[1, 0], [2, 1], [0, 2]], "Y": [0, 0, 1], "start": 0}
    inv = Investigation(config(teacher=teacher, state_bound=4), tmp_path)
    result = run_planner(inv)
    assert result["verified"] and result["proof_type"] == "conformance"
    assert len(result["compiled"]["Y"]) == 3


def test_planner_budget_and_public_evidence_only(tmp_path):
    inv = Investigation(config(query_budget=1, symbol_budget=1), tmp_path / "a")
    other = {"T": [[1, 0], [0, 1]], "Y": [0, 1], "start": 0}
    other_inv = Investigation(config(teacher=other, query_budget=1, symbol_budget=1), tmp_path / "b")
    assert inv.learn_plan() == other_inv.learn_plan()
    inv.query([[]])
    other_inv.query([[]])
    assert inv.learn_plan() == other_inv.learn_plan()
    assert inv.learn_plan()["status"] == "budget_exhausted"
    assert not run_planner(inv)["verified"]


def test_planner_deterministic_generated_controls(tmp_path):
    import random

    for seed in range(32):
        rng = random.Random(seed)
        n = 2 + seed % 3
        alphabet = 2 + seed % 2
        teacher = {"T": [[rng.randrange(n) for _ in range(alphabet)] for _ in range(n)],
                   "Y": [rng.randrange(2) for _ in range(n)], "start": rng.randrange(n)}
        inv = Investigation(config(teacher=teacher, state_bound=n, alphabet=alphabet,
                                   query_budget=1024), tmp_path / str(seed))
        assert run_planner(inv)["verified"], seed


def run_portfolio(inv, strategy="repair"):
    worker = Service(inv)
    for _ in range(128):
        before = (len(inv.ledger), inv.symbols)
        plan = worker.call("ldt_portfolio_plan", {"strategy": strategy, "limit": 16})
        assert (len(inv.ledger), inv.symbols) == before
        if plan["status"] == "needs_evidence":
            assert plan["words"]
            worker.call("ldt_query", {"words": plan["words"]})
        elif plan["status"] == "ready":
            if plan["proof_type"] == "cover":
                return worker.call("ldt_submit_cover", {"representatives": plan["representatives"],
                                                        "suffixes": plan["suffixes"]})
            return worker.call("ldt_submit_conformance", {"hyp": plan["hypothesis"]})
        else:
            return worker.call("ldt_abstain", {})
    raise AssertionError("portfolio loop limit")


def test_portfolio_repairs_proposal(tmp_path):
    proposal = {"T": [[1, 1], [1, 0]], "Y": [0, 1], "start": 0}
    inv = Investigation(config(proposal=proposal), tmp_path)
    assert inv.portfolio_plan()["route"] == "repair"
    assert run_portfolio(inv)["verified"]
    assert inv.execute([[0], [1], [1, 1]])["rows"] == [
        {"word": [0], "certified": True, "output": 0},
        {"word": [1], "certified": True, "output": 1},
        {"word": [1, 1], "certified": True, "output": 0},
    ]


def test_portfolio_evidence_isolation_and_fallback(tmp_path):
    inv = Investigation(config(proposal=TEACHER), tmp_path / "a")
    other = {"T": [[0, 1], [0, 0]], "Y": [0, 1], "start": 0}
    b = Investigation(config(teacher=other, proposal=TEACHER), tmp_path / "b")
    assert inv.portfolio_plan() == b.portfolio_plan()
    assert run_portfolio(b)["verified"]
    constant = {"T": [[0, 0]], "Y": [0], "start": 0}
    c = Investigation(config(proposal=constant), tmp_path / "c")
    assert run_portfolio(c)["verified"]


def test_failed_replay_charges_shared_budget(tmp_path):
    assert complete(Investigation(config(), tmp_path))["verified"]
    with sqlite3.connect(tmp_path / "skills.sqlite3") as db:
        packet = json.loads(db.execute("SELECT packet FROM skills").fetchone()[0])
        packet["ledger"][-1][1] ^= 1
        db.execute("UPDATE skills SET packet=?", (json.dumps(packet),))
    fresh = Investigation(config(query_budget=6), tmp_path)
    fresh.query([[1]])
    with pytest.raises(ValueError, match="replay"):
        fresh.reuse()
    assert fresh.status()["remaining_queries"] == 0
    assert fresh.metrics["replay_queries"] == 5
    assert fresh.metrics["replay_symbols"] == 6
    assert fresh.metrics["replay_ns"] > 0
    with pytest.raises(ValueError, match="already attempted"):
        fresh.reuse()
    with pytest.raises(ValueError, match="budget"):
        fresh.query([[0]])


def test_replay_reservation_before_oracle(tmp_path):
    assert complete(Investigation(config(), tmp_path))["verified"]
    inv = Investigation(config(query_budget=5), tmp_path)
    inv.query([[0]])
    with pytest.raises(ValueError, match="limit"):
        inv.reuse()
    assert inv.metrics["replay_queries"] == 0
    assert inv.status()["remaining_queries"] == 4
    assert inv.metrics["replay_ns"] > 0
