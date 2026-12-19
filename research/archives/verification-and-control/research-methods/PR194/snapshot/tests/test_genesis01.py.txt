"""Offline qualification; fake provider is an oracle, never model evidence."""
import json

import pytest

from Agonist import genesis01 as g


def test_fixture():
    assert g.fixture() == {"status": "fixture_pass", "unique_roots": 384, "provider_calls": 0}


def solve(problem):
    x = problem["start"]
    trace = []
    if "operations" in problem:
        for a, b in problem["operations"]:
            x = (a * x + b) % problem["modulus"]
            trace.append(x)
    else:
        for _ in range(problem["steps"]):
            x = problem["next"][x]
            trace.append(x)
    return {"answer": x, "certificate": trace}


class FakeProvider:
    def __init__(self):
        self.fits = {}
        self.calls = []

    def fit(self, arm, rows):
        assert arm not in self.fits
        self.fits[arm] = rows
        return arm

    def sample(self, key, prompt, effort, cap, snapshot=None):
        self.calls.append((key, effort, cap, snapshot))
        obj = json.loads(prompt)
        if "problem" in obj:
            answer = solve(obj["problem"])
        elif "tracked_keys" in obj:
            assert set(obj) == {"tracked_keys", "events", "instruction"}
            state = {k: v for k, v in obj["events"] if k in obj["tracked_keys"]}
            answer = {"state": state}
        else:
            state = obj["state"] if "state" in obj else dict(obj["events"])
            answer = {"answer": state.get(obj["query"])}
        return {"object": answer, "input_tokens": len(prompt),
                "output_tokens": len(json.dumps(answer)), "clean": True}


def test_reason_matrix():
    p = FakeProvider()
    result = g.run_reason(p, 8, 8)
    assert result["status"] == "complete"
    assert len(result["records"]) == 4 * 2 * 8
    assert len(p.calls) == 8 + 64
    assert all(r["correct"] for r in result["records"])
    direct, cert = p.fits["teacher_direct"], p.fits["same_root_certificate"]
    assert len(direct) == len(cert) == len(p.fits["random_oracle_direct"]) == 8
    assert [row[0] for row in direct] == [row[0] for row in cert]
    assert all(set(json.loads(row[1]["content"])) == {"answer"} for row in direct)
    assert all(set(json.loads(row[1]["content"])) == {"answer", "certificate"} for row in cert)
    assert set(result["selected_roots"]).isdisjoint(r["root"] for r in result["records"])


def test_memory_matrix():
    p = FakeProvider()
    result = g.run_memory(p, 8, 8)
    assert len(result["records"]) == 5 * 8
    assert len(p.calls) == 7 * 8
    assert set(p.fits) == {"memory"}
    for row in result["records"]:
        assert row["correct"] == (row["arm"] != "suffix")
    for key, effort, cap, snapshot in p.calls:
        if key.startswith("read:"):
            assert (effort, cap, snapshot) == (g.LOW, 256, None)


def test_reject_bad_labels_and_heldout_sft():
    task = g.reasoning("dev", 0)
    assert g.grade_reason(task, solve(task["public"]), True)
    assert not g.grade_reason(task, {"answer": True})
    assert not g.grade_reason(task, {"answer": task["answer"], "certificate": []}, True)
    with pytest.raises(ValueError, match="train roots"):
        g.sft_row(task, g.reason_prompt(task), {"answer": task["answer"]})
    m = g.memory("dev", 0)
    assert g.normalize_memory(m, {"state": {"invented": 12345, m["keys"][0]: True}}) == {}


def test_teacher_failure_stops_before_training():
    class Failing(FakeProvider):
        def sample(self, *args, **kwargs):
            return {"object": None, "output_tokens": 1}
    p = Failing()
    result = g.run_reason(p, 8, 8)
    assert result["status"] == "insufficient_verified_teacher_rows"
    assert p.fits == {}
