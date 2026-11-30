"""Offline transfer and candidate-export qualification; no model calls."""
import hashlib
import json

import pytest

from Agonist import genesis01 as g1
from Agonist import genesis06 as g6
from Agonist import genesis08 as g8
from Agonist import genesis10 as g10
from Agonist.tinker_gym import Journal


def solve(p):
    if p["representation"] == "array transformations":
        x = p["start"]
        for a in p["program"]:
            x = p["tables"][a][x]
    elif p["representation"] == "labeled directed graph":
        x = p["initial_vertex"]
        for a in p["walk_labels"]:
            destinations = [v for u, label, v in p["edges"] if u == x and label == a]
            assert len(destinations) == 1
            x = destinations[0]
    else:
        x = p["initial_register"]
        for a in p["instructions"]:
            x = p["cases"][str(x)][a]
    return x


class Fake:
    def __init__(self):
        self.fits = {}
        self.calls = []

    def fit(self, arm, rows):
        self.fits[arm] = rows
        return arm

    def sample(self, key, prompt, effort, cap, snapshot=None):
        self.calls.append(key)
        return {"object": {"answer": solve(json.loads(prompt)["problem"])},
                "input_tokens": 100, "output_tokens": 10, "clean": True}


def test_transfer_equivalence_and_split():
    assert g8.fixture()["roots"] == 192
    for split in ("train", "dev", "fixture"):
        for i in range(16):
            task = g8.task_at(split, i)
            assert all(solve(g8.problem(task, d)) == task["answer"] for d in g8.DOMAINS)
    with pytest.raises(ValueError, match="train roots"):
        g8.training_rows([g8.task_at("dev", 1)], "mixed")


def test_transfer_matrix():
    p = Fake()
    r = g8.run_transfer(p, 8, 8)
    assert len(r["records"]) == len(p.calls) == 96
    assert all(x["correct"] for x in r["records"])
    assert {x["band"] for x in r["records"]} == {"short", "long"}
    assert set(r["train_roots"]).isdisjoint(x["root"] for x in r["records"])
    assert all(len(rows) == 8 for rows in p.fits.values())
    for arm, rows in p.fits.items():
        representations = [json.loads(row[0]["content"])["problem"]["representation"] for row in rows]
        assert "register machine" not in representations
        if arm.endswith("mixed"):
            assert representations.count("array transformations") == 4
            assert representations.count("labeled directed graph") == 4


def test_oracle_export_reproducible(tmp_path):
    first, second = tmp_path / "one", tmp_path / "two"
    m = g10.export(first, count=8)
    assert m["rows"] == m["oracle_only_rows"] == m["unique_roots"] == 40
    assert m["observed_rows"] == 0
    assert not m["training_ready"]
    assert g10.export(second, count=8) == m
    data = (first / "candidates.jsonl").read_bytes()
    assert data == (second / "candidates.jsonl").read_bytes()
    assert hashlib.sha256(data).hexdigest() == m["sha256"]
    rows = [json.loads(line) for line in data.splitlines()]
    assert all(row["split"] == "train" and not row["training_ready"] for row in rows)
    assert all(row["evidence"] is None for row in rows)
    with pytest.raises(ValueError, match="fresh"):
        g10.export(first, count=8)
    t = g1.reasoning("dev", 0)
    with pytest.raises(ValueError, match="training roots"):
        g10.reason_candidate(t, "GEN-01", g1.VERSION)


def make_reason_journal(path):
    j = Journal(path, "clean")
    j.event("genesis:contract", {"version": g1.VERSION, "mode": "reason",
                                  "model": g1.FREE, "train": 4})
    for split, index, good in (("train", 0, True), ("train", 1, False), ("dev", 0, True)):
        t = g1.reasoning(split, index)
        reply = {"object": {"answer": t["answer"], "certificate": t["certificate"] if good else []},
                 "effort": g1.HIGH, "output_tokens": 10, "clean": True}
        j.call("teacher:" + t["root"], "tinker-free", [t["root"]], 0, 0, lambda reply=reply: reply)
    j.db.close()


def test_observed_export_regrades_and_deduplicates(tmp_path):
    path = tmp_path / "journal"
    make_reason_journal(path)
    out = tmp_path / "export"
    m = g10.export(out, count=4, journals=[path])
    assert m["rows"] == 20
    assert m["observed_rows"] == 1
    assert m["duplicates_rejected"] == 1
    first = json.loads((out / "candidates.jsonl").read_text().splitlines()[0])
    assert first["root"] == g1.reasoning("train", 0)["root"]
    assert first["evidence"]["outcome"] == "exact_certificate_pass"
    assert json.loads(first["messages"][1]["content"]) == {"answer": g1.reasoning("train", 0)["answer"]}
    assert "object" not in first["evidence"]


def test_curriculum_observation_regraded(tmp_path):
    path = tmp_path / "journal"
    j = Journal(path, "clean")
    j.event("genesis:contract", {"version": g6.VERSION, "mode": "curriculum",
                                  "model": g1.FREE, "pool_per_cell": 1})
    t = g6.task_at("train", "affine", "short", 0)
    reply = {"object": {"answer": t["answer"] + 1}, "effort": g1.LOW,
             "output_tokens": 10, "clean": True}
    j.call("curriculum:pool:" + t["root"], "tinker-free", [t["root"]], 0, 0, lambda: reply)
    j.db.close()
    rows = list(g10.observed_candidates(path))
    assert len(rows) == 1
    assert rows[0]["evidence"]["outcome"] == "verified_wrong_answer"
    assert json.loads(rows[0]["messages"][1]["content"]) == {"answer": t["answer"]}


def test_advisory_and_pending_journals_rejected(tmp_path):
    path = tmp_path / "advisory"
    j = Journal(path, "advisory")
    j.db.close()
    with pytest.raises(ValueError, match="clean"):
        g10.read_journal(path)
    path = tmp_path / "pending"
    j = Journal(path, "clean")

    def crash():
        raise RuntimeError("unknown remote outcome")

    with pytest.raises(RuntimeError, match="unknown"):
        j.call("x", "tinker-free", ["x"], 0, 0, crash)
    j.db.close()
    with pytest.raises(ValueError, match="unresolved"):
        g10.read_journal(path)
