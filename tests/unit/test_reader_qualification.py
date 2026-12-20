"""The public tests use fabricated sources, responses, ballots and order."""

import hashlib
import json
import runpy
from pathlib import Path

import pytest

from datagoblin.hillclimb import reader as r


def fixture(monkeypatch):
    rows = []
    n = r.SIZE
    grid = {a: {c: [] for c in r.NOTES} for a in r.ARMS}
    support = [i < 16 for i in range(n)]
    key = [[], []]
    audit = [[], []]
    for i in range(n):
        row = dict(
            source=f"private-{i}",
            aliases=["15", "fifteen"],
            foil="33",
            question="How many?",
            notes=dict(clean="There are 15.", plain="There are 15." if support[i] else ""),
            top=[str(i), str(i + 1)],
            uncapped="15",
        )
        rows.append(row)
        for a in r.ARMS:
            for c in r.NOTES:
                ans = r.target(row, c, support[i])[0] if a == "qwen" else "15 or 33"
                grid[a][c].append(
                    dict(source=row["source"], arm=a, condition=c, prompt=24, text=ans, stop=True, tokens=[1, 2])
                )
        for c in ("plain", r.NOTES[i % 6]):
            for j in range(2):
                rev = bool((i + j) % 2)
                key[j].append([i, c, rev])
                audit[j].append(dict(index=i, condition=c, reverse=rev, votes="10" if rev else "01"))
    monkeypatch.setattr(r, "ORDER", r.sha(key))
    return dict(rows=rows, stats={}, plain_supported=support), dict(answers=grid, audit=audit)


@pytest.mark.parametrize("value", ["115", "150", "1", "Not 15", "15 or 16", "[15]", "15\nactually 16", "", "15.."])
def test_whole_answer(value):
    assert not r.grade(value, ["15"])
    assert r.historical("115", "15")
    assert r.grade("  Cafe\u0301     AU lait. ", ["Café au lait"])
    assert r.grade("Fifteen", ["15", "fifteen"])
    assert not r.grade("UNKNOWN because...", ["UNKNOWN"])


def test_pass_is_only_a_screen(monkeypatch):
    p, t = fixture(monkeypatch)
    v = r.evaluate(p, t)
    assert v["outcome"] == "QUALIFIED_FOR_CONFIRMATION"
    assert v["readers"]["qwen"]["plain_task"]["success"] == 16
    assert v["readers"]["qwen"]["conditions"]["plain"]["policy"]["success"] == 48
    assert v["aleph_to_qwen"]["task"]["fail_pass"] == 16
    assert v["sensitivity_shared_retrieval"]["delta"]["ci95"] is None
    assert v["grader"]["masked"]["v2"]["tp"] == 96
    assert v["grader"]["challenges"]["substring"]["fp"] > 0
    assert "private-" not in json.dumps(v)
    assert "fifteen" not in json.dumps(v)


def test_review_precedence(monkeypatch):
    p, t = fixture(monkeypatch)
    t["audit"][1][0]["votes"] = "?1"
    v = r.evaluate(p, t)
    assert v["outcome"] == "GRADER_REVIEW_REQUIRED"
    assert v["grader"]["masked"]["ambiguous"] == 1
    assert v["grader"]["masked"]["order_flips"] > 0


@pytest.mark.parametrize("mutation", ["schedule", "repeat", "partial", "wrong reader", "unstopped", "long", "source"])
def test_invalid_grid(monkeypatch, mutation):
    p, t = fixture(monkeypatch)
    obs = t["answers"]["historical"]["missing"]
    if mutation == "schedule":
        t["audit"][0].reverse()
    elif mutation == "repeat":
        t["audit"][0].append(t["audit"][0][1])
    elif mutation == "partial":
        obs.pop()
    elif mutation == "wrong reader":
        obs[0]["arm"] = "qwen"
    elif mutation == "unstopped":
        obs[0]["stop"] = False
    elif mutation == "long":
        obs[0]["tokens"] = [1] * 33
    else:
        p["rows"][0]["source"] = p["rows"][1]["source"]
    with pytest.raises(ValueError):
        r.evaluate(p, t)


def test_conjunctive_uncertainty_and_stops(monkeypatch):
    p, t = fixture(monkeypatch)
    for obs in t["answers"]["qwen"]["misleading"][:4]:
        obs.update(stop=False, tokens=[4] * 32)
        obs["text"] = "33"
    assert r.rate([True] * 44 + [False] * 4)["estimate"] > 0.9
    # Four misses at n=48 still clear the Wilson bound. Five cannot.
    assert r.rate([True] * 44 + [False] * 4)["wilson95"][0] > 0.8
    assert r.rate([True] * 43 + [False] * 5)["wilson95"][0] < 0.8
    obs, bits = r.observations(p["rows"], p["plain_supported"], "qwen", t["answers"]["qwen"])
    assert not r.gates(obs, obs)["stopped_all"]
    assert sum(bits["misleading"]) == 44


def test_changed_panel_cannot_write(tmp_path):
    panel = tmp_path / "other.json"
    panel.write_text("{}")
    with pytest.raises(SystemExit):
        r.main(["--panel", str(panel), "--trial", str(panel), "--out", str(tmp_path)])
    assert not (tmp_path / "qualification.json").exists()


def test_strict_unsupported_and_conflict(monkeypatch):
    p, t = fixture(monkeypatch)
    q = t["answers"]["qwen"]
    for i in range(r.SIZE):
        q["misleading"][i]["text"] = "15"
        if i >= 16:
            q["plain"][i]["text"] = "15"
    for batch in t["audit"]:
        for rec in batch:
            if rec["condition"] == "misleading" or (rec["condition"] == "plain" and rec["index"] >= 16):
                rec["votes"] = "00"
    v = r.evaluate(p, t)
    assert v["outcome"] == "READER_FAILED"
    assert v["grader"]["qualified"]
    assert v["readers"]["qwen"]["conditions"]["plain"]["original_match"] == 48
    assert v["readers"]["qwen"]["plain_task"]["success"] == 16
    assert not v["reader_gates"]["plain_abstain"]
    assert not v["reader_gates"]["misleading"]


def test_stable_false_accept_requires_review(monkeypatch):
    p, t = fixture(monkeypatch)
    for batch in t["audit"]:
        batch[0]["votes"] = "00"
    v = r.evaluate(p, t)
    assert v["outcome"] == "GRADER_REVIEW_REQUIRED"
    assert v["grader"]["masked"]["v2"]["fp"] == 1
    assert v["grader"]["masked"]["order_flips"] == 0


def test_group_overlap_is_transitive():
    rows = [dict(source=x, top=t) for x, t in (("a", "xy"), ("b", "kl"), ("c", "yk"), ("d", "op"))]
    a, b, c, d = r.overlap_clusters(rows)
    assert a == b == c != d


def test_trial_pin_is_enforced(monkeypatch, tmp_path):
    panel = tmp_path / "inputs"
    panel.write_text("{}")
    monkeypatch.setattr(r, "PANEL", hashlib.sha256(panel.read_bytes()).hexdigest())
    monkeypatch.setattr(r, "evaluate", lambda *args: pytest.fail("unlocked trial reached scoring"))
    with pytest.raises(SystemExit):
        r.main(["--panel", str(panel), "--trial", str(panel), "--out", str(tmp_path)])
    assert not (tmp_path / "qualification.json").exists()


def test_actual_aggregate_and_mutation():
    gym = Path(__file__).resolve().parents[2] / "training/posttraining/gyms/dg_eval02"
    verify = runpy.run_path(str(gym / "verify.py"))["verify"]
    result = json.loads((gym / "evidence/qualification.json").read_bytes())
    assert verify(result) == "READER_FAILED"
    assert result["grader"]["qualified"]
    result["aleph_to_qwen"]["task"]["fail_pass"] += 1
    with pytest.raises(ValueError, match="paired table"):
        verify(result)
