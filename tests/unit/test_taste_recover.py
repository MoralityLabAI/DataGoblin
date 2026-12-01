"""Quarantine recovery, exact receipts and expected-stage balance."""
import json
from copy import deepcopy
from fractions import Fraction

import pytest

from datagoblin.training_gym import taste_corpus as c
from datagoblin.training_gym import taste_open as o
from datagoblin.training_gym import taste_recover as q
from datagoblin.training_gym import taste_transfer as t


def test_balance():
    plan = q.balanced_plan({1: 10000, 2: 1000, 3: 1000, 4: 1000, 5: 1000, 6: 1000})
    assert plan["cap_tokens_per_stage"] == 1250
    assert plan["expected_research_tokens"] == 6250
    assert plan["stages"]["1"]["retain_probability"] == "1/8"
    assert all(Fraction(r["expected_share"]) <= Fraction(1, 5) for r in plan["stages"].values())
    with pytest.raises(ValueError):
        q.balanced_plan({1: 100})


def test_planning():
    ep = o.generate("public-recovery-fixture", "train", 1, 0, 10)
    p = ep.public()
    answer = o.solve_public(p)
    payload = {"observation": p, "response": answer}
    parts = list(q.planning(payload, len, 1000000))
    assert len(parts) == 2
    assert all(r["disposition"] == "candidate" for r in parts)
    assert json.loads(parts[0]["text"])["target"]["receipt"] == answer["certificate"]
    assert json.loads(parts[1]["text"])["target"]["receipt"] == answer["stress_certificate"]
    bad = deepcopy(payload)
    bad["response"]["certificate"]["tree"]["regret"] = "99/1"
    with pytest.raises(ValueError, match="certificate mismatch"):
        list(q.planning(bad, len, 1000000))


def test_stream():
    worlds = list(t.stream("public-recovery-fixture", "train", 1, 27, 0, 6))
    _, _, receipts = t.run(worlds, "indexed", 4, collect=True, work=True)
    parts = list(q.proof_stream({"receipts": receipts}, len, 100000, 6))
    assert len(parts) == len(worlds)
    for i, part in enumerate(parts):
        obj = json.loads(part["text"])
        assert obj["input"]["observation"] == worlds[i]
        assert obj["target"]["proof"] == receipts[i]["proof"]
        assert len(obj["input"]["memory"]) <= 4
        assert all(m["step"] < i for m in obj["input"]["memory"])
    bad = deepcopy(receipts)
    bad[0]["value"] ^= 1
    with pytest.raises(ValueError, match="replay mismatch"):
        list(q.proof_stream({"receipts": bad}, len, 100000, 6))


def test_recover_or_quarantine():
    worlds = list(t.stream("public-recovery-fixture", "train", 1, 27, 0, 3))
    _, _, receipts = t.run(worlds, "indexed", 4, collect=True, work=True)
    text = c.canonical({"receipts": receipts})
    sha = c.digest(text.encode())
    row = {"origin": "source_document", "source_sha256": sha, "sha256": sha,
           "stage": 12, "level": 27, "source_id": worlds[0]["stream_id"], "text": text}
    out = q.recover(row, len, 100000, 3)
    assert len(out) == 3
    assert all(x["source_sha256"] == sha and x["recovery_parts"] == 3 for x in out)
    assert q.recover(row, len, 1, 3) is None
