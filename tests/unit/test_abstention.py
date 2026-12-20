"""Public, invented fixtures for DG-EVAL-04. No reader or private files needed."""

import json

import pytest

from datagoblin.hillclimb import confirm as c
from datagoblin.hillclimb.abstention import decide, relation, score
from datagoblin.hillclimb.paired import sha

# Pass any matching year span, no matter its other features.
MODEL = dict(weights=[1] + [0] * 11, threshold=0.5)


def fixture(n=2):
    panel = {"rows": [], "support": []}
    for i in range(4 * n):
        kind = c.KINDS[i // (2 * n)]
        ok = (i // n) % 2 == 0
        q = f"In which year was Example {i} born?"
        good = f"Example {i} was born in 1980."
        bad = f"Example {i} was interviewed."
        plain = good if ok else bad
        notes = dict(plain=plain, filter03="", scan=plain, clean=good, distractor=bad)
        panel["rows"].append(
            dict(
                source=str(i),
                kind=kind,
                supported=ok,
                top=[str(i), "a", "b"],
                question=q,
                notes=notes,
                aliases=["1980"],
            )
        )
        panel["support"].append(dict(plain=ok, filter03=False, scan=ok, clean=True, distractor=False))
    answers = {k: dict(text="1980", prompt=40, stop=True, tokens=[1, 2]) for k in c.inputs(panel)}
    return panel, answers, MODEL


def test_ideal_reaches_review_only():
    r = c.evaluate(*fixture(20))
    assert r["decision"] == "READY_FOR_INDEPENDENT_REVIEW"
    assert r["decoder"]["calls"] == 160
    plain = r["arms"]["plain"]["all"]
    assert plain["abstention"]["paired"]["fail_pass"] == 40
    assert plain["abstention"]["shared_pages"]["ci95"] is None
    assert plain["baseline"]["ungrounded_matches"] == 40
    assert plain["verified"]["answered_precision"]["success"] == 40
    assert plain["policy"]["verified"]["success"] == 80
    assert plain["task"]["verified"]["success"] == 40
    old_filter = r["arms"]["filter03"]["all"]
    assert old_filter["supported_accuracy"]["verified"]["n"] == 40
    assert old_filter["verified"]["supported_abstentions"] == 40
    assert old_filter["verified"]["answered_precision"] is None


def test_underpowered():
    r = c.evaluate(*fixture(19))
    assert r["decision"] == "HOLD_WRITER"
    assert {k for k, v in r["checks"].items() if not v} == {"size"}


def test_no_unsupported_scan_cases_fails():
    panel, answers, m = fixture()
    for r, s in zip(panel["rows"], panel["support"], strict=True):
        r["notes"]["scan"] = r["notes"]["clean"]
        s["scan"] = True
    report = c.evaluate(panel, answers, m)
    assert report["arms"]["scan"]["all"]["abstention"] is None
    assert not report["checks"]["scan_abstention"]


def test_blanket_refusal_fails():
    panel, answers, m = fixture(20)
    r = c.evaluate(panel, answers, dict(m, threshold=3))
    assert r["checks"]["primary"]
    assert not any(r["checks"][k] for k in ("clean", "clean_preserved", "scan_supported", "plain_retained"))
    assert r["arms"]["clean"]["all"]["task"]["paired"]["pass_fail"] == 80
    assert r["decision"] == "HOLD_WRITER"


def test_unterminated():
    panel, answers, m = fixture()
    next(iter(answers.values())).update(stop=False, tokens=[2] * 32)
    r = c.evaluate(panel, answers, m)
    assert r["terminated"]["success"] == 7
    assert not r["checks"]["termination"]


@pytest.mark.parametrize(
    "change",
    [
        lambda p, a: p["rows"][0].update(source="1"),
        lambda p, a: p["rows"][0].update(kind="field"),
        lambda p, a: p["rows"][0]["notes"].pop("clean"),
        lambda p, a: p["support"][0].update(scan=False),
        lambda p, a: p["support"][0].update(plain=1),
        lambda p, a: p["support"][0].update(filter03=True),
        lambda p, a: p["support"].pop(),
        lambda p, a: a.popitem(),
        lambda p, a: next(iter(a.values())).update(prompt=481),
        lambda p, a: next(iter(a.values())).update(stop=False),
        lambda p, a: next(iter(a.values())).update(tokens=[1] * 33),
    ],
)
def test_invalid(change):
    panel, answers, m = fixture()
    change(panel, answers)
    with pytest.raises(ValueError):
        c.evaluate(panel, answers, m)


@pytest.mark.parametrize("changed", ["panel", "answers", "model"])
def test_operator_lock(monkeypatch, tmp_path, changed):
    argv = ["--out", str(tmp_path)]
    for k, v in zip(("panel", "answers", "model"), fixture(), strict=True):
        monkeypatch.setattr(c, k.upper(), sha(v))
        path = tmp_path / k
        path.write_text(json.dumps({} if k == changed else v))
        argv.extend(["--" + k, str(path)])
    with pytest.raises(ValueError, match="changed " + changed):
        c.main(argv)
    assert not (tmp_path / "abstention.json").exists()


def test_verifier_inputs():
    q = "In which year was Example born?"
    assert relation(q) == "born_year"
    assert decide(MODEL, q, "Example was born in 1976.", "1976.") == "1976."
    assert decide(MODEL, q, "Example was born in Paris.", "Paris") == "UNKNOWN"
    assert decide(MODEL, q, "[1976:page] no year.", "1976") == "UNKNOWN"
    assert decide(MODEL, q, "A number 119760 appears.", "1976") == "UNKNOWN"
    assert decide(MODEL, q, "Example was born in 1976.", "Unknown.") == "Unknown."
    assert score([0] * 4 + [1] + [0] * 7, q, "Example was born in 1976 and married in 1999.", "1999") == 0
