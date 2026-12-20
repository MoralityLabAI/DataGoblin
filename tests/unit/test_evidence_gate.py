"""Synthetic public fixtures for a private, one-shot evidence audit."""

import json

import pytest

from datagoblin.hillclimb import evidence as e
from datagoblin.hillclimb import sufficiency as s
from datagoblin.hillclimb.paired import sha


def fixture():
    rows = []
    labels = []
    answers = {}
    for i in range(60):
        source = f"hidden-{i}"
        question = f"What is the capital of County {i}?"
        city = f"Center {i}"
        fact = f"County {i} has its capital in {city}."
        other = f"County {i} has a park in East."
        bad = f"County {i + 1} has its capital in East."
        new = f"County {i} has its capital in East."
        notes = dict(
            clean=fact,
            empty="",
            relation=other,
            subject=bad,
            first=fact + "\n" + other,
            last=other + "\n" + fact,
            changed=new,
        )
        kept = dict(clean=fact, empty="", relation="", subject="", first=fact, last=fact, changed=new)
        visible = i < 20
        retrieval = dict(plain=fact if visible else other, filtered=fact if visible else "", scan=fact)
        labels.append(dict(plain=visible, filtered=visible, scan=True))
        rows.append(
            dict(
                source=source,
                top=[source, f"a{i}", f"b{i}"],
                attribute=list(e.ATTRIBUTES)[i // 5],
                question=question,
                aliases=[city],
                foil="East",
                probes=notes,
                admitted=kept,
                retrieval=retrieval,
                scan_chars=1200,
            )
        )
        for key, note in notes.items():
            answer = city if key in ("clean", "first", "last") else "East"
            answers[sha((note, question))] = dict(text=answer, tokens=[1, 2], stop=True, prompt=42)
    return dict(rows=rows, support=labels), answers


def test_extracted_field_scoped_to_source():
    x = list(e.units("[green_county:lead] | capital = [Shore](North)(North Shore)\n[ford:lead] | runtime = 77 minutes"))
    assert x == [("green county", "capital", "North Shore"), ("ford", "runtime", "77 minutes")]
    assert list(e.fields("| language =\n| capital = North\n| count = 1")) == [("capital", "North")]
    assert not list(e.fields("x" * 3500 + "\n| capital = North"))


def test_private_fitter_refuses_unlocked_pages():
    with pytest.raises(ValueError, match="custody"):
        e.fit({"a": dict(content="staged")})


def test_relation_subject_and_distractor_features():
    q = "Who edited Blue Town?"
    match = e.features(q, "", "editing", "One")
    assert match[1] == 1
    assert not e.features(q, "", "music", "One")[1]
    assert e.features(q, "Blue Town", "editing", "One")[2] == 1
    assert e.features(q, "Red County", "editing", "One")[2] == 0
    assert e.features(q, "", None, "The editor of Blue Town is unknown.")[4] == 1
    assert e.features(q, "", None, "The sequel to Blue Town was edited by One.")[5] == 1


def test_top_three_only():
    with pytest.raises(ValueError, match="page budget"):
        e.search({}, "Who edited Star?", "", [{}] * 4)


def test_paired_and_no_promotion():
    p, t = fixture()
    assert len(s.inputs(p)) == 420
    v = s.evaluate(p, t)
    assert v["outcome"] == "READY_FOR_INDEPENDENT_REVIEW"
    assert v["plain_to_scan"]["task"]["fail_pass"] == 40
    assert v["unsupported_abstention_change"]["fail_pass"] == 40
    assert v["retrieval"]["filtered"]["cost"]["calls"] == 20
    assert v["retrieval"]["scan"]["unsupported_abstention"] is None
    assert v["retrieval"]["scan"]["processing_characters"] == 72000
    assert v["intervention"]["conditions"]["empty"]["cost"]["calls"] == 0
    assert "hidden-" not in json.dumps(v)


def test_filter_may_not_erase_answerable_denominator():
    p, t = fixture()
    for i in range(20):
        p["rows"][i]["retrieval"]["filtered"] = ""
        p["support"][i]["filtered"] = False
    v = s.evaluate(p, t)
    z = v["retrieval"]["filtered"]
    assert z["supported_accuracy"]["n"] == 20 and z["supported_accuracy"]["success"] == 0
    assert z["policy"]["success"] == 40
    assert not v["gates"]["no_lost_passes"] and v["outcome"] == "HOLD_WRITER"


def test_answer_without_evidence():
    p, t = fixture()
    u = p["rows"][32]
    t[sha((u["retrieval"]["plain"], u["question"]))]["text"] = u["aliases"][0]
    v = s.evaluate(p, t)
    b = v["retrieval"]["plain"]
    assert b["raw_match"]["success"] == 21
    assert b["task"]["success"] == 20
    assert b["ungrounded_matches"] == 1


@pytest.mark.parametrize("bad", ["count", "unpaired", "extra", "missing", "flag", "support", "short", "long", "prompt"])
def test_invalid_inputs(bad):
    p, t = fixture()
    row = p["rows"][0]
    rec = next(iter(t.values()))
    if bad == "count":
        p["rows"].pop()
    elif bad == "unpaired":
        row["source"] = p["rows"][1]["source"]
    elif bad == "extra":
        t["other"] = rec
    elif bad == "missing":
        t.popitem()
    elif bad == "flag":
        p["support"][0]["plain"] = 1
    elif bad == "support":
        p["support"][0]["plain"] = False
    elif bad == "short":
        rec["stop"] = False
    elif bad == "long":
        rec["tokens"] = [1] * 33
    else:
        rec["prompt"] = 481
    with pytest.raises(ValueError):
        s.evaluate(p, t)


def test_pins_prevent_writes(tmp_path):
    source = tmp_path / "a.json"
    source.write_text("{}")
    with pytest.raises(SystemExit):
        s.main(["--panel", str(source), "--answers", str(source), "--out", str(tmp_path)])
    assert not (tmp_path / "sufficiency.json").exists()


def test_perfect_small_stratum_does_not_clear():
    p, t = fixture()
    for i in range(8, 20):
        r = p["rows"][i]
        r["retrieval"].update(plain=r["probes"]["relation"], filtered="")
        p["support"][i].update(plain=False, filtered=False)
    v = s.evaluate(p, t)
    assert v["retrieval"]["filtered"]["supported_accuracy"]["success"] == 8
    assert [k for k, b in v["gates"].items() if not b] == ["plain_supported_count"]
    assert v["outcome"] == "HOLD_WRITER"


def test_public_checker_rejects_changed_delta(monkeypatch):
    import runpy
    from pathlib import Path

    p, t = fixture()
    monkeypatch.setattr(s, "PANEL", sha(p))
    monkeypatch.setattr(s, "ANSWERS", sha(t))
    gym = Path(__file__).resolve().parents[2] / "training/posttraining/gyms/dg_eval03"
    check = runpy.run_path(str(gym / "verify.py"))["verify"]
    v = s.evaluate(p, t)
    training = dict(model_sha256=e.MODEL)
    sources = dict(
        train_sha256=e.TRAIN,
        confirm_sha256=e.CONFIRM,
        train=12,
        confirm=11,
        public_pages=33,
        excluded=8,
        eligible=25,
        previous_union=2,
        unique_available=23,
    )
    assert check(v, training, sources) == "READY_FOR_INDEPENDENT_REVIEW"
    v["plain_to_scan"]["task"]["delta"]["estimate"] = 0.1
    with pytest.raises(ValueError, match="effect"):
        check(v, training, sources)
