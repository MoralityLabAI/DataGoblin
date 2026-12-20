"""Invented private-input lookalikes for the prose confirmation scorer."""

import json

import pytest

from datagoblin.hillclimb import attribution as a
from datagoblin.hillclimb import prose as p

# Test-only weights accept a complete, attached path. Never load study artifacts.
MODEL = {"weights": [0] * 8 + [1, 0, 0, 0], "threshold": 0.5}
PRIOR = {"weights": [1] + [0] * 11, "threshold": 0.5}


@pytest.mark.parametrize(
    "note,expected",
    [
        ("Cal Rowan (born April 2, 1976) was a painter.", True),
        ("Cal Joseph Rowan was born on 2 April 1976.", True),
        ("Cal Rowan was born in 1976. His sister came later.", True),
        ("Cal Rowan wrote about Pat Finch, who was born in 1976.", False),
        ("The father of Cal Rowan was born in 1976.", False),
        ("Cal Rowan was born in May and went to school in 1976.", False),
        ("Cal Rowan. Una Stone was born in 1976.", False),
        ("Cal Rowan was not born in 1976.", False),
        ("Cal Rowan was born in 19760.", False),
        ("[Cal_Rowan:1976] Cal Rowan was born in April.", False),
    ],
)
def test_binding(note, expected):
    q = "In which year was Cal Rowan born? Give just the year."
    assert a.decide(MODEL, q, note, "1976.") == ("1976." if expected else "UNKNOWN")
    assert a.decide(MODEL, q, note, "unknown.") == "unknown."


def test_credits():
    q = "Who directed the film Little Pine? Give the full name."
    t = "Little Pine is a 2000 film directed by Cy Moss and edited by Mo Clay."
    assert a.decide(MODEL, q, t, "Cy Moss") == "Cy Moss"
    assert a.decide(MODEL, q, t, "Mo Clay") == "UNKNOWN"
    assert a.decide(MODEL, "Who made it?", t, "Cy Moss") == "UNKNOWN"


def fixture(n=2):
    panel = {"rows": [], "support": []}
    for i in range(n * 3):
        name = f"Sample {i}"
        kind = p.KINDS[i % 3]
        q, good, bad, role, val = {
            "film_year": (
                f"What year is the film {name} from? Give just the year.",
                "is a 1984 film",
                "is a 1984 film",
                "is a film from a 1984 book",
                "1984",
            ),
            "director": (
                f"Who directed the film {name}? Give the full name.",
                "was directed by Cy Moss",
                "was directed by Cy Moss",
                "was edited by Cy Moss",
                "Cy Moss",
            ),
            "born_year": (
                f"In which year was {name} born? Give just the year.",
                "was born in 1984",
                "was born in 1984",
                "moved in 1984",
                "1984",
            ),
        }[kind]
        src = name.replace(" ", "_")
        prefix = f"[{src}:article] "
        clean = prefix + name + " " + good
        subject = prefix + name + " appeared. Pat Linn " + bad
        relation = prefix + name + " " + role
        support = i % 2 == 0
        plain = clean if support else subject
        panel["rows"].append(
            dict(
                source=src,
                top=[src, "link", "shared"],
                question=q,
                aliases=[val],
                kind=kind,
                notes=dict(plain=plain, scan=plain if support else "", clean=clean, subject=subject, relation=relation),
            )
        )
        panel["support"].append(dict(plain=support, scan=support, clean=True, subject=False, relation=False))
    answers = {
        k: dict(text="Cy Moss" if q.startswith("Who") else "1984", prompt=12, stop=True, tokens=[2])
        for k, (note, q) in p.inputs(panel).items()
    }
    return panel, answers, PRIOR, MODEL


def test_paired_perfect_requires_review():
    r = p.evaluate(*fixture(28))
    assert r["decision"] == "READY_FOR_INDEPENDENT_REVIEW"
    assert r["decoder"]["calls"] == 252
    all_rows = r["groups"]["all"]
    assert all_rows["forced"]["joint"]["dg04_to_dg05"]["fail_pass"] == 84
    assert all_rows["generated"]["joint"]["raw_to_dg05"]["shared_pages"]["ci95"] is None
    assert all_rows["plain"]["ungrounded_matches"]["raw"] == 42
    assert all_rows["scan"]["empty"] == 42
    assert all_rows["scan"]["nonempty_abstention"] is None
    assert all_rows["scan"]["policy"]["dg05"]["success"] == 84
    assert all_rows["scan"]["task"]["dg05"]["success"] == 42


def test_forced_does_not_repair_raw():
    panel, answers, old, m = fixture()
    for x in answers.values():
        x.update(text="UNKNOWN")
    r = p.evaluate(panel, answers, old, m)
    assert r["checks"]["forced_joint"]
    assert not r["checks"]["clean_retained"] and not r["checks"]["generated_joint"]
    assert r["decision"] == "HOLD_WRITER"


def test_empty_scan_denominator():
    panel, answers, old, m = fixture()
    for row, s in zip(panel["rows"], panel["support"], strict=True):
        row["notes"]["scan"] = ""
        s["scan"] = False
    r = p.evaluate(panel, answers, old, m)
    assert not r["checks"]["scan_size"] and not r["checks"]["scan_accuracy"]
    assert r["groups"]["all"]["scan"]["supported_accuracy"] is None


@pytest.mark.parametrize(
    "change",
    [
        lambda r, t: r["rows"][0].update(source="Sample_1"),
        lambda r, t: r["rows"][0]["notes"].update(clean=""),
        lambda r, t: r["rows"][0]["notes"].update(relation=r["rows"][0]["notes"]["subject"]),
        lambda r, t: r["rows"][0]["notes"].update(subject="1984"),
        lambda r, t: r["support"][0].update(scan=False),
        lambda r, t: r["support"][0].update(relation=True),
        lambda r, t: r["support"].pop(),
        lambda r, t: t.popitem(),
        lambda r, t: next(iter(t.values())).update(prompt=481),
        lambda r, t: next(iter(t.values())).update(stop=False),
        lambda r, t: next(iter(t.values())).update(tokens=[3] * 33),
    ],
)
def test_reject(change):
    panel, answers, old, m = fixture()
    change(panel, answers)
    with pytest.raises(ValueError):
        p.evaluate(panel, answers, old, m)


@pytest.mark.parametrize("changed", ["panel", "answers", "prior", "model"])
def test_changed_inputs(changed, tmp_path, monkeypatch):
    argv = ["--out", str(tmp_path)]
    for k, obj in zip(("panel", "answers", "prior", "model"), fixture(), strict=True):
        mod = {"prior": p.abstention, "model": a}.get(k, p)
        monkeypatch.setattr(mod, "MODEL" if mod is not p else k.upper(), p.sha(obj))
        path = tmp_path / k
        path.write_text(json.dumps({} if k == changed else obj))
        argv.extend(["--" + k, str(path)])
    with pytest.raises(ValueError, match="changed " + changed):
        p.main(argv)
    assert not (tmp_path / "prose.json").exists()
