"""Invented fixtures for held-out name swaps and template grouping. No private inputs."""

import json

import pytest

from datagoblin.hillclimb import name_eval as p
from datagoblin.hillclimb import resolution as r

# Test only the combined attachment indicator, without fitted weights.
MODEL = {"weights": [0] * 14 + [1, 0, 0], "threshold": 0.5}
PRIOR = {"weights": [1] + [0] * 11, "threshold": 0.5}


@pytest.mark.parametrize(
    ("question", "kind"),
    [
        ('Provide the birth year for "North Film".', "born_year"),
        ('Who directed "Born in May"?', "director"),
        ('Say the film year for "The Director".', "film_year"),
    ],
)
def test_question_adapter(question, kind):
    assert r.canonical(question) == r.FORMS[kind].replace("@", question.split('"')[1])


@pytest.mark.parametrize("question", ["Who directed this?", 'Choose between "A" and "B".', 'Why "Three"?'])
def test_unrecognized_question(question):
    assert not r.canonical(question)
    assert r.decide(MODEL, question, "Three was born in 2000.", "2000") == "UNKNOWN"


@pytest.mark.parametrize(
    "text,valid",
    [
        ("Mira Town was born in 1982.", True),
        ("Mira Jana Town (born 12 May 1982) is a poet.", True),
        ("An account by Asha Town mentions Mira Town, born in 1982.", True),
        ("An account by Mira Town mentions Asha Town, born in 1982.", False),
        ("Mira Town spent time with someone born in 1982.", False),
        ("Mira Town. Asha Town was born in 1982.", False),
        ("Mira Town was not born in 1982.", False),
        ("Mira Town was born in 1966 and moved in 1982.", False),
        ("Mira Town was born in 19820.", False),
        ("[Mira_Town:1982] Mira Town was born in July.", False),
    ],
)
def test_subject_and_relation(text, valid):
    q = 'Birth year for "Mira Town"?'
    assert r.decide(MODEL, q, text, "1982.") == ("1982." if valid else "UNKNOWN")
    assert r.decide(MODEL, q, text, "unknown.") == "unknown."


def test_pronoun_requires_local_antecedent():
    q = 'Who directed "Saline"?'
    assert r.decide(MODEL, q, "Saline is a short film. It was directed by Bea Ash.", "Bea Ash") == "Bea Ash"
    assert (
        r.decide(MODEL, q, "[Saline:film] River is a short film. It was directed by Bea Ash.", "Bea Ash") == "UNKNOWN"
    )
    assert r.decide(MODEL, q, "Blue Saline was directed by Bea Ash.", "Bea Ash") == "UNKNOWN"


def fixture(full=False):
    panel = {"rows": [], "support": []}
    for kind, n in p.QUOTA.items():
        for j in range(n if full else 4):
            i = len(panel["rows"])
            name = f"Sample {i}"
            src = name.replace(" ", "_")
            good, value = {
                "director": ("was directed by Cy Moon", "Cy Moon"),
                "film_year": ("is a 1982 film", "1982"),
                "born_year": ("was born in 1982", "1982"),
            }[kind]
            q = r.FORMS[kind].replace("@", name)
            prefix = f"[{src}:article] "
            clean = prefix + name + " " + good
            positive = clean + ". See also Blue Cove."
            subject = prefix + "Blue Cove " + good + ". See also " + name + "."
            relation = prefix + name + " was advertised by " + value
            ok = j % 2 == 0
            notes = dict(
                plain=clean if ok else subject,
                scan=clean if ok else "",
                clean=clean,
                positive=positive,
                subject=subject,
                relation=relation,
            )
            panel["rows"].append(
                dict(
                    kind=kind,
                    question=q,
                    source=src,
                    aliases=[value],
                    notes=notes,
                    near=ok,
                    first=j % 4 < 2,
                    qgroup=f"q{j % 4}",
                    frame=f"f{j % 2}",
                    role_group=f"r{j % 3}",
                    top=[src, "shared", "extra"],
                )
            )
            panel["support"].append(dict(plain=ok, scan=ok, clean=True, positive=True, subject=False, relation=False))
    answers = {
        k: dict(text="Cy Moon" if q.startswith("Who") else "1982", tokens=[2], stop=True, prompt=30)
        for k, (note, q) in p.inputs(panel).items()
    }
    return panel, answers, PRIOR, MODEL


def test_perfect_fixture_needs_review(monkeypatch):
    monkeypatch.setattr(p.attribution, "decide", lambda model, q, t, x: x)
    result = p.evaluate(*fixture(True))
    assert result["decision"] == "READY_FOR_INDEPENDENT_REVIEW"
    assert result["decoder"]["calls"] == 320
    group = result["groups"]["all"]
    matrix = group["forced"]["pair"]["dg05_to_dg06"]
    assert matrix["fail_pass"] == 80 and matrix["pass_fail"] == 0
    assert matrix["shared_pages"]["ci95"] is None
    assert matrix["qgroup"]["clusters"] == 4 and matrix["frame"]["clusters"] == 2
    assert group["scan"]["empty"] == 40
    assert group["plain"]["task"]["dg06"]["success"] == 40
    assert group["plain"]["ungrounded_matches"]["raw"] == 40
    assert group["plain"]["policy"]["dg06"]["success"] == 80


def test_forced_and_generated_separate():
    panel, answers, old, m = fixture()
    for x in answers.values():
        x["text"] = "UNKNOWN"
    report = p.evaluate(panel, answers, old, m)
    assert report["checks"]["forced_pair"]
    assert not report["checks"]["generated_joint"] and not report["checks"]["clean_retained"]
    assert report["decision"] == "HOLD_WRITER"


def test_no_positive_scan():
    panel, answers, old, m = fixture()
    for row, s in zip(panel["rows"], panel["support"], strict=True):
        row["notes"]["scan"] = ""
        s["scan"] = False
    result = p.evaluate(panel, answers, old, m)
    assert result["groups"]["all"]["scan"]["supported_accuracy"] is None
    assert not result["checks"]["scan_accuracy"]


@pytest.mark.parametrize(
    "change",
    [
        lambda t, a: t["rows"][0].update(source="Sample_1"),
        lambda t, a: t["rows"][0].update(first=1),
        lambda t, a: t["rows"][0]["notes"].update(positive=t["rows"][0]["notes"]["subject"]),
        lambda t, a: t["rows"][0]["notes"].update(subject=t["rows"][0]["notes"]["subject"] + " Extra."),
        lambda t, a: t["support"][0].update(positive=False),
        lambda t, a: t["support"][0].update(scan=False),
        lambda t, a: t["support"].pop(),
        lambda t, a: a.popitem(),
        lambda t, a: next(iter(a.values())).update(prompt=481),
        lambda t, a: next(iter(a.values())).update(stop=False),
        lambda t, a: next(iter(a.values())).update(tokens=[3] * 33),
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
        mod = {"prior": p.attribution, "model": r}.get(k, p)
        monkeypatch.setattr(mod, "MODEL" if mod is not p else k.upper(), p.sha(obj))
        path = tmp_path / k
        path.write_text(json.dumps({} if k == changed else obj))
        argv.extend(["--" + k, str(path)])
    with pytest.raises(ValueError, match="changed " + changed):
        p.main(argv)
    assert not (tmp_path / "names.json").exists()
