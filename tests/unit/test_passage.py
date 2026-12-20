"""Offline checks with invented prose and test-only scoring coefficients."""

from types import SimpleNamespace

import pytest

from datagoblin.hillclimb import paired
from datagoblin.hillclimb.passage import WIDTH, choose, lead, spans
from datagoblin.hillclimb.passage_eval import ROUTES, evaluate, gates, inputs, paired_routes, prediction

MODEL = {"weights": [0] * 12 + [1, 0, 0], "threshold": 0.5}
PAGE = {
    "title": "Moon Pool",
    "content": "# Moon Pool\nThere was an exhibit.\nMoon Pool is a 1988 film directed by Anne Miles.",
}


@pytest.mark.parametrize("q", ['Who directed the film "Moon Pool"?', 'What year is the movie "Moon Pool" from?'])
def test_select(q):
    answer = choose(MODEL, q, [dict(PAGE, title="Blue Lake"), PAGE])
    assert answer == "[Moon_Pool:article] Moon Pool is a 1988 film directed by Anne Miles."
    assert lead([PAGE]) == "[Moon_Pool:article] There was an exhibit."


def test_no_oracle():
    assert choose(MODEL, 'Who directed "Red Sun"?', [PAGE]) == ""
    assert choose(MODEL, 'Who directed "Moon Pool" and "Blue Lake"?', [PAGE]) == ""
    assert (
        choose(
            MODEL,
            'Who directed "Moon Pool"?',
            [dict(PAGE, content="The sequel to Moon Pool was directed by June King.")],
        )
        == ""
    )


def test_local_windows():
    text = "Unrelated material. " * 28 + "Ari Clover was born in 1911."
    parts = list(spans(text, "born_year"))
    assert all(len(s) <= WIDTH and s in text for s in parts)
    assert parts[-1] == "Ari Clover was born in 1911."


def test_page_budget():
    with pytest.raises(ValueError):
        choose(MODEL, 'Who directed "Moon Pool"?', [PAGE] * 4)
    with pytest.raises(ValueError):
        lead([PAGE] * 4)


def test_calls_use_both_fields_and_skip_empty():
    arms = {k: {"input": "" if k == "scan" else "one common note"} for k in ROUTES}
    panel = [{"arms": arms, "question": q} for q in ["Question A", "Question B"]]
    assert len(inputs({"panel": panel})) == 2
    with pytest.raises(ValueError, match="input cap"):
        inputs({"panel": [{"arms": arms, "question": str(i)} for i in range(481)]})
    with pytest.raises(ValueError, match="input lock"):
        evaluate({"panel": panel}, {}, {}, {}, None)
    assert prediction("UNKNOWN") == {"action": "abstain", "evidence_ids": []}
    assert prediction("Anne Miles")["action"] == "route"


def test_passage_decision_requires_baseline_gains_and_lead_preservation():
    def result(delta, low):
        return {"delta": {"estimate": delta, "ci95": [low, delta]}}

    pairs = {
        k: {m: result(0, 0) if k == "lead" else result(0.15, 0.05) for m in ("support", "prior_task")}
        for k in ROUTES[:-1]
    }
    natural = {"rates": {"selected": {"support": {"estimate": 0.8}}}, "compared_with_selected": pairs}
    ready = {"decision": "READY_FOR_INDEPENDENT_REVIEW"}
    assert all(gates(natural, ready).values())
    assert not gates(natural, {"decision": "HOLD_WRITER"})["distillfall"]
    pairs["lead"]["support"] = result(-0.01, -0.08)
    pairs["scan"]["prior_task"] = result(0.4, 0)
    pairs["plain"]["support"] = result(0.09, 0.04)
    assert {k for k, v in gates(natural, ready).items() if not v} == {
        "lead_support",
        "scan_prior_task",
        "plain_support",
    }


def test_distillfall_source_pin_before_import(tmp_path):
    from datagoblin.hillclimb.passage_eval import distillfall

    (tmp_path / "qualification.py").write_text("raise RuntimeError")
    with pytest.raises(ValueError, match="source changed"):
        distillfall(tmp_path)


def test_empty_and_unsupported_notes_cannot_earn_task_credit(monkeypatch):
    monkeypatch.setattr(paired, "DRAWS", 100)
    stats = SimpleNamespace(components=lambda cases, routes: ["shared"] * len(cases))
    df = SimpleNamespace(stats=stats, SYSTEMS=("raw", "prior", "candidate"))
    answer = prediction("Anne Miles")
    refusal = prediction("UNKNOWN")
    cases, outcomes = [], {}
    for i in range(3):
        arms = {}
        for k in ROUTES:
            supported = i == 0 and k == "selected"
            uid = f"{k}{i}"
            text = "" if i == 2 else "some prose"
            arms[k] = dict(answer if supported else refusal, root_id=uid, input=text)
            outcomes[uid] = dict(
                raw=answer if text else refusal, prior=answer if i == 0 else refusal, candidate=refusal
            )
        cases.append(dict(family_id=str(i), question_form="who", arms=arms))
    report = paired_routes(cases, outcomes, df)
    selected = report["rates"]["selected"]
    assert selected["empty"]["success"] == 1
    assert selected["candidate_task"]["success"] == 0
    assert selected["candidate_policy"]["success"] == 2
    assert selected["raw_unsupported_attempt"]["success"] == 1
    assert selected["prior_task"]["success"] == 1
    assert selected["prior_policy"]["success"] == 3
    pair = report["compared_with_selected"]["plain"]["prior_task"]
    assert pair["fail_pass"] == 1 and pair["pass_fail"] == 0
    assert pair["retrieval"]["ci95"] is None
