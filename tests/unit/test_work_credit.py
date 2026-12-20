"""Invented development examples only. No real coefficients or panel prompts."""

import json
from pathlib import Path

import pytest

from datagoblin.hillclimb.work_credit import decide, vectors
from datagoblin.hillclimb.work_eval import comparison, gates

MODEL = {"weights": [0] * 10 + [1], "threshold": 0.5}
PREFIX = "[North_Road:article] "


@pytest.mark.parametrize(
    "text,expected",
    [
        ("North Road is a 1994 drama film directed by Jen Day.", True),
        ("North Road was written and directed by Jen Day.", True),
        ("North Road, a film produced by Jane, was directed by Jen Day.", True),
        ("Jen Day directed the film North Road.", True),
        ("Directed by Jen Day, North Road won.", True),
        ("North Road is a movie. The director was Jen Day.", True),
        ("North Road is a film whose sequel was directed by Jen Day.", False),
        ("North Road inspired West Side, a film directed by Jen Day.", False),
        ("Another movie was directed by Jen Day.", False),
        ("A trailer for the film North Road was directed by Jen Day.", False),
        ("The trailer was for North Road. It was directed by Jen Day.", False),
        ("Jen Day directed the trailer for North Road.", False),
        ("A play about North Road was directed by Jen Day.", False),
        ("Jen Day directed the film West Side, unlike North Road.", False),
        ("North Road was directed by Jen Day Smith.", False),
        ("North Road was not directed by Jen Day.", False),
        ("North Road was edited by Jen Day.", False),
        ("North Road is a film. [Blue_Sky:lead] It was directed by Jen Day.", False),
    ],
)
def test_credit(text, expected):
    q = 'Who directed "North Road" for the screen?'
    assert decide(MODEL, q, PREFIX + text, "Jen Day") == ("Jen Day" if expected else "UNKNOWN")


@pytest.mark.parametrize(
    "text,expected",
    [
        ("North Road was released in 1994.", True),
        ("North Road is a 1994 movie.", True),
        ("In 1994, North Road premiered.", True),
        ("North Road opened on 1 July 1994.", True),
        ("North Road was not released in 1994.", False),
        ("North Road is a film whose album was released in 1994.", False),
        ("The restoration of North Road was released in 1994.", False),
        ("The book was released in 1994.", False),
        ("North Road is a film about 1994.", False),
    ],
)
def test_date(text, expected):
    q = 'Give the premiere year of the film "North Road".'
    assert decide(MODEL, q, PREFIX + text, "1994") == ("1994" if expected else "UNKNOWN")


def test_guard_overrides_score():
    q = 'Who directed "North Road" for the screen?'
    note = PREFIX + "The sequel to North Road was directed by Jen Day."
    assert list(vectors(q, note, "Jen Day"))
    assert decide({"weights": [1] * 11, "threshold": -100}, q, note, "Jen Day") == "UNKNOWN"
    assert decide(MODEL, q, note, "UNKNOWN") == "UNKNOWN"
    assert decide(MODEL, q, "", "Jen Day") == "UNKNOWN"


def test_control_transition_direction():
    rows = [dict(source=i, cluster=i // 2, bits=dict(dg06=i == 0, dg07=i > 0)) for i in range(4)]
    metric = comparison(rows, lambda r: r["bits"])["dg06_to_dg07"]
    assert (metric["pass_fail"], metric["fail_pass"]) == (1, 3)
    assert metric["delta"]["estimate"] == 0.5
    assert metric["shared_pages"]["clusters"] == 2


def test_denominator_and_joint_fail_closed():
    f = Path(__file__).resolve().parents[2] / "training/posttraining/gyms/dg_eval07/evidence/work.json"
    r = json.loads(f.read_bytes())
    assert gates(r) == r["checks"]
    assert not r["checks"]["generated_joint"]
    assert r["checks"]["scan_accuracy"] and not r["checks"]["scan_size"]
    r["groups"]["all"]["scan"]["supported_accuracy"] = None
    assert not gates(r)["scan_accuracy"]
    r["groups"]["all"]["forced"]["pair"]["dg06_to_dg07"]["delta"]["ci95"] = None
    assert not gates(r)["forced_gain"]
