"""Independent posterior checks, out-of-language separation and transaction integrity."""
import random
from copy import deepcopy
from fractions import Fraction

import pytest

from datagoblin.training_gym import taste_robust as r


@pytest.mark.parametrize("level", (13, 14, 15))
def test_classes_and_panel(level):
    episodes = [r.generate("public-robust-fixture", "dev", 1, i, level) for i in range(4)]
    assert {e.true_class for e in episodes} == {"core", "compound", "extension", "outside"}
    for ep in episodes:
        p = r.Session(ep).observation()
        groups = r.classes(p["n"], p["arity"])
        assert sum(map(len, groups)) == len(set().union(*map(set, groups)))
        assert ep.outside == all(ep.target not in g for g in groups)
        assert not {"target", "labels", "true_class", "outside"} & p.keys()
    p = r.Session(episodes[0]).observation()
    panel = r.Panel(p)
    query = next(iter(map(int, p["query_cost"])))
    targets = p["holdout_rows"][:3]
    neg = r.Panel({**p, "history": [*p["history"], [query, 0]]})
    pos = r.Panel({**p, "history": [*p["history"], [query, 1]]})
    for name, model in panel.panels.items():
        q = model.probability(query)
        after = (1-q)*neg.panels[name].risk(targets) + q*pos.panels[name].risk(targets)
        assert model.gain(query, targets) == model.risk(targets) - after


@pytest.mark.parametrize("arm", r.ARMS)
def test_controls(arm):
    ep = r.generate("public-robust-fixture", "dev", 3, 0)
    rec, grade = r.trial(ep, arm)
    assert grade["valid"] and grade["work_verified"]
    assert grade["spent"] <= ep.public["budget"]
    if arm != "adaptive_stop":
        assert grade["spent"] == ep.public["budget"]
    assert "result" not in rec["transcript"][-1]


def test_corruption():
    ep = r.generate("public-robust-fixture", "dev", 1, 0)
    session = r.Session(ep)
    obs = session.observation()
    req = r.reference_request(obs, "robust", random.Random(0))
    bad = deepcopy(req)
    bad["robust_receipt"]["model_check"]["extension_bayes_factor"] = "0/1"
    with pytest.raises(ValueError):
        session.submit(bad)
    assert session.observation() == obs
    assert not session.transcript
    session.submit(req)
    assert session.transcript[0]["request"]["extension"] == req["extension"]


def test_gate():
    assert r.activate({"model_check": {"alarm": False, "extension_posterior": "1/3"}})
    assert r.activate({"model_check": {"alarm": True, "extension_posterior": "0/1"}})
    assert not r.activate({"model_check": {"alarm": False, "extension_posterior": "1/4"}})


def test_exact_empty_history():
    p = {"n": 5, "arity": 2, "noise_tenths": 1, "history": []}
    panel = r.Panel(p)
    check = panel.model_check(panel.best_extension())
    assert check["class_evidence"] == ["1/1"] * 3
    assert check["base_fair_coin_e"] == check["extension_bayes_factor"] == "1/1"
    assert check["extension_posterior"] == "1/3"
    assert panel.panels["nominal"].probability(0) == Fraction(1, 2)
