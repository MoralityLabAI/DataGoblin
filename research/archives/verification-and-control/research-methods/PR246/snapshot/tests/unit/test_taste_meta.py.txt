"""Finite metacontrol checks independent of the fitted policy."""
from copy import deepcopy

import pytest

from datagoblin.training_gym import taste_meta as m


@pytest.mark.parametrize("level", (19, 20, 21))
def test_world(level):
    p, tape, outcomes = m.generate("public-fixture", "dev", 2, 0, level)
    w = m.World(p)
    assert (p, tape, outcomes) == m.generate("public-fixture", "dev", 2, 0, level)
    assert p["id"] != m.generate("public-fixture", "test", 2, 0, level)[0]["id"]
    assert not {"tape", "outcomes", "latent", "root"} & p.keys()
    assert w.opt(w.initial)[0] <= w.stats(w.initial)["stop"]
    row = m.rollout(w, tape, outcomes, "oracle", work=True)
    assert row["spend"] <= p["budget"]
    assert m.verify_trace(p, row["work"], tape)
    assert m.expected(w, "oracle") == pytest.approx(w.opt(w.initial)[0])
    bad = deepcopy(row["work"])
    bad[-1]["stop_loss"] += 1
    assert not m.verify_trace(p, bad, tape)
    assert not m.verify_trace(p, row["work"][:-1], tape)


def test_two_outcome_hand_calculation():
    p = {"budget": 1, "cost": [1, 1, 1, 1], "caps": [1, 0, 0, 0], "price": [0.01]*4,
         "prior": [1, 1], "rates": [[1, 9]]*4, "targets": [[1], [9]],
         "abstain_price": 0.25, "core_count": 2, "level": 19}
    w = m.World(p)
    s = w.initial
    assert w.stats(s)["stop"] == pytest.approx(.25)
    # After a positive signal P(h=1)=.9, target forecast=.82; negative gives .18.
    assert w.stats(w.child(s, 0, 1))["forecast"] == pytest.approx([.82])
    assert w.stats(w.child(s, 0, 0))["forecast"] == pytest.approx([.18])
    assert w.opt(s) == pytest.approx((.01+.82*.18, 0))


def test_budget_and_replication():
    p, _, _ = m.generate("public-fixture", "dev", 1, 0, 21)
    w = m.World(p)
    assert 3 not in w.available(w.initial)
    s = w.child(w.initial, 2, 1)
    assert 3 in w.available(s) and 2 not in w.available(s)
    assert w.remaining(s) == p["budget"]-2
    assert w.stats(s)["mass"] == [a*b for a, b in zip(p["prior"], p["rates"][2], strict=True)]
    s2 = w.child(s, 3, 1)
    assert w.stats(s2)["mass"] == [a*b*b for a, b in zip(p["prior"], p["rates"][2], strict=True)]


def test_independent_tree():
    p, _, _ = m.generate("public-independent", "dev", 1, 0, 19)
    w = m.World(p)

    def value(state):
        # No use of q() or cached opt(); explicit branching and costs.
        options = [w.stats(state)["stop"]]
        for action in w.available(state):
            prob = w.stats(state)["probs"][action]
            options.append(p["price"][action] + (1-prob)*value(w.child(state, action, 0))
                           + prob*value(w.child(state, action, 1)))
        return min(options)

    assert value(w.initial) == pytest.approx(w.opt(w.initial)[0])
    for row in w.label_rows():
        assert len(row["features"]) == 17
        assert row["action"] in w.available(tuple(row["state"]))


def test_fit_and_controls():
    roots = {s: "public-meta-fixture-"+s for s in ("train", "dev", "test")}
    report = m.campaign(roots, 1, [19])
    assert report["worlds"] == {"train": 12, "dev": 12, "test": 12}
    oracle = report["summary"]["oracle"]["expected_loss"]
    assert all(r["expected_loss"] >= oracle-1e-12 for r in report["summary"].values())
    assert report["summary"]["oracle"]["expected_regret"] < 1e-12
    with pytest.raises(ValueError):
        m.campaign(dict.fromkeys(roots, "same-root"), 1, [19])
