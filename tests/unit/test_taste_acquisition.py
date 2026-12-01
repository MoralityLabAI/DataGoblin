"""Independent explicit-outcome checks for target-aware acquisition."""
import random
from copy import deepcopy
from fractions import Fraction

import pytest

from datagoblin.training_gym import taste_acquisition as a
from datagoblin.training_gym import taste_prospective as p


def direct_risk(post, targets):
    return sum((q * (1 - q) for q in (post.prediction(t) for t in targets)), Fraction(0)) / len(targets)


@pytest.mark.parametrize("difficulty", (13, 14, 15))
def test_exact_gain(difficulty):
    ep = a.generate("public-acquisition-fixture", "dev", 1, 0, difficulty)
    obs = a.Session(ep).observation()
    post = p.Posterior(obs, obs["history"])
    moments = a.Moments(post)
    targets = obs["holdout_rows"]
    assert moments.risk(targets) == direct_risk(post, targets)
    for row in sorted(map(int, obs["query_cost"]))[:3]:
        prob = post.prediction(row)
        neg = p.Posterior(obs, [*obs["history"], [row, 0]])
        pos = p.Posterior(obs, [*obs["history"], [row, 1]])
        after = (1 - prob) * direct_risk(neg, targets) + prob * direct_risk(pos, targets)
        assert moments.probability(row) == prob
        assert moments.gain(row, targets) == direct_risk(post, targets) - after


@pytest.mark.parametrize("arm", a.ARMS)
def test_controls_and_spend(arm):
    ep = a.generate("public-acquisition-fixture", "dev", 4, 0)
    record, grade = a.trial(ep, arm)
    assert grade["valid"] and grade["work_verified"]
    assert grade["spent"] == (0 if arm == "no_query" else ep.public["budget"])
    assert record["transcript"][-1]["request"]["kind"] == "finish"
    assert "result" not in record["transcript"][-1]


def test_exact_fill():
    assert a.exact_fill({"1": 1, "2": 2, "3": 2}, 4) == [2, 3]
    assert a.exact_fill({"1": 1, "2": 2}, 1) == [1]


def test_certificate_rejection():
    ep = a.generate("public-acquisition-fixture", "dev", 8, 0)
    session = a.Session(ep)
    before = session.observation()
    request = a.reference_request(before, "target", random.Random(0))
    bad = deepcopy(request)
    bad["acquisition"]["queries"][0]["gain"] = "1/1"
    with pytest.raises(ValueError):
        session.submit(bad)
    assert session.observation() == before
    assert not session.transcript
    session.submit(request)
    assert session.transcript[0]["request"]["acquisition"] == request["acquisition"]


def test_root_separation():
    ep = a.generate("public-acquisition-fixture", "dev", 1, 0)
    assert ep.public["id"] != p.generate("public-acquisition-fixture", "dev", 1, 0).public["id"]
    assert ep.public["id"] != a.generate("public-acquisition-fixture", "test", 1, 0).public["id"]
