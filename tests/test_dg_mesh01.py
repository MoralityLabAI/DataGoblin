import numpy as np
import pytest

from datagoblin.dg_mesh01 import ARMS, Proxy, campaign, choose, regret, roots


def test_split_and_oracle():
    splits = [{r.seed for r in roots(s, 16)} for s in ("train", "dev", "test")]
    assert sum(map(len, splits)) == len(set.union(*splits))
    for root in roots("test", 1):
        assert np.allclose(regret(root, choose(root.utility, root.feasible)), 0)
    with pytest.raises(ValueError, match="empty"):
        choose(np.zeros((1, 2)), np.zeros((1, 2), dtype=bool))


def test_action_permutation_and_feasibility():
    train = roots("train", 2)
    root = roots("dev", 1)[0]
    perm = np.array([4, 2, 0, 1, 3])
    for kind in ("recurrent", "convolution"):
        model = Proxy(kind, 7)
        model.fit(train)
        scores = model.score(root.x, root.family)
        shuffled = model.score(root.x[:, perm], root.family)
        assert np.allclose(shuffled, scores[:, perm])
        selected = choose(scores, root.feasible)
        shuffled_selected = choose(shuffled, root.feasible[:, perm])
        assert np.array_equal(selected, perm[shuffled_selected])
        assert root.feasible[np.arange(len(selected)), selected].all()


def test_campaign_report():
    report = campaign()
    assert report["evidence"] == "synthetic_random_feature_proxies_only"
    assert report["test_menus"] == 1536
    assert report["promotion_authorized"] is False
    assert report["selected_control"] in ("dg_dg", "liquid_liquid")
    assert set(report["regret"]) == set(ARMS)
    assert all(0 <= value <= 1 for value in report["regret"].values())
    assert all(report["scorer_calls_per_menu"][a] == 2 for a in ("dyad", "dg_dg", "liquid_liquid"))
    assert report["oracle_selector_regret_lower_bound"] <= min(
        report["regret"]["dg"], report["regret"]["liquid"]
    )
    assert np.isclose(
        report["disagreement"],
        report["dg_error_liquid_correct"] + report["liquid_error_dg_correct"],
    )
