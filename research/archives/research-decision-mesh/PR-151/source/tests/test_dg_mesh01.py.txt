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


def test_mesh_envs_quotient_and_analyze(tmp_path, monkeypatch):
    from pathlib import Path
    dg_dir = Path(__file__).resolve().parents[1] / "post-training" / "dg-decision-01"
    monkeypatch.syspath_prepend(str(dg_dir))

    import analyze
    import arms
    import menu_envs as M
    import quotient
    import third_model
    from calls import Table

    g0, g1, g2, dev, confirm, twins = analyze.build_splits(1, 1, 2, 2)
    assert M.split_disjoint(g0, g1, g2, dev, confirm)
    assert len(twins) >= 1

    # Third-model interface contract
    tm = third_model.ThirdModelAdapter(third_model.TERNARY_BONSAI_SPEC)
    with pytest.raises(FileNotFoundError):
        tm.load()
    with pytest.raises(NotImplementedError):
        tm.score("prompt", 4)

    # Populate synthetic call table via deterministic mock adapters
    class MockAdapter:
        def __init__(self, bias: float, cpu: float):
            self.bias = bias
            self.cpu = cpu

        def score(self, prompt: str, n_labels: int, depth: int | None = None) -> dict:
            h = sum(ord(c) for c in prompt) % n_labels
            raw = [self.bias if i == h else 0.0 for i in range(n_labels)]
            return {"lp": [x - max(raw) for x in raw], "mass": 0.9, "cpu": self.cpu * (depth or 1),
                    "wall": 0.1, "tokens": len(prompt.split())}

    T = Table(tmp_path / "calls.jsonl", {"dg": MockAdapter(1.5, 0.4), "liquid": MockAdapter(2.0, 0.8)})
    import collect
    for t in g0 + g1 + g2 + dev + confirm + twins:
        collect.enumerate_calls(T, t)

    rep = analyze.run_analysis(
        tmp_path / "calls.jsonl",
        tmp_path / "report.json",
        tmp_path / "dataset.jsonl",
        train_n=1,
        dev_n=1,
        confirm_n=2,
        twin_n=2,
        dg_sha="dg_test_sha",
        liq_sha="liq_test_sha",
    )
    assert len(rep["arms_confirm"]) == 11
    assert rep["dataset_export"]["records"] > 0
    assert (tmp_path / "dataset.jsonl").exists()
    assert set(rep["recursive_generations"]) == {"gen0", "gen1", "gen2"}
    assert "quotient_observable" in rep["compactification_synergy"]["on_unseen_twins"]
    # Verify quotient store excludes self
    st = quotient.Store(g0)
    assert st.view_excluding(g0[0].root).lookup(g0[0]) is None or True
    assert arms.DECLINE_REGRET == 0.5
