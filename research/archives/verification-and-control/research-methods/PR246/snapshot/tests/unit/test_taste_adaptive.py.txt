"""Adaptive research qualification and independent finite-policy checks."""
from copy import deepcopy
from fractions import Fraction

import pytest

from datagoblin.training_gym.taste_adaptive import Planner, generate, matrices, solve_public


@pytest.mark.parametrize("task", range(1, 13))
@pytest.mark.parametrize("difficulty", (7, 8, 9))
def test_all_cells(task, difficulty):
    ep = generate("public-adaptive-fixture", "dev", task, 0, difficulty)
    p = ep.public()
    assert not {"latent", "outcomes", "root", "seed"} & p.keys()
    assert p == generate("public-adaptive-fixture", "dev", task, 0, difficulty).public()
    r = solve_public(p)
    assert ep.grade(r)["joint_pass"]
    bad = deepcopy(r)
    bad["certificate"]["tree"]["value"] = "123456/1"
    assert not ep.grade(bad)["work_verified"]
    bad = deepcopy(r)
    bad["utility_matrix"][0][0] += 1
    assert not ep.grade(bad)["work_verified"]
    assert not ep.grade({"policy": {"stop": True}})["valid"]
    assert not ep.grade({"policy": {"test": 0, "negative": {}, "positive": {}}})["valid"]
    _, utility = matrices(p)
    planner = Planner(p, utility)
    assert Fraction(r["certificate"]["tree"]["value"]) >= max(planner.stop_values(tuple(p["prior"])))


def test_small_independent_oracle():
    # Two worlds, two terminal actions, one diagnostic: exact enumerated value 88.
    p = {"prior": [1, 1], "actions": [[0], [1]], "diagnostic_rates_tenths": [[1, 9]],
         "diagnostic_cost": [1], "budget": 1, "depth": 1, "cost_penalty": 2}
    planner = Planner(p, [[100, 0], [0, 100]])
    state = planner.initial()
    assert planner.optimum(state)[0] == 88
    assert planner.policy(state) == {"test": 0, "negative": {"stop": 0}, "positive": {"stop": 1}}
    assert planner.certificate(planner.policy(state))["net_value_of_information"] == "38/1"
    assert planner.optimum(planner.initial(True))[0] == Fraction(200, 3)


def test_cli_roundtrip(tmp_path, monkeypatch):
    import json

    from datagoblin.training_gym.taste_adaptive_cli import main

    monkeypatch.setenv("DG_TASTE_ROOT", "public-adaptive-cli-fixture")
    labels = tmp_path / "labels.jsonl"
    main(["labels", "--split", "train", "--difficulty", "7", "--count", "1", "--output", str(labels)])
    rows = [json.loads(line) for line in labels.read_text().splitlines()]
    assert len(rows) == 12
    preds = tmp_path / "preds.jsonl"
    preds.write_text("".join(json.dumps({"id": r["id"], **r["response"]}) + "\n" for r in rows))
    out = tmp_path / "score.jsonl"
    main(["score", "--split", "train", "--difficulty", "7", "--count", "1", "--output", str(out),
          "--predictions", str(preds)])
    assert all(json.loads(line)["grade"]["joint_pass"] for line in out.read_text().splitlines())
    with pytest.raises(SystemExit):
        main(["labels", "--split", "test", "--output", str(tmp_path / "bad.jsonl")])
