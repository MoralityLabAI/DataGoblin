"""Qualification of constructed actions, calibration and model criticism."""
from copy import deepcopy
from fractions import Fraction

import pytest

from datagoblin.training_gym.taste_open import Planner, beta_likelihood, generate, solve_public


@pytest.mark.parametrize("task", range(1, 13))
@pytest.mark.parametrize("difficulty", (10, 11, 12))
def test_open_cells(task, difficulty):
    ep = generate("public-open-test-fixture", "dev", task, 0, difficulty)
    p = ep.public()
    assert not {"actual", "outside", "outcomes", "root", "seed", "actions"} & p.keys()
    assert p == generate("public-open-test-fixture", "dev", task, 0, difficulty).public()
    r = solve_public(p)
    assert ep.grade(r)["joint_pass"]
    bad = deepcopy(r)
    bad["certificate"]["audit"]["bayes_factor"] = "0/1"
    assert not ep.grade(bad)["work_verified"]
    bad = deepcopy(r)
    bad["stress_certificate"]["tree"]["mass"][0] = "-1"
    assert not ep.grade(bad)["work_verified"]
    assert not ep.grade({"policy": {"stop": [True]}})["valid"]
    assert Fraction(r["certificate"]["expansion_gain"]) >= 0
    assert Fraction(r["certificate"]["net_voi"]) >= 0
    assert r["certificate"]["domain_size"] >= 2


def test_beta_evidence():
    assert beta_likelihood(1, 1, 2, 1) == Fraction(1, 12)
    assert 3*beta_likelihood(1, 1, 2, 1) == Fraction(1, 4)
    assert beta_likelihood(2, 3, 0, 0) == 1
    assert beta_likelihood(2, 3, 1, 0) == Fraction(2, 5)
    assert beta_likelihood(2, 3, 2, 0) == Fraction(1, 5)


def test_repeated_probe_handcheck():
    # TASTE-08 is not needed here: a two-portfolio direction world has utilities 100/10.
    base = {"task": 1, "n": 1, "costs": [1], "budget": 1, "requires": [[]],
            "impacts": [1], "success": [1]}
    second = {**base, "impacts": [-1]}
    p = {"worlds": [base, second], "prior": [1, 1], "core_count": 1,
         "calibration": [[[1, 0]], [[0, 1]]], "audit": [[0, 0]],
         "diagnostic_cost": [1], "budget": 2, "depth": 2, "cost_penalty": 1}
    planner = Planner(p)
    q, rates = planner.predictive(planner.base, 0)
    assert q == Fraction(1, 2)
    assert rates == [Fraction(2, 3), Fraction(1, 3)]
    plus = planner.branch(planner.start, 0, 1)
    q, rates = planner.predictive(plus[0], 0)
    assert rates == [Fraction(3, 4), Fraction(1, 2)]
    assert q == Fraction(2, 3)
    # If first test positive, repeat then choose project only after another positive.
    policy = {"test": 0, "negative": {"stop": []}, "positive": {
        "test": 0, "negative": {"stop": []}, "positive": {"stop": [0]}}}
    # Conditional expected utility: world 0 has P(++ )=1/2, world 1 has P(++ )=1/6.
    assert planner.conditional_values(policy) == [Fraction(160, 3), Fraction(251, 3)]
    assert planner.certificate(policy)["tree"]["value"] == "137/2"


def test_cli_roundtrip(tmp_path, monkeypatch):
    import json

    from datagoblin.training_gym.taste_open_cli import main

    monkeypatch.setenv("DG_TASTE_ROOT", "public-open-cli-fixture")
    labels = tmp_path / "labels.jsonl"
    main(["labels", "--split", "train", "--difficulty", "10", "--count", "1", "--output", str(labels)])
    rows = [json.loads(line) for line in labels.read_text().splitlines()]
    assert len(rows) == 12
    assert all("grade" not in row for row in rows)
    preds = tmp_path / "preds.jsonl"
    preds.write_text("".join(json.dumps({"id": r["id"], **r["response"]}) + "\n" for r in rows))
    out = tmp_path / "score.jsonl"
    main(["score", "--split", "train", "--difficulty", "10", "--count", "1", "--output", str(out),
          "--predictions", str(preds)])
    assert all(json.loads(line)["grade"]["joint_pass"] for line in out.read_text().splitlines())
    with pytest.raises(SystemExit):
        main(["labels", "--split", "test", "--output", str(tmp_path / "bad.jsonl")])
