"""Prospective intervention checks, including evaluator-owned preregistration."""
from copy import deepcopy
from fractions import Fraction

import pytest

from datagoblin.training_gym.taste_prospective import (
    Posterior,
    evaluate,
    generate,
    grammar,
    reference_request,
    trial,
    validate_program,
)


@pytest.mark.parametrize("task", range(1, 13))
@pytest.mark.parametrize("difficulty", (13, 14, 15))
def test_prospective_cells(task, difficulty):
    ep = generate("public-prospective-fixture", "dev", task, 0, difficulty)
    p = ep.public
    assert p == generate("public-prospective-fixture", "dev", task, 0, difficulty).public
    assert not {"target", "labels", "outside", "true_class"} & p.keys()
    assert not set(p["holdout_rows"]) & (set(map(int, p["query_cost"])) | {r for r, _ in p["initial"]})
    record, grade = trial(ep)
    assert grade["valid"] and grade["work_verified"]
    assert 0 <= grade["holdout_brier"] <= 1
    assert 0 <= grade["expected_brier_regret"] <= 1
    assert grade["spent"] <= p["budget"]
    assert record["transcript"][-1]["request"]["kind"] == "finish"
    assert "result" not in record["transcript"][-1]


def test_prior_and_exact_prediction():
    # Uniform signed semantic classes are balanced before seeing a label.
    p = {"n": 2, "arity": 2, "noise_tenths": 1}
    post = Posterior(p, [])
    assert post.prediction(0) == Fraction(1, 2)
    assert post.prediction(0, True) == Fraction(1, 2)
    assert post.model_evidence()["bayes_factor"] == "1/1"
    post = Posterior(p, [[0, 1]])
    assert post.prediction(0) == Fraction(41, 50)
    # Independent evaluation of one constructed program: x0 XOR NOT x1.
    code = [0, 0, 2, 1, 1]
    assert [evaluate(code, r) for r in range(4)] == [1, 0, 0, 1]
    assert validate_program(code, 2, 2) == 9
    assert 9 in grammar(2, 2)[1]


def test_freeze_and_rejection():
    ep = generate("public-prereg-fixture", "train", 1, 0)
    session = ep.session()
    before = session.observation()
    req = reference_request(before)
    bad = deepcopy(req)
    bad["receipt"]["bayes_factor"] = "0/1"
    with pytest.raises(ValueError):
        session.submit(bad)
    assert session.observation() == before
    assert not session.transcript
    result = session.submit(req)
    req["row"] = -1
    assert session.transcript[0]["request"]["row"] == result["row"]
    with pytest.raises(ValueError):
        session.submit(session.transcript[0]["request"])
    final = reference_request(session.observation(), "no_query")
    bad = deepcopy(final)
    bad["forecasts"][0] = "1/0"
    with pytest.raises(ValueError):
        session.submit(bad)
    bad = deepcopy(final)
    bad["leave_last_out"][0] = "0/1"
    with pytest.raises(ValueError):
        session.submit(bad)
    assert session.submit(final)["work_verified"]
    with pytest.raises(ValueError):
        session.submit(final)


def test_oog_and_root_split():
    for i in range(256):
        ep = generate("public-oog-fixture", "dev", 2, i, 13)
        if ep.outside:
            core, compound = grammar(ep.public["n"], ep.public["arity"])
            assert ep.target not in core and ep.target not in compound
            break
    else:
        pytest.fail("fixture did not encounter an outside-language target")
    assert ep.public["id"] != generate("public-oog-fixture", "test", 2, i, 13).public["id"]


def test_cli_roundtrip(tmp_path, monkeypatch):
    import json

    from datagoblin.training_gym.taste_prospective_cli import main

    monkeypatch.setenv("DG_TASTE_ROOT", "public-prospective-cli-fixture")
    labels = tmp_path / "labels.jsonl"
    main(["labels", "--split", "train", "--difficulty", "13", "--output", str(labels)])
    rows = [json.loads(line) for line in labels.read_text().splitlines()]
    assert len(rows) == 12
    assert all("grade" not in row for row in rows)
    preds = tmp_path / "preds.jsonl"
    preds.write_text("".join(json.dumps({"id": r["observation"]["id"], "requests": [x["request"]
                           for x in r["transcript"]]}) + "\n" for r in rows))
    out = tmp_path / "replay.jsonl"
    main(["replay", "--split", "train", "--difficulty", "13", "--predictions", str(preds), "--output", str(out)])
    assert all(json.loads(line)["grade"]["valid"] for line in out.read_text().splitlines())
    with pytest.raises(SystemExit):
        main(["labels", "--split", "test", "--output", str(tmp_path / "bad.jsonl")])
