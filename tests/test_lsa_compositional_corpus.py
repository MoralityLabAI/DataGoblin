from datagoblin.training_gym import lsa_compositional_corpus as c


def test_dispatch():
    x = {"p": 2, "q": 2, "r": 1, "word": "(A^2.B)^2.C^1",
         "modules": {"A": 0, "B": 1, "C": 0}, "width": 16, "last_k": 3,
         "batch": 2, "input_slots": 10,
         "reads": {"A": {"workspace_count": 1, "input": True},
                   "B": {"workspace_count": 2, "input": False},
                   "C": {"workspace_count": 1, "input": False}}}
    a, _ = c.solve("dispatch", x)
    assert a["total_parameters"] == 9696
    assert a["visits_per_module"] == [5, 2]
    assert a["gradient_visits_per_module"] == [2, 1]
    assert a["forward_key_slots"] == 116 and a["gradient_key_slots"] == 36


def test_attachment():
    a, _ = c.solve("attachment", {"visits": 6, "last_k": 3, "sites": [0, 3, 5],
                                  "traces": [[1, 2], [], [3, 4, 5]]})
    assert a["invalid_sites"] == [0] and not a["valid_schedule"]
    assert a["attachments"] == {"3": [{"row": 0, "index": 1, "label": 2},
                                     {"row": 2, "index": 1, "label": 4}]}


def test_factorial():
    a, _ = c.solve("factorial", {"eval_count": 16, "seeds": [{"AA": 12, "AB": 10, "BA": 9, "BB": 8}],
                                 "joint_min": "1/4", "architecture_min": "1/8"})
    assert a["means"] == {"architecture": "1/8", "recipe": "1/16", "interaction": "1/16", "joint": "1/4"}
    assert a["passes"]


def test_portfolio():
    a, _ = c.solve("portfolio", {"cpu_budget": 4, "ram_cap": 2,
                                 "groups": [[{"id": 1, "cpu": 2, "ram": 2, "utility": 5},
                                             {"id": 2, "cpu": 3, "ram": 1, "utility": 5}],
                                            [{"id": 1, "cpu": 2, "ram": 2, "utility": 5},
                                             {"id": 2, "cpu": 1, "ram": 3, "utility": 100}]]})
    assert a == {"choices": [1, 1], "utility": 10, "cpu": 4}


def test_forecast():
    a, _ = c.solve("forecast_revision", {"observations": [
        {"observed": 0, "benefit": 1, "A": {"counts": [1, 1], "q": "1"},
         "B": {"counts": [1, 3], "q": "0"}}]})
    assert a == {"scores": {"A": {"rps": "1/4", "brier": "0"},
                            "B": {"rps": "9/16", "brier": "1"}}, "winner": "A"}


def test_matched_design():
    key = {"architecture": 0, "panel": 1, "seed": 2, "updates": 100, "order": 3, "count": 32}
    a, _ = c.solve("matched_design", {"rows": [
        {"id": 0, **key, "weight": "0", "correct": 16},
        {"id": 1, **key, "weight": "1/4", "correct": 20},
        {"id": 2, **key, "order": 4, "weight": "1/4", "correct": 30}]})
    assert a == {"pairs": [[0, 1]], "mean_delta": "1/8"}


def test_replay(tmp_path):
    p = tmp_path / "corpus"
    bundle = c.generate(p, train=32, dev=8, ood=8)
    report = c.verify(p)
    assert report["unique_roots"] == bundle["unique_roots"] == 288
    assert report["train_tokens"] is None
