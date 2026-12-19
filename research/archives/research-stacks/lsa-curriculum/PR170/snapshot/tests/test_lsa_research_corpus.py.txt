import json
from fractions import Fraction

import pytest

from datagoblin.training_gym import lsa_research_corpus as c


def test_exact_arithmetic():
    answer, _ = c.solve("accounting", {"width": 32, "modules": 2, "word": [0, 1, 0, 1],
                                       "last_k": 3, "batch": 8, "batches": 10})
    assert answer["parameters"] == 27552
    assert answer["forward_visits"] == 320
    assert answer["gradient_visits"] == 240
    assert answer["gradient_visits_per_module_per_example"] == [1, 2]
    answer, _ = c.solve("trace_geometry", {"norm_ratio": "2", "cosine": "-1/2",
                                            "weight_cap": "1/4", "norm_cap": "1/2",
                                            "descent_floor": "9/10"})
    assert answer == {"weight": "1/10", "retained_descent": "9/10", "relative_aux_norm": "1/5"}
    answer, _ = c.solve("calibration", {"bin_counts": [1, 1, 2], "observed_bin": 2,
                                         "benefit_probability": "3/4", "benefit": 1})
    assert answer == {"rps": "5/32", "brier": "1/16"}
    assert c.sign_tail([1, 2, 0, -1]) == (2, 3, Fraction(1, 2))
    assert c.sign_tail([0, 0]) == (0, 0, Fraction(1))
    assert c.holm_for_primary(Fraction(1, 16), [Fraction(1, 32), Fraction(1, 2)]) == Fraction(1, 8)


def test_replay_and_tamper(tmp_path):
    out = tmp_path / "data"
    bundle = c.generate(out, train=32, dev=8, ood=8)
    assert bundle["unique_roots"] == 6*48
    assert c.verify(out) == bundle
    gold = out/"train"/"gold.jsonl"
    rows = gold.read_text().splitlines()
    row = json.loads(rows[0])
    row["answer"] = {}
    rows[0] = c.canonical(row)
    gold.write_text("\n".join(rows)+"\n")
    with pytest.raises(AssertionError):
        c.verify(out)


def test_research_decision_both_outcomes():
    positive = {"panel_effects": [[8]*8, [9]*8], "min_panel_mean": "2",
                "minimum_positive_blocks": 6, "alpha": "1/20", "other_p": ["1/2", "1/4"]}
    answer, _ = c.solve("decision", positive)
    assert answer["replicated"] is True
    negative = {**positive, "panel_effects": [[8]*8, [-1]*8]}
    answer, _ = c.solve("decision", negative)
    assert answer["replicated"] is False and not answer["gates"]["effect"]
