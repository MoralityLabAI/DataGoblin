"""Offline population and paired-activation qualification; no provider calls."""
import copy
import json

import numpy as np
import pytest

from Agonist import genesis05 as pop
from Agonist import genesis09 as mech


class Fake:
    def __init__(self):
        self.fits = {}
        self.calls = []

    def fit(self, arm, rows):
        self.fits[arm] = rows
        return arm

    def sample(self, key, prompt, effort, cap, snapshot=None):
        self.calls.append(key)
        p = json.loads(prompt)["problem"]
        x = p["start"]
        if "operations" in p:
            for a, b in p["operations"]:
                x = (a * x + b) % p["modulus"]
        else:
            for _ in range(p["steps"]):
                x = p["next"][x]
        return {"object": {"answer": x}, "input_tokens": 10, "output_tokens": 5, "clean": True}


def test_population_fixture_and_equal_row_counts():
    assert pop.fixture() == {"status": "fixture_pass", "unique_train_roots": 32,
                             "calibration_roots": 16, "transfer_roots": 16, "provider_calls": 0}
    tasks, rows = pop.training_population(8)
    assert all(len(r) == 8 for r in rows.values())
    assert tasks["mixed"] == tasks["mixed_certificate"]
    assert all(set(json.loads(r[1]["content"])) == {"answer"} for r in rows["mixed"])
    assert all(set(json.loads(r[1]["content"])) == {"answer", "certificate"}
               for r in rows["mixed_certificate"])
    with pytest.raises(ValueError, match="multiple of four"):
        pop.training_population(5)


def test_population_matrix():
    p = Fake()
    result = pop.run_population(p, 8, 4)
    assert len(p.fits) == 4
    assert len(result["records"]) == len(p.calls) == 80
    assert all(r["correct"] for r in result["records"])
    assert all(v["pareto_nondominated"] for panel in result["profiles"].values() for v in panel.values())
    train = {root for row in result["lineage"].values() for root in row["training_roots"]}
    assert train.isdisjoint(r["root"] for r in result["records"])
    assert {r["band"] for r in result["records"] if r["panel"] == "transfer"} == {"medium", "long"}


def test_pareto_strict_dominance():
    rows = [{"arm": arm, "family": "affine", "band": "short", "correct": ok, "output_tokens": tokens}
            for arm, ok, tokens in (("a", True, 10), ("b", False, 10), ("c", True, 20))]
    p = pop.profiles(rows)
    assert p["a"]["pareto_nondominated"]
    assert p["b"]["dominated_by"] == ["a"]
    assert p["c"]["dominated_by"] == ["a"]


def test_mech_fixture_and_pair_order():
    base, adapted = mech.fixture_pair()
    result = mech.analyze(base, adapted)
    assert result["capture_kind"] == "fixture"
    assert result["roots"] == 8 and result["passes"] == 3
    assert not result["causal_claim"]
    assert result["pass_metrics"][0]["mean_relative_adapter_drift"] == 0
    p2 = result["pass_metrics"][1]
    assert p2["linear_cka"] == pytest.approx(1)
    assert p2["base_relative_step"] == pytest.approx(0.5)
    assert p2["adapter_relative_step"] == pytest.approx(0.2)
    assert p2["paired_step_change"]["mean_delta"] == pytest.approx(-0.3)
    adapted["rows"].reverse()
    assert mech.analyze(base, adapted) == result


def test_mech_reject_unmatched_metadata_and_roots():
    base, adapted = mech.fixture_pair()
    changed = copy.deepcopy(adapted)
    changed["rows"][0]["token_index"] += 1
    with pytest.raises(ValueError, match="unmatched roots"):
        mech.analyze(base, changed)
    changed = copy.deepcopy(adapted)
    changed["layer"] += 1
    with pytest.raises(ValueError, match="unmatched trace metadata"):
        mech.analyze(base, changed)
    changed = copy.deepcopy(adapted)
    changed["rows"][0]["states"][0][0] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        mech.analyze(base, changed)
    changed = copy.deepcopy(adapted)
    changed["rows"][0]["root"] = changed["rows"][1]["root"]
    with pytest.raises(ValueError, match="duplicate root"):
        mech.analyze(base, changed)


def test_mech_degenerate_and_load(tmp_path):
    base, adapted = mech.fixture_pair()
    path = tmp_path / "trace.json"
    path.write_text(json.dumps(base), encoding="utf-8")
    trace, sha = mech.load_trace(path)
    assert trace == base and mech.valid_hash(sha)
    assert mech.cka(np.ones((4, 3)), np.ones((4, 3))) is None
    base["rows"][0]["states"][0] = [0, 0, 0]
    with pytest.raises(ValueError, match="degenerate"):
        mech.analyze(base, adapted)
