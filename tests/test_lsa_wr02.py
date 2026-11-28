"""LSA-WR-02 regression, including real CPU training smoke."""
import copy
import json
from collections import Counter

import pytest

from datagoblin.training_gym.lsa_wr02 import (
    CONDITIONS, digest, freeze, panel, prepare, ranked_score, reference,
    run, shuffled_rows, validate_forecast,
)


def test_placebo_preserves_labels_and_trace_marginals():
    rows = [
        {"id": str(i), "family": "xor", "depth": 3, "answer": i, "trace": [i, i+1]}
        for i in range(5)
    ] + [{"id": "d", "family": "dag_peak", "depth": 3, "answer": 1, "trace": []}]
    shuffled, stat = shuffled_rows(rows, 17)
    assert stat["changed"]["xor"] == 5
    assert Counter(tuple(x["trace"]) for x in rows) == Counter(tuple(x["trace"]) for x in shuffled)
    assert [{k: v for k, v in x.items() if k != "trace"} for x in rows] == [
        {k: v for k, v in x.items() if k != "trace"} for x in shuffled]
    assert rows[0]["trace"] == [0, 1]


def test_rps_and_forecast_contract():
    assert ranked_score([0]*9+[1], 1.0) == 0
    assert ranked_score([1]+[0]*9, 1.0) == 1
    request = {"forecast_keys": ["x"], "pair_keys": ["y"]}
    f = reference(request)
    validate_forecast(request, f)
    bad = copy.deepcopy(f)
    bad["distributions"]["x"] = [0.2]*10
    with pytest.raises(ValueError):
        validate_forecast(request, bad)
    bad = copy.deepcopy(f)
    bad["benefit_probability"]["y"] = float("nan")
    with pytest.raises(ValueError):
        validate_forecast(request, bad)


def test_panel_exact_root_exclusion():
    p = panel(20261129, 4, 2, set())
    keys = {r["id"] for rows in p.values() for r in rows}
    assert len(keys) == 64
    q = panel(20261130, 4, 2, keys)
    assert keys.isdisjoint({r["id"] for rows in q.values() for r in rows})


def test_real_cpu_smoke_and_commitments(tmp_path):
    pytest.importorskip("torch")
    p = tmp_path / "prepared"
    request = prepare("horn", "smoke", 20261129, p)
    assert "data" not in request and "data_seed" not in request
    assert request["host_sha256"] == digest(json.loads((p/"host.json").read_text()))
    frozen = p / "frozen.json"
    freeze(p/"request.json", None, frozen)
    host = json.loads((p/"host.json").read_text())
    host["data_seed"] += 1
    bad = p / "bad.json"
    bad.write_text(json.dumps(host))
    with pytest.raises(ValueError, match="host commitment"):
        run(p/"request.json", bad, frozen, tmp_path/"bad_run")
    out = tmp_path / "results"
    result = run(p/"request.json", p/"host.json", frozen, out)
    assert result["rows"] == result["expected_rows"] == 2*len(CONDITIONS)
    assert result["mock"] and not result["training_eligible"]
    for arch in ("A", "B"):
        receipts = [json.loads((out/f"{arch}-{cond}-137-2.json").read_text()) for cond in CONDITIONS]
        assert len({r["initial_sha256"] for r in receipts}) == 1
        assert len({r["order_sha256"] for r in receipts}) == 1
        assert len({r["costs"]["forward_visits"] for r in receipts}) == 1
        assert all("cosine" in r["true_gradient_alignment"] for r in receipts)


def test_historical_pilot_preparation(tmp_path):
    p = tmp_path / "pilot"
    request = prepare("horn", "pilot", 260204, p)
    assert len(request["historical_reference"]["sources"]) >= 2
    ref = request["historical_reference"]["forecast"]
    validate_forecast(request, ref)
    frozen = freeze(p/"request.json", None, p/"frozen.json", historical=True)
    assert frozen["forecast_source"] == "historical" and not frozen["mock"]
    assert frozen["forecast"] == ref
    with pytest.raises(ValueError, match="prospective forecast"):
        freeze(p/"request.json", None, p/"invalid.json")
    host = json.loads((p/"host.json").read_text())
    assert len(host["data"]["train"]) == 256
    assert len(host["data"]["ood"]) == 128
    assert len({row["id"] for rows in host["data"].values() for row in rows}) == 512
