"""Public qualification fixtures; private evaluation roots are kept outside git."""

import json

import pytest

from datagoblin.research.gremlin_gym01 import FAMILIES, make_case, qualify, solve


@pytest.mark.parametrize("baseline", [False, True])
def test_topology_ambiguous(baseline):
    obs = {
        "family": "GR-01",
        "n": 4,
        "known": [],
        "candidates": [[0, 1], [0, 3], [1, 2], [2, 3]],
        "degree": [1, 1, 1, 1],
    }
    result = solve(obs, baseline=baseline)
    assert result == {
        "completion_count": 2,
        "certain": [],
        "possible": [(0, 1), (0, 3), (1, 2), (2, 3)],
    }


@pytest.mark.parametrize("baseline", [False, True])
def test_duplicate_evidence(baseline):
    row = {"root": 0, "value": [0, 1], "verified": True}
    obs = {
        "family": "GR-02",
        "claims": 2,
        "threshold": 2,
        "reports": [row, row, {"root": 1, "value": [0, 1], "verified": False}],
    }
    assert solve(obs, baseline=baseline) == {"counts": [1, 0], "corroborated": []}
    obs["reports"].append({"root": 2, "value": [0, 1], "verified": True})
    assert solve(obs, baseline=baseline) == {"counts": [2, 0], "corroborated": [0]}


@pytest.mark.parametrize("baseline", [False, True])
def test_attribution_abstention_and_duplicate_invariance(baseline):
    row = {"root": 0, "value": [3, 1], "verified": True}
    obs = {"family": "GR-03", "prior_weights": [1, 1], "reports": [row, row]}
    assert solve(obs, baseline=baseline) == {"posterior": [[3, 4], [1, 4]], "decision": "abstain"}
    obs["reports"].append({"root": 1, "value": [1, 2], "verified": True})
    assert solve(obs, baseline=baseline) == {"posterior": [[3, 5], [2, 5]], "decision": "abstain"}
    obs["reports"].append({"root": 2, "value": [3, 1], "verified": True})
    assert solve(obs, baseline=baseline) == {"posterior": [[9, 11], [2, 11]], "decision": "H0"}


@pytest.mark.parametrize("baseline", [False, True])
def test_transitive_flow(baseline):
    obs = {"family": "GR-04", "n": 3, "flows": [[0, 1], [1, 2]], "allowed": [[0, 1], [1, 2]]}
    assert solve(obs, baseline=baseline) == {"violations": [(0, 2)]}
    obs["flows"].append([2, 0])
    assert solve(obs, baseline=baseline) == {"violations": [(0, 2), (1, 0), (2, 0), (2, 1)]}


@pytest.mark.parametrize("family", ["GR-02", "GR-03"])
def test_conflicting_verified_provenance_fails_closed(family):
    obs = {
        "family": family,
        "reports": [
            {"root": 0, "value": [1, 1], "verified": True},
            {"root": 0, "value": [0, 1], "verified": True},
        ],
        "claims": 2,
        "threshold": 2,
        "prior_weights": [1, 1],
    }
    for baseline in (False, True):
        with pytest.raises(ValueError, match="inconsistent verified provenance"):
            solve(obs, baseline=baseline)


@pytest.mark.parametrize("family", FAMILIES)
def test_case_determinism_and_grade(family):
    case = make_case(family, 101)
    assert make_case(family, 101) == case
    assert len(case.root_id) == 64
    assert case.grade(solve(case.observation(), baseline=True))
    assert case.grade(json.loads(case.answer_json))
    assert not case.grade({"invalid": True})
    assert not case.grade(float("nan"))
    assert "answer_json" not in case.observation()
    obs = case.observation()
    obs.clear()
    assert case.observation()["family"] == family


def test_qualification():
    summary = qualify(80)
    assert set(summary) == set(FAMILIES)
    assert all(row["passed"] == row["total"] == 80 for row in summary.values())
    assert summary == qualify(80)


def test_invalid_generation_arguments():
    with pytest.raises(ValueError):
        make_case("unknown", 1)
    with pytest.raises(ValueError):
        make_case("GR-01", 1, size=17)
    with pytest.raises(ValueError):
        qualify(0)
