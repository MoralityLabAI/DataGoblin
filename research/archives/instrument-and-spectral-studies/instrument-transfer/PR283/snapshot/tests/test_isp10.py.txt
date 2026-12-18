from dataclasses import replace
from fractions import Fraction

import pytest

from datagoblin.training_gym.isp10 import (
    Problem,
    export_training,
    propose,
    public_cases,
    split_error,
    verify,
)


def test_public_certificates():
    cases = public_cases()
    assert len(cases) == 120
    assert len({c.root for c in cases}) == 60
    roots = {}
    for c in cases:
        roots.setdefault(c.root, set()).add(c.split)
        receipt = verify(c.problem, propose(c.problem))
        assert receipt["accepted"]
        assert not receipt["analytic_proof_verified"]
    assert all(len(splits) == 1 for splits in roots.values())


@pytest.mark.parametrize(("p", "q", "m", "dimension"), [(1, 1, 3, 222), (1, 2, 7, 1182), (1, 10, 39, 36510)])
def test_known_thresholds(p, q, m, dimension):
    problem = Problem("split", p=p, q=q)
    assert propose(problem) == {"m": m, "dimension": dimension}
    assert split_error(m) < Fraction(p, q) <= split_error(m - 1)


def test_strict_boundary_and_nonminimal_candidate():
    boundary = split_error(3)
    problem = Problem("split", p=boundary.numerator, q=boundary.denominator)
    assert not verify(problem, {"m": 3, "dimension": 222})["accepted"]
    assert propose(problem)["m"] == 4
    problem = Problem("split", p=1, q=1)
    assert not verify(problem, {"m": 4, "dimension": 390})["accepted"]


def test_uniform_bound_and_adversarial_fields():
    p = Problem("reach", m=3)
    good = {"B": 1469, "exponent": 97780, "degree_min": 205, "degree_max": 221}
    assert propose(p) == good
    assert verify(p, good)["accepted"]
    for field in good:
        assert not verify(p, {**good, field: good[field] + 1})["accepted"]
    assert not verify(p, {**good, "B": True})["accepted"]
    assert not verify(p, {**good, "analytic_proof_verified": True})["accepted"]


def test_train_custody():
    cases = public_cases()
    train = tuple(c for c in cases if c.split == "train")
    assert len(export_training(train).splitlines()) == 40
    with pytest.raises(ValueError):
        export_training((next(c for c in cases if c.split == "dev"),))
    with pytest.raises(ValueError):
        export_training((replace(next(c for c in cases if c.split == "dev"), split="train"),))
    with pytest.raises(ValueError):
        export_training((train[0], train[0]))


def test_no_huge_materialization():
    p = Problem("reach", m=1_000_000)
    result = propose(p)
    assert verify(p, result)["accepted"]
    assert result["exponent"] > 10**12
