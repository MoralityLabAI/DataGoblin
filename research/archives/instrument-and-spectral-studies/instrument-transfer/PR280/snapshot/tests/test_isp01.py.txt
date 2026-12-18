"""Independent evidence, adversarial submissions, and scientific controls."""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from research.isp01.run import export_task
from research.isp01.shift_gym import (
    Task,
    dyadic_spectral_fixture,
    exact_columns,
    exact_oracle,
    exact_proposal,
    matrix,
    numerical_diagnostics,
    numerical_proposal,
    public_tasks,
    verify_proposal,
)


def fixture(**changes):
    defaults = {
        "task_id": "fixture",
        "root_id": "root",
        "split": "train",
        "edge_exponents": (1, 10),
        "source": 0,
        "target": 2,
        "degree_limit": 2,
        "coefficient_bits": 11,
    }
    defaults.update(changes)
    return Task(**defaults)


def test_exact_polynomial_and_budget_boundary():
    task = fixture()
    assert exact_oracle(task)["coefficients"] == {"2": "2048"}
    assert verify_proposal(task, {"status": "reachable", "coefficients": {"2": "2048"}})["accepted"]
    assert exact_oracle(replace(task, coefficient_bits=10))["status"] == "coefficient_limited"
    assert exact_oracle(replace(task, degree_limit=1))["status"] == "degree_limited"


@pytest.mark.parametrize(
    "coefficients",
    [
        {"2": "4"},
        {"2": "-2048"},
        {"2": "NaN"},
        {"2": "2049"},
        {"3": "2048"},
        {"02": "2048"},
        {"2": "2048", "0": "1"},
        {"2": 2048},
        {"2": "1e1000000000"},
        {"2": "2_048"},
        {"2": "2048.0"},
        {"\u0662": "2048"},
    ],
)
def test_environment_rejects_fabricated_success(coefficients):
    assert not verify_proposal(fixture(), {"status": "reachable", "coefficients": coefficients})["accepted"]


def test_zero_bridge_and_noncyclic_source():
    blocked = fixture(edge_exponents=(1, None))
    assert exact_oracle(blocked)["status"] == "unreachable"
    assert exact_oracle(blocked)["exact_krylov_rank"] == 2
    assert not verify_proposal(blocked, {"status": "reachable", "coefficients": {"2": "2048"}})["accepted"]
    assert exact_oracle(fixture(source=2, target=0))["exact_krylov_rank"] == 1
    assert exact_oracle(fixture(source=1, target=1))["coefficients"] == {"0": "1"}


def test_matched_spectra_erase_reachability():
    open_task = fixture()
    blocked = fixture(edge_exponents=(1, None))
    assert np.array_equal(np.linalg.eigvals(matrix(open_task)), np.linalg.eigvals(matrix(blocked)))
    assert exact_oracle(open_task)["algebraically_reachable"]
    assert not exact_oracle(blocked)["algebraically_reachable"]


def test_rescaling_recovers_rank_while_budget_still_binds():
    task = next(task for task in public_tasks() if task.task_id == "n16-b4-a24-open")
    gold = exact_oracle(task)
    assert gold["exact_krylov_rank"] == 16
    assert gold["coefficient_log2"] == 84
    diagnostic = numerical_diagnostics(task, np.float64)
    assert diagnostic["raw_rank"] < 16
    assert diagnostic["rescaled_rank"] == 16
    assert verify_proposal(task, numerical_proposal(task, np.float64, rescale=True))["accepted"]
    limited = replace(task, coefficient_bits=32)
    assert numerical_proposal(limited, np.float64, rescale=True)["status"] == "coefficient_limited"


def test_rescaling_cannot_restore_edge_lost_during_input_rounding():
    task = fixture(edge_exponents=(1, 160), coefficient_bits=161)
    assert exact_oracle(task)["status"] == "reachable"
    assert numerical_diagnostics(task, np.float32)["stored_nonzero_edges"] == 1
    assert numerical_proposal(task, np.float32, rescale=True)["status"] == "unreachable"
    assert verify_proposal(task, numerical_proposal(task, np.float64, rescale=True))["accepted"]


def test_exact_oracle_matches_independent_symbolic_linear_system():
    sp = pytest.importorskip("sympy")
    for edges in ((1, 10), (None, 0, 2), (1, 2, None, 3), (0, 1, 3, 2)):
        for source in range(len(edges) + 1):
            task = fixture(
                edge_exponents=edges, source=source, target=len(edges), degree_limit=len(edges), coefficient_bits=128
            )
            operator = sp.zeros(task.dimension)
            for index, exponent in enumerate(edges):
                operator[index + 1, index] = 0 if exponent is None else sp.Rational(1, 2**exponent)
            vector = sp.eye(task.dimension)[:, source]
            target = sp.eye(task.dimension)[:, task.target]
            columns = sp.Matrix.hstack(*(operator**k * vector for k in range(task.dimension)))
            gold = exact_oracle(task)
            assert gold["exact_krylov_rank"] == columns.rank()
            assert gold["algebraically_reachable"] == (columns.row_join(target).rank() == columns.rank())


def test_public_splits_keep_root_variants_together():
    tasks = public_tasks()
    root_splits = {}
    dimensions = {}
    for task in tasks:
        root_splits.setdefault(task.root_id, set()).add(task.split)
        dimensions.setdefault(task.split, set()).add(task.dimension)
        assert verify_proposal(task, exact_proposal(task))["accepted"]
    assert len(tasks) == 300
    assert len(root_splits) == 60
    assert all(len(splits) == 1 for splits in root_splits.values())
    assert dimensions["train"].isdisjoint(dimensions["dev"] | dimensions["stress"])
    assert dimensions["dev"].isdisjoint(dimensions["stress"])


def test_training_export_scope():
    task = fixture()
    row = export_task(task)
    assert row["model_generated"] is False
    assert row["verification"]["accepted"]
    assert "fixture" not in row["id"]
    assert row["model_input_field"] == "prompt"
    with pytest.raises(ValueError, match="train roots"):
        export_task(replace(task, split="dev"))


@pytest.mark.parametrize("proposal", [None, [], "reachable", 1])
def test_malformed_submission_is_rejected(proposal):
    assert not verify_proposal(fixture(), proposal)["accepted"]


def test_dyadic_power_norm_via_independent_interval_products():
    for k in range(1, 20):
        products = []
        for start in range(1, 65):
            product = Fraction(1)
            for number in range(start, start + k):
                valuation = (number & -number).bit_length() - 1
                product *= Fraction(1, 2**valuation)
            products.append(product)
        assert max(products) == Fraction(1, 2 ** (k - k.bit_count()))
    rows = dyadic_spectral_fixture()["rows"]
    assert rows[-1]["root_of_power_norm"] > 0.5
    assert rows[-1]["root_of_power_norm"] < 0.501


def test_fraction_columns_are_exact_under_tiny_coupling():
    task = fixture(edge_exponents=(1000, 1000), coefficient_bits=2000)
    assert exact_columns(task)[2][2] == Fraction(1, 2**2000)
    assert verify_proposal(task, exact_proposal(task))["accepted"]
