"""BPD-INFER-06 scoped counterexamples and synthetic quotient regression tests."""

from fractions import Fraction

import numpy as np

from Agonist.continuation_quotient import run_panel


def test_damping_continuous_lower_bound():
    a = Fraction(1, 5)
    f = (1 - a) ** 8 + 4 * a**2
    slope = -8 * (1 - a) ** 7 + 8 * a
    assert f - a * slope > Fraction(1, 4)
    assert f + (1 - a) * slope > Fraction(1, 4)


def test_nonlinear_fiber_counterexample():
    def t(z):
        x, y = z
        return x + x * y, y

    assert t((0, 1))[0] == 0
    assert t((1, 1))[0] != t((1, 0))[0]


def test_fixed_projection_does_not_multiply_independent_expectations():
    p = np.diag([1.0, 0.0])
    assert np.array_equal(p @ p, p)
    assert np.array_equal(np.linalg.matrix_power(p, 8), p)


def test_horizon_compression_and_heldout_shift():
    result = run_panel(seeds=(17,), horizons=(0, 4), ranks=(1, 5, 24))
    rows = result["rows"]

    def row(kind, h, rank, arm, split):
        return next(
            x for x in rows
            if (x["world"], x["horizon"], x["rank"], x["arm"], x["split"]) == (kind, h, rank, arm, split)
        )

    for kind in ("shift", "cycle"):
        for split in ("iid", "nuisance_shift"):
            learned = row(kind, 4, 5, "continuation_supervised", split)
            assert learned["direct_max_abs"] < 1e-8
            assert learned["extension_max_abs"] < 1e-8
            assert learned["closure_frobenius"] < 1e-8
            assert row(kind, 4, 24, "ordinary_pca", split)["extension_max_abs"] < 1e-8
            short = row(kind, 0, 1, "continuation_supervised", split)
            assert short["direct_max_abs"] < 1e-8
            assert short["extension_rmse"] > 0.1
            assert row(kind, 4, 1, "continuation_supervised", split)["direct_rmse"] > 0.1
