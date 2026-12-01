"""SE14 analytic fixed-input Jacobian qualification."""
import numpy as np
import pytest

from datagoblin.research.se14_jacobian import diagnose_aligned_write


@pytest.mark.parametrize("rank,values", [(1, 1), (1, 4), (3, 1), (5, 4)])
def test_complete_jacobian(rank: int, values: int) -> None:
    rng = np.random.default_rng(20271 + rank * 101 + values)
    for _ in range(8):
        k = rng.normal(size=rank)
        k /= np.linalg.norm(k)
        s = rng.normal(size=(rank, values))
        v = rng.normal(size=values)
        p = dict(bias=0.2, read_weight=0.9, residual_weight=-1.2, decay=0.95)

        def step(z: np.ndarray, k=k, v=v, p=p) -> np.ndarray:
            d = diagnose_aligned_write(z, k, v, **p)
            return d.decay * z + np.outer(k, d.gate * d.residual)

        d = diagnose_aligned_write(s, k, v, **p)
        columns = []
        h = 1e-5
        for i in range(s.size):
            e = np.zeros_like(s)
            e.flat[i] = 1.0
            col = (step(s + h * e) - step(s - h * e)) / (2.0 * h)
            assert np.allclose(d.jvp(e), col, rtol=1e-6, atol=1e-7)
            columns.append(col.ravel())
        mat = np.column_stack(columns)
        assert d.full_gain == pytest.approx(np.linalg.norm(mat, ord=2), abs=1e-6)
        z = rng.normal(size=s.shape)
        assert np.allclose(d.vjp(z).ravel(), mat.T @ z.ravel(), rtol=1e-6, atol=1e-7)
        assert d.full_gain <= d.ball_gain_bound(0.0) + 1e-10


def test_zero_norm_and_constant_gate() -> None:
    k = np.array([1.0, 0.0])
    s = np.zeros((2, 2))
    v = np.zeros(2)
    d = diagnose_aligned_write(s, k, v, bias=0.0, read_weight=1.0, residual_weight=1.0)
    assert d.full_gain is None
    assert np.isfinite(d.ball_gain_bound(1.0))
    with pytest.raises(ValueError, match="nondifferentiability"):
        d.jvp(s)
    c = diagnose_aligned_write(s, k, v, bias=0.0, read_weight=0.0, residual_weight=0.0)
    assert c.full_gain == pytest.approx(1.0)
    assert np.allclose(c.jvp(np.ones_like(s)), [[0.5, 0.5], [1.0, 1.0]])


def test_state_dependent_gate_can_expand() -> None:
    k = np.array([1.0, 0.0])
    s = np.array([[1.0, 0.0], [0.0, 0.0]])
    v = np.array([5.0, 0.0])
    d = diagnose_aligned_write(s, k, v, bias=-4.0, read_weight=4.0, residual_weight=0.0)
    assert d.frozen_gain == 1.0
    assert d.full_gain == pytest.approx(4.5)
