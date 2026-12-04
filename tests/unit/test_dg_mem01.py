import numpy as np
import pytest

from datagoblin.training_gym.dg_mem01 import FAMILIES, Memory, Retrieval, key, run


def test_delta_write_and_overwrite():
    m = Memory(2048, False, False, False)
    k = key(5, m.banks, m.block)
    m.write(5, 3)
    np.testing.assert_allclose(m.state.T @ k, np.eye(16)[3], atol=1e-6)
    m.write(5, 7)
    np.testing.assert_allclose(m.state.T @ k, np.eye(16)[7], atol=1e-6)


def test_restore_and_validation():
    m = Memory(8192, True, False, True)
    assert m.read(9, 1) is None
    m.write(9, 2)
    payload = m.snapshot()
    other = Memory(8192, True, False, True)
    other.restore(payload)
    assert other.snapshot() == payload
    assert other.read(9, 1) == m.read(9, 1)
    with pytest.raises(ValueError):
        other.restore(payload[:-1])
    with pytest.raises(ValueError):
        other.restore(np.full(other.state.shape, np.nan, dtype="<f4").tobytes())


def test_fifo_and_exact_budget():
    m = Retrieval(24)
    m.write(1, 2)
    m.write(2, 3)
    m.write(1, 4)
    assert m.read(1, 0) == 4
    m.write(3, 5)
    assert m.read(1, 0) is None
    payload = m.snapshot()
    assert len(payload) == 24
    fresh = Retrieval(24)
    fresh.restore(payload)
    assert fresh.read(3, 0) == 5
    assert fresh.snapshot() == payload


def test_paired_roots_and_oracle():
    report = run(2, 8, 2048, 10)
    rows = report["rows"]
    assert len(rows) == 2 * len(FAMILIES) * 9
    assert report["oracle_correct"] == 2 * len(FAMILIES)
    assert all(row["bytes"] == 2048 for row in rows)
    assert all(row["correct"] for row in rows if row["arm"] == "retrieval")
    again = run(2, 8, 2048, 10)["rows"]
    assert [{k: v for k, v in row.items() if k != "seconds"} for row in rows] == [
        {k: v for k, v in row.items() if k != "seconds"} for row in again
    ]
