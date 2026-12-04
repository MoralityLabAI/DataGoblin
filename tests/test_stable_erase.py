import numpy as np
import pytest

from datagoblin.research.stable_erase import (
    COUNTERFACTUAL_ARMS,
    aligned_delta,
    apply_counterfactual_step,
    arm_transition_gain,
    erase_replay,
    factors,
    rank_one_gain,
)


def test_gain_oracle():
    rng = np.random.default_rng(0)
    for d in (1, 2, 8, 32):
        for _ in range(64):
            k = rng.normal(size=d)
            k /= np.linalg.norm(k)
            b = rng.random(d)
            for mode in ("asym", "symmetric", "scalar"):
                left_vec, right_vec = factors(k, b, mode)
                expected = np.linalg.norm(np.eye(d) - np.outer(left_vec, right_vec), 2)
                assert rank_one_gain(left_vec, right_vec) == pytest.approx(expected, abs=1e-12)


def test_exact_switched_witness():
    ks = np.tile([[0.6, 0.8], [0.8, 0.6]], (2048, 1))
    bs = np.tile([[1.0, 0.0], [0.0, 1.0]], (2048, 1))
    state = np.array([[3.0], [-2.0]])
    a = erase_replay(state, ks, bs, "asym")
    assert a.expansive_steps == len(ks)
    assert a.final_log10_ratio is not None and a.final_log10_ratio >= 2048 * np.log10(1.1)
    for mode in ("symmetric", "scalar"):
        r = erase_replay(state, ks, bs, mode)
        assert r.expansive_steps == 0
        assert r.max_log10_ratio is not None and r.max_log10_ratio <= 1e-10
    np.testing.assert_array_equal(state, [[3.0], [-2.0]])


def test_aligned_energy_identity():
    rng = np.random.default_rng(1)
    for _ in range(256):
        k = rng.normal(size=16)
        k /= np.linalg.norm(k)
        b = rng.random(16)
        s = rng.normal(size=(16, 8))
        v = rng.normal(size=8)
        c = b @ (k * k)
        read = k @ s
        out = aligned_delta(s, k, b, v)
        lhs = np.linalg.norm(out) ** 2 - np.linalg.norm(s) ** 2
        rhs = c * (v @ v - read @ read) - c * (1 - c) * np.linalg.norm(v - read) ** 2
        assert lhs == pytest.approx(rhs, abs=1e-10)


def test_zero_and_invalid():
    k = np.array([[1.0, 0.0]])
    b = np.ones_like(k)
    zero = erase_replay(np.zeros((2, 1)), k, b, "scalar")
    assert zero.final_log10_ratio is None and not zero.annihilated
    killed = erase_replay(np.array([[1.0], [0.0]]), k, b, "scalar")
    assert killed.final_log10_ratio is None and killed.annihilated
    with pytest.raises(ValueError):
        factors(np.array([2.0, 0.0]), b[0], "scalar")
    with pytest.raises(ValueError):
        factors(k[0], -b[0], "symmetric")


def test_extreme_scales_and_empty_trace():
    keys = np.array([[1.0, 0.0]])
    gates = np.ones_like(keys)
    for scale in (1e-300, 1e300):
        r = erase_replay(np.array([[0.0], [scale]]), keys, gates, "scalar")
        assert r.initial_norm == pytest.approx(scale, rel=1e-12, abs=0)
        assert r.final_log10_ratio == pytest.approx(0.0)
        assert not r.annihilated
    with pytest.raises(ValueError):
        erase_replay(np.ones((2, 1)), keys[:0], gates[:0], "unknown")


def test_counterfactual_arms_nonexpansive_and_identical_writes():
    rng = np.random.default_rng(42)
    k = rng.normal(size=16)
    k /= np.linalg.norm(k)
    b = rng.uniform(0.1, 0.9, size=16)
    s = rng.normal(size=(16, 8))
    v = rng.normal(size=8)
    c = float(b @ (k * k))
    wl, wr = c * k, v

    for arm in COUNTERFACTUAL_ARMS:
        g = arm_transition_gain(k, b, arm)
        if arm != "A_native_asym":
            assert g <= 1.0 + 1e-12
        out = apply_counterfactual_step(s, k, b, arm, write_left=wl, write_right=wr, value=v, reset=True)
        assert np.isfinite(out).all()

    # Arms B-E must have strictly identical additive write term (difference vs zero-write equals outer(wl, wr)).
    expected_write = np.outer(wl, wr)
    for arm in ("B_symmetric", "C_scalar_key", "D_spectral_norm", "E_key_aligned_proj"):
        with_w = apply_counterfactual_step(s, k, b, arm, write_left=wl, write_right=wr)
        no_w = apply_counterfactual_step(s, k, b, arm)
        np.testing.assert_allclose(with_w - no_w, expected_write, atol=1e-12)
