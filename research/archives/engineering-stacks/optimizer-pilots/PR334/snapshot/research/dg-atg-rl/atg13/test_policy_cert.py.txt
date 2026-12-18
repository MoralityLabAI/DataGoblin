"""Offline numerical cross-checks for the exact interval construction."""

from fractions import Fraction as F
from random import Random

import mpmath as mp

from policy_cert import (classify, curvature, exp_neg, kl, log_point, reward_gain,
                         search, verify)

mp.mp.dps = 120


def m(x):
    return mp.mpf(x.numerator) / x.denominator


def oracle(state, step):
    z, d = [[m(x) for x in row] for row in state]
    z = [x - max(z) for x in z]
    d = [x - d[0] for x in d]
    p = [mp.exp(x) for x in z]
    total = sum(p)
    return mp.log(sum(w * mp.exp(m(step) * v) for w, v in zip(p, d, strict=True)) / total) - m(step) * sum(w * v for w, v in zip(p, d, strict=True)) / total


def check(interval, truth):
    lo, hi = interval
    assert m(lo) - mp.mpf('1e-100') <= truth <= m(hi) + mp.mpf('1e-100')


def test_scalar():
    for bits in (16, 32, 64, 96):
        for x in (F(0), -F(1, 3), -F(17, 5), -F(1000), -F(1, 1 << 80)):
            check(exp_neg(x, bits), mp.exp(m(x)))
        for x in (F(1), F(2), F(1, 10**20), F(10**20), F(13, 7)):
            check(log_point(x, bits), mp.log(m(x)))


def test_kl_curvature():
    rng = Random(137)
    for _ in range(30):
        state = tuple(tuple(F(rng.randrange(-20, 21), 7) for _ in range(5)) for _ in range(2))
        for step in (F(1, 10**12), F(1, 100), F(1, 2), F(3)):
            truth = oracle(state, step)
            check(kl(state, step, 64), truth)
            check(curvature(state, step, 96), truth)
    s = ((F(0), F(0)), (F(1), F(-1)))
    assert kl(s, F(1, 10**12), 32)[1] > F(1, 10**24)
    assert curvature(s, F(1, 10**12), 32)[1] < F(1, 10**24)


def test_search():
    s = (((F(0), F(0)), (F(1), F(-1))),)
    cap = F(1)
    for budget, width in ((F(1, 100), F(1, 1 << 20)), (F(1, 10**24), F(1, 1 << 55))):
        c = (((F(1),), budget),)
        out = search(s, c, cap, width=width, precisions=(32, 64, 96, 128))
        assert verify(s, c, cap, out, width)
        lo, hi, _, _, status = out
        assert status == 'bracket' and hi - lo <= width
        assert oracle(s[0], lo) <= m(budget) < oracle(s[0], hi)
        assert not verify(s, c, cap, (hi, hi, 96, 96, 'cap'), width)
    zero = (((F(1),), F(0)),)
    assert classify(s, zero, F(1, 10**100), 32) == 'outside'
    const = (((F(0), F(0)), (F(7), F(7))),)
    out = search(const, zero, cap)
    assert out[-1] == 'cap' and verify(const, zero, cap, out)
    p = search(s, (((F(1),), F(1, 100)),), cap, steps=0)
    assert p[-1] == 'partial' and verify(s, (((F(1),), F(1, 100)),), cap, p)


def test_shift_and_reward():
    state = ((F(-3), F(2), F(1)), (F(2), F(1), F(-1)))
    shifted = tuple(tuple(v + F(10**20) for v in row) for row in state)
    assert kl(state, F(1, 10), 64) == kl(shifted, F(1, 10), 64)
    lo, hi = reward_gain((F(0), F(0)), (F(1), F(-1)), (F(1), F(0)), F(1, 10))
    assert 0 < lo < hi
    check((lo, hi), 1 / (1 + mp.exp(-mp.mpf('0.2'))) - mp.mpf('0.5'))
