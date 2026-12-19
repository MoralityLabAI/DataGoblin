"""Offline dyadic polynomial synthesis for damped polar; exact residual bounds."""

import json
import math
from fractions import Fraction as Q

import numpy as np
from numpy.polynomial import chebyshev as cheb

from pilot import damped_ns, polar

BUCKETS = (16, 64, 256, 1024)
DEGREES = (3, 5, 7, 11, 15)


def add(a, b):
    out = [Q(0)] * max(len(a), len(b))
    for i, v in enumerate(a):
        out[i] += v
    for i, v in enumerate(b):
        out[i] += v
    return out


def mul(a, b):
    out = [Q(0)] * (len(a) + len(b) - 1)
    for i, u in enumerate(a):
        for j, v in enumerate(b):
            out[i + j] += u * v
    return out


def scale(a, s):
    return [s * v for v in a]


def power_on_unit(coeffs):
    """Exact coefficients of p(2t-1), for t in [0,1]."""
    prev, cur = [Q(1)], [Q(-1), Q(2)]
    result = [coeffs[0]]
    for c in coeffs[1:]:
        result = add(result, scale(cur, c))
        prev, cur = cur, add(mul([Q(-2), Q(4)], cur), scale(prev, -1))
    return result


def bernstein(power):
    n = len(power) - 1
    return [sum((power[j] * Q(math.comb(k, j), math.comb(n, j)) for j in range(k + 1)), Q(0))
            for k in range(n + 1)]


def split(b):
    left, right = [b[0]], [b[-1]]
    while len(b) > 1:
        b = [(u + v) / 2 for u, v in zip(b[:-1], b[1:], strict=True)]
        left.append(b[0])
        right.append(b[-1])
    return left, right[::-1]


def residual_bound(coeffs, a, depth=5):
    """Exact upper bound on |1-x*p(x)^2| for x in [a,1]."""
    p = power_on_unit(coeffs)
    residual = add([Q(1)], scale(mul([a, 1 - a], mul(p, p)), -1))
    blocks = [bernstein(residual)]
    for _ in range(depth):
        blocks = [part for b in blocks for part in split(b)]
    bound = max(abs(v) for b in blocks for v in b)
    # A residual below 1 prevents a zero anywhere; positivity at a fixes the sign.
    assert p[0] > 0
    return bound


def synthesize(bucket, degree, minimax=False):
    a = Q(1, bucket)
    c = cheb.chebinterpolate(lambda t: 1 / np.sqrt(float(a) + (1 - float(a)) * (t + 1) / 2), degree)
    if minimax:
        from scipy.optimize import linprog

        # Offline sampled minimax fit; the subsequent rational certificate covers the full interval.
        t = np.linspace(-1, 1, 2049)
        v = cheb.chebvander(t, degree) * np.sqrt(float(a) + (1 - float(a)) * (t + 1) / 2)[:, None]
        ones = np.ones(len(t))
        lhs = np.vstack((np.column_stack((v, -ones)), np.column_stack((-v, -ones))))
        result = linprog(np.r_[np.zeros(degree + 1), 1.], A_ub=lhs, b_ub=np.r_[ones, -ones],
                         bounds=[(None, None)] * (degree + 1) + [(0, None)], method="highs")
        if not result.success:
            raise RuntimeError(result.message)
        c = result.x[:-1]
    coeffs = [Q(round(float(v) * 2**24), 2**24) for v in c]
    bound = residual_bound(coeffs, a)
    # For r<1, |sqrt(x)*p-1| = |x*p^2-1|/(sqrt(x)*p+1) <= r.
    # The rational residual itself is a safe relative bound; the square-root bound is tighter.
    r = math.nextafter(float(bound), math.inf)
    rel = r / (1 + math.sqrt(1 - r)) if r < 1 else None
    return np.array([float(v) for v in coeffs]), r, rel


def shifted_gram(m, eps):
    if eps <= 0:
        raise ValueError("positive damping required")
    transposed = m.shape[0] < m.shape[1]
    if transposed:
        m = m.T
    g = m.T @ m
    c = min(np.trace(g), np.max(np.abs(g).sum(axis=1))) + eps**2
    return m, (g + eps**2 * np.eye(g.shape[0])) / c, c, transposed


def poly_damp(m, eps, bucket, coeffs):
    m, g, c, transposed = shifted_gram(m, eps)
    a = 1 / bucket
    if eps**2 / c < a:
        raise ValueError("spectrum outside certified bucket")
    identity = np.eye(g.shape[0])
    t = (2 * g - (1 + a) * identity) / (1 - a)
    prev, cur = identity, t
    p = coeffs[0] * prev + coeffs[1] * cur
    for coeff in coeffs[2:]:
        prev, cur = cur, 2 * (t @ cur) - prev
        p += coeff * cur
    out = m @ p / np.sqrt(c)
    return out.T if transposed else out


def gram_ns(m, eps, steps):
    """Smaller Gram inverse-square-root iteration with safe scaling."""
    m, y, c, transposed = shifted_gram(m, eps)
    z = identity = np.eye(y.shape[0])
    lower = np.sqrt(eps**2 / c)
    for _ in range(steps):
        t = (3 * identity - z @ y) / 2
        y, z = y @ t, t @ z
        lower = (3 * lower - lower**3) / 2
    out = m @ z / np.sqrt(c)
    return (out.T if transposed else out), 1 - lower


def augmented_safe(m, eps, steps):
    """Matched-scaling reference, avoiding a false Gram recurrence advantage."""
    m, _, c, transposed = shifted_gram(m, eps)
    identity = np.eye(m.shape[1])
    x = np.vstack((m, eps * identity)) / np.sqrt(c)
    for _ in range(steps):
        x = x @ ((3 * identity - x.T @ x) / 2)
    out = x[:m.shape[0]]
    return out.T if transposed else out


def experiment(roots=128):
    catalog = {(b, d): synthesize(b, d) for b in BUCKETS for d in DEGREES}
    fitted = {(b, d): synthesize(b, d, minimax=True) for b in BUCKETS for d in DEGREES}
    certs = {f"{b}/{d}": [r, rel] for (b, d), (_, r, rel) in catalog.items()}
    fitted_certs = {f"{b}/{d}": [r, rel] for (b, d), (_, r, rel) in fitted.items()}
    rows = []
    for rank in (4, 32):
        for noise in (.05, .25, .75):
            counts = {str(b): 0 for b in BUCKETS}
            counts["outside"] = 0
            ns_errors, poly_errors, fitted_errors = [], [], []
            ns_bounds = []
            for root in range(roots):
                rng = np.random.default_rng(root)
                u = np.linalg.qr(rng.normal(size=(32, rank)))[0]
                v = np.linalg.qr(rng.normal(size=(32, rank)))[0]
                truth = (u * np.geomspace(1., .1, rank)) @ v.T
                a = truth + noise * rng.normal(size=(32, 32)) / np.sqrt(32)
                b = truth + noise * rng.normal(size=(32, 32)) / np.sqrt(32)
                m, eps = (a + b) / 2, np.linalg.norm((a - b) / 2, ord=2)
                exact = polar(m, eps)
                norm = np.linalg.norm(exact)
                g = shifted_gram(m, eps)[2]
                bucket = next((q for q in BUCKETS if eps**2 / g >= 1 / q), None)
                counts[str(bucket) if bucket else "outside"] += 1
                ns = [gram_ns(m, eps, k) for k in (3, 5, 7)]
                ns_errors.append([np.linalg.norm(d - exact) / norm for d, _ in ns]
                                 + [np.linalg.norm(damped_ns(m, eps, 5) - exact) / norm])
                ns_bounds.append([r for _, r in ns])
                np.testing.assert_allclose(augmented_safe(m, eps, 5), ns[1][0], atol=1e-12)
                if bucket:
                    poly_errors.append([np.linalg.norm(poly_damp(m, eps, bucket, catalog[bucket, d][0]) - exact)
                                        / norm for d in DEGREES])
                    fitted_errors.append([np.linalg.norm(poly_damp(m, eps, bucket, fitted[bucket, d][0]) - exact)
                                          / norm for d in DEGREES])
            rows.append({"rank": rank, "noise": noise, "buckets": counts,
                         "ns_mean_3_5_7_aug5": np.mean(ns_errors, axis=0).tolist(),
                         "ns_max_bound_3_5_7": np.max(ns_bounds, axis=0).tolist(),
                         "poly_mean": np.mean(poly_errors, axis=0).tolist() if poly_errors else None,
                         "minimax_mean": np.mean(fitted_errors, axis=0).tolist() if fitted_errors else None})
    return {"certs": certs, "minimax_certs": fitted_certs, "rows": rows}


def test_certified_poly():
    rng = np.random.default_rng(112)
    for bucket in BUCKETS:
        coeffs, r, rel = synthesize(bucket, 15)
        x = np.linspace(1 / bucket, 1, 10001)
        t = (2 * x - (1 + 1 / bucket)) / (1 - 1 / bucket)
        p = cheb.chebval(t, coeffs)
        assert np.max(np.abs(1 - x * p**2)) <= r + 1e-12
        if rel is not None:
            assert np.max(np.abs(np.sqrt(x) * p - 1)) <= rel + 1e-12
    coeffs, r, rel = synthesize(64, 7, minimax=True)
    x = np.linspace(1 / 64, 1, 10001)
    t = (2 * x - (1 + 1 / 64)) / (1 - 1 / 64)
    assert np.max(np.abs(1 - x * cheb.chebval(t, coeffs)**2)) <= r + 1e-12
    assert rel < .1
    for shape in ((8, 5), (5, 8)):
        m = rng.normal(size=shape)
        eps = np.linalg.norm(m)
        exact = polar(m, eps)
        coeffs, _, rel = synthesize(16, 15)
        assert np.linalg.norm(poly_damp(m, eps, 16, coeffs) - exact) / np.linalg.norm(exact) <= rel + 1e-12
        out, bound = gram_ns(m, eps, 5)
        assert np.linalg.norm(out - exact) / np.linalg.norm(exact) <= bound + 1e-12


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
