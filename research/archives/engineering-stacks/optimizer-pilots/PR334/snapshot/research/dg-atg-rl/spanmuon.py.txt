"""ATG-11: exact bilateral span transforms and damped compression gate."""

import json
import time

import numpy as np

# Prime v0.12 mathematical schedule, pinned by DataGoblin 61744388869340bed6a7634d0e8a6b45fd537901.
COEFFS = ((4.0848, -6.8946, 2.9270), (3.9505, -6.3029, 2.6377),
          (3.7418, -5.5913, 2.3037), (2.8769, -3.1427, 1.2046), (2.8366, -3.0525, 1.2012))


def direction(m, rule, eps):
    if rule == "prime":
        # Exact-real identity studied in FP64, NOT native BF16 Prime parity.
        x = m / (np.linalg.norm(m) + 1e-8)
        wide = x.shape[0] <= x.shape[1]
        if not wide:
            x = x.T
        for a, b, c in COEFFS:
            g = x @ x.T
            x = a * x + (b * g + c * (g @ g)) @ x
        return x if wide else x.T
    if rule != "damped" or not np.isfinite(eps) or eps <= 0:
        raise ValueError("positive damping required")
    u, s, vh = np.linalg.svd(m, full_matrices=False)
    return (u * (s / np.hypot(s, eps))) @ vh


def exact_factor(a, b, rule, eps):
    """Transform A.T @ B using two reduced QR factorizations."""
    q, r = np.linalg.qr(a.T, mode="reduced")
    v, t = np.linalg.qr(b.T, mode="reduced")
    return q @ direction(r @ t.T, rule, eps) @ v.T


def relative_error(x, ref):
    return float(np.linalg.norm(x - ref) / max(np.linalg.norm(ref), 1e-300))


def compress(m, q, v, eps):
    """One or two sided projection; v=None means left side only."""
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("positive damping required")
    z = q.T @ m
    if v is not None:
        z = z @ v
    projected = q @ z if v is None else q @ z @ v.T
    residual = np.linalg.norm(m - projected)
    norm = np.linalg.norm(m)
    # Exact-real bound, evaluated in FP64; not a rounding-error certificate.
    bound = residual * np.hypot(norm, eps) / (eps * norm) if norm else 0.
    return z, float(bound), float(residual / norm) if norm else 0.


def expand(q, m, extra, rng):
    """Augment a left span by residual range probes; keep full momentum intact."""
    if extra <= 0:
        return q
    y = m @ rng.normal(size=(m.shape[1], extra))
    y -= q @ (q.T @ y)
    return np.linalg.qr(np.column_stack((q, y)), mode="reduced")[0]


def candidate(m, a, b, eps, cap, *, extra=0, seed=0, tol=.01):
    """Fail closed when rank or the exact-real relative error gate is too large."""
    # The token-row cap is conservative even if activations have repeated rows.
    if a.shape[0] > cap or b.shape[0] > cap:
        return {"status": "rank", "rank": None, "bound": None, "residual": None}, None
    q = np.linalg.qr(a.T, mode="reduced")[0]
    v = np.linalg.qr(b.T, mode="reduced")[0]
    if extra:
        rng = np.random.default_rng(seed)
        q = expand(q, m, min(extra, cap - q.shape[1]), rng)
        v = expand(v, m.T, min(extra, cap - v.shape[1]), rng)
    z, bound, residual = compress(m, q, v, eps)
    rec = {"status": "accept" if bound <= tol else "residual", "rank": [q.shape[1], v.shape[1]],
           "bound": bound, "residual": residual}
    if bound > tol:
        return rec, None
    return rec, q @ direction(z, "damped", eps) @ v.T



def bypass_candidate(m, a, b, eps, cap, *, extra=0, seed=0, tol=.01):
    """Approximate Gram whitening but retain every momentum component."""
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("positive damping required")
    transpose = m.shape[0] > m.shape[1]
    if transpose:
        m, a = m.T, b
    if a.shape[0] > cap:
        return {"status": "rank", "rank": None, "bound": None, "residual": None}, None
    q = np.linalg.qr(a.T, mode="reduced")[0]
    q = expand(q, m, min(extra, cap - q.shape[1]), np.random.default_rng(seed))
    z = q.T @ m
    residual, norm = np.linalg.norm(m - q @ z), np.linalg.norm(m)
    # Integral resolvent bound: ||M(B^-1/2-A^-1/2)||F <= ||R||F^2/(pi*eps^2).
    bound = residual**2 * np.hypot(norm, eps) / (np.pi * eps**2 * norm) if norm else 0.
    rec = {"status": "accept" if bound <= tol else "residual", "rank": [q.shape[1]],
           "bound": float(bound), "residual": float(residual / norm) if norm else 0.}
    if bound > tol:
        return rec, None
    _, s, vh = np.linalg.svd(z, full_matrices=False)
    out = m / eps + ((m @ vh.T) * (1 / np.hypot(s, eps) - 1 / eps)) @ vh
    return rec, out.T if transpose else out


def test_bypass():
    rng = np.random.default_rng(68)
    for m, n in ((40, 24), (24, 40), (24, 24)):
        a, b = rng.normal(size=(4, m)), rng.normal(size=(4, n))
        g = a.T @ b
        for amplitude in (0., .001, .01, .03, .1, .5):
            noise = rng.normal(size=g.shape)
            x = g + amplitude * np.linalg.norm(g) * noise / np.linalg.norm(noise)
            eps = .25 * np.linalg.norm(x)
            ref = direction(x, "damped", eps)
            rec, out = bypass_candidate(x, a, b, eps, 12, tol=np.inf)
            assert relative_error(out, ref) <= rec["bound"] + 1e-12
            strict, accepted = bypass_candidate(x, a, b, eps, 12)
            if accepted is not None:
                assert strict["status"] == "accept" and relative_error(accepted, ref) <= .01 + 1e-12
    a, b = np.eye(8)[:2], np.eye(8)[:2]
    m = a.T @ b + .02 * np.diag([0., 0., 1., 1., 0., 0., 0., 0.])
    eps = .25 * np.linalg.norm(m)
    assert candidate(m, a, b, eps, 4)[0]["status"] == "residual"
    rec, out = bypass_candidate(m, a, b, eps, 4)
    assert rec["status"] == "accept" and relative_error(out, direction(m, "damped", eps)) < .01


def test_exact_factor():
    rng = np.random.default_rng(51)
    for k, m, n in ((4, 12, 9), (8, 9, 17), (12, 5, 6)):
        a, b = rng.normal(size=(k, m)), rng.normal(size=(k, n))
        for rule in ("prime", "damped"):
            ref = direction(a.T @ b, rule, .5)
            np.testing.assert_allclose(exact_factor(a, b, rule, .5), ref, atol=2e-12)
            np.testing.assert_array_equal(exact_factor(a, b * 0, rule, .5), np.zeros((m, n)))


def test_gate():
    rng = np.random.default_rng(55)
    for _ in range(20):
        a, b = rng.normal(size=(4, 24)), rng.normal(size=(4, 17))
        q = np.linalg.qr(a.T, mode="reduced")[0]
        v = np.linalg.qr(b.T, mode="reduced")[0]
        for noise in (0., .001, .1, 1.):
            m = a.T @ b + noise * rng.normal(size=(24, 17))
            eps = .25 * np.linalg.norm(m)
            z, bound, _ = compress(m, q, v, eps)
            ref = direction(m, "damped", eps)
            assert relative_error(q @ direction(z, "damped", eps) @ v.T, ref) <= bound + 1e-12
            for extra in (0, 4):
                rec, out = candidate(m, a, b, eps, 8, extra=extra)
                if out is not None:
                    assert rec["status"] == "accept" and relative_error(out, ref) <= .01 + 1e-12
                else:
                    assert rec["status"] != "accept"
        assert candidate(a.T @ b, a, b, 1., 2)[0]["status"] == "rank"
    q = np.eye(2)[:, :1]
    m = np.diag([1., 1e-12])
    z, _, _ = compress(m, q, None, .1)
    # Undamped polar has a discontinuity at rank loss; no residual-only relative bound.
    u, _, vh = np.linalg.svd(z, full_matrices=False)
    assert relative_error(q @ u @ vh, np.eye(2)) > .7


def median_ms(fn, repeats=5):
    fn()
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        times.append(1000 * (time.perf_counter() - t))
    return float(np.median(times))


def benchmark():
    rng = np.random.default_rng(60)
    rows = []
    for m, n, k in ((128, 128, 8), (256, 256, 16), (512, 128, 16),
                    (128, 512, 16), (256, 256, 64), (128, 128, 128)):
        a, b = rng.normal(size=(k, m)), rng.normal(size=(k, n))
        g = a.T @ b
        eps = .25 * np.linalg.norm(g)
        for rule in ("prime", "damped"):
            ref = direction(g, rule, eps)
            rows.append({"shape": [m, n], "token_rows": k, "rule": rule,
                         "direction_ms": median_ms(lambda: direction(g, rule, eps)),
                         "full_from_factors_ms": median_ms(lambda: direction(a.T @ b, rule, eps)),
                         "span_ms": median_ms(lambda: exact_factor(a, b, rule, eps)),
                         "rel_error": relative_error(exact_factor(a, b, rule, eps), ref)})
    return rows


def bypass_benchmark():
    rng = np.random.default_rng(61)
    rows = []
    for m, n, k in ((256, 256, 16), (512, 128, 16), (128, 512, 16), (256, 256, 64)):
        a, b = rng.normal(size=(k, m)), rng.normal(size=(k, n))
        g = a.T @ b
        noise = rng.normal(size=g.shape)
        x = g + .03 * np.linalg.norm(g) * noise / np.linalg.norm(noise)
        eps = .25 * np.linalg.norm(x)
        ref = direction(x, "damped", eps)
        rec, out = bypass_candidate(x, a, b, eps, min(m, n) // 2)
        assert rec["status"] == "accept" and relative_error(out, ref) <= rec["bound"] + 1e-12
        rows.append({"shape": [m, n], "token_rows": k, "bound": rec["bound"],
                     "actual_error": relative_error(out, ref),
                     "projection_status": candidate(x, a, b, eps, min(m, n) // 2)[0]["status"],
                     "full_ms": median_ms(lambda: direction(x, "damped", eps)),
                     "bypass_ms": median_ms(lambda: bypass_candidate(x, a, b, eps, min(m, n) // 2))})
    return rows


if __name__ == "__main__":
    print(json.dumps({"exact": benchmark(), "bypass": bypass_benchmark()}, indent=2))
