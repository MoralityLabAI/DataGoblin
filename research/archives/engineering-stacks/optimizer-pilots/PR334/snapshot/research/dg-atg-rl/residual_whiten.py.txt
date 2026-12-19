"""ATG-12: trace-aware residual whitening, rank gates and CPU reference.

All certificates are exact-real statements. FP32 is audited, not certified.
"""

import json
import math
import time

import numpy as np

# Pinned ATG-09 dyadic degree-11 table (on [1/16, 1]).
NUM = (29918861, -18950158, 8689886, -4387564, 2317347, -1256472,
       693079, -386960, 217957, -123520, 70197, -39722)
POWER = np.polynomial.chebyshev.cheb2poly(np.array(NUM) / 2**24)


def lower_ratio(k, failure):
    """q in (0,1): exp(k/2*(1-q+log(q))) <= failure (real arithmetic)."""
    if k < 1 or not 0 < failure < 1:
        raise ValueError("invalid confidence parameters")
    lo, hi = 0., 1.
    for _ in range(64):
        mid = (lo + hi) / 2
        if k / 2 * (1 - mid + math.log(mid)) <= math.log(failure):
            lo = mid
        else:
            hi = mid
    return lo


def norm2(x):
    return float(np.sum(x * x, dtype=np.float64))


def reference(m, eps):
    u, s, vh = np.linalg.svd(m.astype(np.float64), full_matrices=False)
    return (u * (s / np.hypot(s, eps))) @ vh


def relative(x, ref):
    return float(np.linalg.norm(x - ref) / max(np.linalg.norm(ref), 1e-300))


def moment_bound(t, core, tau, n, eps, upper):
    """Relative error bound given upper >= ||R.T R - (tau/n) I||_F."""
    a = tau / n
    center = math.sqrt(core**2 + 2 * a * (max(0., t - tau)) + n * a**2)
    gram = min(t, center + upper)
    return upper * math.sqrt(gram**2 + eps**2 * t) / (math.pi * eps**2 * t)


def residual_stats(m, q, eps, omega=None, ratio=None):
    z = q.T @ m
    residual = m - q @ z
    t, tau = norm2(m), norm2(residual)
    n = m.shape[1]
    alpha = tau / n
    core = math.sqrt(norm2(z @ z.T))
    upper_det = tau * math.sqrt(1 - 1 / n)
    old = tau * math.sqrt(t + eps**2) / (math.pi * eps**2 * math.sqrt(t))
    det = moment_bound(t, core, tau, n, eps, upper_det)
    upper = upper_det
    if omega is not None:
        sketch = residual.T @ (residual @ omega) - alpha * omega
        upper = min(upper, math.sqrt(norm2(sketch) / (omega.shape[1] * ratio)))
    improved = moment_bound(t, core, tau, n, eps, upper)
    return z, residual, {"old": old, "det": det, "bound": improved, "tau": tau,
                         "alpha": alpha, "upper": upper, "core": core, "t": t}


def thin_whiten(m, z, beta2):
    """M (Z.T Z + beta2 I)^(-1/2) with no large-side Gram or SVD."""
    beta = math.sqrt(beta2)
    s, u = np.linalg.eigh(z @ z.T)
    # FP32 PSD roundoff guard; the algebraic identity assumes nonnegative s.
    s = np.maximum(s, 0.)
    root = np.sqrt(s + beta2)
    coeff = -1 / (beta * root * (beta + root))
    v = u.T @ z
    return m / beta + ((m @ v.T) * coeff) @ v


def orient(m, a, b):
    return (m.T, b, True) if m.shape[0] > m.shape[1] else (m, a, False)


def normalized(m, eps):
    """Scale both inputs together; reject unsupported floating-point ranges."""
    if not np.isfinite(eps) or eps <= 0 or not np.isfinite(m).all():
        raise ValueError("invalid input")
    peak = float(np.max(np.abs(m)))
    if peak == 0:
        return m, 1.
    scale = max(peak, eps)
    # Use an FP64 division only when scale is outside the input dtype range.
    limits = np.finfo(m.dtype)
    x = m / scale if limits.tiny <= scale <= limits.max else (m.astype(np.float64) / scale).astype(m.dtype)
    damping = eps / scale
    if not norm2(x) or damping <= 0 or damping * damping == 0:
        raise ValueError("unsupported scaled dynamic range")
    return x, damping


def basis(x, a, cap, rng):
    k = a.shape[0]
    if not k or k > cap:
        raise ValueError("rank cap exceeded")
    extra = cap - k
    peak = float(np.max(np.abs(a)))
    factors = (a / peak if peak else a).T
    if extra:
        factors = np.column_stack((factors, x @ rng.normal(size=(x.shape[1], extra)).astype(x.dtype)))
    return np.linalg.qr(factors, mode="reduced")[0]


def hybrid(m, a, b, eps, *, seed=0, cap=None, probes=32, failure=1e-9,
           tol=.0075, sketch=True, single=False):
    """Try at most three nested spans; return None on rejection.

    The validation probes are independent of all candidate spans. failure is
    a union-bound budget for this invocation, not for an entire training run.
    No live optimizer state is touched.
    """
    try:
        m, eps = normalized(m, eps)
    except ValueError:
        return None, {"status": "invalid", "attempts": 0, "sketches": 0}
    size = math.sqrt(norm2(m))
    if not size:
        return np.zeros_like(m), {"status": "zero", "attempts": 0, "sketches": 0, "bound": 0.}
    if eps < .025 * size:
        return None, {"status": "weak_damping", "attempts": 0, "sketches": 0}
    x, f, transposed = orient(m, a, b)
    if not np.isfinite(f).all():
        return None, {"status": "invalid_factors", "attempts": 0, "sketches": 0}
    cap = min(x.shape[0] // 2, f.shape[0] + 32) if cap is None else min(cap, x.shape[0] // 2)
    if f.shape[0] > cap or not f.shape[0]:
        return None, {"status": "rank", "attempts": 0, "sketches": 0}
    ranks = [cap] if single else sorted(set((f.shape[0], min(cap, f.shape[0] + 16), cap)))
    # Independent streams: rank candidates must not depend on validation probes.
    rb, rv = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    q = basis(x, f, cap, rb)
    ratio = lower_ratio(probes, failure / len(ranks)) if sketch else None
    n, sketches = x.shape[1], 0
    for attempt, rank in enumerate(ranks, 1):
        z, residual, info = residual_stats(x, q[:, :rank], eps)
        if sketch and info["bound"] > tol:
            # Optimistic lower bound on our certificate numerator, NOT on true direction error.
            # A rank-r projection leaves R of rank <= x.shape[0]-r.
            low = info["tau"] * math.sqrt(max(0., 1 / (x.shape[0] - rank) - 1 / n))
            if moment_bound(info["t"], info["core"], info["tau"], n, eps, low) <= tol:
                omega = rv.normal(size=(n, probes)).astype(x.dtype)
                sample = residual.T @ (residual @ omega) - info["alpha"] * omega
                upper = min(info["upper"], math.sqrt(norm2(sample) / (probes * ratio)))
                info["bound"] = moment_bound(info["t"], info["core"], info["tau"], n, eps, upper)
                sketches += 1
        if info["bound"] <= tol:
            out = thin_whiten(x, z, eps**2 + info["alpha"])
            if np.isfinite(out).all():
                return (out.T if transposed else out), {"status": "accept", "attempts": attempt,
                        "sketches": sketches, "rank": rank, **info}
            return None, {"status": "nonfinite", "attempts": attempt, "sketches": sketches}
    return None, {"status": "residual", "attempts": len(ranks), "sketches": sketches, **info}


def full_kernel(m, eps):
    """NumPy transcription of ATG-09 FP32 blocked-poly/NS fallback, same target."""
    m, eps = normalized(m, eps)
    if not np.any(m):
        return np.zeros_like(m)
    transposed = m.shape[0] > m.shape[1]
    x = m.T if transposed else m
    g = x @ x.T
    eye = np.eye(len(g), dtype=m.dtype)
    c = 1.02 * (eps**2 + min(float(np.trace(g)), math.sqrt(norm2(g)), float(np.abs(g).sum(1).max())))
    h = (g + eps**2 * eye) / c
    lower = eps**2 / c
    s, k = math.sqrt(lower), 0
    while s < .995 and k < 12:
        s, k = s * (3 - s * s) / 2, k + 1
    if s < .995 or lower <= 0 or not np.isfinite(h).all():
        raise ValueError("NS budget exhausted or invalid Gram")
    if lower >= 1 / 16 and k >= 2:
        t = (2 * h - (1 + 1/16) * eye) / (1 - 1/16)
        t2 = t @ t
        t3 = t2 @ t
        p = POWER.astype(m.dtype)
        blocks = [p[i] * eye + p[i+1] * t + p[i+2] * t2 for i in range(0, 12, 3)]
        z = blocks[-1]
        for block in blocks[-2::-1]:
            z = block + t3 @ z
    else:
        y, z = h, eye
        for _ in range(k):
            u = (3 * eye - z @ y) / 2
            y, z = y @ u, u @ z
    out = ((z + z.T) / 2) @ x / math.sqrt(c)
    if not np.isfinite(out).all():
        raise ValueError("nonfinite fallback")
    return out.T if transposed else out


def route(m, a, b, eps, **kwargs):
    out, info = hybrid(m, a, b, eps, **kwargs)
    return (full_kernel(m, eps) if out is None else out), info


def shape_gate(m, a, b, eps, **kwargs):
    """Frozen after development panel: small or rectangular shapes use full path."""
    if m.shape[0] != m.shape[1] or m.shape[0] < 256:
        return full_kernel(m, eps), {"status": "shape", "attempts": 0, "sketches": 0}
    return route(m, a, b, eps, single=True, **kwargs)


def fixture(seed, shape, k, amplitude, kind):
    rng = np.random.default_rng(seed)
    m, n = shape
    a, b = rng.normal(size=(k, m)), rng.normal(size=(k, n))
    g = a.T @ b
    if kind == "diffuse":
        r = rng.normal(size=shape)
    elif kind == "coherent":
        r = rng.normal(size=(m, 2)) @ rng.normal(size=(2, n))
    else:
        raise ValueError(kind)
    x = g + amplitude * np.linalg.norm(g) * r / np.linalg.norm(r)
    return x, a, b


def test_bound_and_whitening():
    for seed in range(6):
        for shape in ((24, 40), (40, 24), (32, 32)):
            m, a, b = fixture(seed, shape, 4, .15, "diffuse")
            x, f, trans = orient(m, a, b)
            q = np.linalg.qr(f.T, mode="reduced")[0]
            eps = .25 * np.linalg.norm(x)
            z, r, rec = residual_stats(x, q, eps)
            c = r.T @ r - rec["alpha"] * np.eye(x.shape[1])
            exact = moment_bound(rec["t"], rec["core"], rec["tau"], x.shape[1], eps, np.linalg.norm(c))
            out = thin_whiten(x, z, eps**2 + rec["alpha"])
            ref = reference(x, eps)
            assert relative(out, ref) <= exact + 1e-12 <= rec["det"] + 1e-11
            assert rec["det"] <= rec["old"] + 1e-12
            _, s, vh = np.linalg.svd(z, full_matrices=False)
            beta = math.sqrt(eps**2 + rec["alpha"])
            direct = x / beta + ((x @ vh.T) * (1 / np.hypot(s, beta) - 1 / beta)) @ vh
            np.testing.assert_allclose(out, direct, atol=2e-12)
            m32, a32, b32 = [v.astype(np.float32) for v in (m, a, b)]
            result, info = route(m32, a32, b32, eps, seed=seed)
            assert relative(result, reference(m32, eps)) < .01
            assert result.shape == m.shape
            if info["status"] == "accept":
                assert info["bound"] <= .0075
    zero = np.zeros((8, 12))
    assert hybrid(zero, zero[:2].T, zero[:2], 1.)[1]["status"] == "zero"
    assert hybrid(zero + 1., zero[:2].T, zero[:2], 0.)[1]["status"] == "invalid"
    assert hybrid(zero + 1., zero[:2].T, zero[:2], 1e-12)[1]["status"] == "weak_damping"
    assert hybrid(zero + 1., np.ones((6, 8)), np.ones((6, 12)), 1.)[1]["status"] == "rank"


def test_sketch_and_full():
    rng = np.random.default_rng(999)
    q = lower_ratio(32, 1e-9)
    assert 0 < q < 1 and 16 * (1 - q + math.log(q)) <= math.log(1e-9) + 1e-12
    for shape in ((32, 48), (48, 32)):
        m, a, b = fixture(9, shape, 5, .08, "coherent")
        x, f, _ = orient(m, a, b)
        basis_q = np.linalg.qr(f.T, mode="reduced")[0]
        eps = .25 * np.linalg.norm(m)
        _, residual, info = residual_stats(x, basis_q, eps, rng.normal(size=(x.shape[1], 32)), q)
        gram = residual.T @ residual - info["alpha"] * np.eye(x.shape[1])
        assert np.linalg.norm(gram) <= info["upper"] + 1e-12
        for scale in (.1, .25, 1.):
            eps = scale * np.linalg.norm(m)
            assert relative(full_kernel(m.astype(np.float32), eps), reference(m, eps)) < .01


def experiment(roots=3, *, confirm=False):
    # Fresh public fixture grid, fixed before running. One-thread FP32 timing.
    rows = []
    fixtures = (((128, 128), 8), ((256, 256), 16), ((128, 512), 16), ((512, 128), 16), ((512, 512), 32))
    if confirm:
        fixtures += (((256, 512), 16), ((384, 384), 24))
    start = 2500 if confirm else 2400
    policy = shape_gate if confirm else route
    for shape, k in fixtures:
        for kind in ("diffuse", "coherent"):
            for amplitude in (.03, .08, .16, .30):
                for root in range(roots):
                    m, a, b = [v.astype(np.float32) for v in fixture(start + root, shape, k, amplitude, kind)]
                    eps = .25 * math.sqrt(norm2(m))
                    ref = reference(m, eps)
                    x, f, _ = orient(m, a, b)
                    rank = min(x.shape[0] // 2, k + 32)
                    q = basis(x, f, rank, np.random.default_rng(start + 900 + root))
                    # Equal-span diagnostic, independent of the runtime schedule.
                    _, r, stat = residual_stats(x, q, eps, np.random.default_rng(start + 2000 + root).normal(
                        size=(x.shape[1], 32)).astype(x.dtype), lower_ratio(32, 1e-9))
                    gram = r.T @ r - stat["alpha"] * np.eye(x.shape[1])
                    exact_bound = moment_bound(stat["t"], stat["core"], stat["tau"], x.shape[1], eps, np.linalg.norm(gram))
                    out, info = policy(m, a, b, eps, seed=start + 3100 + root)
                    base = full_kernel(m, eps)
                    times = {"hybrid": [], "full": []}
                    for rep in range(5):
                        funcs = [("hybrid", lambda: policy(m, a, b, eps, seed=start + 3100 + root)),
                                 ("full", lambda: full_kernel(m, eps))]
                        for name, fn in (funcs if rep % 2 == 0 else funcs[::-1]):
                            t = time.perf_counter()
                            fn()
                            times[name].append(1000 * (time.perf_counter() - t))
                    rows.append({"shape": shape, "kind": kind, "amplitude": amplitude, "root": root,
                                 "old": stat["old"], "det": stat["det"], "sketch": stat["bound"],
                                 "oracle_bound": exact_bound, "route": info, "error": relative(out, ref),
                                 "full_error": relative(base, ref), "ms": {k: float(np.median(v)) for k, v in times.items()}})
    return rows


def test_scale_and_shape_gate():
    m, a, b = [v.astype(np.float32) for v in fixture(19, (32, 32), 4, .03, "diffuse")]
    eps = .25 * np.linalg.norm(m)
    ref = reference(m, eps)
    for scale in (1e-20, 1., 1e20):
        x, damping = m * scale, float(eps) * scale
        assert relative(route(x, a, b, damping, seed=3)[0], ref) < .01
        assert relative(full_kernel(x, damping), ref) < .01
    out, info = shape_gate(m, a, b, eps)
    assert info["status"] == "shape" and relative(out, ref) < .01
    assert hybrid(m, a * np.nan, b, eps)[1]["status"] == "invalid_factors"


if __name__ == "__main__":
    import sys

    print(json.dumps(experiment(confirm="--confirm" in sys.argv), indent=2))
