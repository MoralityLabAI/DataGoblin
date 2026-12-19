"""ATG-09 static-shape JAX direction pilot; never starts a training job."""

import json
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

# Prime v0.12 reference: DataGoblin muon_variants.py, blob e3e18dcc.
PRIME = ((4.0848, -6.8946, 2.9270), (3.9505, -6.3029, 2.6377),
         (3.7418, -5.5913, 2.3037), (2.8769, -3.1427, 1.2046),
         (2.8366, -3.0525, 1.2012))
# Dyadic Chebyshev coefficients from poly_damp.synthesize(16, 11, True).
# Store numerator rather than decimal text; offline certificate checks below.
NUM = (29918861, -18950158, 8689886, -4387564, 2317347, -1256472, 693079, -386960, 217957, -123520, 70197, -39722)
# Set coefficient table from exact integer numerators.
CHEB = np.array(NUM, dtype=np.float64) / 2**24
POWER = tuple(np.polynomial.chebyshev.cheb2poly(CHEB).tolist())
SHAPES = ((2048, 2048, 28), (512, 2048, 28), (8960, 2048, 20),
          (2048, 8960, 10), (8192, 2048, 8), (2048, 8192, 4))


def mm(a, b, mixed=False):
    if mixed:
        a, b = a.astype(jnp.bfloat16), b.astype(jnp.bfloat16)
    return jnp.matmul(a, b, precision=lax.Precision.HIGHEST, preferred_element_type=jnp.float32)


def transpose(a):
    return jnp.swapaxes(a, -1, -2)


def orient(m):
    return transpose(m) if m.shape[-2] < m.shape[-1] else m


def unorient(x, m):
    return transpose(x) if m.shape[-2] < m.shape[-1] else x


def norm(x):
    return jnp.sqrt(jnp.sum(x * x, axis=(-2, -1), keepdims=True))


def prepare(m, eps):
    x = orient(m).astype(jnp.float32)
    g = mm(transpose(x), x)
    eye = jnp.eye(x.shape[-1], dtype=jnp.float32)
    e2 = eps[:, None, None] ** 2
    upper = jnp.minimum(jnp.trace(g, axis1=-2, axis2=-1)[:, None, None], norm(g))
    upper = jnp.minimum(upper, jnp.max(jnp.sum(jnp.abs(g), axis=-1), axis=-1)[:, None, None])
    c = 1.02 * (upper + e2)  # heuristic floating-point guard
    h = (g + e2 * eye) / c
    return x, h, c, jnp.min(e2 / c), eye


def ns(h, eye, k, mixed=False):
    def step(_, carry):
        y, z = carry
        t = (3 * eye - mm(z, y, mixed)) / 2
        return mm(y, t, mixed), mm(t, z, mixed)
    z = jnp.broadcast_to(eye, h.shape)
    _, z = lax.fori_loop(0, k, step, (h, z))
    return (z + transpose(z)) / 2


def polynomial(h, eye, mixed=False, blocked=True):
    """Degree 11: 5 square GEMMs via 3-wide Paterson-Stockmeyer blocks."""
    t = (2 * h - (1 + 1/16) * eye) / (1 - 1/16)
    if not blocked:
        prev, cur = eye, t
        p = CHEB[0] * prev + CHEB[1] * cur
        for coef in CHEB[2:]:
            prev, cur = cur, 2 * mm(t, cur, mixed) - prev
            p = p + coef * cur
        return (p + transpose(p)) / 2
    t2 = mm(t, t, mixed)
    t3 = mm(t2, t, mixed)
    blocks = [POWER[i] * eye + POWER[i+1] * t + POWER[i+2] * t2 for i in range(0, 12, 3)]
    p = blocks[-1]
    for b in blocks[-2::-1]:
        p = b + mm(t3, p, mixed)
    return (p + transpose(p)) / 2


def residual(h, z, eye):
    r = mm(z, mm(h, z)) - eye
    return jnp.max(jnp.minimum(norm(r), jnp.max(jnp.sum(jnp.abs(r), axis=-1), axis=-1)[:, None, None]))


def required(lower):
    """Exact-real error budget .005; 12-step cap, device scalar control."""
    def step(_, carry):
        s, k = carry
        return s * (3 - s * s) / 2, k + (s < .995).astype(jnp.int32)
    s, k = lax.fori_loop(0, 12, step, (jnp.sqrt(lower), jnp.int32(0)))
    return k, s >= .995


@jax.jit
def adaptive(m, eps):
    """Batch-wide plan; positive eps and finite inputs are caller preconditions.

    Codes 0=FP32 NS, 1=mixed polynomial, 2=FP32 polynomial fallback,
    3=rejected. Return diagnostics on device, without host scalar dispatch.
    """
    x, h, c, lower, eye = prepare(m, eps)
    k, admissible = required(lower)

    def poly(_):
        z = polynomial(h, eye, True)
        r = residual(h, z, eye)
        good = jnp.isfinite(r) & (r <= .005)
        z = lax.cond(good, lambda: z, lambda: polynomial(h, eye, False))
        return z, jnp.where(good, 1, 2), r

    def iterative(_):
        z = ns(h, eye, k)
        return z, jnp.int32(0), jnp.float32(-1)

    z, code, r = lax.cond(lower >= 1/16, poly, iterative, operand=None)
    out = unorient(mm(x, z) / jnp.sqrt(c), m)
    valid = admissible & jnp.all(jnp.isfinite(out)) & (lower > 0) & jnp.all(jnp.isfinite(eps) & (eps > 0))
    return jnp.where(valid, out, jnp.zeros_like(out)), jnp.where(valid, code, 3), k, lower, r


@jax.jit
def fp32_adaptive(m, eps):
    """Preferred CPU candidate: no mixed-precision retry or residual overhead."""
    x, h, c, lower, eye = prepare(m, eps)
    k, admissible = required(lower)
    use_poly = (lower >= 1/16) & (k >= 2)
    z = lax.cond(use_poly, lambda: polynomial(h, eye), lambda: ns(h, eye, k))
    out = unorient(mm(x, z) / jnp.sqrt(c), m)
    valid = admissible & jnp.all(jnp.isfinite(out)) & (lower > 0) & jnp.all(jnp.isfinite(eps) & (eps > 0))
    return jnp.where(valid, out, jnp.zeros_like(out)), jnp.where(valid, use_poly.astype(jnp.int32), 3)


@jax.jit
def matched_ns(m, eps):
    x, h, c, lower, eye = prepare(m, eps)
    k, _ = required(lower)
    return unorient(mm(x, ns(h, eye, k)) / jnp.sqrt(c), m)


@jax.jit
def fixed5(m, eps):
    x, h, c, _, eye = prepare(m, eps)
    return unorient(mm(x, ns(h, eye, 5)) / jnp.sqrt(c), m)


@jax.jit
def poly_pair(m, eps):
    x, h, c, _, eye = prepare(m, eps)
    return tuple(unorient(mm(x, polynomial(h, eye, blocked=b)) / jnp.sqrt(c), m) for b in (True, False))


@jax.jit
def prime_reference(m):
    """JAX transcription of BF16 direct schedule, separate update target."""
    x = orient(m).astype(jnp.bfloat16)
    x = (x / (norm(x.astype(jnp.float32)).astype(jnp.bfloat16) + jnp.bfloat16(1e-8))).astype(jnp.bfloat16)
    for a, b, c in PRIME:
        g = mm(transpose(x), x, True).astype(jnp.bfloat16)
        p = (b * g.astype(jnp.float32) + c * mm(g, g, True)).astype(jnp.bfloat16)
        x = (a * x.astype(jnp.float32) + mm(x, p, True)).astype(jnp.bfloat16)
    return unorient(x.astype(jnp.float32), m)


def fixtures(shape, seed):
    rng = np.random.default_rng(seed)
    m, n = shape
    dense = rng.normal(size=shape) / np.sqrt(max(shape))
    u, v = [rng.normal(size=(d, 8)) / np.sqrt(d) for d in shape]
    low = u @ v.T + .01 * rng.normal(size=shape) / np.sqrt(max(shape))
    return np.stack((dense, low)).astype(np.float32)


def reference(m, damping):
    u, s, vh = np.linalg.svd(m.astype(np.float64), full_matrices=False)
    eps = (s[:, 0] * damping).astype(np.float32)
    ref = (u * (s / np.hypot(s, eps[:, None]))[:, None, :]) @ vh
    return eps, ref


def errors(x, ref):
    return (np.linalg.norm(x-ref, axis=(-2, -1)) / np.maximum(np.linalg.norm(ref, axis=(-2, -1)), 1e-30)).tolist()


def measure(f, *args):
    t = time.perf_counter()
    out = jax.block_until_ready(f(*args))
    first = time.perf_counter() - t
    ts = []
    for _ in range(7):
        t = time.perf_counter()
        jax.block_until_ready(f(*args))
        ts.append(time.perf_counter() - t)
    return out, first, float(np.median(ts))


def experiment():
    rows = []
    for shape in ((64, 64), (64, 256), (280, 64)):
        m = fixtures(shape, 991)
        for damp in (.1, .5, 1., 2.):
            eps, ref = reference(m, damp)
            args = jax.device_put(m), jax.device_put(eps)
            (out, code, k, lower, r), first, warm = measure(adaptive, *args)
            base, _, base_time = measure(fixed5, *args)
            p, _, prime_time = measure(prime_reference, args[0])
            (pure, pure_route), pure_first, pure_time = measure(fp32_adaptive, *args)
            matched, _, matched_time = measure(matched_ns, *args)
            p_np, pure_np = np.array(p), np.array(pure)
            cosine = np.sum(p_np*pure_np, axis=(-2, -1)) / (np.linalg.norm(p_np, axis=(-2,-1)) * np.linalg.norm(pure_np, axis=(-2,-1)))
            row = dict(shape=shape, damping=damp, route=int(code), k=int(k), lower=float(lower), residual=float(r),
                       error=errors(np.array(out), ref), fixed5_error=errors(np.array(base), ref),
                       prime_damped_error=errors(np.array(p), ref), first_ms=first*1000,
                       adaptive_ms=warm*1000, fixed5_ms=base_time*1000, prime_ms=prime_time*1000,
                       fp32_route=int(pure_route), fp32_error=errors(pure_np, ref), fp32_first_ms=pure_first*1000,
                       fp32_ms=pure_time*1000, matched_ns_ms=matched_time*1000,
                       matched_ns_error=errors(np.array(matched), ref), prime_cosine=cosine.tolist())
            if lower >= 1/16:
                pair, _, _ = measure(poly_pair, *args)
                row['poly_ps_vs_cheb'] = errors(np.array(pair[0]), np.array(pair[1]))
            rows.append(row)
    lowered = []
    for m, n, count in SHAPES:
        h = fp32_adaptive.lower(jax.ShapeDtypeStruct((2, m, n), jnp.float32), jax.ShapeDtypeStruct((2,), jnp.float32))
        ir = str(h.compiler_ir(dialect='stablehlo'))
        lowered.append(dict(shape=(m,n), count=count, ir_chars=len(ir), dot_general=ir.count('stablehlo.dot_general')))
    return dict(jax=jax.__version__, devices=str(jax.devices()), rows=rows, abstract_lowering=lowered)


def test_certificate():
    from fractions import Fraction
    from poly_damp import residual_bound
    assert residual_bound([Fraction(n, 2**24) for n in NUM], Fraction(1,16)) < Fraction(2,1000)


def test_routes():
    for shape in ((16, 12), (12, 16)):
        m = fixtures(shape, 1401)
        for damping in (.1, 1., 2.):
            eps, ref = reference(m, damping)
            out, code, _, lower, _ = adaptive(m, eps)
            assert int(code) != 3
            assert max(errors(np.array(out), ref)) < .01
            pure, route = fp32_adaptive(m, eps)
            assert int(route) != 3 and max(errors(np.array(pure), ref)) < .01
            if lower >= 1/16:
                ps, ch = poly_pair(m, eps)
                assert max(errors(np.array(ps), np.array(ch))) < .0001
    out, code, *_ = adaptive(jnp.zeros((2, 8, 9)), jnp.ones(2))
    assert int(code) != 3 and not np.any(np.array(out))
    out, code, *_ = adaptive(jnp.ones((2, 8, 9)), jnp.full((2,), 1e-12))
    assert int(code) == 3 and not np.any(np.array(out))


def test_invalid():
    m = jnp.ones((2, 8, 9))
    for kernel in (adaptive, fp32_adaptive):
        for eps in (jnp.array([1., -1.]), jnp.array([1., jnp.nan]), jnp.zeros(2)):
            out, code, *_ = kernel(m, eps)
            assert int(code) == 3 and not np.any(np.array(out))


if __name__ == '__main__':
    print(json.dumps(experiment(), indent=2))
