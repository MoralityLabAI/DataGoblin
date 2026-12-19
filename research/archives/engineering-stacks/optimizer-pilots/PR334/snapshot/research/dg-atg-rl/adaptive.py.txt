"""ATG-08: adaptive damped-polar CPU kernel audit, no device jobs."""

import json
import math
import time

import numpy as np
import torch

from poly_damp import synthesize


def ns_bound(lower, steps):
    s = math.sqrt(lower)
    for _ in range(steps):
        s = s * (3 - s * s) / 2
    return max(0., 1 - s)


def catalog():
    out = {}
    for b in (16, 64, 256, 1024):
        for d in (3, 5, 7, 11, 15):
            c, r, _ = synthesize(b, d, minimax=True)
            out[b, d] = (c, r)
    return out


def choose(m, n, lower, polynomials, tol=.01, cap=12):
    """Analytic GEMM cost in units of n^3, including common Gram and output."""
    choices = []
    for k in range(1, cap + 1):
        err = ns_bound(lower, k)
        if err <= tol:
            choices += [(2 * m / n + 3 * k, "gram", k, 0, err),
                        (m / n + 2 * k * (m / n + 1), "aug", k, 0, err)]
            break
    for (b, d), (_, r) in polynomials.items():
        if lower >= 1 / b and r <= tol:
            choices.append((2 * m / n + d - 1, "cheb", d, b, r))
    return min(choices) if choices else None


def matmul(a, b, mode):
    if mode == "fp32":
        return a @ b
    if mode == "bf16_native":
        return (a.bfloat16() @ b.bfloat16()).float()
    if mode == "bf16_operands":
        # Emulated BF16 operands, FP32 multiplication/accumulation/output.
        return a.bfloat16().float() @ b.bfloat16().float()
    raise ValueError(mode)


def prepare(m, eps, mode):
    if not math.isfinite(eps) or eps <= 0 or not torch.isfinite(m).all():
        raise ValueError("finite matrix and positive epsilon required")
    transposed = m.shape[0] < m.shape[1]
    x = m.T.contiguous() if transposed else m
    g = matmul(x.T, x, mode)
    eye = torch.eye(x.shape[1], dtype=x.dtype)
    old = min(float(torch.trace(g)), float(g.abs().sum(1).max()))
    new = min(old, float(torch.linalg.vector_norm(g)))
    # Guard is heuristic in floating point; the exact-real proof excludes it.
    c = (new + eps**2) * 1.02
    return x, g, eye, c, transposed, (old + eps**2) / c


def kernel(m, eps, mode, polynomials, tol=.01, fixed=None):
    x, g, eye, c, transposed, ratio = prepare(m, eps, mode)
    lower = eps**2 / c
    plan = choose(*x.shape, lower, polynomials, tol) if fixed is None else fixed
    if plan is None:
        return None, None, ratio
    _, rule, k, b, bound = plan
    h = (g + eps**2 * eye) / c
    mm = lambda a, b: matmul(a, b, mode)  # noqa: E731
    if rule == "gram":
        y, z = h, eye
        for _ in range(k):
            t = (3 * eye - mm(z, y)) / 2
            y, z = mm(y, t), mm(t, z)
        out = mm(x, z) / math.sqrt(c)
    elif rule == "aug":
        y = torch.cat((x, eps * eye), 0) / math.sqrt(c)
        for _ in range(k):
            y = mm(y, (3 * eye - mm(y.T, y)) / 2)
        out = y[:x.shape[0]]
    elif rule == "cheb":
        if lower < 1 / b:
            return None, None, ratio
        a = 1 / b
        coeffs = polynomials[b, k][0]
        t = (2 * h - (1 + a) * eye) / (1 - a)
        prev, cur = eye, t
        p = float(coeffs[0]) * prev + float(coeffs[1]) * cur
        for q in coeffs[2:]:
            prev, cur = cur, 2 * mm(t, cur) - prev
            p = p + float(q) * cur
        out = mm(x, p) / math.sqrt(c)
    else:
        raise ValueError(rule)
    return out.T if transposed else out, plan, ratio


def experiment():
    torch.set_num_threads(1)
    polys = catalog()
    rng = np.random.default_rng(91)
    rows = []
    for shape in ((256, 256), (512, 128), (128, 512)):
        for spectrum in ("dense", "lowrank"):
            if spectrum == "dense":
                a = rng.normal(size=shape) / np.sqrt(max(shape))
            else:
                u, v = [rng.normal(size=(n, 8)) / np.sqrt(n) for n in shape]
                a = u @ v.T + .03 * rng.normal(size=shape) / np.sqrt(max(shape))
            x = torch.from_numpy(a.astype(np.float32))
            u, s, vh = np.linalg.svd(x.numpy().astype(float), full_matrices=False)
            for damping in (.1, .5, 1.):
                eps = damping * s[0]
                ref = (u * (s / np.hypot(s, eps))) @ vh
                for mode in ("fp32", "bf16_operands", "bf16_native"):
                    results = []
                    for tag, fixed in (("adaptive", None), ("gram5", (0., "gram", 5, 0, None)),
                                       ("aug5", (0., "aug", 5, 0, None))):
                        out, plan, ratio = kernel(x, eps, mode, polys, fixed=fixed)
                        if out is None:
                            results.append({"tag": tag, "rejected": True})
                            continue
                        times = []
                        for _ in range(5):
                            t = time.perf_counter()
                            kernel(x, eps, mode, polys, fixed=fixed)
                            times.append(time.perf_counter() - t)
                        error = np.linalg.norm(out.numpy() - ref) / np.linalg.norm(ref)
                        results.append({"tag": tag, "plan": plan, "error": float(error),
                                        "seconds": float(np.median(times)), "finite": bool(torch.isfinite(out).all()),
                                        "old_scale_ratio": ratio})
                    rows.append({"shape": shape, "spectrum": spectrum, "damping": damping,
                                 "mode": mode, "results": results})
    return rows


def test_schedule():
    rng = np.random.default_rng(41)
    polynomials = catalog()
    for shape in ((12, 7), (7, 12), (8, 8)):
        x = torch.tensor(rng.normal(size=shape), dtype=torch.float32)
        u, s, vh = np.linalg.svd(x.numpy().astype(float), full_matrices=False)
        for eps in (.05, 1., 5.):
            out, plan, _ = kernel(x, eps, "fp32", polynomials)
            if plan is not None:
                ref = (u * (s / np.hypot(s, eps))) @ vh
                assert np.linalg.norm(out.numpy() - ref) / np.linalg.norm(ref) <= .01001
    assert choose(256, 256, 1e-20, polynomials) is None
    assert choose(256, 256, .9, polynomials)[4] <= .01


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
