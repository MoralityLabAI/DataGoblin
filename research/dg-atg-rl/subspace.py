"""ATG-10B: exact activation-span reduction and momentum residual bound."""

import json
import time

import numpy as np

from matrix_free import Edges, edge_norms, fixture, objective, solve


class ActivationSpan(Edges):
    """Store L restricted to the left activation span, without lifting each step."""

    def __init__(self, op):
        super().__init__(op.h, op.p, op.w, op.r)
        self.q = np.linalg.qr(np.concatenate((op.h[1].T, op.h[2].T), axis=1), mode="reduced")[0]
        self.a, self.b = op.h[1] @ self.q, op.h[2] @ self.q

    def apply(self, d):
        h, p, w, r = self.h, self.p, self.w, self.r
        u = (self.a @ d) * (1 - h[2] ** 2)
        v = (u @ w + self.b @ d) * (1 - h[3] ** 2)
        a, b = self.whiten(p[1], u @ r), self.whiten(p[2], v @ r)
        return np.stack((a, b, b - a))

    def adjoint(self, y):
        h, p, w, r = self.h, self.p, self.w, self.r
        dz2 = self.unwhiten(p[1], y[0] - y[2])
        dz3 = self.unwhiten(p[2], y[1] + y[2])
        a3 = (dz3 @ r.T) * (1 - h[3] ** 2)
        a2 = (dz2 @ r.T + a3 @ w.T) * (1 - h[2] ** 2)
        return self.a.T @ a2 + self.b.T @ a3


def reduced(m, op, eps, mu, lam, scale, **kwargs):
    z = op.q.T @ m
    residual = m - op.q @ z
    d, y, receipt = solve(z, op, eps, mu, lam, scale, **kwargs)
    allowance = float(np.sum(residual**2) / (2 * mu))
    receipt["projection_allowance"] = allowance
    receipt["full_upper"] = receipt["upper"] + allowance
    receipt["full_gap"] = receipt["gap"] + allowance
    return op.q @ d, y, receipt


def test_exact_and_residual():
    for seed in range(6):
        op, noise = fixture(seed, 24, n=5, actions=4)
        span = ActivationSpan(op)
        assert span.q.shape == (24, 10)
        rng = np.random.default_rng(seed + 90)
        y, d = rng.normal(size=op.shape), rng.normal(size=(10, 24))
        np.testing.assert_allclose(span.apply(d), op.apply(span.q @ d), atol=1e-12)
        np.testing.assert_allclose(span.adjoint(y), span.q.T @ op.adjoint(y), atol=1e-12)
        m = op.adjoint(y)
        scale = op.estimate(m)
        eps, mu, lam = .02, .7, .1 / scale
        for mm in (m, m + noise):
            full, _, c = solve(mm, op, eps, mu, lam, scale, steps=200, tol=1e-10)
            small, _, s = reduced(mm, span, eps, mu, lam, scale, steps=200, tol=1e-10)
            np.testing.assert_allclose(objective(mm, small, op, eps, mu, lam), s["lower"], atol=1e-11)
            assert c["lower"] <= s["full_upper"] + 1e-10
            assert s["lower"] <= c["upper"] + 1e-10
            assert np.linalg.norm(small, ord=2) <= 1 + 1e-12
            assert np.linalg.norm(small - full) <= np.sqrt(2 * s["full_gap"] / mu) + 1e-4
            if mm is m:
                assert s["projection_allowance"] < 1e-24
                np.testing.assert_allclose(small, full, atol=1e-8)
        np.testing.assert_allclose(edge_norms(span.apply(d)), edge_norms(op.apply(span.q @ d)))


def benchmark():
    rows = []
    for d, n in ((64, 8), (128, 8), (256, 8), (128, 32), (64, 32)):
        op, _ = fixture(88, d, n=n)
        m = op.adjoint(np.random.default_rng(89).normal(size=op.shape))
        scale = op.estimate(m)
        norm = np.linalg.norm(m, ord=2)
        eps, mu, lam = .1 * norm, .5 * norm, .25 * np.linalg.norm(m) / scale
        for method in ("full", "span"):
            times = []
            for _ in range(5):
                t = time.perf_counter()
                if method == "full":
                    out, _, c = solve(m, op, eps, mu, lam, scale, steps=32)
                else:
                    span = ActivationSpan(op)
                    out, _, c = reduced(m, span, eps, mu, lam, scale, steps=32)
                times.append(time.perf_counter() - t)
            if method == "full":
                ref = out
            rows.append({"d": d, "n": n, "method": method, "rank_cap": min(d, 2 * n),
                         "ms": 1000 * np.median(times), "svds": c["svds"], "relative_gap": c["gap"] / c["base"],
                         "relative_diff": np.linalg.norm(out - ref) / np.linalg.norm(ref),
                         "projection_allowance": c.get("projection_allowance", 0.)})
    return rows


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2))
