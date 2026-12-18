"""ATG-10: matrix-free triangle-width dual and exploratory recurrent bandit."""

import json
import time

import numpy as np


def policy(x, w, r, depth):
    h, p = [np.zeros_like(x)], []
    for _ in range(depth):
        h.append(np.tanh(x + h[-1] @ w))
        z = h[-1] @ r
        e = np.exp(z - z.max(axis=1, keepdims=True))
        p.append(e / e.sum(axis=1, keepdims=True))
    return h, p


def backward(h, w, r, dz):
    g = np.zeros_like(w)
    adj = dz @ r.T
    for k in range(len(h) - 1, 0, -1):
        adj = adj * (1 - h[k] ** 2)
        g += h[k - 1].T @ adj
        adj = adj @ w.T
    return g


class Edges:
    """Linear maps (A, B, B-A), with Fisher-whitened depth-2/3 responses."""

    def __init__(self, h, p, w, r):
        self.h, self.p, self.w, self.r = h, p, w, r
        self.shape = (3, *p[-1].shape)
        self.n = len(p[-1])

    def whiten(self, p, z):
        return np.sqrt(p / self.n) * (z - (p * z).sum(1, keepdims=True))

    def unwhiten(self, p, y):
        q = np.sqrt(p / self.n) * y
        return q - p * q.sum(1, keepdims=True)

    def apply(self, d):
        h, p, w, r = self.h, self.p, self.w, self.r
        u = (h[1] @ d) * (1 - h[2] ** 2)
        v = (u @ w + h[2] @ d) * (1 - h[3] ** 2)
        a, b = self.whiten(p[1], u @ r), self.whiten(p[2], v @ r)
        return np.stack((a, b, b - a))

    def adjoint(self, y):
        h, p, w, r = self.h, self.p, self.w, self.r
        dz2 = self.unwhiten(p[1], y[0] - y[2])
        dz3 = self.unwhiten(p[2], y[1] + y[2])
        a3 = (dz3 @ r.T) * (1 - h[3] ** 2)
        a2 = (dz2 @ r.T + a3 @ w.T) * (1 - h[2] ** 2)
        return h[1].T @ a2 + h[2].T @ a3

    def estimate(self, d, iterations=4):
        # Only a scale heuristic. Backtracking and dual gaps check the solver.
        for _ in range(iterations):
            d = self.adjoint(self.apply(d))
            norm = np.linalg.norm(d)
            if norm == 0:
                return 0.
            d /= norm
        return float(np.linalg.norm(self.apply(d)))


class Dense:
    def __init__(self, op):
        self.shape = op.shape
        self.wshape = op.w.shape
        self.matrix = np.stack([op.apply(e.reshape(self.wshape)).ravel()
                                for e in np.eye(op.w.size)], axis=1)

    def apply(self, d):
        return (self.matrix @ d.ravel()).reshape(self.shape)

    def adjoint(self, y):
        return (self.matrix.T @ y.ravel()).reshape(self.wshape)


def prox(s, eps, mu):
    u, sigma, vh = np.linalg.svd(s, full_matrices=False)
    f = np.clip((sigma - eps) / mu, 0, 1)
    return (u * f) @ vh, float((sigma - eps) @ f - mu / 2 * (f @ f))


def edge_norms(y):
    return np.linalg.norm(y.reshape(3, -1), axis=1)


def project(y, radius):
    return y * np.minimum(1., radius / np.maximum(edge_norms(y), 1e-300))[:, None, None]


def solve(m, op, eps, mu, lam, scale, steps=32, y0=None, tol=1e-6):
    """Feasible dual iterates, matrix-free projected gradient with backtracking.

    Returns best primal direction, dual warm start and FP64 gap receipt.
    """
    radius = lam / 2
    y = np.zeros(op.shape) if y0 is None else project(y0, radius)
    d0, base = prox(m, eps, mu)
    lower = base - radius * edge_norms(op.apply(d0)).sum()
    best_d = d0
    upper = base  # y=0 is feasible
    count = 1
    lr = mu / max(scale**2, 1e-20)

    def evaluate(y):
        nonlocal count, upper, lower, best_d
        d, value = prox(m - op.adjoint(y), eps, mu)
        ld = op.apply(d)
        gap = radius * edge_norms(ld).sum() - np.sum(y * ld)
        primal = value - gap
        if primal > lower:
            lower, best_d = primal, d
        upper = min(upper, value)
        count += 1
        return value, ld

    value, ld = evaluate(y)
    done = 0
    for _ in range(steps):
        if upper - lower <= tol * max(base, 1e-12):
            break
        # grad dual = -L D. Majorization test, with FP64 slack.
        for _ in range(30):
            trial = project(y + lr * ld, radius)
            diff = trial - y
            v, nxt = evaluate(trial)
            if v <= value - np.sum(ld * diff) + np.sum(diff**2) / (2 * lr) + 1e-14:
                break
            lr *= .5
        else:
            break
        y, value, ld = trial, v, nxt
        done += 1
        lr *= 1.5
    return best_d, y, {"gap": float(max(0., upper - lower)), "base": base,
                      "lower": float(lower), "upper": float(upper), "iterations": done, "svds": count}


def fixture(seed, d, n=32, actions=6):
    rng = np.random.default_rng(seed)
    r = rng.normal(size=(d, actions)) / np.sqrt(d)
    w = rng.normal(size=(d, d)) / (2 * np.sqrt(d))
    x = rng.normal(size=(n, d))
    h, p = policy(x, w, r, 3)
    return Edges(h, p, w, r), rng.normal(size=w.shape) / d


def objective(m, d, op, eps, mu, lam):
    return np.sum(m * d) - eps * np.linalg.norm(d, ord="nuc") - mu / 2 * np.sum(d**2) - lam / 2 * edge_norms(op.apply(d)).sum()


def test_adjoint_and_fd():
    for seed in range(6):
        op, d = fixture(seed, 5, n=9, actions=4)
        y = np.random.default_rng(seed + 55).normal(size=op.shape)
        np.testing.assert_allclose(np.sum(op.apply(d) * y), np.sum(d * op.adjoint(y)), atol=1e-12)
        # h[1] is tanh(x); use the original x via arctanh for small fixtures.
        x = np.arctanh(op.h[1])
        hp, _ = policy(x, op.w + 1e-5 * d, op.r, 3)
        hm, _ = policy(x, op.w - 1e-5 * d, op.r, 3)
        a, b = [op.whiten(op.p[k - 1], (hp[k] - hm[k]) @ op.r / 2e-5) for k in (2, 3)]
        np.testing.assert_allclose(op.apply(d), np.stack((a, b, b - a)), atol=1e-9)


def test_dense_gap():
    for seed in range(6):
        op, m = fixture(seed, 5, n=9, actions=4)
        dense = Dense(op)
        scale = op.estimate(m)
        eps, mu, lam = .03, .3, .25 / scale
        d, y, c = solve(m, op, eps, mu, lam, scale, steps=200, tol=1e-9)
        dd, _, cd = solve(m, dense, eps, mu, lam, scale, steps=200, tol=1e-9)
        np.testing.assert_allclose(d, dd, atol=1e-8)
        np.testing.assert_allclose(objective(m, d, op, eps, mu, lam), c["lower"], atol=1e-12)
        assert c["gap"] <= 1e-8 * c["base"] and cd["gap"] <= 1e-8 * cd["base"]
        assert np.linalg.norm(d, ord=2) <= 1 + 1e-12
        assert np.max(edge_norms(y)) <= lam / 2 + 1e-12
        short, _, cs = solve(m, op, eps, mu, lam, scale, steps=1)
        assert np.linalg.norm(short - d) <= np.sqrt(2 * cs["gap"] / mu) + 1e-4
        assert cs["lower"] <= c["upper"] + 1e-12
        assert cs["upper"] >= c["lower"] - 1e-12


def bench():
    rows = []
    for d in (8, 16, 32, 64):
        op, m = fixture(72, d)
        scale = op.estimate(m)
        eps, mu, lam = .1 * np.linalg.norm(m, ord=2), .5 * np.linalg.norm(m, ord=2), .25 * np.linalg.norm(m) / scale
        t = time.perf_counter()
        dense = Dense(op)
        build = time.perf_counter() - t
        for name, obj in (("dense", dense), ("matrix_free", op)):
            times = []
            for _ in range(5):
                t = time.perf_counter()
                out, _, c = solve(m, obj, eps, mu, lam, scale, steps=32)
                times.append(time.perf_counter() - t)
            if name == "dense":
                reference = out
            rows.append({"d": d, "method": name, "build_ms": 1000 * build if name == "dense" else 0.,
                         "solve_ms": 1000 * np.median(times), "gap_rel": c["gap"] / c["base"],
                         "rel_direction_diff": np.linalg.norm(out - reference) / np.linalg.norm(reference),
                         "dense_map_bytes": dense.matrix.nbytes, "svds": c["svds"]})
    return rows


def sampled_gradient(h, p, w, r, labels, u):
    probs = p[-1]
    action = (u[:, :, None] >= np.cumsum(probs, axis=1)[None]).sum(2).clip(0, probs.shape[1] - 1)
    reward = action == labels[None]
    dz = ((np.eye(probs.shape[1])[action] - probs) * reward[:, :, None]).mean(0) / len(probs)
    return backward(h, w, r, dz)


def step_kl(p, q):
    return float(np.mean(np.sum(p * (np.log(p) - np.log(q)), axis=1)))


def accept(x, w, r, p, direction, delta=.003):
    def check(alpha):
        qs = policy(x, w + alpha * direction, r, 3)[1]
        return np.array([step_kl(a, b) for a, b in zip(p[1:], qs[1:], strict=True)])

    lo, hi = 0., .5
    if max(check(hi)) <= delta:
        lo = hi
    else:
        for _ in range(12):
            mid = (lo + hi) / 2
            if max(check(mid)) <= delta:
                lo = mid
            else:
                hi = mid
    actual = check(lo)
    assert max(actual) <= delta + 1e-12
    return lo, actual


ARMS = ("raw", "prox", "cold1", "warm1", "warm8", "warm64")
DEPTHS = (2, 3, 4, 6)


def run_root(seed, steps=60, d=16):
    rng = np.random.default_rng(seed)
    n, actions = 32, 6
    r = rng.normal(size=(d, actions)) / np.sqrt(d)
    teacher = rng.normal(size=(d, d)) / np.sqrt(d)
    initial = rng.normal(size=(d, d)) / (2 * np.sqrt(d))
    x, test = rng.normal(size=(2, n, d))
    labels, test_labels = [policy(v, teacher, r, 3)[1][-1].argmax(1) for v in (x, test)]
    uniforms = rng.random(size=(steps, 2, 2, n))
    result = {}
    for arm in ARMS:
        w, y, stats, certs = initial.copy(), None, [], []
        t = time.perf_counter()
        for u in uniforms:
            h, p = policy(x, w, r, 3)
            a, b = [sampled_gradient(h, p, w, r, labels, v) for v in u]
            m = (a + b) / 2
            if arm == "raw":
                direction = m
            else:
                eps = .25 * np.linalg.norm(a - b, ord=2)
                mu = max(.5 * np.linalg.norm(m, ord=2), 1e-12)
                if arm == "prox":
                    direction = prox(m, eps, mu)[0]
                else:
                    op = Edges(h, p, w, r)
                    scale = op.estimate(m)
                    lam = .25 * np.linalg.norm(m) / max(scale, 1e-12)
                    budget = int(arm[-1]) if arm != "warm64" else 64
                    direction, y, c = solve(m, op, eps, mu, lam, scale, steps=budget,
                                            y0=y if arm.startswith("warm") else None)
                    certs.append([c["gap"] / max(c["base"], 1e-12), c["svds"], c["iterations"]])
            norm = np.linalg.norm(direction, ord=2)
            direction = direction / norm if norm else direction
            alpha, actual = accept(x, w, r, p, direction)
            w = w + alpha * direction
            stats.append([alpha, *actual, norm == 0])
        elapsed = time.perf_counter() - t
        heldout = policy(test, w, r, max(DEPTHS))[1]
        result[arm] = {"reward": [float(heldout[k - 1][np.arange(n), test_labels].mean()) for k in DEPTHS],
                       "stats": np.mean(stats, axis=0).tolist(), "seconds": elapsed}
        if certs:
            c = np.array(certs)
            result[arm]["cert_mean"] = c.mean(0).tolist()
            result[arm]["cert_max_gap"] = float(c[:, 0].max())
    return result


def experiment(roots=12):
    rows = [run_root(s) for s in range(1000, 1000 + roots)]
    out = {}
    raw = np.array([v["raw"]["reward"] for v in rows])
    for arm in ARMS:
        out[arm] = {k: np.mean([r[arm][k] for r in rows], axis=0).tolist() for k in rows[0][arm]}
        values = np.array([r[arm]["reward"] for r in rows])
        out[arm]["wins_vs_raw"] = (values > raw).sum(0).tolist()
        out[arm]["paired_se_pp"] = (100 * (values - raw).std(0, ddof=1) / np.sqrt(roots)).tolist()
    return out


if __name__ == "__main__":
    print(json.dumps({"bench": bench(), "bandit": experiment()}, indent=2))
