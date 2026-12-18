"""Certified convex Tensor Trust subproblem and CPU-only exploratory bandit."""

import json
import time

import numpy as np

from pilot import polar
from recurrent import accept_step, kl, policy, responses, sampled_gradient, score

ARMS = ("raw", "polar", "prox", "spectral", "width", "joint", "raw_prefix", "joint_prefix")


def spectral_prox(s, eps, mu):
    """Maximize <s,d> - eps*||d||_* - mu/2*||d||_F^2, ||d||_op <= 1."""
    u, sv, vh = np.linalg.svd(s, full_matrices=False)
    scale = np.clip((sv - eps) / mu, 0, 1)
    d = (u * scale) @ vh
    value = float(np.dot(sv - eps, scale) - mu / 2 * np.dot(scale, scale))
    return d, value


def project(y, radius):
    norms = np.linalg.norm(y, axis=1, keepdims=True)
    return y * np.minimum(1, radius / np.maximum(norms, 1e-300))


def solve(m, maps, eps, mu, lam, *, max_iter=256, rtol=1e-6):
    """Three maps A, B, B-A, each (response_dim, m.size).

    Optimize the triangle mean-width penalty with a dual ball per edge.
    Return a primal direction and a numerical primal-dual gap certificate.
    """
    if eps < 0 or mu <= 0 or lam < 0 or max_iter < 1:
        raise ValueError("invalid regularization or iteration budget")
    maps = np.asarray(maps, dtype=float)
    if maps.ndim != 3 or maps.shape[0] != 3 or maps.shape[2] != m.size:
        raise ValueError("expected three edge maps")
    l = maps.reshape(-1, m.size)
    lip = np.linalg.norm(l, ord=2) ** 2 / mu
    d0, upper0 = spectral_prox(m, eps, mu)
    if lam == 0 or lip == 0:
        return d0, {"gap": 0., "upper": upper0, "lower": upper0, "iterations": 0, "converged": True}
    radius = lam / 2
    y = np.zeros(maps.shape[:2])
    z = y.copy()
    t = 1.
    # Normalize stopping criterion by the unpenalized optimum, not the matrix size.
    tol = rtol * max(upper0, 1e-12)
    best_lower = -np.inf
    best_upper = np.inf
    best_d = d0
    for i in range(1, max_iter + 1):
        dz, _ = spectral_prox(m - (l.T @ z.ravel()).reshape(m.shape), eps, mu)
        next_y = project(z + (l @ dz.ravel()).reshape(y.shape) / lip, radius)
        d, upper = spectral_prox(m - (l.T @ next_y.ravel()).reshape(m.shape), eps, mu)
        ld = (l @ d.ravel()).reshape(y.shape)
        gap = radius * np.linalg.norm(ld, axis=1).sum() - np.sum(next_y * ld)
        lower = upper - gap
        if lower > best_lower:
            best_lower, best_d = lower, d
        best_upper = min(best_upper, upper)
        if best_upper - best_lower <= tol:
            break
        next_t = (1 + np.sqrt(1 + 4 * t * t)) / 2
        z = next_y + (t - 1) / next_t * (next_y - y)
        y, t = next_y, next_t
    return best_d, {"gap": float(best_upper - best_lower), "upper": float(best_upper),
                    "lower": float(best_lower), "iterations": i,
                    "converged": bool(best_upper - best_lower <= tol)}


def objective(m, d, maps, eps, mu, lam):
    ld = maps @ d.ravel()
    return float(np.sum(m * d) - eps * np.linalg.norm(d, ord="nuc")
                 - mu / 2 * np.sum(d * d) - lam / 2 * np.linalg.norm(ld, axis=1).sum())


def edge_maps(states, probs, w, readout):
    """Dense reference Jacobians; production should use JVP/VJP operators."""
    a, b = [], []
    for e in np.eye(w.size):
        v2, v3, _ = responses(states, probs, w, readout, e.reshape(w.shape))
        a.append(v2)
        b.append(v3)
    a, b = np.array(a).T, np.array(b).T
    return np.stack((a, b, b - a))


def run_root(seed, steps=40, delta=0.003):
    rng = np.random.default_rng(seed)
    d, actions, n = 8, 4, 32
    readout = rng.normal(size=(d, actions)) / np.sqrt(d)
    teacher = rng.normal(size=(d, d)) / np.sqrt(d)
    initial = .5 * rng.normal(size=(d, d)) / np.sqrt(d)
    x, test_x = rng.normal(size=(2, n, d))
    targets = policy(x, teacher, readout, 3)[1][-1].argmax(axis=1)
    test_targets = policy(test_x, teacher, readout, 3)[1][-1].argmax(axis=1)
    uniforms = rng.random(size=(steps, 2, 2, n))
    rows = {}
    for arm in ARMS:
        start = time.perf_counter()
        w = initial.copy()
        stats, certs = [], []
        for step in range(steps):
            states, ps = policy(x, w, readout, 3)
            a, b = [sampled_gradient(states, ps, w, readout, targets, u) for u in uniforms[step]]
            m = (a + b) / 2
            if arm.startswith("raw"):
                direction = m
            elif arm == "polar":
                direction = polar(m)
            else:
                mu = max(.5 * np.linalg.norm(m, ord=2), 1e-12)
                eps = .25 * np.linalg.norm(a - b, ord=2) if arm in ("spectral", "joint", "joint_prefix") else 0.
                if arm in ("width", "joint", "joint_prefix"):
                    maps = edge_maps(states, ps, w, readout)
                    lam = .25 * np.linalg.norm(m) / max(np.linalg.norm(maps.reshape(-1, w.size), ord=2), 1e-12)
                    direction, cert = solve(m, maps, eps, mu, lam)
                    certs.append([cert["gap"] / max(abs(cert["upper"]), 1e-12), cert["iterations"], cert["converged"]])
                else:
                    direction, _ = spectral_prox(m, eps, mu)
            # Isolate direction geometry at an equal cap; certificate applies before this rescaling.
            norm = np.linalg.norm(direction, ord=2)
            if norm > 0:
                direction /= norm
            alpha = accept_step(x, w, readout, ps, direction, .5, delta, arm.endswith("prefix"))
            new_w = w + alpha * direction
            _, qs = policy(x, new_w, readout, 3)
            final, prefix = kl(ps[-1], qs[-1]), kl(ps[1], qs[1])
            assert final <= delta + 1e-12
            if arm.endswith("prefix"):
                assert prefix <= delta + 1e-12
            stats.append([alpha, final, prefix, prefix > delta + 1e-12, norm == 0])
            w = new_w
        heldout = score(test_x, w, readout, test_targets)
        rows[arm] = {"heldout": heldout.tolist(), "train": score(x, w, readout, targets).tolist(),
                     "stats": np.mean(stats, axis=0).tolist(), "seconds": time.perf_counter() - start}
        if certs:
            rows[arm]["cert"] = np.mean(certs, axis=0).tolist()
            rows[arm]["max_rel_gap"] = float(np.max(np.array(certs)[:, 0]))
    return rows


def experiment(roots=8):
    rows = [run_root(seed) for seed in range(200, 200 + roots)]
    report = {}
    for arm in ARMS:
        report[arm] = {k: np.mean([row[arm][k] for row in rows], axis=0).tolist() for k in rows[0][arm]}
        gain = np.array([row[arm]["heldout"] for row in rows])
        raw = np.array([row["raw"]["heldout"] for row in rows])
        report[arm]["paired_wins_vs_raw"] = (gain > raw).mean(0).tolist()
        if "max_rel_gap" in report[arm]:
            report[arm]["max_rel_gap"] = max(row[arm]["max_rel_gap"] for row in rows)
    return report


def test_spectral_prox():
    m = np.diag([2., .7, .1])
    d, value = spectral_prox(m, .2, 1.)
    np.testing.assert_allclose(d, np.diag([1., .5, 0.]))
    np.testing.assert_allclose(value, 1.425)


def test_certificates():
    rng = np.random.default_rng(90)
    for _ in range(12):
        m = rng.normal(size=(4, 3))
        a, b = rng.normal(size=(2, 7, m.size)) / 3
        maps = np.stack((a, b, b - a))
        eps, mu, lam = .2, .8, .7
        d, cert = solve(m, maps, eps, mu, lam, max_iter=2000, rtol=1e-8)
        assert cert["converged"] and cert["gap"] >= -1e-12
        assert np.linalg.norm(d, ord=2) <= 1 + 1e-12
        np.testing.assert_allclose(objective(m, d, maps, eps, mu, lam), cert["lower"], atol=1e-12)
        for candidate in (np.zeros_like(m), polar(m), spectral_prox(m, eps, mu)[0]):
            assert objective(m, candidate, maps, eps, mu, lam) <= cert["upper"] + 1e-12
        zero_lam, _ = solve(m, maps, eps, mu, 0.)
        np.testing.assert_allclose(zero_lam, spectral_prox(m, eps, mu)[0])
        zero_maps, _ = solve(m, np.zeros_like(maps), eps, mu, lam)
        np.testing.assert_allclose(zero_maps, zero_lam)


def test_jacobian():
    rng = np.random.default_rng(32)
    x, w, r = rng.normal(size=(5, 4)), rng.normal(size=(4, 4)) / 2, rng.normal(size=(4, 3))
    d = rng.normal(size=w.shape)
    h, p = policy(x, w, r, 3)
    a, b, _ = responses(h, p, w, r, d)
    np.testing.assert_allclose(edge_maps(h, p, w, r) @ d.ravel(), np.stack((a, b, b - a)), atol=1e-12)


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
