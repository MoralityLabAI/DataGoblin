"""CPU-only ATG pilot. Synthetic public seeds; no model downloads."""

import json

import numpy as np


def polar(m, eps=0.0, hard=False):
    u, s, vh = np.linalg.svd(m, full_matrices=False)
    if hard or eps == 0:
        f = (s > eps).astype(float)
    else:
        f = s / np.hypot(s, eps)
    return (u * f) @ vh


def damped_ns(m, eps, steps):
    """Top block of the polar factor of [M; eps I], using only matmuls."""
    if eps <= 0:
        raise ValueError("eps must be positive")
    n = m.shape[1]
    identity = np.eye(n)
    x = np.vstack((m, eps * identity))
    x /= np.linalg.norm(x)
    for _ in range(steps):
        x = x @ (1.5 * identity - 0.5 * (x.T @ x))
    return x[: m.shape[0]]


def spectral_pilot(roots=128, n=32):
    """Two independent observations; epsilon estimated from their difference."""
    rows = []
    for rank in (4, n):
        for noise in (0.05, 0.25, 0.75):
            gains = []
            errors = []
            op_gains = []
            covered = []
            for root in range(roots):
                rng = np.random.default_rng(root)
                u = np.linalg.qr(rng.normal(size=(n, rank)))[0]
                v = np.linalg.qr(rng.normal(size=(n, rank)))[0]
                truth = (u * np.geomspace(1.0, 0.1, rank)) @ v.T
                a = truth + noise * rng.normal(size=(n, n)) / np.sqrt(n)
                b = truth + noise * rng.normal(size=(n, n)) / np.sqrt(n)
                m = (a + b) / 2
                eps = np.linalg.norm((a - b) / 2, ord=2)
                covered.append(np.linalg.norm(m - truth, ord=2) <= eps)
                directions = [polar(m), polar(m, eps, True), polar(m, eps), m]
                # Equal nonzero Frobenius budget; zero steps stay zero.
                scores = [np.sum(truth * d) / max(np.linalg.norm(d), 1e-15)
                          for d in directions]
                # Normalize by the optimum under this budget.
                gains.append(np.array(scores) / np.linalg.norm(truth))
                op_gains.append([np.sum(truth * d) / max(np.linalg.norm(d, ord=2), 1e-15)
                                 / np.linalg.norm(truth, ord="nuc") for d in directions])
                exact = directions[2]
                errors.append([np.linalg.norm(damped_ns(m, eps, k) - exact)
                               / np.linalg.norm(exact) for k in (5, 10, 20)])
            g = np.array(gains)
            rows.append({"rank": rank, "noise": noise, "mean_gain": g.mean(0).tolist(),
                         "paired_win_vs_muon": (g[:, 1:] > g[:, :1]).mean(0).tolist(),
                         "operator_budget_gain": np.mean(op_gains, axis=0).tolist(),
                         "epsilon_coverage": float(np.mean(covered)),
                         "hard_zero_fraction": float(np.mean(g[:, 1] == 0)),
                         "ns_relative_error_mean": np.mean(errors, axis=0).tolist()})
    return rows


def kl_affine(p, d, alpha):
    """KL(p || softmax(log(p) + alpha*d)), evaluated stably."""
    x = np.log(p) + alpha * d
    offset = x.max()
    return float(offset + np.log(np.exp(x - offset).sum()) - alpha * (p @ d))


def fisher_vector(p, d):
    return np.sqrt(p) * (d - p @ d)


def triangle_width(a, b):
    """Normalized Gaussian mean width of {0,a,b}; exact in any dimension."""
    return (np.linalg.norm(a) + np.linalg.norm(b) + np.linalg.norm(b - a)) / 2


def kl_step(p, d, delta, cap=1.0):
    if kl_affine(p, d, cap) <= delta:
        return cap
    lo, hi = 0.0, cap
    for _ in range(50):
        mid = (lo + hi) / 2
        if kl_affine(p, d, mid) <= delta:
            lo = mid
        else:
            hi = mid
    return lo


def width_pilot(roots=256, delta=0.01):
    """Affine two-occurrence bandit; transfer to prefix and cancellation shift."""
    records = []
    for root in range(roots):
        rng = np.random.default_rng(root)
        p = np.full(8, 1 / 8)
        reward = rng.normal(size=8)
        first = 4 * rng.normal(size=8)
        final = reward + 0.25 * rng.normal(size=8)
        second = final - first
        # Test unseen loop prefix and a perturbation of the second occurrence.
        shifted = first + 1.2 * second
        a, b = fisher_vector(p, first), fisher_vector(p, final)
        diameter = max(np.linalg.norm(a), np.linalg.norm(b), np.linalg.norm(b - a))
        width = triangle_width(a, b)
        base = kl_step(p, final, delta)
        steps = [base, min(base, np.sqrt(2 * delta) / diameter),
                 min(base, np.sqrt(2 * delta) / width)]
        # Prefix-aware baseline uses only training trajectory information.
        steps.append(min(kl_step(p, d, delta) for d in (final, first)))
        row = []
        for alpha in steps:
            q = np.exp(alpha * final - np.max(alpha * final)) * p
            q /= q.sum()
            row.append([alpha, (q - p) @ reward, kl_affine(p, final, alpha),
                        kl_affine(p, first, alpha), kl_affine(p, shifted, alpha)])
        records.append(row)
    r = np.array(records)
    return {"mean_alpha_reward_trainkl_prefixkl_shiftkl": r.mean(0).tolist(),
            "prefix_violation_rate": (r[:, :, 3] > delta + 1e-12).mean(0).tolist(),
            "shift_violation_rate": (r[:, :, 4] > delta + 1e-12).mean(0).tolist()}


def test_math():
    rng = np.random.default_rng(43)
    m = rng.normal(size=(9, 5))
    eps = 0.7
    np.testing.assert_allclose(damped_ns(m, eps, 20), polar(m, eps), atol=1e-11)
    np.testing.assert_allclose(polar(np.diag([2., 0.1]), 0.5, True), np.diag([1., 0.]))
    np.testing.assert_allclose(triangle_width(np.array([1., 0.]), np.array([0., 1.])),
                               1 + np.sqrt(2) / 2)
    p = np.array([0.25, 0.75])
    d = np.array([1., -1.])
    np.testing.assert_allclose(kl_affine(p, d, 0.), 0., atol=1e-14)
    np.testing.assert_allclose(kl_affine(p, d, kl_step(p, d, 0.01)), 0.01, atol=1e-13)
    assert kl_affine(p, d, 0.1) >= 0
    # The hard polar update maximizes the dual robust linear objective.
    for _ in range(30):
        m = rng.normal(size=(5, 4))
        eps = 0.5
        d = polar(m, eps, True)
        s = np.linalg.svd(m, compute_uv=False)
        expected = np.maximum(s - eps, 0).sum()
        np.testing.assert_allclose(np.sum(m * d) - eps * np.linalg.norm(d, ord="nuc"),
                                   expected, atol=1e-12)


if __name__ == "__main__":
    test_math()
    print(json.dumps({"spectral": spectral_pilot(), "width": width_pilot()}, indent=2))
