"""Exploratory shared-matrix contextual bandit, CPU only."""

import json

import numpy as np

from pilot import fisher_vector, polar, triangle_width

ARMS = ("polar_final", "raw_final", "damped_final", "polar_half", "polar_diameter",
        "polar_depth_width", "polar_occ_width", "polar_prefix_kl")
DEPTHS = (2, 3, 4, 6)


def policy(x, w, readout, depth):
    states = [np.zeros_like(x)]
    probs = []
    for _ in range(depth):
        states.append(np.tanh(x + states[-1] @ w))
        z = states[-1] @ readout
        p = np.exp(z - z.max(axis=1, keepdims=True))
        probs.append(p / p.sum(axis=1, keepdims=True))
    return states, probs


def gradient(states, w, readout, dz):
    adj = dz @ readout.T
    g = np.zeros_like(w)
    for k in range(len(states) - 1, 0, -1):
        adj = adj * (1 - states[k] ** 2)
        g += states[k - 1].T @ adj
        adj = adj @ w.T
    return g


def sampled_gradient(states, probs, w, readout, targets, uniforms):
    p = probs[-1]
    # Two independent groups of rollout samples, one shared batch of contexts.
    action = (uniforms[:, :, None] >= np.cumsum(p, axis=1)[None, :, :]).sum(axis=2)
    action = np.minimum(action, p.shape[1] - 1)
    reward = action == targets[None, :]
    hot = np.eye(p.shape[1])[action]
    dz = ((hot - p[None, :, :]) * reward[:, :, None]).mean(axis=0) / len(p)
    return gradient(states, w, readout, dz)


def fisher_batch(p, dz):
    return (np.sqrt(p) * (dz - (p * dz).sum(axis=1, keepdims=True)) / np.sqrt(len(p))).ravel()


def responses(states, probs, w, readout, direction):
    """Depth JVPs plus the occurrence-decomposed final-depth JVP (K=3)."""
    dh = np.zeros_like(states[0])
    vs = []
    for k in range(1, len(states)):
        dh = (dh @ w + states[k - 1] @ direction) * (1 - states[k] ** 2)
        vs.append(fisher_batch(probs[k - 1], dh @ readout))
    second_only = (states[1] @ direction) * (1 - states[2] ** 2)
    second_final = (second_only @ w) * (1 - states[3] ** 2)
    occ = fisher_batch(probs[-1], second_final @ readout)
    return vs[1], vs[2], occ


def kl(p, q):
    return float(np.mean(np.sum(p * (np.log(p) - np.log(q)), axis=1)))


def accept_step(x, w, readout, probs, direction, cap, delta, prefix):
    """Feasible-endpoint bisection; always check actual KL."""
    def constraint(alpha):
        _, qs = policy(x, w + alpha * direction, readout, 3)
        if prefix:
            return max(kl(p, q) for p, q in zip(probs, qs, strict=True))
        return kl(probs[-1], qs[-1])

    if constraint(cap) <= delta:
        return cap
    hi, lo = cap, 0.0
    for _ in range(12):
        mid = (lo + hi) / 2
        if constraint(mid) <= delta:
            lo = mid
        else:
            hi = mid
    return lo


def score(x, w, readout, targets):
    _, ps = policy(x, w, readout, max(DEPTHS))
    return np.array([ps[k - 1][np.arange(len(x)), targets].mean() for k in DEPTHS])


def run_root(seed, steps=80, delta=0.003):
    rng = np.random.default_rng(seed)
    d, actions, n = 16, 6, 64
    readout = rng.normal(size=(d, actions)) / np.sqrt(d)
    teacher = rng.normal(size=(d, d)) / np.sqrt(d)
    initial = 0.5 * rng.normal(size=(d, d)) / np.sqrt(d)
    x, test_x = rng.normal(size=(2, n, d))
    _, teacher_p = policy(x, teacher, readout, 3)
    _, teacher_test_p = policy(test_x, teacher, readout, 3)
    targets = teacher_p[-1].argmax(axis=1)
    test_targets = teacher_test_p[-1].argmax(axis=1)
    uniforms = rng.random(size=(steps, 2, 2, n))
    results = []
    for arm in ARMS:
        w = initial.copy()
        stats = []
        before = score(test_x, w, readout, test_targets)
        for step in range(steps):
            states, ps = policy(x, w, readout, 3)
            a, b = [sampled_gradient(states, ps, w, readout, targets, u) for u in uniforms[step]]
            m = (a + b) / 2
            if arm == "raw_final":
                direction = m
            elif arm == "damped_final":
                eps = np.linalg.norm((a - b) / 2, ord=2)
                direction = polar(m, eps) if np.linalg.norm(m) > 0 else m
            else:
                direction = polar(m) if np.linalg.norm(m) > 0 else m
            norm = np.linalg.norm(direction, ord=2)
            if norm > 0:
                direction /= norm
            cap = 0.5
            v2, v3, occ = responses(states, ps, w, readout, direction)
            if arm == "polar_diameter":
                width = max(np.linalg.norm(v2), np.linalg.norm(v3), np.linalg.norm(v3 - v2))
                cap = min(cap, np.sqrt(2 * delta) / max(width, 1e-15))
            elif arm == "polar_depth_width":
                cap = min(cap, np.sqrt(2 * delta) / max(triangle_width(v2, v3), 1e-15))
            elif arm == "polar_occ_width":
                cap = min(cap, np.sqrt(2 * delta) / max(triangle_width(occ, v3), 1e-15))
            alpha = accept_step(x, w, readout, ps, direction, cap, delta, arm == "polar_prefix_kl")
            if arm == "polar_half":
                alpha *= 0.5
                # Nonlinear KL need not be monotone; check the shortened step too.
                alpha = accept_step(x, w, readout, ps, direction, alpha, delta, False)
            new_w = w + alpha * direction
            _, qs = policy(x, new_w, readout, 3)
            train_kl = kl(ps[-1], qs[-1])
            prefix_kl = kl(ps[1], qs[1])
            assert train_kl <= delta + 1e-12
            if arm == "polar_prefix_kl":
                assert prefix_kl <= delta + 1e-12
            stats.append([alpha, train_kl, prefix_kl, prefix_kl > delta + 1e-12])
            w = new_w
        after = score(test_x, w, readout, test_targets)
        results.append({"train": score(x, w, readout, targets).tolist(),
                        "heldout": after.tolist(), "heldout_gain": (after - before).tolist(),
                        "mean_step_finalkl_prefixkl_prefixviol": np.mean(stats, axis=0).tolist()})
    return results


def test_derivatives():
    rng = np.random.default_rng(33)
    x = rng.normal(size=(5, 4))
    w = rng.normal(size=(4, 4)) / 2
    r = rng.normal(size=(4, 3))
    d = rng.normal(size=(4, 4))
    dz = rng.normal(size=(5, 3))
    h, p = policy(x, w, r, 3)
    h_plus, _ = policy(x, w + 1e-6 * d, r, 3)
    h_minus, _ = policy(x, w - 1e-6 * d, r, 3)
    g = gradient(h, w, r, dz)
    jvp = [(hp - hm) @ r / 2e-6 for hp, hm in zip(h_plus, h_minus, strict=True)]
    np.testing.assert_allclose(np.sum(g * d), np.sum(jvp[-1] * dz), rtol=1e-7, atol=1e-7)
    v2, v3, _ = responses(h, p, w, r, d)
    np.testing.assert_allclose(v2, fisher_batch(p[1], jvp[2]), atol=1e-7)
    np.testing.assert_allclose(v3, fisher_batch(p[2], jvp[3]), atol=1e-7)
    np.testing.assert_allclose(fisher_vector(p[0][0], jvp[1][0]), np.zeros(3), atol=1e-10)


def experiment(roots=12):
    runs = [run_root(seed) for seed in range(100, 100 + roots)]
    result = {}
    for j, arm in enumerate(ARMS):
        result[arm] = {k: np.mean([row[j][k] for row in runs], axis=0).tolist() for k in runs[0][j]}
        gain = np.array([row[j]["heldout_gain"] for row in runs])
        control = np.array([row[0]["heldout_gain"] for row in runs])
        result[arm]["paired_wins_vs_polar"] = (gain > control).mean(axis=0).tolist()
    return result


if __name__ == "__main__":
    test_derivatives()
    print(json.dumps(experiment(), indent=2))
