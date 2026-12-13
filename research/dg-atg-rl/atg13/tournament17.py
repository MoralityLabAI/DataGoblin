"""ATG-17: independent behavior sampling and shared-core optimizer tournament."""

import json
import math
import time

import numpy as np
import torch
from scipy.special import logsumexp, softmax

COEFFS = ((4.0848, -6.8946, 2.9270), (3.9505, -6.3029, 2.6377),
          (3.7418, -5.5913, 2.3037), (2.8769, -3.1427, 1.2046), (2.8366, -3.0525, 1.2012))
AXES = ('raw', 'adam', 'natural', 'prime', 'damped', 'tensor')
ARMS = ('lcb_explore', 'lcb_old', *AXES, 'axis', 'mix', 'matched')


def policy(x, w, r, depth=3):
    h = [np.zeros_like(x)]
    for _ in range(depth):
        h.append(np.tanh(x + h[-1] @ w))
    return h, np.stack([a @ r for a in h[2:]])


def draw(b, uniforms, labels):
    a = (uniforms[..., None] >= np.cumsum(b, axis=1)[None]).sum(2).clip(0, b.shape[1] - 1)
    return a, (a == labels[None]).astype(float)


def behavior(p, qs, eta):
    """Mixture of old policy and minimizer of the unweighted envelope proxy."""
    if not 0 <= eta < 1:
        raise ValueError('eta must be in [0,1)')
    mass = np.max(np.abs(qs - p[None]), axis=0)
    total = mass.sum(1, keepdims=True)
    e = np.divide(mass, total, out=p.copy(), where=total > 0)
    return (1-eta)*p + eta*e


def estimate(p, qs, b, actions, rewards, failure=.05):
    """Conditional finite-panel Bernstein bound with known behavior probabilities."""
    if np.any(b <= 0) or not np.isfinite(b).all() or not 0 < failure < 1:
        raise ValueError('invalid behavior support or failure budget')
    if not np.allclose(b.sum(1), 1., atol=1e-12, rtol=0):
        raise ValueError('invalid behavior probabilities')
    h = (qs - p[None]) / b[None]
    if not np.isfinite(h).all() or actions.shape != rewards.shape or not actions.size:
        raise ValueError('invalid samples or ratios')
    if not np.isfinite(rewards).all() or np.any((rewards < 0) | (rewards > 1)):
        raise ValueError('invalid rewards')
    sample = h[:, np.arange(len(p))[None, :], actions]*(rewards-.5)[None]
    mean = sample.mean(axis=(1, 2))
    variance = .25*np.mean(np.sum(b[None]*h*h, axis=2), axis=1)
    width = np.max(np.abs(h), axis=(1, 2))
    t = math.log(len(qs)/failure)
    margin = np.sqrt(2*variance*t/actions.size) + 2*width*t/(3*actions.size)
    return mean, mean-margin, variance


def jacobian(h, w, r):
    d = len(w)
    e = np.eye(d*d).reshape(-1, d, d)
    u = (h[1][None] @ e)*(1-h[2]**2)
    v = (u @ w+h[2][None] @ e)*(1-h[3]**2)
    return np.stack([(a @ r).transpose(1, 2, 0) for a in (u, v)])


def prime(m):
    # Prime v0.12 CPU BF16 schedule, pinned in DataGoblin muon_variants.py e3e18dcc.
    x = torch.from_numpy(m.copy()).to(torch.bfloat16)
    x = x/(x.reshape(-1).norm()+1e-8)
    tall = x.shape[0] > x.shape[1]
    for a, b, c in COEFFS:
        g = x.T @ x if tall else x @ x.T
        p = torch.addmm(g, g, g, beta=b, alpha=c)
        x = torch.addmm(x, x, p, beta=a) if tall else torch.addmm(x, p, x, beta=a)
    return x.float().numpy().astype(float)


def prox(s, eps, mu):
    u, v, vh = np.linalg.svd(s, full_matrices=False)
    f = np.clip((v-eps)/mu, 0, 1)
    return (u*f)@vh, float((v-eps)@f-mu/2*(f@f))


def tensor(m, l, eps):
    """One cold dual step with exact small-problem Lipschitz constant."""
    mu = max(.5*np.linalg.norm(m, 2), 1e-12)
    flat = l.reshape(-1, m.size)
    lip0 = max(float(np.linalg.eigvalsh(flat.T@flat)[-1]), 1e-20)
    lam = .25*np.linalg.norm(m)/np.sqrt(lip0)
    d, val = prox(m, eps, mu)
    ld = l@d.ravel()
    y = ld*(mu/lip0)
    y *= np.minimum(1., lam/2/np.maximum(np.linalg.norm(y, axis=1), 1e-300))[:, None]
    new, upper = prox(m-(flat.T@y.ravel()).reshape(m.shape), eps, mu)
    nl = l@new.ravel()
    gap = lam/2*np.linalg.norm(nl, axis=1).sum()-np.sum(y*nl)
    lower0 = val-lam/2*np.linalg.norm(ld, axis=1).sum()
    return (new if upper-gap >= lower0 else d), max(0., min(upper, val)-max(upper-gap, lower0))/max(val, 1e-12)


def proposal(h, w, r, p, actions, rewards, state, step):
    j = jacobian(h, w, r)
    dz = (np.eye(p.shape[-1])[actions]-p[-1])*(rewards-.5)[..., None]
    grads = np.array([np.einsum('nau,na->u', j[-1], a.mean(0))/len(p[-1]) for a in np.split(dz, 2)])
    g = grads.mean(0).reshape(w.shape)
    state[0] = .95*state[0]+g
    m = .95*state[0]+g
    state[1] = .9*state[1]+.1*g
    state[2] = .999*state[2]+.001*g*g
    adam = (state[1]/(1-.9**step))/(np.sqrt(state[2]/(1-.999**step))+1e-8)
    centered = j-np.sum(p[..., None]*j, axis=2, keepdims=True)
    a, b = (np.sqrt(p[..., None]/len(p[-1]))*centered).reshape(2, -1, w.size)
    fisher = (a.T@a+b.T@b)/2
    ridge = max(.1*np.trace(fisher)/w.size, 1e-8)
    natural = np.linalg.solve(fisher+ridge*np.eye(w.size), g.ravel()).reshape(w.shape)
    u, s, vh = np.linalg.svd(m, full_matrices=False)
    damp = (u*(s/np.hypot(s, max(.25*np.linalg.norm(m), 1e-12))))@vh
    tt, gap = tensor(m, np.stack((a, b, b-a)), .25*np.linalg.norm((grads[0]-grads[1]).reshape(w.shape), 2))
    ds = [g, adam, natural, prime(m), damp, tt]
    return np.stack([v*.5/max(np.linalg.norm(v, 2), 1e-12) for v in ds]), gap


def endpoint(x, w, r, p, z, update):
    zz = policy(x, w+update, r)[1]
    kl = (logsumexp(zz, axis=-1)-logsumexp(z, axis=-1)-np.sum(p*(zz-z), axis=-1)).mean(1)
    return softmax(zz[-1], axis=1), float(max(kl))


def guard(x, w, r, p, z, update, delta):
    q, kl = endpoint(x, w, r, p, z, update)
    if kl <= delta:
        return update, q, kl
    lo, hi = 0., 1.
    for _ in range(14):
        mid = (lo+hi)/2
        if endpoint(x, w, r, p, z, mid*update)[1] <= delta:
            lo = mid
        else:
            hi = mid
    update = lo*update
    q, kl = endpoint(x, w, r, p, z, update)
    assert kl <= delta+1e-12
    return update, q, kl


def panel(x, w, r, p, z, ds, delta):
    rays = [*ds, (ds[0]+ds[5])/2, (ds[3]+ds[5])/2, (ds[4]+ds[5])/2]
    updates, qs, kinds, kls = [np.zeros_like(w)], [p[-1]], [-1], [0.]
    for i, ray in enumerate(rays):
        full, q, kl = guard(x, w, r, p, z, ray, delta)
        half, qh, kh = guard(x, w, r, p, z, full/2, delta)
        updates.extend((half, full)); qs.extend((qh, q)); kinds.extend((i, i)); kls.extend((kh, kl))
    return np.stack(updates), np.stack(qs), np.array(kinds), np.array(kls)


def experiment(root, steps=30, m=16, delta=.03, n=24, d=12):
    rng = np.random.default_rng(root)
    r = rng.normal(size=(d, 5))/np.sqrt(d)
    initial = rng.normal(size=(d, d))/(2*np.sqrt(d))
    teacher = rng.normal(size=(d, d))/np.sqrt(d)
    x, test = rng.normal(size=(2, n, d))
    labels, test_labels = [policy(v, teacher, r)[1][-1].argmax(1) for v in (x, test)]
    up = rng.random((steps, 4, n)); us = rng.random((steps, m, n))
    result = {}; schedule = []
    for arm in ARMS:
        w = initial.copy(); state = np.zeros((3, d, d)); stats = []
        t0 = time.perf_counter()
        for step in range(steps):
            h, z = policy(x, w, r); p = softmax(z, axis=-1)
            a, y = draw(p[-1], up[step], labels)
            ds, gap = proposal(h, w, r, p, a, y, state, step+1)
            updates, qs, kinds, kls = panel(x, w, r, p, z, ds, delta*(1-1e-8))
            b = behavior(p[-1], qs, 0. if arm == 'lcb_old' else .5)
            a, y = draw(b, us[step], labels)
            mean, lcb, variance = estimate(p[-1], qs, b, a, y)
            allowed = (kinds == -1) | (kinds == AXES.index(arm)) if arm in AXES else kinds < len(AXES) if arm in ('axis', 'matched') else np.ones(len(kinds), bool)
            i = int(np.argmax(np.where(allowed, lcb if arm.startswith('lcb') else mean, -np.inf)))
            update, kl = updates[i], kls[i]
            if arm == 'matched':
                target = schedule[step]
                if target == 0:
                    update, kl = updates[0], 0.
                elif i != 0:
                    # Retrospective intensity control: use the chosen axis's full ray.
                    full = updates[np.where(kinds == kinds[i])[0][-1]]
                    update, _, kl = guard(x, w, r, p, z, full, target)
            elif arm == 'lcb_explore':
                schedule.append(float(kl))
            _, actual = endpoint(x, w, r, p, z, update)
            assert actual <= delta+1e-12
            w += update
            stats.append([not np.any(update), max(0., actual), kinds[i] >= len(AXES) and np.any(update), gap,
                          variance.max()])
        q = softmax(policy(test, w, r, 6)[1], axis=-1)
        value = q[:, np.arange(n), test_labels].mean(1)
        result[arm] = {'reward': value.tolist(), 'stats': np.mean(stats, axis=0).tolist(), 'seconds': time.perf_counter()-t0}
    return result


def rare(roots=512):
    p = np.array([[.999, .001]]); qs = np.array([p, [[.98, .02]], [[.9, .1]]]); truth = qs[:, 0, 1]-p[0, 1]
    result = {}
    for eta in (0., .25, .5, .75):
        b = behavior(p, qs, eta); rows = []
        for seed in range(roots):
            a, y = draw(b, np.random.default_rng(8000+seed).random((128, 1)), np.array([1]))
            est, lcb, var = estimate(p, qs, b, a, y)
            rows.append([not np.any(y), int(lcb.argmax()) != 0, np.all(lcb <= truth+1e-12), est[-1], lcb[-1], var[-1]])
        result[str(eta)] = {'behavior': b.tolist(), 'mean': np.mean(rows, axis=0).tolist()}
    return result


def test_estimate():
    p = np.array([[.8, .2], [.3, .7]]); qs = np.array([p, [[.6, .4], [.4, .6]]]); b = behavior(p, qs, .5)
    reward = np.array([[0., 1.], [1., 0.]])
    expected = np.zeros(2)
    for i in range(2):
        for j in range(2):
            a = np.array([[i, j]]); y = reward[np.arange(2), a]
            mean, lcb, _ = estimate(p, qs, b, a, y)
            expected += b[0, i]*b[1, j]*mean
            assert lcb[0] == 0
    np.testing.assert_allclose(expected, np.mean(np.sum((qs-p)*reward, axis=2), axis=1), atol=1e-14)


def test_jacobian_and_replay():
    torch.set_num_threads(1)
    rng = np.random.default_rng(1); x, w, r, d = [rng.normal(size=s)/3 for s in ((5, 4), (4, 4), (4, 3), (4, 4))]
    h, _ = policy(x, w, r)
    fd = (policy(x, w+1e-5*d, r)[1]-policy(x, w-1e-5*d, r)[1])/2e-5
    np.testing.assert_allclose(jacobian(h, w, r)@d.ravel(), fd, atol=1e-9)
    assert not np.any(prime(np.zeros((4, 4))))
    result = experiment(8100, steps=2, m=4, n=8, d=4)
    assert all(v['stats'][1] <= .03 for v in result.values())


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps({'rare': rare(), 'training': [experiment(s) for s in range(8200, 8212)]}, indent=2))
