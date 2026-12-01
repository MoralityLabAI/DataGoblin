"""FILT-LDT-11: dynamic shared reliability and Rao-Blackwellized filtration."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

RATES = np.array([[.32, .68], [.06, .94]])
CERT = np.array([[.91, .17], [.36, .55], [.17, .91]])
REGIMES = {'static': (0., 0.), 'slow': (.025, .025), 'fast': (.18, .18), 'shift': (.04, .04)}
ARMS = ('nominal', 'static', 'projected', 'rb32', 'rb128')


def likelihood(kind, outcome):
    rates = RATES if kind == -1 else np.broadcast_to(CERT[kind], (2, 2))
    return rates if outcome else 1-rates


def kernel(hazard):
    a, b = hazard
    return np.array([[1-a, a], [b, 1-b]])


class Projected:
    """Moment projection onto product distributions conditional on current reliability."""

    def __init__(self, groups, hazard, nominal=False):
        self.t = kernel(hazard)
        self.mass = np.array([0., 1.]) if nominal else np.full(2, .5)
        self.conditional = np.full((2, groups), .5)

    def update(self, group, kind, outcome):
        flow = self.mass[:, None]*self.t
        predicted = flow.sum(axis=0)
        self.conditional = np.divide(flow.T @ self.conditional, predicted[:, None],
                                     out=self.conditional.copy(), where=predicted[:, None] > 0)
        self.mass = predicted
        lk = likelihood(kind, outcome)
        p = self.conditional[:, group]
        evidence = (1-p)*lk[:, 0]+p*lk[:, 1]
        self.conditional[:, group] = p*lk[:, 1]/evidence
        self.mass *= evidence
        normalizer = float(self.mass.sum())
        self.mass /= normalizer
        return normalizer

    def predict(self):
        return self.mass @ self.conditional, float(self.mass[1])


class Exact:
    """Finite exact-state reference, exponential in group count."""

    def __init__(self, groups, hazard):
        if not 1 <= groups <= 12:
            raise ValueError('exact reference supports 1 to 12 groups')
        self.t = kernel(hazard)
        self.z = ((np.arange(2**groups)[:, None] >> np.arange(groups)) & 1).astype(float)
        self.mass = np.full((2, len(self.z)), .5/len(self.z))

    def update(self, group, kind, outcome):
        self.mass = self.t.T @ self.mass
        self.mass *= likelihood(kind, outcome)[:, self.z[:, group].astype(int)]
        normalizer = float(self.mass.sum())
        self.mass /= normalizer
        return normalizer

    def predict(self):
        return self.mass.sum(axis=0) @ self.z, float(self.mass[1].sum())


class RBParticle:
    """Sample reliability histories; integrate static group modes analytically."""

    def __init__(self, groups, hazard, n, rng):
        self.t = kernel(hazard)
        self.rng, self.n = rng, n
        self.r = rng.integers(0, 2, n)
        self.p = np.full((n, groups), .5)
        self.mass = np.full(n, 1/n)
        self.resamples = 0

    def update(self, group, kind, outcome):
        lk = likelihood(kind, outcome)
        p = self.p[:, group, None]
        marginal = (1-p)*lk[:, 0]+p*lk[:, 1]
        proposal = self.t[self.r]*marginal
        weights = proposal.sum(axis=1)
        self.r = (self.rng.random(self.n) < proposal[:, 1]/weights).astype(int)
        rows = np.arange(self.n)
        self.p[:, group] *= lk[self.r, 1]/marginal[rows, self.r]
        self.mass *= weights
        normalizer = float(self.mass.sum())
        self.mass /= normalizer
        if 1/np.dot(self.mass, self.mass) < self.n/2:
            points = (self.rng.random()+np.arange(self.n))/self.n
            idx = np.minimum(np.searchsorted(np.cumsum(self.mass), points, side='right'), self.n-1)
            self.r, self.p = self.r[idx], self.p[idx]
            self.mass.fill(1/self.n)
            self.resamples += 1
        return normalizer

    def predict(self):
        return self.mass @ self.p, float(self.mass @ self.r)


def model(arm, groups, hazard, seed):
    if arm == 'exact':
        return Exact(groups, hazard)
    if arm == 'nominal':
        return Projected(groups, (0., 0.), nominal=True)
    if arm == 'static':
        return Projected(groups, (0., 0.))
    if arm == 'projected':
        return Projected(groups, hazard)
    return RBParticle(groups, hazard, int(arm[2:]), np.random.default_rng(seed))


def world(groups, regime, root):
    rng = np.random.default_rng(root)
    z = rng.integers(0, 2, groups)
    order = np.concatenate([rng.permutation(groups) for _ in range(4)])
    draws = rng.random(len(order))
    cert_draws = rng.random((groups, 3, 3))
    r = int(rng.integers(2))
    states = []
    for i, u in enumerate(rng.random(6*groups)):
        if regime == 'shift':
            r = int(i < 3*groups)
        elif u < REGIMES[regime][r]:
            r = 1-r
        states.append(r)
    return z, order, draws, cert_draws, states


def trial(groups, regime, root, arm, model_factory=model):
    z, order, draws, cert_draws, states = world(groups, regime, root)
    m = model_factory(arm, groups, REGIMES[regime], root+800001)
    remaining = np.full((groups, 3), 3, dtype=int)
    admitted = step = 0
    brier_z = brier_r = logloss = 0.
    start = time.process_time()
    for i, g in enumerate(order):
        r = states[step]
        e = int(draws[i] < RATES[r, z[g]])
        norm = m.update(g, -1, e)
        p, pr = m.predict()
        brier_z += float(np.mean((p-z)**2))
        brier_r += (pr-r)**2
        logloss -= float(np.log(max(norm, 1e-15)))
        step += 1
        if i % 2 == 1:
            scores = (1-p[:, None])*CERT[:, 0]+p[:, None]*CERT[:, 1]
            cg, k = np.unravel_index(np.argmax(np.where(remaining > 0, scores, -1)), scores.shape)
            ix = 3-remaining[cg, k]
            ok = int(cert_draws[cg, k, ix] < CERT[k, z[cg]])
            remaining[cg, k] -= 1
            admitted += ok
            m.update(cg, k, ok)
            step += 1
    return {'groups': groups, 'regime': regime, 'root': root, 'arm': arm,
            'admitted': admitted, 'certificates': 2*groups, 'probes': len(order),
            'z_brier': brier_z/len(order), 'reliability_brier': brier_r/len(order),
            'probe_logloss': logloss/len(order), 'cpu_seconds': time.process_time()-start,
            'resamples': getattr(m, 'resamples', 0)}


def audit(groups=4, hazard=(.05, .12), root=41):
    """Common forced observations, independent of policy decisions."""
    rng = np.random.default_rng(root)
    exact = Exact(groups, hazard)
    models = {'projected': Projected(groups, hazard),
              'rb128': RBParticle(groups, hazard, 128, np.random.default_rng(root+1)),
              'rb2048': RBParticle(groups, hazard, 2048, np.random.default_rng(root+2))}
    errors = {a: [] for a in models}
    for _ in range(40):
        g, outcome, kind = int(rng.integers(groups)), int(rng.integers(2)), int(rng.integers(-1, 3))
        exact.update(g, kind, outcome)
        p, r = exact.predict()
        for a, m in models.items():
            m.update(g, kind, outcome)
            q, s = m.predict()
            errors[a].append(float(np.mean(np.abs(np.r_[p-q, r-s]))))
    return {a: {'mean_error': float(np.mean(v)), 'max_error': max(v)} for a, v in errors.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--roots', type=int, default=16, choices=range(1, 65))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [trial(g, r, i+41000, a) for g in (4, 8, 32, 64) for r in REGIMES
            for i in range(args.roots) for a in (*ARMS, 'exact') if g <= 8 or a != 'exact']
    summary = {'trials': len(rows), 'strata': {}, 'audit': {}}
    for g in (4, 8, 32, 64):
        for r in REGIMES:
            by_arm = {}
            for a in (*ARMS, 'exact'):
                sub = [x for x in rows if (x['groups'], x['regime'], x['arm']) == (g, r, a)]
                if sub:
                    by_arm[a] = {k: sum(x[k] for x in sub) for k in ('admitted', 'certificates', 'cpu_seconds')}
                    by_arm[a].update({k: float(np.mean([x[k] for x in sub]))
                                      for k in ('z_brier', 'reliability_brier', 'probe_logloss')})
            summary['strata'][f'{g}/{r}'] = by_arm
    for name, hazard in [('static', (0., 0.)), ('dynamic', (.05, .12))]:
        summary['audit'][name] = [audit(hazard=hazard, root=42+i) for i in range(8)]
    (args.out/'dynamic_trials.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows), encoding='utf8')
    (args.out/'dynamic_summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
