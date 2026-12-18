"""FILT-LDT-08: conditionally factored reliability filter and particle controls."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

ARMS = ('factored', 'nominal', 'particle64', 'particle256', 'ess256', 'gibbs256')
REGIMES = ('strong', 'weak', 'switch')
SIZES = (4, 16, 64)
RATES = np.array([[.32, .68], [.06, .94]])
CERT = np.array([[.91, .17], [.36, .55], [.17, .91]])


class Factored:
    """p(r,z|history) = p(r|history) product_g p(z_g|r,history_g)."""

    def __init__(self, groups, nominal=False):
        self.mass = np.array([0., 1.]) if nominal else np.full(2, .5)
        self.conditional = np.full((2, groups), .5)

    def predict(self):
        return self.mass @ self.conditional

    def update(self, group, outcome, kind):
        rates = RATES if kind == -1 else np.broadcast_to(CERT[kind], (2, 2))
        likelihood = rates if outcome else 1-rates
        p = self.conditional[:, group]
        evidence = (1-p)*likelihood[:, 0]+p*likelihood[:, 1]
        self.conditional[:, group] = p*likelihood[:, 1]/evidence
        self.mass *= evidence
        self.mass /= self.mass.sum()


class Particle:
    """Static latent modes; multinomial resampling or ESS-triggered resample-move."""

    def __init__(self, groups, n, rng, method):
        self.rng, self.n, self.method = rng, n, method
        self.z = rng.integers(0, 2, (n, groups))
        self.r = rng.integers(0, 2, n)
        self.mass = np.full(n, 1/n)
        self.loglike = np.zeros((2, groups, 2))
        self.resamples = 0

    def predict(self):
        return self.mass @ self.z

    def update(self, group, outcome, kind):
        rates = RATES if kind == -1 else np.broadcast_to(CERT[kind], (2, 2))
        likelihood = rates if outcome else 1-rates
        self.loglike[:, group, :] += np.log(likelihood)
        self.mass *= likelihood[self.r, self.z[:, group]]
        self.mass /= self.mass.sum()
        if self.method != 'always' and 1/np.dot(self.mass, self.mass) >= self.n/2:
            return
        ids = self.rng.choice(self.n, self.n, p=self.mass)
        self.r, self.z = self.r[ids], self.z[ids]
        self.mass.fill(1/self.n)
        self.resamples += 1
        if self.method == 'move':
            # One Gibbs sweep leaves the static joint posterior invariant.
            log_r = np.stack([self.loglike[k, np.arange(self.z.shape[1]), self.z].sum(axis=1)
                              for k in (0, 1)], axis=1)
            pr = 1/(1+np.exp(np.clip(log_r[:, 0]-log_r[:, 1], -700, 700)))
            self.r = (self.rng.random(self.n) < pr).astype(int)
            log_z = self.loglike[self.r]
            pz = 1/(1+np.exp(np.clip(log_z[:, :, 0]-log_z[:, :, 1], -700, 700)))
            self.z = (self.rng.random(self.z.shape) < pz).astype(int)


def trial(groups, regime, root, arm):
    rng = np.random.default_rng(root)
    truth = rng.integers(0, 2, groups)
    order = rng.permutation(np.repeat(np.arange(groups), 4))
    evidence = rng.random(len(order))
    cert_draws = rng.random((groups, 3, 3))
    if arm in ('factored', 'nominal'):
        model = Factored(groups, arm == 'nominal')
    else:
        n = 64 if arm == 'particle64' else 256
        method = {'ess256': 'ess', 'gibbs256': 'move'}.get(arm, 'always')
        model = Particle(groups, n, np.random.default_rng(root+900001), method)
    start = time.process_time()
    brier = nll = 0.
    for i, g in enumerate(order):
        reliability = int(regime == 'strong' or (regime == 'switch' and i < len(order)//2))
        outcome = int(evidence[i] < RATES[reliability, truth[g]])
        model.update(g, outcome, -1)
        p = model.predict()
        brier += float(np.mean((p-truth)**2))
        p_true = np.where(truth, p, 1-p)
        nll -= float(np.mean(np.log(np.maximum(p_true, 1e-9))))
    # Allocate exactly 2G certificates with shared random outcomes by candidate identity.
    remaining = np.full((groups, 3), 3, dtype=int)
    admitted = 0
    for _ in range(2*groups):
        p = model.predict()[:, None]
        scores = (1-p)*CERT[:, 0]+p*CERT[:, 1]
        g, k = np.unravel_index(np.argmax(np.where(remaining > 0, scores, -1)), scores.shape)
        idx = 3-remaining[g, k]
        outcome = int(cert_draws[g, k, idx] < CERT[k, truth[g]])
        remaining[g, k] -= 1
        admitted += outcome
        model.update(g, outcome, k)
    elapsed = time.process_time()-start
    return {'groups': groups, 'regime': regime, 'root': root, 'arm': arm, 'admitted': admitted,
            'certificates': 2*groups, 'observations': len(order), 'brier': brier/len(order),
            'nll': nll/len(order), 'cpu_seconds': elapsed, 'resamples': getattr(model, 'resamples', 0)}


def audit(groups=6, steps=20):
    """Compare against exhaustive enumeration of all 2^(G+1) joint modes."""
    rng = np.random.default_rng(41)
    modes = (np.arange(2**(groups+1))[:, None] >> np.arange(groups+1)) & 1
    mass = np.full(len(modes), 1/len(modes))
    model = Factored(groups)
    errors = []
    for i in range(steps):
        g, outcome, kind = int(rng.integers(groups)), int(rng.integers(2)), (i % 4)-1
        rates = RATES if kind == -1 else np.broadcast_to(CERT[kind], (2, 2))
        p = rates[modes[:, -1], modes[:, g]]
        mass *= p if outcome else 1-p
        mass /= mass.sum()
        model.update(g, outcome, kind)
        errors.append(float(np.max(np.abs(mass @ modes[:, :-1]-model.predict()))))
        errors.append(abs(float(mass @ modes[:, -1])-model.mass[1]))
    return max(errors, default=0.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--roots', type=int, default=16, choices=range(1, 65))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [trial(g, r, i+22000, a) for g in SIZES for r in REGIMES for i in range(args.roots) for a in ARMS]
    summary = {'trials': len(rows), 'exact_max_error': audit(), 'strata': {}}
    for g in SIZES:
        for r in REGIMES:
            summary['strata'][f'{g}/{r}'] = {}
            for a in ARMS:
                sub = [x for x in rows if x['groups'] == g and x['regime'] == r and x['arm'] == a]
                summary['strata'][f'{g}/{r}'][a] = {
                    'admitted': sum(x['admitted'] for x in sub),
                    'certificates': sum(x['certificates'] for x in sub),
                    'brier': math.fsum(x['brier'] for x in sub)/len(sub),
                    'nll': math.fsum(x['nll'] for x in sub)/len(sub),
                    'cpu_seconds': math.fsum(x['cpu_seconds'] for x in sub),
                    'resamples': sum(x['resamples'] for x in sub)}
    (args.out/'scale_trials.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows), encoding='utf8')
    (args.out/'scale_summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
