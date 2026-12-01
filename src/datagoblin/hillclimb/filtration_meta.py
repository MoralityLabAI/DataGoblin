"""FILT-LDT-13: priced one-shot escalation of reliability inference."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from datagoblin.hillclimb import filtration_dynamic as d
from datagoblin.hillclimb import filtration_hazard as h

GROUPS = (8, 32, 64)
OPTIONS = ('stay', 'fast', 'bank_warm', 'bank_replay')
FIXED = ('fixed04', 'fixed18', 'static', 'bank')
PRICES = (0., .001, .003, .01)


class Session:
    """Only public observations reach filters and escalation features."""

    def __init__(self, groups, arm):
        self.groups = groups
        self.model = h.model(arm, groups, (0., 0.), 0)
        self.history = []
        self.loss = []
        self.work = 0

    def update(self, group, kind, outcome):
        norm = self.model.update(group, kind, outcome)
        self.work += len(self.model.models) if isinstance(self.model, h.Bank) else 1
        self.history.append((group, kind, outcome))
        if kind == -1:
            self.loss.append(-float(np.log(max(norm, 1e-15))))

    def features(self):
        p, r = self.model.predict()
        loss = np.asarray(self.loss)
        return np.array([1., np.log2(self.groups)/6, r, r*(1-r),
                         np.mean(p*(1-p)), np.std(p), np.mean(abs(p-.5)),
                         np.mean(loss), np.std(loss), np.mean(loss > .9),
                         np.mean(loss[-max(1, len(loss)//2):])])

    def escalate(self, option):
        if option == 'stay':
            return
        if option == 'fast':
            self.model.t = d.kernel((.18, .18))
            return
        bank = h.Bank(self.groups)
        if option == 'bank_warm':
            for model in bank.models:
                model.mass = self.model.mass.copy()
                model.conditional = self.model.conditional.copy()
        elif option == 'bank_replay':
            for group, kind, outcome in self.history:
                bank.update(group, kind, outcome)
                self.work += len(bank.models)
        else:
            raise ValueError('unknown option')
        self.model = bank


def run(groups, regime, root, arm, choose=None):
    """Common random tapes by identity; cheap prefix for escalation options."""
    z, order, draws, cert_draws, states = d.world(groups, regime, root)
    session = Session(groups, arm if arm in FIXED else 'fixed04')
    remaining = np.full((groups, 3), 3, dtype=int)
    admitted = step = 0
    calibration = 0.
    selected, features = arm, None
    start = time.process_time()
    for i, g in enumerate(order):
        r = states[step]
        outcome = int(draws[i] < d.RATES[r, z[g]])
        session.update(g, -1, outcome)
        p, pr = session.model.predict()
        calibration += (pr-r)**2
        step += 1
        if i % 2 == 1:
            scores = (1-p[:, None])*d.CERT[:, 0]+p[:, None]*d.CERT[:, 1]
            cg, k = np.unravel_index(np.argmax(np.where(remaining > 0, scores, -1)), scores.shape)
            ix = 3-remaining[cg, k]
            ok = int(cert_draws[cg, k, ix] < d.CERT[k, z[cg]])
            remaining[cg, k] -= 1
            admitted += ok
            session.update(cg, k, ok)
            step += 1
        if i+1 == groups and arm not in FIXED:
            features = session.features()
            selected = choose(features) if choose is not None else arm
            session.escalate(selected)
    assert step == 6*groups
    assert session.work <= 36*groups
    return {'groups': groups, 'regime': regime, 'root': root, 'arm': arm,
            'choice': selected, 'features': features.tolist() if features is not None else None,
            'admitted': admitted, 'certificates': 2*groups, 'filter_updates': session.work,
            'update_cap': 36*groups, 'reliability_brier': calibration/len(order),
            'cpu_seconds': time.process_time()-start}


def train(roots):
    x, targets = [], []
    for g in GROUPS:
        for regime in d.REGIMES:
            for root in range(43000, 43000+roots):
                rows = [run(g, regime, root, a) for a in OPTIONS]
                base = rows[0]['admitted']
                assert all(r['features'] == rows[0]['features'] for r in rows)
                x.append(rows[0]['features'])
                targets.append([(r['admitted']-base)/(2*g) for r in rows[1:]])
    x, y = np.array(x), np.array(targets)
    mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), .05)
    mean[0] = 0.
    scale[0] = 1.
    xx = (x-mean)/scale
    w = np.linalg.solve(xx.T @ xx+4*np.eye(xx.shape[1]), xx.T @ y)
    return {'mean': mean.tolist(), 'scale': scale.tolist(), 'weights': w.tolist(), 'train_prefixes': len(y)}


def policy(fit, price):
    def choose(features):
        predicted = ((features-np.asarray(fit['mean']))/np.asarray(fit['scale'])) @ np.asarray(fit['weights'])
        # Incremental component updates normalized by 2G certificates, including replay.
        values = np.r_[0., predicted-price*np.array([0., 9., 12.75])]
        return OPTIONS[int(np.argmax(values))]
    return choose


def summary(rows):
    result = {}
    for arm in sorted({r['arm'] for r in rows}):
        sub = [r for r in rows if r['arm'] == arm]
        row = {k: sum(r[k] for r in sub) for k in ('admitted', 'certificates', 'filter_updates', 'cpu_seconds')}
        row['reliability_brier'] = float(np.mean([r['reliability_brier'] for r in sub]))
        row['choices'] = {a: sum(r['choice'] == a for r in sub) for a in OPTIONS}
        row['net'] = {str(p): (row['admitted']-p*row['filter_updates'])/row['certificates'] for p in PRICES}
        result[arm] = row
    return result


def paired(rows, left, right, price):
    """Root-block bootstrap across shared sizes/regimes; conditional on fixed fit."""
    def totals(arm):
        out = {}
        for r in rows:
            if r['arm'] == arm:
                out[r['root']] = out.get(r['root'], 0.)+r['admitted']-price*r['filter_updates']
        return out
    a, b = totals(left), totals(right)
    delta = np.array([a[k]-b[k] for k in sorted(a)])
    denominator = sum(r['certificates'] for r in rows if r['arm'] == left)/len(a)
    rng = np.random.default_rng(913)
    boot = delta[rng.integers(len(delta), size=(4000, len(delta)))].mean(axis=1)/denominator
    return {'delta': float(delta.mean()/denominator), 'ci95': np.quantile(boot, [.025, .975]).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--roots', type=int, default=16, choices=range(1, 65))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.process_time()
    fit = train(args.roots)
    fit_cpu = time.process_time()-start
    rows = []
    for g in GROUPS:
        for regime in d.REGIMES:
            for root in range(45000, 45000+args.roots):
                rows.extend(run(g, regime, root, a) for a in FIXED)
                rows.extend(run(g, regime, root, a) for a in OPTIONS[1:])
                rows.extend(run(g, regime, root, f'meta_{p}', policy(fit, p)) for p in PRICES)
    scores = summary(rows)
    result = {'trials': len(rows), 'fit': fit, 'fit_cpu': fit_cpu, 'arms': scores,
              'comparisons': {str(p): paired(rows, f'meta_{p}', 'fixed04', p) for p in PRICES}}
    (args.out/'meta_trials.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows), encoding='utf8')
    (args.out/'meta_summary.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
