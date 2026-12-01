"""FILT-LDT-09: equal-example curation and downstream policy uplift."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from datagoblin.hillclimb import filtration_branch as b
from datagoblin.hillclimb import filtration_distill as d

ARMS = ('uniform', 'residual', 'balanced', 'logdet', 'weighted_logdet')
BUDGETS = (128, 512)


def strata(x):
    # Public action class and observation regime, no outcome information.
    return 4*np.argmax(x[:, -4:], axis=1)+np.argmax(x[:, -8:-4], axis=1)


def select(x, y, budget, seed, arm):
    rng = np.random.default_rng(seed)
    if not 64 <= budget <= len(x):
        raise ValueError('budget must cover shared pilot and fit in candidate pool')
    pilot = rng.choice(len(x), 64, replace=False)
    remaining = np.setdiff1d(np.arange(len(x)), pilot)
    count = budget-len(pilot)
    if arm == 'uniform':
        return np.concatenate((pilot, rng.choice(remaining, count, replace=False)))
    pred = d.design(x, True) @ d.fit(x[pilot], y[pilot], True)
    residual = np.abs(pred-y)
    if arm == 'residual':
        return np.concatenate((pilot, remaining[np.argsort(-residual[remaining], kind='stable')[:count]]))
    if arm == 'balanced':
        groups = strata(x)
        occupancy = np.bincount(groups[pilot], minlength=16)
        active = np.ones(len(x), dtype=bool)
        active[pilot] = False
        chosen = []
        for _ in range(count):
            scores = np.where(active, 1/(1+occupancy[groups]), -1.)
            i = int(np.argmax(scores+1e-6*residual))
            chosen.append(i)
            active[i] = False
            occupancy[groups[i]] += 1
        return np.concatenate((pilot, chosen)).astype(int)
    if arm not in ('logdet', 'weighted_logdet'):
        raise ValueError('unknown selector')
    # PSD gradient-feature proxy: ridge-regularized D-optimal design, not DPP sampling.
    phi = (x-x.mean(axis=0))/np.maximum(x.std(axis=0), .05)
    phi[:, 0] = 1.
    phi /= np.maximum(np.linalg.norm(phi, axis=1, keepdims=True), 1e-8)
    if arm == 'weighted_logdet':
        quality = np.clip(residual/(np.median(residual)+.01), .25, 4.)
        phi *= np.sqrt(quality[:, None])
    inv = np.linalg.inv(np.eye(phi.shape[1])+phi[pilot].T @ phi[pilot])
    scores = np.einsum('ij,jk,ik->i', phi, inv, phi)
    scores[pilot] = -np.inf
    chosen = []
    for _ in range(count):
        i = int(np.argmax(scores))
        v = inv @ phi[i]
        denom = 1+float(phi[i] @ v)
        inv -= np.outer(v, v)/denom
        scores -= (phi @ v)**2/denom
        scores[i] = -np.inf
        chosen.append(i)
    return np.concatenate((pilot, chosen)).astype(int)


def evaluate(x, y, roots, repeats):
    rows, fitting = [], []
    for seed in range(repeats):
        rng = np.random.default_rng(seed+32000)
        pool = rng.choice(len(x), min(4096, len(x)), replace=False)
        for budget in BUDGETS:
            for arm in ARMS:
                start = time.process_time()
                idx = select(x[pool], y[pool], budget, seed, arm)
                ids = pool[idx]
                weights = d.fit(x[ids], y[ids], True)
                fitting.append({'seed': seed, 'budget': budget, 'arm': arm, 'fit_cpu': time.process_time()-start,
                                'unique_rows': len(set(ids)), 'strata': len(set(strata(x[ids])))})
                for r in b.REGIMES:
                    for root in range(24000, 24000+roots):
                        row = b.episode(r, root, 'test', 'quadratic', {'quadratic': weights},
                                        budget=24+root%3, policy=d.policy)
                        row.update({'arm': arm, 'training_budget': budget, 'fit_seed': seed})
                        rows.append(row)
    return rows, fitting


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--roots', type=int, default=16, choices=range(1, 65))
    parser.add_argument('--train-roots', type=int, default=32, choices=range(16, 129))
    parser.add_argument('--repeats', type=int, default=3, choices=range(1, 9))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.process_time()
    x, y = d.collect(args.train_roots)
    collect_cpu = time.process_time()-start
    rows, fitting = evaluate(x, y, args.roots, args.repeats)
    summary = {'train_targets': len(y), 'collect_cpu': collect_cpu, 'trials': len(rows), 'arms': {}}
    for budget in BUDGETS:
        summary['arms'][str(budget)] = {}
        for arm in ARMS:
            sub = [r for r in rows if r['training_budget'] == budget and r['arm'] == arm]
            fits = [r for r in fitting if r['budget'] == budget and r['arm'] == arm]
            summary['arms'][str(budget)][arm] = {
                'admitted': sum(r['admitted'] for r in sub), 'credits': sum(r['budget'] for r in sub),
                'probes': sum(r['probes'] for r in sub), 'fit_cpu': sum(r['fit_cpu'] for r in fits),
                'mean_strata': sum(r['strata'] for r in fits)/len(fits),
                'by_seed': [sum(r['admitted'] for r in sub if r['fit_seed'] == i) for i in range(args.repeats)]}
    (args.out/'curation_summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf8')
    (args.out/'curation_trials.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows), encoding='utf8')
    (args.out/'curation_fits.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in fitting), encoding='utf8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
