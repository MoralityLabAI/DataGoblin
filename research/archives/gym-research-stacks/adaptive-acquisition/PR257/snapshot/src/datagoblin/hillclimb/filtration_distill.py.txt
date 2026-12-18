"""FILT-LDT-05: distill branch controller action values, with train-only custody."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from datagoblin.hillclimb import filtration_branch as b
from datagoblin.hillclimb import filtration_followup as f

ARMS = ('greedy', 'cert_aware', 'robust2', 'linear', 'quadratic')


def legal(state):
    actions = [(g, k) for _, g, k in b.cert_options(state)] if state.budget >= b.COST else []
    if actions and state.budget >= b.COST+b.PROBE:
        actions.extend((g, -1) for g in range(b.GROUPS) if len(state.history[g]) < 2)
    return actions


def features(state, regime, actions):
    options = b.cert_options(state)
    values = [p for p, g, k in options for _ in range(state.remaining[g][k])]
    slots = state.budget//b.COST
    frontier = values[min(slots-1, len(values)-1)] if values and slots else 0.
    rows = []
    for g, k in actions:
        p = state.belief[g]
        h = state.history[g]
        rates = b.likelihood(regime, h) if k == -1 else b.RATES[k]
        if k == -1 and regime in ('delayed', 'shift') and h:
            rates = (.25, .75)
        r = [1., p, p*(1-p), abs(p-.5), state.budget/24, (state.budget % b.COST)/3,
             len(h)/2, h[-1] if h else .5, *[x/3 for x in state.remaining[g]],
             options[0][0], frontier, b.terminal_value(state)/8, sum(values)/27,
             *rates, abs(rates[1]-rates[0]), (1-p)*rates[0]+p*rates[1],
             *[float(k == j) for j in (-1, 0, 1, 2)],
             *[float(regime == r or (r == 'delayed' and regime == 'shift')) for r in b.REGIMES[:-1]]]
        rows.append(r)
    return np.array(rows)


def design(x, quadratic):
    if not quadratic:
        return x
    i, j = np.triu_indices(x.shape[1]-1)
    return np.column_stack((x, x[:, i+1]*x[:, j+1]))


def collect(roots):
    x, y = [], []

    def teacher(state, regime, arm, weights=None, records=None):
        actions = legal(state)
        if not actions:
            return None
        base = b.terminal_value(state)
        gains = [f.aware_probe(state, g, regime, 2, True)-base if k == -1 else
                 f.cert_value(state, g, k, regime, b.terminal_value)-base for g, k in actions]
        x.extend(features(state, regime, actions))
        y.extend(gains)
        if arm == 'greedy':
            return b.decide(state, regime, arm)
        # Match the teacher tie-break and avoid zero-gain probes.
        return max(zip(gains, actions, strict=True), key=lambda z: (z[0], z[1][1] != -1, z[1]))[1]

    for regime in b.REGIMES[:-1]:
        for root in range(roots):
            b.episode(regime, root, 'train', 'robust2' if root % 2 else 'greedy',
                      budget=24+root%3, policy=teacher)
    return np.asarray(x), np.asarray(y)


def fit(x, y, quadratic):
    xx = design(x, quadratic)
    return np.linalg.solve(xx.T @ xx + np.eye(xx.shape[1])*2., xx.T @ y)


def policy(state, regime, arm, weights=None, records=None):
    if arm not in ('linear', 'quadratic'):
        return f.decide(state, regime, arm, weights, records)
    actions = legal(state)
    if not actions:
        return None
    values = design(features(state, regime, actions), arm == 'quadratic') @ weights[arm]
    return actions[int(np.argmax(values))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--roots', type=int, default=64, choices=range(1, 257))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    x, y = collect(args.roots*2)
    weights = {a: fit(x, y, a == 'quadratic') for a in ARMS[-2:]}
    np.savez_compressed(args.out/'distill_train.npz', features=x, targets=y, split='train')
    summary = {'train_targets': len(y), 'parameters': {a: len(w) for a, w in weights.items()}, 'results': {}}
    rows = []
    for split, offset in [('dev', 6000), ('test', 8000)]:
        subset = [b.episode(r, root, split, arm, weights, budget=24+root%3, policy=policy)
                  for r in b.REGIMES for root in range(offset, offset+args.roots) for arm in ARMS]
        rows.extend(subset)
        summary['results'][split] = {a: {'admitted': sum(t['admitted'] for t in subset if t['arm'] == a),
                                        'probes': sum(t['probes'] for t in subset if t['arm'] == a),
                                        'vs_greedy': f.paired(subset, a, 'greedy'),
                                        'vs_robust': f.paired(subset, a, 'robust2')} for a in ARMS}
    (args.out/'distill_summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf8')
    (args.out/'distill_weights.json').write_text(
        json.dumps({a: w.tolist() for a, w in weights.items()}), encoding='utf8'
    )
    (args.out/'distill_trials.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows), encoding='utf8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
