"""FILT-LDT-04: certificate-aware acquisition and exact small-state reference."""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from datagoblin.hillclimb import filtration_branch as b

ARMS = ('greedy', 'depth1', 'depth2', 'cert_aware', 'aware1', 'aware2', 'robust2')


def cert_value(state, group, kind, regime, continuation):
    value = 0.
    for outcome in (0, 1):
        nxt, mass = b.update(state, group, kind, outcome, regime)
        value += mass * (outcome + continuation(nxt))
    return value


def cert_plan(state, regime):
    options = b.cert_options(state)
    if state.budget < b.COST or not options:
        return 0., None
    # One certificate followed by the open-loop approximation; include all public types.
    return max((cert_value(state, g, k, regime, b.terminal_value), (g, k)) for _, g, k in options)


def aware_probe(state, group, regime, depth, conservative=False):
    if state.budget < b.PROBE + b.COST or len(state.history[group]) >= 2:
        return -1.
    result = 0.
    for outcome in (0, 1):
        nxt, mass = b.update(state, group, -1, outcome, regime)
        if conservative and regime in ('delayed', 'shift') and state.history[group]:
            # Use a less informative likelihood for both delayed regimes, not the hidden true rate.
            p, mass = b.observe(state.belief[group], (.25, .75), outcome)
            beliefs = list(nxt.belief)
            beliefs[group] = p
            nxt = replace(nxt, belief=tuple(beliefs))
        stop, _ = cert_plan(nxt, regime)
        if depth > 1:
            stop = max(stop, aware_probe(nxt, group, regime, depth-1, conservative))
        result += mass * stop
    return result


def decide(state, regime, arm, weights=None, records=None):
    if arm in ('greedy', 'depth1', 'depth2'):
        return b.decide(state, regime, arm, weights, records)
    stop, action = cert_plan(state, regime)
    if action is None or arm == 'cert_aware':
        return action
    best = stop + 1e-9
    for group in range(b.GROUPS):
        value = aware_probe(state, group, regime, 1 if arm == 'aware1' else 2, arm == 'robust2')
        if value > best:
            best, action = value, (group, -1)
    return action


def episode(regime, root, split, arm, budget=24):
    return b.episode(regime, root, split, arm, budget=budget, policy=decide)


@lru_cache(maxsize=100000)
def exact(state, regime):
    """Full finite Bellman reference for tiny states; no terminal approximation."""
    options = b.cert_options(state)
    if state.budget < b.COST or not options:
        return 0.
    best = max(cert_value(state, g, k, regime, lambda s: exact(s, regime)) for _, g, k in options)
    if state.budget >= b.COST + b.PROBE:
        for group in range(b.GROUPS):
            if len(state.history[group]) >= 2 or not any(state.remaining[group]):
                continue
            value = 0.
            for outcome in (0, 1):
                nxt, mass = b.update(state, group, -1, outcome, regime)
                value += mass * exact(nxt, regime)
            best = max(best, value)
    return best


def paired(rows, arm, base):
    left = {(r['regime'], r['root']): r['admitted']/r['budget'] for r in rows if r['arm'] == arm}
    right = {(r['regime'], r['root']): r['admitted']/r['budget'] for r in rows if r['arm'] == base}
    groups = np.array([[left[k]-right[k] for k in sorted(left) if k[0] == regime] for regime in b.REGIMES])
    rng = np.random.default_rng(103)
    idx = rng.integers(groups.shape[1], size=(2000, *groups.shape))
    draws = np.take_along_axis(np.broadcast_to(groups, idx.shape), idx, axis=2).mean(axis=(1, 2))
    return {'delta': float(groups.mean()), 'ci95': np.quantile(draws, [.025, .975]).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--roots', type=int, default=128, choices=range(1, 513))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    all_rows = []
    for split, offset in [('dev', 2000), ('test', 4000)]:
        rows = [episode(r, i, split, arm, 24+i%3) for r in b.REGIMES
                for i in range(offset, offset+args.roots) for arm in ARMS]
        all_rows.extend(rows)
        summary[split] = {'trials': len(rows), 'arms': {}}
        for arm in ARMS:
            sub = [r for r in rows if r['arm'] == arm]
            summary[split]['arms'][arm] = {
                'admitted': sum(r['admitted'] for r in sub), 'budget': sum(r['budget'] for r in sub),
                'probes': sum(r['probes'] for r in sub), 'vs_greedy': paired(rows, arm, 'greedy'),
                'vs_cert_aware': paired(rows, arm, 'cert_aware')}
        summary[split]['by_regime'] = {r: {a: sum(t['admitted'] for t in rows if t['regime'] == r and t['arm'] == a)
                                          for a in ARMS} for r in b.REGIMES}
    (args.out/'followup_trials.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in all_rows), encoding='utf8')
    (args.out/'followup_summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
