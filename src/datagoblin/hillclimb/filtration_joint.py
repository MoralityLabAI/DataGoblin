"""FILT-LDT-07: joint channel calibration and finite Feynman-Kac particle audit."""
from __future__ import annotations

import argparse
import itertools
import json
import random
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from datagoblin.hillclimb import filtration_branch as b
from datagoblin.hillclimb import filtration_followup as f

MODES = np.array(list(itertools.product((0, 1), repeat=4)), dtype=int)
ARMS = ('greedy', 'cert_aware', 'robust2', 'joint', 'weak_consistent', 'particle64')


@dataclass(frozen=True)
class Joint:
    mass: tuple[float, ...]
    remaining: tuple[tuple[int, ...], ...]
    history: tuple[tuple[int, ...], ...]
    budget: int


def signal(regime, history, group, kind):
    if kind != -1:
        return np.asarray(b.RATES[kind])[MODES[:, group]]
    if regime in ('delayed', 'shift') and history[group]:
        return np.where(MODES[:, 3], np.asarray((.06, .94))[MODES[:, group]],
                        np.asarray((.32, .68))[MODES[:, group]])
    return np.asarray(b.likelihood(regime, history[group]))[MODES[:, group]]


def transition(state, group, kind, outcome, regime):
    rates = signal(regime, state.history, group, kind)
    post = np.asarray(state.mass)*(rates if outcome else 1-rates)
    total = float(post.sum())
    hist = list(state.history)
    counts = list(state.remaining)
    if kind == -1:
        hist[group] += (outcome,)
        cost = b.PROBE
    else:
        row = list(counts[group])
        row[kind] -= 1
        counts[group] = tuple(row)
        cost = b.COST
    if total <= 0 or state.budget < cost or any(n < 0 for row in counts for n in row):
        raise ValueError('illegal transition')
    return Joint(tuple(post/total), tuple(counts), tuple(hist), state.budget-cost), total


def options(state):
    p = np.asarray(state.mass) @ MODES[:, :3]
    return sorted((((1-p[g])*b.RATES[k][0]+p[g]*b.RATES[k][1], g, k)
                   for g in range(3) for k in range(3) if state.remaining[g][k]), reverse=True)


def terminal(state):
    slots, value = state.budget//b.COST, 0.
    for p, g, k in options(state):
        n = min(slots, state.remaining[g][k])
        value += p*n
        slots -= n
    return value


def cert_plan(state, regime):
    if state.budget < b.COST:
        return 0., None
    best, action = 0., None
    for _, g, k in options(state):
        value = 0.
        for outcome in (0, 1):
            nxt, p = transition(state, g, k, outcome, regime)
            value += p*(outcome+terminal(nxt))
        if action is None or (value, (g, k)) > (best, action):
            best, action = value, (g, k)
    return best, action


def probe_plan(state, regime, group, depth):
    if state.budget < b.COST+b.PROBE or len(state.history[group]) >= 2 or not any(state.remaining[group]):
        return -1.
    value = 0.
    for outcome in (0, 1):
        nxt, p = transition(state, group, -1, outcome, regime)
        stop, _ = cert_plan(nxt, regime)
        if depth > 1:
            stop = max(stop, probe_plan(nxt, regime, group, depth-1))
        value += p*stop
    return value


def decide(state, regime):
    best, action = cert_plan(state, regime)
    if action is None:
        return None
    best += 1e-9
    for g in range(3):
        value = probe_plan(state, regime, g, 2)
        if value > best:
            best, action = value, (g, -1)
    return action


def resample(state, rng, n):
    # Identity transition on static hypotheses; likelihood weighting then multinomial resampling.
    counts = rng.multinomial(n, np.asarray(state.mass))
    return replace(state, mass=tuple(counts/n))


def episode(regime, root, split, arm, budget):
    if arm in ('greedy', 'cert_aware', 'robust2'):
        return f.episode(regime, root, split, arm, budget)
    rng = random.Random(f'branch-v1:{split}:{regime}:{root}')
    modes = [int(rng.random() < .5) for _ in range(3)]
    counts = tuple(tuple(rng.randint(1, 3) for _ in range(3)) for _ in range(3))
    cert_u = {(g, k, i): rng.random() for g in range(3) for k in range(3) for i in range(3)}
    probe_u = {(g, i): rng.random() for g in range(3) for i in range(2)}
    mass = tuple(np.where(MODES[:, 3] == 0, 1/8, 0.) if arm == 'weak_consistent' else np.full(16, 1/16))
    state = Joint(mass, counts, ((),)*3, budget)
    particle_rng = np.random.default_rng(root + 700000)
    admitted = probes = failures = 0
    while (action := decide(state, regime)) is not None:
        g, k = action
        if k == -1:
            rates = b.likelihood(regime, state.history[g])
            if regime == 'shift' and state.history[g]:
                rates = (.32, .68)
            outcome = int(probe_u[g, len(state.history[g])] < rates[modes[g]])
            probes += 1
        else:
            outcome = int(cert_u[g, k, counts[g][k]-state.remaining[g][k]] < b.RATES[k][modes[g]])
            admitted += outcome
            failures += 1-outcome
        state, _ = transition(state, g, k, outcome, regime)
        if arm == 'particle64':
            state = resample(state, particle_rng, 64)
    return {'regime': regime, 'root': root, 'split': split, 'arm': arm, 'budget': budget,
            'work': budget-state.budget, 'admitted': admitted, 'probes': probes, 'failures': failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--roots', type=int, default=32, choices=range(1, 129))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [episode(r, i, 'test', a, 24+i%3) for r in b.REGIMES
            for i in range(12000, 12000+args.roots) for a in ARMS]
    summary = {'trials': len(rows), 'arms': {}}
    for a in ARMS:
        sub = [r for r in rows if r['arm'] == a]
        summary['arms'][a] = {'admitted': sum(r['admitted'] for r in sub), 'probes': sum(r['probes'] for r in sub),
                              'vs_robust': f.paired(rows, a, 'robust2'),
                              'by_regime': {r: sum(t['admitted'] for t in sub if t['regime'] == r) for r in b.REGIMES}}
    (args.out/'joint_summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf8')
    (args.out/'joint_trials.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows), encoding='utf8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
