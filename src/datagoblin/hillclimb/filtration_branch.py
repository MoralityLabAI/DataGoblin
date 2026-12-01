"""FILT-LDT-03: shared evidence, budgeted branch planning and CPU policy distillation."""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

REGIMES = ('delayed', 'direct', 'weak', 'correlated', 'shift')
ARMS = ('greedy', 'depth1', 'depth2', 'fixed_price', 'student')
RATES = ((.91, .17), (.36, .55), (.17, .91))
COST = 3
PROBE = 1
GROUPS = 3
TYPES = 3


@dataclass(frozen=True)
class State:
    belief: tuple[float, ...]
    remaining: tuple[tuple[int, ...], ...]
    history: tuple[tuple[int, ...], ...]
    budget: int


def likelihood(regime, history):
    """P(signal=1 | mode=0), P(signal=1 | mode=1)."""
    if len(history) >= 2:
        raise ValueError('probe channel exhausted')
    if regime in ('delayed', 'shift'):
        return (.47, .53) if not history else (.06, .94)
    if regime == 'direct':
        return (.12, .88)
    if regime == 'weak':
        return (.40, .60)
    if history:
        return (.92, .92) if history[0] else (.08, .08)
    return (.15, .85)


def observe(p, rates, outcome):
    a, b = rates if outcome else (1 - rates[0], 1 - rates[1])
    mass = (1 - p) * a + p * b
    return (p * b / mass if mass else p), mass


def probability(state, group, kind):
    lo, hi = RATES[kind]
    p = state.belief[group]
    return (1 - p) * lo + p * hi


def update(state, group, kind, outcome, regime):
    beliefs = list(state.belief)
    counts = list(state.remaining)
    hist = list(state.history)
    if kind == -1:
        rates = likelihood(regime, hist[group])
        hist[group] += (outcome,)
        cost = PROBE
    else:
        rates = RATES[kind]
        row = list(counts[group])
        row[kind] -= 1
        counts[group] = tuple(row)
        cost = COST
    if state.budget < cost or any(n < 0 for row in counts for n in row):
        raise ValueError('illegal action')
    beliefs[group], mass = observe(beliefs[group], rates, outcome)
    return State(tuple(beliefs), tuple(counts), tuple(hist), state.budget - cost), mass


def cert_options(state):
    return sorted(((probability(state, g, k), g, k)
                   for g in range(GROUPS) for k in range(TYPES) if state.remaining[g][k]), reverse=True)


def terminal_value(state):
    """Open-loop certificate continuation; ignores future learning from certificates."""
    slots = state.budget // COST
    value = 0.
    for p, g, k in cert_options(state):
        n = min(slots, state.remaining[g][k])
        value += p * n
        slots -= n
    return value


def probe_value(state, group, regime, depth):
    """Exact two-outcome expectation for probe trees over a frozen continuation."""
    if state.budget < PROBE + COST or len(state.history[group]) >= 2:
        return -1.
    result = 0.
    for outcome in (0, 1):
        nxt, mass = update(state, group, -1, outcome, regime)
        stop = terminal_value(nxt)
        if depth > 1:
            stop = max(stop, probe_value(nxt, group, regime, depth - 1))
        result += mass * stop
    return result


def feature(state, group, regime):
    options = cert_options(state)
    return np.array([1., state.belief[group], state.belief[group]*(1-state.belief[group]),
                     state.budget/24, (state.budget % COST)/COST, len(state.history[group])/2,
                     sum(state.remaining[group])/9, *[n/3 for n in state.remaining[group]],
                     options[0][0] if options else 0., terminal_value(state)/8,
                     *likelihood(regime, state.history[group]),
                     *[float(regime == r) for r in REGIMES]])


def decide(state, regime, arm, weights=None, records=None):
    options = cert_options(state)
    if not options or state.budget < COST:
        return None
    _, g, k = options[0]
    stop = terminal_value(state)
    best, action = 1e-9, (g, k)
    if arm == 'greedy':
        return action
    for group in range(GROUPS):
        if len(state.history[group]) >= 2 or state.budget < COST + PROBE:
            continue
        if arm == 'student':
            gain = float(feature(state, group, regime) @ weights)
        elif arm == 'fixed_price':
            cheap = replace(state, budget=state.budget + PROBE)
            gain = probe_value(cheap, group, regime, 1) - stop - .22
        else:
            gain = probe_value(state, group, regime, 1 if arm == 'depth1' else 2) - stop
        if records is not None:
            records.append((feature(state, group, regime), gain))
        if gain > best:
            best, action = gain, (group, -1)
    return action


def episode(regime, root, split, arm, weights=None, records=None, budget=24, policy=decide):
    rng = random.Random(f'branch-v1:{split}:{regime}:{root}')
    modes = [int(rng.random() < .5) for _ in range(GROUPS)]
    counts = tuple(tuple(rng.randint(1, 3) for _ in range(TYPES)) for _ in range(GROUPS))
    cert_u = {(g, k, i): rng.random() for g in range(GROUPS) for k in range(TYPES) for i in range(3)}
    probe_u = {(g, i): rng.random() for g in range(GROUPS) for i in range(2)}
    state = State((.5,)*GROUPS, counts, ((),)*GROUPS, budget)
    admitted = probes = failures = 0
    while (action := policy(state, regime, arm, weights, records)) is not None:
        g, k = action
        if k == -1:
            rates = likelihood(regime, state.history[g])
            true_rates = (.32, .68) if regime == 'shift' and state.history[g] else rates
            outcome = int(probe_u[g, len(state.history[g])] < true_rates[modes[g]])
            probes += 1
        else:
            outcome = int(cert_u[g, k, counts[g][k]-state.remaining[g][k]] < RATES[k][modes[g]])
            admitted += outcome
            failures += 1-outcome
        state, _ = update(state, g, k, outcome, regime)
        assert state.budget >= 0
    return {'regime': regime, 'root': root, 'split': split, 'arm': arm, 'budget': budget,
            'work': budget-state.budget, 'admitted': admitted, 'probes': probes, 'failures': failures}


def fit(roots):
    records = []
    for regime in REGIMES[:-1]:
        for root in range(roots):
            episode(regime, root, 'train', 'depth2', records=records, budget=24+root%3)
    x, y = zip(*records, strict=True)
    x, y = np.asarray(x), np.asarray(y)
    weights = np.linalg.solve(x.T @ x + np.eye(x.shape[1])*.5, x.T @ y)
    return weights, len(y), float(np.mean((x @ weights-y)**2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--roots', type=int, default=64, choices=range(1, 513))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    weights, n, mse = fit(args.roots)
    rows = [episode(r, i, split, a, weights, budget=24+i%3)
            for split in ('dev', 'test') for r in REGIMES for i in range(args.roots) for a in ARMS]
    summary = {'train_targets': n, 'parameters': len(weights), 'train_mse': mse, 'results': {}}
    for split in ('dev', 'test'):
        for regime in REGIMES:
            subset = [r for r in rows if r['split'] == split and r['regime'] == regime]
            summary['results'][split+'/'+regime] = {
                a: {k: sum(r[k] for r in subset if r['arm'] == a) for k in ('admitted', 'budget', 'work', 'probes')}
                for a in ARMS}
    (args.out/'trials.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows), encoding='utf8')
    (args.out/'weights.json').write_text(json.dumps(weights.tolist()), encoding='utf8')
    (args.out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
