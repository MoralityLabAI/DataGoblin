"""SYNVAL-05: budget-neutral cross-family transfer and soft routing."""
import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from joint import NAMES, Model, datasets, measure
from torch import nn

F = len(NAMES)
PER = 8
POLICIES = ('uniform', 'gap_soft', 'low_soft', 'random_soft', 'self_soft', 'transfer_soft', 'gap_hard')


def quota(arm, step, chosen):
    q = [4] * F
    if arm.startswith('probe_'):
        i = int(arm.split('_')[1])
        donors = [j for j in range(F) if j != i]
        q[i] = 8
        for k in range(4):
            q[donors[(4 * step + k) % (F - 1)]] -= 1
    elif arm != 'uniform':
        high = 8 if arm == 'gap_hard' else 6
        q = [8 - high] * F
        for i in chosen:
            q[i] = high
    assert sum(q) == 64 and all(0 <= v <= PER for v in q)
    return q


def train(model, data, arm, steps, seed, chosen=(), marks=(), sets=None):
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    rng = torch.Generator().manual_seed(seed)
    mrng = torch.Generator().manual_seed(seed + 100000)
    x, y = data
    labels = 0
    counts = [0] * F
    out = []
    for step in range(steps):
        ids = torch.randint(x.shape[1], (F, PER), generator=rng)
        ii = torch.arange(F)[:, None]
        xx, yy = x[ii, ids].flatten(0, 1), y[ii, ids].flatten(0, 1)
        mask = torch.zeros((F, PER, 4), dtype=torch.bool)
        mask[:, :, 3] = True
        q = [0] * F if arm == 'endpoint' else quota(arm, step, chosen)
        for i, n in enumerate(q):
            mask[i, torch.randperm(PER, generator=mrng)[:n], :3] = True
            counts[i] += 3 * n
        mask = mask.flatten(0, 1)
        loss = nn.functional.cross_entropy(model(xx)[mask], yy[mask])
        opt.zero_grad()
        loss.backward()
        opt.step()
        labels += int(mask.sum())
        if step + 1 in marks:
            n = (step + 1) * F * PER
            assert labels == n + sum(counts)
            assert labels == n * (1 if arm == 'endpoint' else 2.5)
            out.append({'steps': step + 1, 'examples': n, 'symbols': 6 * n,
                        'labels': labels, 'prefix_labels': counts.copy(), 'score': measure(model, sets)})
    return out


def top(scores):
    return sorted(range(F), key=lambda i: (-scores[i], i))[:F // 2]


def calibration(seed, warmup, probe):
    torch.manual_seed(seed)
    data, (screen, _) = datasets()
    model = Model('gru')
    train(model, data, 'endpoint', warmup, seed)
    pilot = measure(model, screen)
    rows = []
    for arm in ('uniform', *(f'probe_{i}' for i in range(F))):
        branch = copy.deepcopy(model)
        rows.extend({'arm': arm, **r} for r in train(branch, data, arm, probe, seed + 20000,
                                                    marks=(probe,), sets=screen))
    return {'seed': seed, 'phase': 'calibration', 'warmup': warmup, 'steps': probe, 'pilot': pilot, 'rows': rows}


def fit(reports):
    matrices = []
    for d in reports:
        assert d['phase'] == 'calibration'
        steps = d['steps']
        assert steps % 15 == 0
        rows = {r['arm']: r for r in d['rows']}
        base = np.asarray(rows['uniform']['score'][1])
        for i in range(F):
            expected = [12 * steps - (12 * steps) // 15] * F
            expected[i] = 24 * steps
            assert rows[f'probe_{i}']['prefix_labels'] == expected
        matrices.append([(np.asarray(rows[f'probe_{i}']['score'][1]) - base) * 100 * 1000 / (12 * steps)
                         for i in range(F)])
    a = np.asarray(matrices)
    m = a.mean(0)
    own = np.diag(m)
    cross = (m.sum(1) - own) / (F - 1)
    return {'matrix': m.tolist(), 'per_seed': a.tolist(), 'self': own.tolist(), 'cross': cross.tolist(),
            'total': m.mean(1).tolist(), 'calibration_seeds': [d['seed'] for d in reports],
            'probe_steps': reports[0]['steps'], 'warmup': reports[0]['warmup']}


def assessment(seed, warmup, repair, fitted):
    assert seed not in fitted['calibration_seeds'] and warmup == fitted['warmup']
    torch.manual_seed(seed)
    data, (screen, test) = datasets()
    model = Model('gru')
    train(model, data, 'endpoint', warmup, seed)
    p4, p8 = measure(model, screen)
    base = measure(model, test)
    gaps = [a - b for a, b in zip(p4, p8, strict=True)]
    selected = {'gap_soft': top(gaps), 'gap_hard': top(gaps), 'low_soft': top([-a for a in p8]),
                'random_soft': sorted(random.Random(seed + 300000).sample(range(F), F // 2)),
                'self_soft': top(fitted['self']), 'transfer_soft': top(fitted['total'])}
    rows = []
    for arm in POLICIES:
        branch = copy.deepcopy(model)
        rows.extend({'arm': arm, **r} for r in train(branch, data, arm, repair, seed + 20000,
                                                    selected.get(arm, ()), (repair // 2, repair), test))
    return {'seed': seed, 'phase': 'assessment', 'warmup': warmup, 'steps': repair,
            'pilot': [p4, p8], 'baseline': base, 'selected': selected, 'rows': rows}


def audit(d):
    phase = d['phase']
    steps = d['steps']
    arms = ('uniform', *(f'probe_{i}' for i in range(F))) if phase == 'calibration' else POLICIES
    marks = (steps,) if phase == 'calibration' else (steps // 2, steps)
    assert len(d['rows']) == len(arms) * len(marks)
    assert {(r['arm'], r['steps']) for r in d['rows']} == {(a, k) for a in arms for k in marks}
    for r in d['rows']:
        n = F * PER * r['steps']
        assert r['examples'] == n and r['symbols'] == 6 * n
        assert r['labels'] == n * 5 // 2 and sum(r['prefix_labels']) == n * 3 // 2
        chosen = d.get('selected', {}).get(r['arm'], ())
        if not r['arm'].startswith('probe_'):
            assert r['prefix_labels'] == [3 * r['steps'] * v for v in quota(r['arm'], 0, chosen)]
        assert len(r['score']) == 2 and all(len(v) == F and all(0 <= x <= 1 for x in v) for v in r['score'])
    return len(d['rows'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=('calibration', 'fit', 'assessment', 'audit'))
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--warmup', type=int, default=960)
    p.add_argument('--probe', type=int, default=120)
    p.add_argument('--repair', type=int, default=640)
    p.add_argument('--reports', nargs='*', default=[])
    p.add_argument('--fitted')
    a = p.parse_args()
    assert a.warmup > 0 and a.probe > 0 and a.probe % 15 == 0 and a.repair > 0 and a.repair % 2 == 0
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = time.perf_counter()
    reports = [json.loads(Path(f).read_text()) for f in a.reports]
    if a.phase == 'fit':
        assert reports and len({d['seed'] for d in reports}) == len(reports)
        assert len({(d['warmup'], d['steps']) for d in reports}) == 1
        for d in reports:
            audit(d)
        result = fit(reports)
    elif a.phase == 'audit':
        result = {'audited_rows': sum(audit(d) for d in reports)}
    elif a.phase == 'calibration':
        result = calibration(a.seed, a.warmup, a.probe)
        result['audited_rows'] = audit(result)
    else:
        result = assessment(a.seed, a.warmup, a.repair, json.loads(Path(a.fitted).read_text()))
        result['audited_rows'] = audit(result)
    result['seconds'] = time.perf_counter() - start
    print(json.dumps(result))


if __name__ == '__main__':
    main()
