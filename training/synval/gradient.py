"""SYNVAL-06: gradient valuation of budget-neutral prefix supervision."""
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
POLICIES = ('uniform', 'gap', 'random', 'grad_macro', 'grad_self', 'grad_cosine', 'grad_norm', 'finite')


def top(values):
    return sorted(range(F), key=lambda i: (-values[i], i))[:F // 2]


def quotas(arm, step, selected):
    q = [4] * F
    if arm.startswith('probe_'):
        i = int(arm.split('_')[1])
        donors = [j for j in range(F) if j != i]
        q[i] = 8
        for k in range(4):
            q[donors[(4 * step + k) % (F - 1)]] -= 1
    elif arm == 'endpoint':
        q = [0] * F
    elif arm != 'uniform':
        assert len(set(selected)) == F // 2
        q = [6 if i in selected else 2 for i in range(F)]
    assert sum(q) == (0 if arm == 'endpoint' else 64)
    return q


def train(model, data, arm, steps, seed, selected=(), marks=(), sets=None):
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    rng = torch.Generator().manual_seed(seed)
    mrng = torch.Generator().manual_seed(seed + 100000)
    x, y = data
    rows = []
    counts = np.zeros(F, dtype=np.int64)
    for step in range(steps):
        ids = torch.randint(x.shape[1], (F, PER), generator=rng)
        ii = torch.arange(F)[:, None]
        xx, yy = x[ii, ids].flatten(0, 1), y[ii, ids].flatten(0, 1)
        mask = torch.zeros((F, PER, 4), dtype=torch.bool)
        mask[:, :, 3] = True
        q = quotas(arm, step, selected)
        for i, n in enumerate(q):
            mask[i, torch.randperm(PER, generator=mrng)[:n], :3] = True
        counts += np.array(q) * 3
        mask = mask.flatten(0, 1)
        loss = nn.functional.cross_entropy(model(xx)[mask], yy[mask])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step + 1 in marks:
            n = (step + 1) * F * PER
            assert int(counts.sum()) == (0 if arm == 'endpoint' else n * 3 // 2)
            rows.append({'arm': arm, 'steps': step + 1, 'symbols': 6 * n,
                         'labels': n + int(counts.sum()), 'prefix_labels': counts.tolist(),
                         'scores': evaluate(model, sets)})
    return rows


def evaluate(model, sets):
    out = []
    with torch.no_grad():
        for x, y in sets:
            metrics = []
            for xx, yy in zip(x, y, strict=True):
                logits = torch.cat([model(a)[:, -1] for a in xx.split(512)])
                target = yy[:, -1]
                metrics.append([float((logits.argmax(-1) == target).float().mean()),
                                float(nn.functional.cross_entropy(logits, target))])
            out.append(metrics)
    return out


def grad(model, x, y, prefix):
    logits = model(x)
    if prefix:
        logits, y = logits[:, :3], y[:, :3]
    else:
        logits, y = logits[:, -1], y[:, -1]
    loss = nn.functional.cross_entropy(logits.reshape(-1, 7), y.reshape(-1))
    return torch.cat([g.flatten() for g in torch.autograd.grad(loss, tuple(model.parameters()))]).detach()


def gradients(model, data, screen, seed, train_n, screen_n):
    rng = torch.Generator().manual_seed(seed + 700000)
    x, y = data
    sx, sy = screen[1]
    train_grad, eval_grad = [], []
    start = time.perf_counter()
    for i in range(F):
        ix = torch.randperm(x.shape[1], generator=rng)[:train_n]
        jx = torch.randperm(sx.shape[1], generator=rng)[:screen_n]
        train_grad.append(grad(model, x[i, ix], y[i, ix], True))
        eval_grad.append(grad(model, sx[i, jx], sy[i, jx], False))
    g, h = torch.stack(train_grad), torch.stack(eval_grad)
    # Recipient minus donors; improvement in negative CE has positive dot sign.
    d = F / (F - 1) * (g - g.mean(0))
    m = d @ h.T
    cos = m / (d.norm(dim=1)[:, None] * h.norm(dim=1)[None, :]).clamp_min(1e-12)
    assert torch.isfinite(m).all() and torch.isfinite(cos).all()
    return {'dot': m.tolist(), 'cosine': cos.tolist(), 'norm': g.norm(dim=1).tolist(),
            'backwards': 2 * F, 'symbols': F * (6 * train_n + 10 * screen_n),
            'targets': F * (3 * train_n + screen_n), 'seconds': time.perf_counter() - start}


def audit(rows, steps, arms, marks, selected):
    assert len(rows) == len(arms) * len(marks)
    assert {(r['arm'], r['steps']) for r in rows} == {(a, k) for a in arms for k in marks}
    for r in rows:
        k = r['steps']
        assert k <= steps
        n = F * PER * k
        assert r['symbols'] == 6 * n and r['labels'] == n * 5 // 2
        expected = np.zeros(F, dtype=np.int64)
        for j in range(k):
            expected += 3 * np.asarray(quotas(r['arm'], j, selected.get(r['arm'], ())))
        assert r['prefix_labels'] == expected.tolist()
        assert len(r['scores']) == 2 and all(len(a) == F for a in r['scores'])
        assert all(0 <= a <= 1 and np.isfinite(loss) and loss >= 0 for v in r['scores'] for a, loss in v)
    return len(rows)


def run(args):
    start = time.perf_counter()
    torch.manual_seed(args.seed)
    data, (screen, test) = datasets()
    model = Model('gru')
    train(model, data, 'endpoint', args.warmup, args.seed)
    pilot = measure(model, screen)
    g = gradients(model, data, screen, args.seed, args.train_n, args.screen_n)
    m = np.asarray(g['dot'])
    cos = np.asarray(g['cosine'])
    if args.phase == 'calibrate':
        arms = ('uniform', *(f'probe_{i}' for i in range(F)))
        steps, marks, sets = args.probe, (args.probe,), screen
        selected = {}
    else:
        fitted = json.loads(Path(args.fitted).read_text())
        assert args.seed not in fitted['seeds'] and args.warmup == fitted['warmup']
        arms = POLICIES
        steps, marks, sets = args.repair, (args.repair // 2, args.repair), test
        selected = {'gap': top(np.asarray(pilot[0]) - pilot[1]),
                    'random': sorted(random.Random(args.seed + 300000).sample(range(F), F // 2)),
                    'grad_macro': top(m.mean(1)), 'grad_self': top(np.diag(m)),
                    'grad_cosine': top(cos.mean(1)), 'grad_norm': top(g['norm']),
                    'finite': fitted['selected']}
    rows = []
    for arm in arms:
        branch = copy.deepcopy(model)
        rows.extend(train(branch, data, arm, steps, args.seed + 20000, selected.get(arm, ()), marks, sets))
    return {'seed': args.seed, 'phase': args.phase, 'warmup': args.warmup, 'steps': steps,
            'pilot': pilot, 'gradient': g, 'selected': selected, 'rows': rows,
            'audited_rows': audit(rows, steps, arms, marks, selected), 'seconds': time.perf_counter() - start}


def fit(reports):
    assert reports and len({d['seed'] for d in reports}) == len(reports)
    assert len({(d['warmup'], d['steps']) for d in reports}) == 1
    acc, ce = [], []
    for d in reports:
        assert d['phase'] == 'calibrate'
        rows = {r['arm']: np.asarray(r['scores'][1]) for r in d['rows']}
        base = rows['uniform']
        delta = np.stack([rows[f'probe_{i}'] - base for i in range(F)])
        acc.append(delta[:, :, 0])
        ce.append(-delta[:, :, 1])
    return {'seeds': [d['seed'] for d in reports], 'warmup': reports[0]['warmup'],
            'selected': top(np.mean(acc, axis=(0, 2))), 'accuracy': np.asarray(acc).tolist(),
            'loss_gain': np.asarray(ce).tolist()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=('calibrate', 'fit', 'assess'))
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--warmup', type=int, default=960)
    p.add_argument('--probe', type=int, default=120)
    p.add_argument('--repair', type=int, default=640)
    p.add_argument('--train-n', type=int, default=128)
    p.add_argument('--screen-n', type=int, default=256)
    p.add_argument('--reports', nargs='+')
    p.add_argument('--fitted')
    args = p.parse_args()
    assert args.warmup > 0 and args.probe > 0 and args.probe % 15 == 0
    assert args.repair > 0 and args.repair % 2 == 0
    assert 0 < args.train_n <= 1344 and 0 < args.screen_n <= 1792
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    result = fit([json.loads(Path(f).read_text()) for f in args.reports]) if args.phase == 'fit' else run(args)
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
