"""SYNVAL-07: local versus finite-horizon optimizer geometry."""
import argparse
import copy
import json
import time

import numpy as np
import torch
from gradient import F, PER, grad, quotas
from joint import Model, datasets
from torch import nn

MARKS = (1, 5, 15, 30, 60)
REGIMES = ('fresh', 'carry')
ARMS = ('uniform', *(f'probe_{i}' for i in range(F)))


def flat(model):
    return torch.cat([p.detach().flatten() for p in model.parameters()])


def stream(data, steps, seed):
    x, y = data
    rng = torch.Generator().manual_seed(seed)
    masks = torch.Generator().manual_seed(seed + 100000)
    for _ in range(steps):
        ids = torch.randint(x.shape[1], (F, PER), generator=rng)
        ii = torch.arange(F)[:, None]
        perm = [torch.randperm(PER, generator=masks) for _ in range(F)]
        yield x[ii, ids].flatten(0, 1), y[ii, ids].flatten(0, 1), perm


def batch_loss(model, batch, arm, step):
    x, y, perm = batch
    q = quotas(arm, step, ())
    mask = torch.zeros((F, PER, 4), dtype=torch.bool)
    mask[:, :, -1] = True
    for i, count in enumerate(q):
        mask[i, perm[i][:count], :3] = True
    mask = mask.flatten(0, 1)
    assert int(mask.sum()) == F * PER + 3 * sum(q)
    return nn.functional.cross_entropy(model(x)[mask], y[mask]), np.asarray(q) * 3


def step(model, opt, batch, arm, j):
    opt.zero_grad()
    loss, counts = batch_loss(model, batch, arm, j)
    loss.backward()
    opt.step()
    return counts


def sample(data, n, rng):
    x, y = data
    ids = torch.stack([torch.randperm(x.shape[1], generator=rng)[:n] for _ in range(F)])
    i = torch.arange(F)[:, None]
    return x[i, ids], y[i, ids]


def evaluate(model, data):
    x, y = data
    with torch.no_grad():
        logits = torch.cat([model(a)[:, -1] for a in x.flatten(0, 1).split(512)])
        target = y[:, :, -1].reshape(-1)
        losses = nn.functional.cross_entropy(logits, target, reduction='none').reshape(F, -1).mean(1)
        accuracy = (logits.argmax(-1) == target).reshape(F, -1).float().mean(1)
    return torch.stack((losses, accuracy), dim=1).tolist()


def grad_batch(model, batch, arm):
    loss, _ = batch_loss(model, batch, arm, 0)
    return torch.cat([g.flatten() for g in torch.autograd.grad(loss, tuple(model.parameters()))]).detach()


def run(seed, warmup, marks, train_n, eval_n):
    torch.manual_seed(seed)
    data, (screen, test) = datasets()
    model = Model('gru')
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    for j, batch in enumerate(stream(data, warmup, seed)):
        step(model, optimizer, batch, 'endpoint', j)
    theta = flat(model)
    opt_state = copy.deepcopy(optimizer.state_dict())
    rng = torch.Generator().manual_seed(seed + 700000)
    tr = sample(data, train_n, rng)
    sc = sample(screen[1], eval_n, rng)
    te = sample(test[1], eval_n, rng)
    h = torch.stack([grad(model, sc[0][i], sc[1][i], False) for i in range(F)])
    g = torch.stack([grad(model, tr[0][i], tr[1][i], True) for i in range(F)])
    d = F / (F - 1) * (g - g.mean(0))
    batches = list(stream(data, marks[-1], seed + 20000))
    matched = torch.stack([grad_batch(model, batches[0], arm) for arm in ARMS])
    result = {'seed': seed, 'warmup': warmup, 'marks': marks, 'train_n': train_n, 'eval_n': eval_n,
              'raw': (d @ h.T).tolist(), 'matched_sgd': ((matched[1:] - matched[0]) @ h.T).tolist(),
              'regimes': {}}
    for regime in REGIMES:
        rows = []
        for arm in ARMS:
            branch = copy.deepcopy(model)
            opt = torch.optim.AdamW(branch.parameters(), lr=.003)
            if regime == 'carry':
                opt.load_state_dict(copy.deepcopy(opt_state))
            counts = np.zeros(F, dtype=np.int64)
            for j, batch in enumerate(batches):
                counts += step(branch, opt, batch, arm, j)
                if j + 1 in marks:
                    k = j + 1
                    assert counts.sum() == 192 * k
                    # Frozen screen gradient projected onto realized displacement.
                    projection = (-(flat(branch) - theta) @ h.T).tolist()
                    rows.append({'arm': arm, 'step': k, 'labels': 320 * k, 'symbols': 768 * k,
                                 'prefix': counts.tolist(), 'screen': evaluate(branch, sc),
                                 'test': evaluate(branch, te), 'projection': projection})
        result['regimes'][regime] = rows
    audit(result)
    return result


def audit(report):
    marks = report['marks']
    assert set(report['regimes']) == set(REGIMES)
    for matrix in (report['raw'], report['matched_sgd']):
        assert np.shape(matrix) == (F, F) and np.isfinite(matrix).all()
    for rows in report['regimes'].values():
        assert len(rows) == len(ARMS) * len(marks)
        assert {(r['arm'], r['step']) for r in rows} == {(a, k) for a in ARMS for k in marks}
        for r in rows:
            k = r['step']
            expected = sum((np.asarray(quotas(r['arm'], j, ())) * 3 for j in range(k)), np.zeros(F, dtype=int))
            assert r['prefix'] == expected.tolist() and expected.sum() == 192 * k
            assert r['labels'] == 320 * k and r['symbols'] == 768 * k
            for key in ('screen', 'test'):
                scores = np.asarray(r[key])
                assert scores.shape == (F, 2) and np.isfinite(scores).all()
                assert (scores[:, 0] >= 0).all() and ((scores[:, 1] >= 0) & (scores[:, 1] <= 1)).all()
            assert len(r['projection']) == F and np.isfinite(r['projection']).all()
    return sum(len(rows) for rows in report['regimes'].values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, default=300)
    p.add_argument('--warmup', type=int, default=480)
    p.add_argument('--marks', nargs='+', type=int, default=MARKS)
    p.add_argument('--train-n', type=int, default=128)
    p.add_argument('--eval-n', type=int, default=256)
    a = p.parse_args()
    assert a.warmup > 0 and 0 < a.train_n <= 1344 and 0 < a.eval_n <= 1792
    assert a.marks[0] == 1 and sorted(set(a.marks)) == list(a.marks)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = time.perf_counter()
    report = run(a.seed, a.warmup, a.marks, a.train_n, a.eval_n)
    report['audited_rows'] = audit(report)
    report['seconds'] = time.perf_counter() - start
    print(json.dumps(report, allow_nan=False))


if __name__ == '__main__':
    main()
