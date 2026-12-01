"""SYNVAL-08: refresh cadence with metered symbolic input budgets."""
import argparse
import copy
import json
import random
import time

import numpy as np
import torch
from gradient import PER, F, grad, top
from horizon import evaluate, sample, step, stream
from joint import Model, datasets
from torch import nn

# (selector, refresh period in updates; 0 means frozen, charge in 768-symbol units)
POLICIES = {
    'uniform': ('uniform', 0, 0), 'random32': ('random', 32, 0),
    'gap_frozen': ('gap', 0, 8), 'gap32': ('gap', 32, 8),
    'norm_frozen': ('norm', 0, 3), 'norm32': ('norm', 32, 3),
    'macro_frozen': ('macro', 0, 8), 'macro8': ('macro', 8, 8),
    'macro32': ('macro', 32, 8), 'macro128': ('macro', 128, 8),
    'adam_frozen': ('adam', 0, 8), 'adam32': ('adam', 32, 8),
}
N_SAMPLE = 24
UNIT = F * PER * 6


def due(j, cadence):
    return j == 0 or (cadence > 0 and j % cadence == 0)


def refreshes(n, cadence):
    return sum(due(j, cadence) for j in range(n))


def net_steps(budget, cadence, charge):
    return max(n for n in range(budget + 1) if n + charge * refreshes(n, cadence) <= budget)


def precondition(model, opt):
    parts = []
    for p in model.parameters():
        state = opt.state[p]
        beta2 = opt.param_groups[0]['betas'][1]
        vhat = state['exp_avg_sq'] / (1 - beta2 ** float(state['step']))
        parts.append((vhat.sqrt() + opt.param_groups[0]['eps']).reciprocal().flatten())
    return torch.cat(parts)


def select(model, opt, kind, samples, seed, index):
    if kind == 'uniform':
        return [], 0, 0
    if kind == 'random':
        return sorted(random.Random(seed + 400000 + index).sample(range(F), F // 2)), 0, 0
    tr, sc4, sc8 = samples
    if kind == 'gap':
        a = np.asarray(evaluate(model, sc4))[:, 1]
        b = np.asarray(evaluate(model, sc8))[:, 1]
        return top(a - b), F * N_SAMPLE * 16, 0
    g = torch.stack([grad(model, tr[0][i], tr[1][i], True) for i in range(F)])
    if kind == 'norm':
        return top(g.norm(dim=1).tolist()), F * N_SAMPLE * 6, F
    h = grad(model, sc8[0].flatten(0, 1), sc8[1].flatten(0, 1), False)
    d = F / (F - 1) * (g - g.mean(0))
    if kind == 'adam':
        d = d * precondition(model, opt)
    scores = d @ h
    assert torch.isfinite(scores).all()
    return top(scores.tolist()), F * N_SAMPLE * 16, F + 1


def update(model, opt, batch, chosen):
    x, y, perm = batch
    mask = torch.zeros((F, PER, 4), dtype=torch.bool)
    mask[:, :, -1] = True
    q = [6 if i in chosen else 2 for i in range(F)] if chosen else [4] * F
    assert sum(q) == 64
    for i, n in enumerate(q):
        mask[i, perm[i][:n], :3] = True
    mask = mask.flatten(0, 1)
    assert int(mask.sum()) == 320
    loss = nn.functional.cross_entropy(model(x)[mask], y[mask])
    opt.zero_grad()
    loss.backward()
    opt.step()
    return np.asarray(q) * 3


def run(seed, warmup, budget):
    torch.manual_seed(seed)
    data, (screen, test) = datasets()
    initial = Model('gru')
    opt = torch.optim.AdamW(initial.parameters(), lr=.003)
    for j, batch in enumerate(stream(data, warmup, seed)):
        step(initial, opt, batch, 'endpoint', j)
    old = copy.deepcopy(opt.state_dict())
    # Identical fixed screening samples for all policies/refreshes; test never used for selection.
    rng = torch.Generator().manual_seed(seed + 700000)
    samples = (sample(data, N_SAMPLE, rng), sample(screen[0], N_SAMPLE, rng),
               sample(screen[1], N_SAMPLE, rng))
    baseline = evaluate(initial, test[1])
    batches = list(stream(data, budget, seed + 20000))
    rows = []
    for name, (kind, cadence, charge) in POLICIES.items():
        branch = copy.deepcopy(initial)
        opt = torch.optim.AdamW(branch.parameters(), lr=.003)
        opt.load_state_dict(copy.deepcopy(old))
        net = net_steps(budget, cadence, charge)
        assert net > 0
        marks = {net, budget}
        selected, history = [], []
        counts = np.zeros(F, dtype=np.int64)
        score_symbols = score_backward = 0
        scoring_s = training_s = 0.
        for j, batch in enumerate(batches):
            if due(j, cadence):
                start = time.perf_counter()
                selected, symbols, backwards = select(branch, opt, kind, samples, seed, j)
                scoring_s += time.perf_counter() - start
                assert symbols == charge * UNIT
                assert len(selected) == (0 if kind == 'uniform' else F // 2)
                score_symbols += symbols
                score_backward += backwards
                history.append({'j': j, 'chosen': selected})
            start = time.perf_counter()
            counts += update(branch, opt, batch, selected)
            training_s += time.perf_counter() - start
            n = j + 1
            if n in marks:
                scores = evaluate(branch, test[1])
                rows.append({'arm': name, 'step': n, 'matched_steps': n == budget, 'matched_charge': n == net,
                             'train_symbols': n * UNIT, 'score_symbols': score_symbols,
                             'total_symbols': n * UNIT + score_symbols, 'train_labels': n * 320,
                             'score_backward': score_backward, 'training_s': training_s, 'scoring_s': scoring_s,
                             'prefix': counts.tolist(), 'history': copy.deepcopy(history), 'scores': scores})
    report = {'seed': seed, 'warmup': warmup, 'budget': budget, 'baseline': baseline, 'rows': rows}
    report['audited_rows'] = audit(report)
    return report


def audit(report):
    budget = report['budget']
    expected = {(name, n) for name, (_, cadence, charge) in POLICIES.items()
                for n in {budget, net_steps(budget, cadence, charge)}}
    rows = report['rows']
    assert len(rows) == len(expected) and {(r['arm'], r['step']) for r in rows} == expected
    for r in rows:
        kind, cadence, charge = POLICIES[r['arm']]
        n = r['step']
        assert r['matched_steps'] == (n == budget)
        assert r['matched_charge'] == (n == net_steps(budget, cadence, charge))
        calls = refreshes(n, cadence)
        assert r['train_symbols'] == UNIT * n and r['score_symbols'] == UNIT * calls * charge
        assert r['total_symbols'] == r['train_symbols'] + r['score_symbols']
        assert r['train_labels'] == n * 320 and sum(r['prefix']) == 192 * n
        assert r['score_backward'] == calls * (F if kind == 'norm' else F + 1 if kind in ('macro', 'adam') else 0)
        assert len(r['history']) == calls
        actual = np.zeros(F, dtype=np.int64)
        chosen = []
        history = {h['j']: h['chosen'] for h in r['history']}
        assert set(history) == {j for j in range(n) if due(j, cadence)}
        for j in range(n):
            if j in history:
                chosen = history[j]
                assert len(set(chosen)) == (0 if kind == 'uniform' else F // 2)
                assert all(0 <= i < F for i in chosen)
            actual += 3 * np.asarray([6 if i in chosen else 2 for i in range(F)] if chosen else [4] * F)
        assert actual.tolist() == r['prefix']
        if r['matched_charge']:
            assert r['total_symbols'] <= UNIT * budget
            assert n == budget or n + 1 + charge * refreshes(n + 1, cadence) > budget
        s = np.asarray(r['scores'])
        assert s.shape == (F, 2) and np.isfinite(s).all()
        assert (s[:, 0] >= 0).all() and ((s[:, 1] >= 0) & (s[:, 1] <= 1)).all()
    return len(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, default=400)
    p.add_argument('--warmup', type=int, default=480)
    p.add_argument('--budget', type=int, default=320)
    a = p.parse_args()
    assert a.warmup > 0 and a.budget > 8
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = time.perf_counter()
    report = run(a.seed, a.warmup, a.budget)
    report['seconds'] = time.perf_counter() - start
    print(json.dumps(report, allow_nan=False))


if __name__ == '__main__':
    main()
