"""DG-MUON-02E: equal-budget tuning and disjoint root panels."""
import copy
import itertools
import json
import math
import statistics
import time

import torch
from shared_core_probe import TinyAleph, direction, eval_loss, loss

TASKS = ('affine', 'xor_rotate')
DEV = (1717, 1811)
CONFIRM = (2003, 2111, 2221, 2333, 2441, 2551)
ARMS = ('native', 'default_fp16')
GRID = (0.8, 1.0, 1.1, 1.4, 2.0, 2.8, 4.0)
STEPS, BATCH, BASE_LR = 40, 8, 0.003


def roots(task, phase):
    rng = torch.Generator().manual_seed(3109 + TASKS.index(task))
    panel = torch.randperm(1024, generator=rng).reshape(2, 512)[('dev', 'confirm').index(phase)]
    return panel[:STEPS*BATCH], panel[STEPS*BATCH:STEPS*BATCH+128]


def sequences(task, ids):
    tokens = [ids//32, ids % 32]
    for _ in range(11):
        a, b = tokens[-2:]
        if task == 'affine':
            c = (a + 3*b + 5) % 32
        elif task == 'xor_rotate':
            c = a ^ (((b << 1) & 31) | (b >> 4)) ^ 21
        else:
            raise ValueError(task)
        tokens.append(c)
    t = torch.stack(tokens, dim=-1).reshape(-1, BATCH, 13)
    return t[..., :-1], t[..., 1:]


def data(task, phase, seed):
    train, test = roots(task, phase)
    rng = torch.Generator().manual_seed(seed+100000)
    train = train[torch.randperm(len(train), generator=rng)]
    return sequences(task, train), sequences(task, test)


def fit(base, train, test, arm, multiplier):
    model = copy.deepcopy(base)
    hidden, other = [], []
    for name, p in model.named_parameters():
        (hidden if name.startswith('blocks.') and p.ndim == 2 else other).append(p)
    assert len(hidden) == 21 and len({p.data_ptr() for p in hidden+other}) == len(hidden+other)
    moms = [torch.zeros_like(p) for p in hidden]
    opt = torch.optim.AdamW([
        {'params': [p for p in other if p.ndim == 2], 'weight_decay': 0.1},
        {'params': [p for p in other if p.ndim == 1], 'weight_decay': 0.0},
    ], lr=BASE_LR, betas=(0.9, 0.95), eps=1e-8, foreach=False)
    update_sum = 0.0
    for x, y in zip(*train, strict=True):
        model.zero_grad(set_to_none=True)
        loss(model, x, y).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        with torch.no_grad():
            for p, m in zip(hidden, moms, strict=True):
                m.lerp_(p.grad, 0.05)
                u = direction(p.grad.lerp(m, 0.95), arm)
                factor = BASE_LR * multiplier * 0.2 * math.sqrt(max(p.shape))
                # Only Muon direction magnitude varies; decay and AdamW LR stay fixed.
                p.mul_(1-BASE_LR*0.1).add_(u, alpha=-factor)
                assert torch.isfinite(p).all()
                update_sum += factor*float(u.square().mean().sqrt())
            opt.step()
    final = eval_loss(model, test)
    assert math.isfinite(final)
    return {'loss': final, 'mean_update_rms': update_sum/(len(hidden)*STEPS)}


def select(rows):
    expected = set(itertools.product(TASKS, DEV, ARMS, GRID))
    keyed = {(r['task'], r['seed'], r['arm'], r['multiplier']): r['loss'] for r in rows}
    if len(rows) != len(expected) or set(keyed) != expected:
        raise ValueError('incomplete or duplicate development inventory')
    scores = {a: {m: statistics.mean(keyed[t, s, a, m] for t in TASKS for s in DEV)
                  for m in GRID} for a in ARMS}
    return {a: min(GRID, key=lambda m: (scores[a][m], m)) for a in ARMS}, scores


def compare(rows, selected):
    configs = set(selected.items()) | {('native', 1.0), ('native', 1.1), ('default_fp16', 1.0)}
    expected = {(t, s, a, m) for t, s in itertools.product(TASKS, CONFIRM) for a, m in configs}
    keyed = {(r['task'], r['seed'], r['arm'], r['multiplier']): r['loss'] for r in rows}
    if len(rows) != len(expected) or set(keyed) != expected:
        raise ValueError('invalid confirmation inventory')
    diffs, native, by_task = [], [], {}
    for t in TASKS:
        panel = []
        for s in CONFIRM:
            a = keyed[t, s, 'native', selected['native']]
            b = keyed[t, s, 'default_fp16', selected['default_fp16']]
            panel.append(a-b)
            native.append(a)
        by_task[t] = {'mean_gain': statistics.mean(panel), 'wins': sum(d>0 for d in panel)}
        diffs.extend(panel)
    mean = statistics.mean(diffs)
    p = sum(sum(s*d for s, d in zip(signs, diffs, strict=True)) >= sum(diffs)-1e-12
            for signs in itertools.product((-1, 1), repeat=len(diffs)))/2**len(diffs)
    relative = mean/statistics.mean(native)
    boundary = any(m in (GRID[0], GRID[-1]) for m in selected.values())
    gate = (not boundary and relative >= .01 and sum(d>0 for d in diffs) >= 9
            and all(r['mean_gain'] > 0 for r in by_task.values()))
    return dict(mean_gain=mean, relative_gain=relative, wins=sum(d>0 for d in diffs),
                paired_sign_flip_p_one_sided=p, per_task=by_task, boundary=boundary, gate=gate)


def self_test():
    for task in TASKS:
        panels = [set(r.tolist()) for phase in ('dev', 'confirm') for r in roots(task, phase)]
        assert list(map(len, panels)) == [320, 128, 320, 128]
        assert all(not a & b for a, b in itertools.combinations(panels, 2))
        x, y = sequences(task, torch.arange(1024))
        full = torch.cat((x, y[..., -1:]), dim=-1).reshape(1024, 13)
        assert all(torch.unique(full[:, i]*32+full[:, i+1]).numel() == 1024 for i in range(12))
    fake = [dict(task=t, seed=s, arm=a, multiplier=m, loss=(m-1.1)**2)
            for t, s, a, m in itertools.product(TASKS, DEV, ARMS, GRID)]
    assert select(fake)[0] == dict.fromkeys(ARMS, 1.1)
    try:
        select(fake[:-1])
    except ValueError:
        pass
    else:
        raise AssertionError('partial tuning inventory accepted')


def run():
    start = time.monotonic()
    development = []
    for t, s in itertools.product(TASKS, DEV):
        torch.manual_seed(s)
        base = TinyAleph()
        train, test = data(t, 'dev', s)
        for a, m in itertools.product(ARMS, GRID):
            result = fit(base, train, test, a, m)
            development.append(dict(task=t, seed=s, arm=a, multiplier=m, **result))
        print(json.dumps({'stage': 'dev_panel', 'task': t, 'seed': s}), flush=True)
    selected, scores = select(development)
    print(json.dumps({'stage': 'frozen_selection', 'selected': selected, 'scores': scores}), flush=True)
    confirmation = []
    for t, s in itertools.product(TASKS, CONFIRM):
        torch.manual_seed(s)
        base = TinyAleph()
        train, test = data(t, 'confirm', s)
        configs = set(selected.items()) | {('native', 1.0), ('native', 1.1), ('default_fp16', 1.0)}
        for a, m in sorted(configs):
            result = fit(base, train, test, a, m)
            confirmation.append(dict(task=t, seed=s, arm=a, multiplier=m, **result))
        print(json.dumps({'stage': 'confirm_panel', 'task': t, 'seed': s,
                          'rows': [r for r in confirmation if r['task'] == t and r['seed'] == s]}), flush=True)
    print(json.dumps({'stage': 'complete', 'torch': torch.__version__, 'selected': selected,
                      'development': development, 'confirmation': confirmation,
                      'comparison': compare(confirmation, selected), 'wall_s': time.monotonic()-start},
                     allow_nan=False), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(True)
    self_test()
    run()
