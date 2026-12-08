"""DG-MUON-02F: incumbent-only learning curves with whole-orbit holdout."""
import argparse
import copy
import itertools
import json
import math
import statistics
import time

import torch
from shared_core_probe import TinyAleph, direction, loss

TASKS = ('lag2_shift', 'affine_sum')
SEEDS = (2801, 2903)
GRID = (1., 2., 4., 8., 12., 16., 24.)
HORIZONS = (40, 128, 256)
BATCH, LR = 8, .003


def transition(task, a, b):
    if task == 'lag2_shift':
        return (a+3) % 32
    if task == 'affine_sum':
        return (a+b+7) % 32
    raise ValueError(task)


def orbit_split(task):
    unseen = set(range(1024))
    cycles = []
    while unseen:
        root = min(unseen)
        r, cycle = root, []
        while r in unseen:
            unseen.remove(r)
            cycle.append(r)
            a, b = divmod(r, 32)
            r = b*32+transition(task, a, b)
        assert r == root
        cycles.append(cycle)
    rng = torch.Generator().manual_seed(3301+TASKS.index(task))
    ordered = [cycles[i] for i in torch.randperm(len(cycles), generator=rng).tolist()]
    panels = [[], [], []]  # dev, reserved, train
    for c in ordered:
        dest = 0 if len(panels[0]) < 128 else 1 if len(panels[1]) < 128 else 2
        panels[dest].extend(c)
    dev, reserve, train = map(sorted, panels)
    return train, dev, reserve


def sequence(task, roots):
    r = torch.as_tensor(roots, dtype=torch.long)
    a, b = r//32, r % 32
    tokens = [a, b]
    for _ in range(11):
        a, b = b, transition(task, a, b)
        tokens.append(b)
    t = torch.stack(tokens, dim=-1)
    return t[:, :-1], t[:, 1:]


def batches(task, seed):
    train, dev, _ = orbit_split(task)
    rng = torch.Generator().manual_seed(seed+100000)
    indices = []
    while len(indices) < HORIZONS[-1]*BATCH:
        indices.extend(train[i] for i in torch.randperm(len(train), generator=rng).tolist())
    x, y = sequence(task, indices[:HORIZONS[-1]*BATCH])
    dx, dy = sequence(task, dev)
    return (x.reshape(-1, BATCH, 12), y.reshape(-1, BATCH, 12)), (dx, dy)


def evaluate(model, dev):
    total_loss, correct, labels = 0., 0, 0
    with torch.no_grad():
        for x, y in zip(dev[0].split(BATCH), dev[1].split(BATCH), strict=True):
            logits = model(x)[:, 1:]
            target = y[:, 1:]
            total_loss += float(torch.nn.functional.cross_entropy(logits.reshape(-1, 32), target.flatten(), reduction='sum'))
            correct += int((logits.argmax(-1) == target).sum())
            labels += target.numel()
    return {'loss': total_loss/labels, 'accuracy': correct/labels}


def fit(base, train, dev, mult):
    model = copy.deepcopy(base)
    hidden, other = [], []
    for name, p in model.named_parameters():
        (hidden if name.startswith('blocks.') and p.ndim == 2 else other).append(p)
    assert len(hidden) == 21 and len({p.data_ptr() for p in hidden+other}) == len(hidden+other)
    moms = [torch.zeros_like(p) for p in hidden]
    opt = torch.optim.AdamW([
        {'params': [p for p in other if p.ndim == 2], 'weight_decay': .1},
        {'params': [p for p in other if p.ndim == 1], 'weight_decay': 0.},
    ], lr=LR, betas=(.9, .95), eps=1e-8, foreach=False)
    out = {0: evaluate(model, dev)}
    for step, (x, y) in enumerate(zip(*train, strict=True), 1):
        model.zero_grad(set_to_none=True)
        loss(model, x, y).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        with torch.no_grad():
            for p, m in zip(hidden, moms, strict=True):
                m.lerp_(p.grad, .05)
                u = direction(p.grad.lerp(m, .95), 'native')
                p.mul_(1-LR*.1).add_(u, alpha=-LR*mult*.2*math.sqrt(max(p.shape)))
                assert torch.isfinite(p).all()
            opt.step()
        if step in HORIZONS:
            out[step] = evaluate(model, dev)
            assert all(math.isfinite(v) for v in out[step].values())
    return out


def audit():
    for task in TASKS:
        panels = list(map(set, orbit_split(task)))
        assert sum(map(len, panels)) == 1024
        assert all(not a & b for a, b in itertools.combinations(panels, 2))
        for panel in panels:
            assert panel and {32*(r % 32)+transition(task, r//32, r % 32) for r in panel} == panel
    assert all(len(orbit_split(t)[i]) >= 128 for t in TASKS for i in (1, 2))


def summarize(rows):
    expected = set(itertools.product(TASKS, SEEDS, GRID))
    keyed = {(r['task'], r['seed'], r['mult']): r['metrics'] for r in rows}
    if set(keyed) != expected or len(rows) != len(expected):
        raise ValueError('incomplete or duplicate run inventory')
    out = {}
    for task in TASKS:
        out[task] = {}
        for h in HORIZONS:
            scores = {m: statistics.mean(keyed[task, s, m][str(h)]['loss'] for s in SEEDS) for m in GRID}
            winner = min(GRID, key=lambda m: (scores[m], m))
            metrics = [keyed[task, s, winner][str(h)] for s in SEEDS]
            # Each seed must learn substantially, and the mean optimum must be interior.
            gate = winner not in (GRID[0], GRID[-1]) and all(
                r['loss'] <= .8*math.log(32) and r['accuracy'] >= .20 for r in metrics)
            out[task][h] = dict(scores=scores, selected=winner, loss=scores[winner],
                                accuracy=statistics.mean(r['accuracy'] for r in metrics), gate=gate)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', choices=TASKS, required=True)
    p.add_argument('--seed', choices=SEEDS, type=int, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(True)
    audit()
    torch.manual_seed(args.seed)
    base = TinyAleph()
    train, dev = batches(args.task, args.seed)
    start = time.monotonic()
    for m in GRID:
        metrics = fit(base, train, dev, m)
        print(json.dumps(dict(task=args.task, seed=args.seed, mult=m, metrics=metrics,
                              wall_s=time.monotonic()-start), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
