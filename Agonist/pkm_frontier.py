"""PKM-16..18: bounded CPU tests of alignment, residual storage and halting."""
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from Agonist.pkm_overlay import worlds

SEEDS = (149, 151, 157, 163, 167, 173, 179, 181)


def align(left, right, anchors):
    n = left.shape[1]
    mapping = np.full(n, -1, dtype=int)
    reverse = mapping.copy()
    todo = list(anchors)
    while todo:
        a, b = todo.pop()
        if mapping[a] == b:
            continue
        if mapping[a] != -1 or reverse[b] != -1:
            return None
        mapping[a], reverse[b] = b, a
        todo.extend(zip(left[:, a], right[:, b], strict=True))
    return mapping


def alignment(seed, shared, count, shuffled):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(64)
    left = np.stack([rng.permutation(64) for _ in range(shared + 2)])
    right = np.empty_like(left)
    right[:, perm] = perm[left]
    nodes = rng.permutation(64)[:count]
    targets = perm[(nodes + 1) % 64] if shuffled else perm[nodes]
    m = align(left[:shared], right[:shared], zip(nodes, targets, strict=True))
    row = dict(seed=seed, shared=shared, anchors=count, shuffled=shuffled, rejected=m is None)
    if m is None:
        return dict(row, coverage=0., correct=0., holdout_edge=None, checked_edges=0)
    known = m >= 0
    a, x = np.nonzero(np.broadcast_to(known, left[shared:].shape) & known[left[shared:]])
    ok = right[shared:][a, m[x]] == m[left[shared:][a, x]]
    return dict(row, coverage=float(known.mean()), correct=float((m == perm).mean()),
                holdout_edge=float(ok.mean()) if len(ok) else None, checked_edges=len(ok))


class Residual(nn.Module):
    def __init__(self, arm, truth, seed):
        super().__init__()
        self.arm = arm
        self.factor_shape = arm.startswith('factor_')
        self.key_right = 3 if self.factor_shape else 12
        self.base = nn.Embedding(512, 64)
        self.delta = nn.Embedding(192, 64)
        self.entity = nn.Embedding(64, 16)
        self.rel = nn.Embedding(8, 16)
        self.left = nn.Parameter(torch.randn(64 if self.factor_shape else 16, 16) / 4)
        self.right = nn.Parameter(torch.randn(self.key_right, 16) / 4)
        self.gate = nn.Linear(32, 1)
        nn.init.zeros_(self.base.weight)
        nn.init.zeros_(self.delta.weight)
        conflict = torch.from_numpy((truth[0] != truth[1]).flatten())
        order = torch.nonzero(conflict).flatten()
        target = torch.full((512,), -1, dtype=torch.long)
        chosen = order[torch.randperm(len(order), generator=torch.Generator().manual_seed(seed))[:192]]
        target[chosen] = torch.arange(len(chosen))
        if arm in ('factor_supervised', 'factor_shuffled'):
            # Same number of rows and parameters; only supervision topology differs.
            target.fill_(-1)
            target[order] = (order % 64)*3 + order // 64 - 5
            if arm == 'factor_shuffled':
                perm = torch.randperm(192, generator=torch.Generator().manual_seed(seed+3))
                target[order] = perm[target[order]]
        self.register_buffer('target', target)
        self.register_buffer('conflict', conflict)
        self.register_buffer('hash', torch.randperm(512, generator=torch.Generator().manual_seed(seed+2)) % 192)

    def forward(self, x, r, domain):
        idx = r * 64 + x
        base = self.base(idx)
        zero = base.new_zeros(())
        if self.arm == 'shared':
            return base, zero
        if self.arm == 'hash':
            return base + domain[:, None] * self.delta(self.hash[idx]), zero
        target = self.target[idx]
        if self.arm == 'oracle':
            return base + (domain.bool() & (target >= 0))[:, None] * self.delta(target.clamp_min(0)), zero
        e, s = self.entity(x), self.rel(r)
        a, b = e @ self.left.T, s @ self.right.T
        av, ai = a.topk(4)
        bv, bi = b.topk(min(4, self.key_right))
        scores, ix = (av[:, :, None] + bv[:, None, :]).flatten(1).topk(4)
        ids = (ai[:, :, None] * self.key_right + bi[:, None, :]).flatten(1).gather(1, ix)
        g = self.gate(torch.cat((e, s), -1)).sigmoid()
        update = (self.delta(ids) * scores.softmax(-1)[..., None]).sum(1)
        aux = zero
        if self.arm in ('supervised', 'factor_supervised', 'factor_shuffled'):
            active = target >= 0
            aux = F.binary_cross_entropy(g[:, 0], active.float())
            if active.any():
                aux = aux + F.cross_entropy(a[active], target[active] // self.key_right)
                aux = aux + F.cross_entropy(b[active], target[active] % self.key_right)
        return base + domain[:, None] * g * update, aux


def residual(seed, arm):
    torch.manual_seed(seed)
    truth = worlds(seed, 5)
    m = Residual(arm, truth, seed)
    x = torch.arange(64).repeat(8)
    r = torch.arange(8).repeat_interleave(64)
    gold = torch.from_numpy(truth.astype(np.int64)).reshape(2, -1)
    gen = torch.Generator().manual_seed(seed + 100)
    opt = torch.optim.AdamW(m.parameters(), lr=.05)
    for _ in range(160):
        i = torch.randint(512, (128,), generator=gen)
        loss = F.cross_entropy(m.base(i), gold[0, i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    m.base.weight.requires_grad_(False)
    for _ in range(400):
        i = torch.randint(512, (128,), generator=gen)
        p, aux = m(x[i], r[i], torch.ones_like(i))
        loss = F.cross_entropy(p, gold[1, i]) + aux
        opt.zero_grad()
        if loss.requires_grad:
            loss.backward()
            opt.step()
    with torch.no_grad():
        preds = torch.stack([m(x, r, torch.full_like(x, d))[0].argmax(-1) for d in (0, 1)]).reshape(2, 8, 64)
        t = torch.from_numpy(truth.astype(np.int64))
        one = (preds == t).float().mean((1, 2)).tolist()
        two = []
        for d in (0, 1):
            vals = [(preds[d, b, preds[d, a]] == t[d, b, t[d, a]]).float().mean()
                    for a, b in itertools.product(range(1, 8), repeat=2)]
            two.append(float(torch.stack(vals).mean()))
    return dict(seed=seed, arm=arm, one=one, two=two, examples=560 * 128,
                conflicts=int(m.conflict.sum()),
                parameter_bytes=sum(p.numel()*p.element_size() for p in m.parameters()),
                buffer_bytes=sum(b.numel()*b.element_size() for b in m.buffers()),
                optimizer_bytes=sum(v.numel()*v.element_size() for s in opt.state.values()
                                    for v in s.values() if torch.is_tensor(v)))


def episodes(seed, n=1024):
    rng = np.random.default_rng(seed)
    lengths = rng.integers(1, 9, size=n)
    terminal = np.arange(1, 9)[None, :] >= lengths[:, None]
    score = np.where(terminal, rng.beta(6, 2, terminal.shape), rng.beta(2, 6, terminal.shape))
    return terminal, score


def policy(terminal, score, low, high):
    n = len(terminal)
    stop = np.full(n, 8)
    active = np.ones(n, dtype=bool)
    checks = np.zeros(n)
    for p in range(8):
        direct = active & (score[:, p] >= high)
        check = active & ~direct & (score[:, p] >= low)
        checks += check
        done = direct | (check & terminal[:, p])
        stop[done] = p + 1
        active[done] = False
    correct = terminal[np.arange(n), stop - 1]
    return dict(accuracy=float(correct.mean()), reads=float(stop.mean()), checks=float(checks.mean()),
                cost=float((stop + checks).mean()))


def halting():
    dev = [episodes(s) for s in (191, 193, 197, 199)]
    test = [episodes(s) for s in SEEDS]
    grid = [(low, high) for low in (.2, .4, .6, .8, 1.) for high in (.6, .8, .9, 1.01) if low <= high]
    rows = []
    for penalty in (.01, .03, .1):
        def utility(pair, penalty=penalty):
            scores = [policy(*ep, *pair) for ep in dev]
            return np.mean([s['accuracy'] - penalty * s['cost'] for s in scores])
        low, high = max(grid, key=utility)
        for seed, (terminal, score) in zip(SEEDS, test, strict=True):
            shuffled = score[np.random.default_rng(seed+1).permutation(len(score))]
            rows.append(dict(seed=seed, penalty=penalty, low=low, high=high,
                             adaptive=policy(terminal, score, low, high),
                             shuffled=policy(terminal, shuffled, low, high),
                             fixed={str(k): dict(accuracy=float(terminal[:, k-1].mean()), cost=k)
                                    for k in range(1, 9)}))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.out.exists():
        p.error('output exists')
    t = time.process_time()
    results = dict(alignment=[alignment(*args) for args in itertools.product(
                       SEEDS, (1, 2, 3), (0, 1, 2, 4, 8), (False, True))],
                   residual=[residual(s, a) for s in SEEDS[:3]
                             for a in ('shared', 'hash', 'oracle', 'learned', 'supervised',
                                       'factor_cold', 'factor_supervised', 'factor_shuffled')], halting=halting())
    results['cpu_seconds'] = time.process_time() - t
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('x') as f:
        json.dump(results, f, indent=2)


if __name__ == '__main__':
    main()
