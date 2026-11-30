"""PKM-21..30 CPU mechanism probes; synthetic data only."""
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from Agonist.pkm01 import Memory

SEEDS = (211, 223, 227, 229, 233, 239, 241, 251)


def align_votes(a, b, anchors, order):
    n = a.shape[1]
    vote = np.zeros((n, n))
    for x, y in anchors:
        paths = [(x, y)]
        for depth in range(4):
            for i, j in paths:
                vote[i, j] += 1 / (depth + 1)
            paths = [(a[r, i], b[order[r], j]) for i, j in paths for r in range(len(a))
                     if b[order[r], j] >= 0]
    m = np.full(n, -1)
    used = set()
    for i, j in anchors:
        m[i] = j
        used.add(j)
    for flat in np.argsort(-vote.ravel(), kind='stable'):
        i, j = divmod(int(flat), n)
        if vote[i, j] == 0:
            break
        if m[i] < 0 and j not in used:
            m[i] = j
            used.add(j)
    known = m >= 0
    score = sum(int(np.sum((b[s, m[known]] == m[a[r, known]]) &
                           (m[a[r, known]] >= 0))) for r, s in enumerate(order))
    return m, score


def alignment(seed, noise, missing, count, blind, shuffled):
    g = np.random.default_rng(seed)
    p = g.permutation(64)
    a = np.stack([g.permutation(64) for _ in range(4)])
    b = np.empty_like(a)
    b[:, p] = p[a]
    order = g.permutation(3) if blind else np.arange(3)
    obs = b[:3][np.argsort(order)].copy()
    mask = g.random(obs.shape) < noise
    obs[mask] = g.integers(64, size=int(mask.sum()))
    obs[g.random(obs.shape) < missing] = -1
    x = g.permutation(64)[:count]
    anchors = list(zip(x, p[(x+1)%64] if shuffled else p[x], strict=True))
    candidates = list(itertools.permutations(range(3))) if blind else [(0, 1, 2)]
    o, m, score = max([(o, *align_votes(a[:3], obs, anchors, o)) for o in candidates], key=lambda t: t[2])
    known = (m >= 0) & (m[a[3]] >= 0)
    return dict(seed=seed, noise=noise, missing=missing, anchors=count, blind=blind, shuffled=shuffled,
                entity=float(np.mean(m == p)), coverage=float(np.mean(m >= 0)),
                relation=bool(np.array_equal(o, order)), score=score,
                heldout_edges=int(known.sum()), heldout_correct=int(np.sum(b[3, m[known]] == m[a[3, known]])))


def domains(seed, n, shared):
    g = np.random.default_rng(seed)
    base = np.stack([g.permutation(64) for _ in range(8)])
    truth = np.stack([base.copy() for _ in range(n)])
    for d in range(1, n):
        for r in range(shared, 8):
            truth[d, r] = g.permutation(64)
    bank, addr = [], np.empty((n, 512), dtype=np.uint16)
    for i, column in enumerate(truth.reshape(n, -1).T):
        local = {}
        for d, value in enumerate(column):
            if int(value) not in local:
                local[int(value)] = len(bank)
                bank.append(value)
            addr[d, i] = local[int(value)]
    assert np.array_equal(np.array(bank)[addr].reshape(truth.shape), truth)
    overrides = int(np.sum(addr[1:] != addr[0]))
    return dict(seed=seed, domains=n, shared=shared, rows=len(bank), overrides=overrides,
                dense_vector_bytes=n*512*256, shared_vector_bytes=len(bank)*256+512*2+overrides*6,
                full_directory_bytes=addr.nbytes)


def quotient(trans, outputs, actions):
    _, labels = np.unique(outputs, return_inverse=True)
    while True:
        sig = np.column_stack((labels, labels[trans[:, actions]]))
        _, nxt = np.unique(sig, axis=0, return_inverse=True)
        if np.array_equal(nxt, labels):
            return labels
        labels = nxt


def compact(seed):
    g = np.random.default_rng(seed)
    n, copies = 16, 8
    core = g.integers(n, size=(n, 3))
    states = np.arange(n*copies)//copies
    trans = core[states]*copies + g.integers(copies, size=(n*copies, 3))
    trans[:, 2] = (states + np.arange(n*copies)%copies)%n*copies
    outputs = states % 4
    policy, full = quotient(trans, outputs, [0, 1]), quotient(trans, outputs, [0, 1, 2])
    violations = []
    for labels in (policy, full):
        for a in range(3):
            violations.append(sum(len(np.unique(labels[trans[labels == c, a]])) > 1 for c in np.unique(labels)))
    return dict(seed=seed, states=len(states), policy_classes=int(len(np.unique(policy))),
                full_classes=int(len(np.unique(full))), policy_violations=[int(v) for v in violations[:3]],
                full_violations=[int(v) for v in violations[3:]])


def allocation(seed, shift, budget):
    g = np.random.default_rng(seed)
    n = 128
    prob = g.permutation(np.arange(1, n+1, dtype=float)**-0.8)
    prob /= prob.sum()
    costs = g.integers(1, 17, n)
    obs = g.choice(n, 2048, p=prob)
    frequency = np.bincount(obs, minlength=n)
    testp = (1-shift)*prob+shift*prob[::-1]
    test = g.choice(n, 4096, p=testp)
    scores = dict(random=g.random(n), frequency=frequency, value=frequency*costs, oracle=testp*costs)
    return [dict(seed=seed, shift=shift, budget=budget, arm=arm,
                 saved=float(np.mean(costs[test]*np.isin(test, np.argsort(score)[-budget:]))),
                 total=float(costs[test].mean())) for arm, score in scores.items()]


def updates(seed, arm):
    g = torch.Generator().manual_seed(seed)
    target = torch.randn(256, 8, generator=g)
    importance = torch.rand(256, generator=g)**2
    rows = torch.zeros_like(target)
    ema = torch.zeros(256)
    for _ in range(32):
        if arm == 'gradient':
            grad = (rows-target)*importance[:, None]
            ids = grad.square().sum(1).topk(16).indices
        elif arm == 'ema':
            candidates = torch.randperm(256, generator=g)[:64]
            grad = (rows[candidates]-target[candidates])*importance[candidates, None]
            ema[candidates] = .5*ema[candidates]+.5*grad.square().sum(1)
            ids = candidates[ema[candidates].topk(16).indices]
        else:
            ids = torch.randperm(256, generator=g)[:16]
        rows[ids] -= .5*(rows[ids]-target[ids])*importance[ids, None]
    return dict(seed=seed, arm=arm, selected_updates=512, scored_rows=32*{'gradient':256,'ema':64,'random':0}[arm],
                loss=float(((rows-target).square().mean(1)*importance).mean()))


class Student(nn.Module):
    def __init__(self, arm, width, keys, passes):
        super().__init__()
        self.entity = nn.Embedding(32, width)
        self.rel = nn.Embedding(8, width)
        self.memory = Memory(arm, width, keys, 4)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, 32)
        self.passes = passes

    def forward(self, x, r):
        h = self.entity(x)+self.rel(r)
        for _ in range(self.passes):
            z, _, _ = self.memory(h, x, r)
            h = self.norm(h+z)
        return self.head(h)


def learner(seed, arm, width, keys, passes, soft, steps):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed+1)
    x = torch.arange(32).repeat(8)
    r = torch.arange(8).repeat_interleave(32)
    teacher = (torch.randn(32, 32, generator=g)[x]+torch.randn(8, 32, generator=g)[r]).softmax(-1)
    held = (x+3*r)%5 == 0
    train = torch.where(~held)[0]
    model = Student(arm, width, keys, passes)
    opt = torch.optim.AdamW(model.parameters(), lr=.01)
    # Precompute matched contexts and sampled labels, independent of arm.
    batches = train[torch.randint(len(train), (steps, 64), generator=g)]
    labels = torch.multinomial(teacher[batches.flatten()], 1, generator=g).reshape(steps, 64)
    t = time.process_time()
    for i, y in zip(batches, labels, strict=True):
        logits = model(x[i], r[i])
        loss = -(teacher[i]*logits.log_softmax(-1)).sum(-1).mean() if soft else F.cross_entropy(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        logits = model(x[held], r[held])
        ce = -(teacher[held]*logits.log_softmax(-1)).sum(-1).mean()
        entropy = -(teacher[held]*teacher[held].log()).sum(-1).mean()
        accuracy = (logits.argmax(-1)==teacher[held].argmax(-1)).float().mean()
    return dict(seed=seed, arm=arm, width=width, keys=keys, passes=passes, soft=soft, steps=steps,
                params=sum(p.numel() for p in model.parameters()), cpu=time.process_time()-t,
                heldout_ce=float(ce), heldout_kl=float(ce-entropy), mode_accuracy=float(accuracy))


def adaptive(seed, policy, threshold):
    g = np.random.default_rng(seed)
    n = 1024
    lengths = g.integers(1, 9, n)
    need = g.integers(1, 5, n)
    cue = np.clip(need+g.choice([-1,0,1], n, p=[.15,.7,.15]), 1, 4)
    signal = g.random((n, 8))
    work = np.zeros(n)
    stop = np.zeros(n, dtype=bool)
    achieved = np.zeros(n, dtype=bool)
    for i in range(8):
        active = ~stop
        width = np.full(n, 4) if policy == 'wide' else np.full(n, 2)
        if policy in ('adaptive', 'shuffled'):
            visible = cue if policy == 'adaptive' else cue[::-1]
            width = np.where((visible >= 3) | (i >= 5), 4, 2)
        work += active*(1+.25*width)
        achieved |= active & (i+1 >= lengths) & (width >= need)
        evidence = np.where(achieved, .45+.55*signal[:, i], .65*signal[:, i])
        if policy in ('adaptive', 'shuffled'):
            stop |= active & (evidence >= threshold)
    return dict(seed=seed, policy=policy, threshold=threshold, accuracy=float(achieved.mean()), cost=float(work.mean()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error('output exists')
    torch.set_num_threads(1)
    t = time.process_time()
    result = dict(alignment=[alignment(*q) for q in itertools.product(SEEDS, (0., .1, .2), (0., .2),
                      (1, 4, 8), (False, True), (False, True))],
                  domains=[domains(*q) for q in itertools.product(SEEDS, (2, 4, 8), (1, 3, 5, 7))],
                  quotient=[compact(s) for s in SEEDS],
                  allocation=[r for q in itertools.product(SEEDS, (0., .5, 1.), (16, 32)) for r in allocation(*q)],
                  updates=[updates(*q) for q in itertools.product(SEEDS, ('random', 'ema', 'gradient'))],
                  distill=[learner(s, arm, 16, 8, 2, soft, 200) for s, arm, soft in itertools.product(
                      SEEDS[:3], ('dense', 'pkm'), (False, True))],
                  scaling=[learner(s, arm, w, k, passes, False, 150) for s, arm, w, k, passes in itertools.product(
                      SEEDS[:3], ('dense', 'pkm'), (16, 32), (8,), (1, 2))])
    threshold = max((.65, .8, .95), key=lambda v: np.mean([z['accuracy']-.03*z['cost'] for z in
                    [adaptive(s, 'adaptive', v) for s in (257, 263, 269)]]))
    result['adaptive'] = [adaptive(s, arm, threshold) for s, arm in itertools.product(
                          SEEDS, ('wide', 'narrow', 'adaptive', 'shuffled'))]
    result['cpu_seconds'] = time.process_time()-t
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('x') as f:
        json.dump(result, f, indent=2)


if __name__ == '__main__':
    main()
