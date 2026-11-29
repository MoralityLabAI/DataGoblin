"""SYNVAL-11: format-neutral linked prefix queries versus independent queries."""
import argparse
import copy
import hashlib
import json
import time
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import torch
from torch import nn

BATCH = 64
ARMS = ('uniform', 'long', 'linked', 'independent', 'sham')


class Task:
    def __init__(self, family):
        self.family = family
        self.n = 3 if family == 's3' else 5
        self.maps = ((1, 2, 0), (1, 0, 2)) if family == 's3' else ((1, 2, 3, 4, 0), (0, 4, 3, 2, 1))
        self.direct, self.eos, self.bos = self.n + 2, self.n + 5, self.n + 6
        self.vocab = self.n + 7
        self.salt = b'synval10-v1' if family == 's3' else b'synval11-d5-v1'

    def roots(self, length):
        return sorted(product(range(2), repeat=length), key=lambda g: hashlib.sha256(self.salt + bytes(g)).digest())

    def encode(self, groups):
        prompts, traces = [], []
        for ops in groups:
            composition = tuple(range(self.n))
            prefixes = []
            for op in ops:
                composition = tuple(self.maps[op][s] for s in composition)
                prefixes.append(composition)
            for initial in range(self.n):
                state, trace = initial, []
                for op in ops:
                    if op == 0:
                        state = (state + 1) % self.n
                    else:
                        state = (1 - state if state < 2 else state) if self.family == 's3' else (-state) % self.n
                    trace.append(state)
                assert trace == [m[initial] for m in prefixes]
                prompts.append([self.bos, initial, *(op + self.n for op in ops)])
                traces.append(trace)
        return torch.tensor(prompts), torch.tensor(traces)

    def data(self):
        train, dev, test, allowed = {}, {}, {}, {}
        for length in range(1, 7):
            g = self.roots(length)
            if length < 3:
                tr = g
            else:
                a, b = 3 * len(g) // 4, 7 * len(g) // 8
                tr, sc, te = g[:a], g[a:b], g[b:]
                assert not (set(tr) & set(sc) or set(tr) & set(te) or set(sc) & set(te))
                dev[length], test[length] = self.encode(sc), self.encode(te)
            train[length], allowed[length] = self.encode(tr), set(tr)
        g = self.roots(8)
        dev[8], test[8] = self.encode(g[:128]), self.encode(g[128:])
        for length in (10, 12):
            test[length] = self.encode(self.roots(length)[:128])
        eligible = {}
        for length in (4, 5, 6):
            x, y = train[length]
            for p in range(1, length):
                ids = [i for i, row in enumerate(x.tolist()) if tuple(v - self.n for v in row[2:2 + p]) in allowed[p]]
                assert ids and len(ids) % self.n == 0
                eligible[length, p] = x[ids], y[ids]
        return train, dev, test, eligible


class LM(nn.Module):
    def __init__(self, task, width=64):
        super().__init__()
        self.emb = nn.Embedding(task.vocab, 24)
        self.cell = nn.GRU(24, width, batch_first=True)
        self.head = nn.Linear(width, task.vocab)

    def forward(self, x, hidden=None):
        h, hidden = self.cell(self.emb(x), hidden)
        return self.head(h), hidden


def serial(task, x, y):
    mark = torch.full((len(x), 1), task.direct, dtype=torch.long)
    return torch.cat((x, mark, y[:, -1:], torch.full_like(mark, task.eos)), dim=1)


def answer(task, model, x):
    mark = torch.full((len(x), 1), task.direct, dtype=torch.long)
    logits, hidden = model(torch.cat((x, mark), dim=1))
    pred = logits[:, -1].argmax(-1)
    logits, _ = model(pred[:, None], hidden)
    return pred, (pred < task.n) & (logits[:, -1].argmax(-1) == task.eos)


def evaluate(task, model, data, decomposition=False):
    out = {}
    with torch.no_grad():
        for length, (x, y) in data.items():
            pred, valid = answer(task, model, x)
            correct = pred == y[:, -1]
            row = {'strict': float((correct & valid).float().mean()), 'semantic': float(correct.float().mean()),
                   'format': float(valid.float().mean())}
            if decomposition:
                state, ok = x[:, 1].clone(), torch.ones(len(x), dtype=torch.bool)
                for j in range(length):
                    query = torch.stack((x[:, 0], state, x[:, 2 + j]), dim=1)
                    state, legal = answer(task, model, query)
                    ok &= legal
                row['iterative'] = float(((state == y[:, -1]) & ok).float().mean())
                row['consistency'] = float(((state == pred) & ok & valid).float().mean())
                mid = length // 2
                first, first_ok = answer(task, model, x[:, :2 + mid])
                q = torch.cat((x[:, :1], first[:, None], x[:, 2 + mid:]), dim=1)
                final, last_ok = answer(task, model, q)
                row['two_chunk'] = float(((final == y[:, -1]) & first_ok & last_ok).float().mean())
            out[str(length)] = row
    return out


def shortcut(train, data):
    counts = defaultdict(Counter)
    for x, y in train.values():
        for prompt, trace in zip(x.tolist(), y.tolist(), strict=True):
            for n in range(1, min(4, len(trace)) + 1):
                counts[prompt[1], tuple(prompt[-n:])][trace[-1]] += 1
    out = {}
    for length, (x, y) in data.items():
        pred = []
        for row in x.tolist():
            for n in range(min(4, length), 0, -1):
                c = counts[row[1], tuple(row[-n:])]
                if c:
                    pred.append(min(c, key=lambda v: (-c[v], v)))
                    break
            else:
                raise AssertionError('no frequency support')
        out[str(length)] = float((torch.tensor(pred) == y[:, -1]).float().mean())
    return out


def gate(scores, baseline):
    return all(scores[str(n)]['strict'] >= max(floor, baseline[str(n)] + .15)
               for n, floor in ((6, .80), (8, .65)))


def plan(step, arm):
    if arm == 'uniform':
        return 1 + step % 6, 0, BATCH * (5 + step % 6)
    length = 4 + step % 3
    p = 1 + (step // 3) % (length - 1)
    cost = BATCH * (length + 4) if arm == 'long' else 32 * (length + p + 8)
    return length, p, cost


def train_arm(task, model, train, eligible, arm, seed, cap):
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    rng = torch.Generator().manual_seed(seed + 20000)
    other = torch.Generator().manual_seed(seed + 120000)
    tokens, step = 0, 0
    lengths = [0] * 6
    while True:
        length, p, cost = plan(step, arm)
        if tokens + cost > cap:
            break
        x, y = train[length] if arm == 'uniform' else eligible[length, p]
        ids = torch.randint(len(x), (BATCH,), generator=rng)
        if arm in ('uniform', 'long'):
            groups = [(x[ids], y[ids])]
            lengths[length - 1] += BATCH
        else:
            a = ids[:32]
            b = torch.randint(len(x), (32,), generator=other) if arm == 'independent' else a
            yy = y[b, :p].clone()
            if arm == 'sham':
                yy[:, -1] = yy[:, -1].roll(1)
            groups = [(x[a], y[a]), (x[b, :2 + p], yy)]
            lengths[length - 1] += 32
            lengths[p - 1] += 32
        used = 0
        opt.zero_grad()
        for xx, yy in groups:
            seq = serial(task, xx, yy)
            logits, _ = model(seq[:, :-1])
            loss = nn.functional.cross_entropy(logits.reshape(-1, task.vocab), seq[:, 1:].reshape(-1), reduction='sum')
            (loss / cost).backward()
            used += seq[:, 1:].numel()
        assert used == cost
        opt.step()
        tokens += used
        step += 1
    assert step and tokens <= cap < tokens + plan(step, arm)[2]
    assert sum(lengths) == step * BATCH and tokens == sum(n * (i + 5) for i, n in enumerate(lengths))
    return {'arm': arm, 'steps': step, 'tokens': tokens, 'completion': step * BATCH * 2, 'lengths': lengths}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--family', choices=('s3', 'd5'), default='s3')
    p.add_argument('--seed', type=int, default=600)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--pilot-cap', type=int, default=1572864)
    p.add_argument('--cap', type=int, default=262144)
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    assert a.pilot_cap >= 1024 and a.cap >= 1024
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    start = time.perf_counter()
    task = Task(a.family)
    train, dev, test, eligible = task.data()
    model = LM(task)
    if a.checkpoint:
        assert a.family == 's3'
        model.load_state_dict(torch.load(a.checkpoint, weights_only=True))
        pilot = None
    else:
        pilot = train_arm(task, model, train, eligible, 'uniform', a.seed, a.pilot_cap)
    base = shortcut(train, dev)
    dev_scores = evaluate(task, model, dev)
    passed = gate(dev_scores, base)
    rows = []
    initial = None
    if passed or a.smoke:
        initial = evaluate(task, model, test, True)
        for arm in ARMS:
            branch = copy.deepcopy(model)
            row = train_arm(task, branch, train, eligible, arm, a.seed + 10000, a.cap)
            row['scores'] = evaluate(task, branch, test, True)
            rows.append(row)
    assert len(rows) == (len(ARMS) if passed or a.smoke else 0)
    for row in rows:
        assert set(row['scores']) == set(map(str, test))
        assert all(0 <= v <= 1 for metric in row['scores'].values() for v in metric.values())
    result = {'family': a.family, 'seed': a.seed, 'cap': a.cap, 'pilot': pilot, 'passed': passed, 'smoke': a.smoke,
              'dev': dev_scores, 'dev_shortcut': base, 'test_shortcut': shortcut(train, test), 'initial': initial,
              'params': sum(p.numel() for p in model.parameters()), 'rows': rows, 'audited_rows': len(rows),
              'seconds': time.perf_counter() - start}
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
