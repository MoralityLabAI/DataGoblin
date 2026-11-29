"""SYNVAL-20: prerequisite curricula and finite reallocation prices."""
import argparse
import copy
import json
import random
import time
from collections import Counter, defaultdict
from itertools import product

import torch
from torch import nn

LANES = ('math', 'register')
PILOTS = ('endpoint', 'ladder')
ARMS = ('uniform', 'math', 'register', 'primitive_math')
BATCH, POSITIONS = 64, 12
UNIT = BATCH * POSITIONS
PAD, BOS, QUERY, EOS = 7, 14, 20, 21
VOCAB = 22
REG = ((2, 3, 2, 3), (0, 1, 0, 1), (0, 1, 3, 2), (0, 2, 1, 3))


def label(lane, initial, ops):
    if lane == 'math':
        x = initial
        for a, b in zip(ops[::2], ops[1::2], strict=True):
            x = (x - b) * pow(a, -1, 5) % 5
        check = []
        for candidate in range(5):
            z = candidate
            for a, b in reversed(list(zip(ops[::2], ops[1::2], strict=True))):
                z = (a * z + b) % 5
            if z == initial:
                check.append(candidate)
        assert check == [x]
        return x
    x = initial
    a, b = divmod(x, 2)
    for op in ops:
        x = REG[op][x]
        a, b = ((1, b), (0, b), (a, a ^ b), (b, a))[op]
        assert x == 2 * a + b
    return x


def record(lane, initial, ops):
    depth = len(ops) // 2
    row = [BOS, 15 + LANES.index(lane), 16 + depth, *([PAD] * (6 - len(ops))), initial,
           *ops, QUERY, 8 + label(lane, initial, ops), EOS]
    assert len(row) == POSITIONS + 1
    return row


def data():
    train, dev, test = {}, {}, {}
    counts = {}
    for lane in LANES:
        for depth in (1, 2, 3):
            if lane == 'math':
                roots = [tuple(v for pair in word for v in pair)
                         for word in product(tuple(product((1, 4), range(5))), repeat=depth)]
            else:
                roots = list(product(range(4), repeat=2 * depth))
            random.Random(f'synval20-v1:{lane}:{depth}').shuffle(roots)
            if depth == 1:
                tr, dv, te = roots, [], []
            else:
                roots = roots[:1024]
                a, b = 3 * len(roots) // 4, 7 * len(roots) // 8
                tr, dv, te = roots[:a], roots[a:b], roots[b:]
                assert not (set(tr) & set(dv) or set(tr) & set(te) or set(dv) & set(te))
            key = (lane, depth)
            counts[f'{lane}{depth}'] = [len(tr), len(dv), len(te)]
            for dest, words in zip((train, dev, test), (tr, dv, te), strict=True):
                if words:
                    dest[key] = torch.tensor([record(lane, x, ops) for ops in words
                                              for x in range(5 if lane == 'math' else 4)])
    return train, dev, test, counts


class LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, 32)
        self.cell = nn.GRU(32, 64, batch_first=True)
        self.head = nn.Linear(64, VOCAB)

    def forward(self, x, hidden=None):
        h, hidden = self.cell(self.emb(x), hidden)
        return self.head(h), hidden


@torch.no_grad()
def score(model, rows):
    logits, hidden = model(rows[:, :-2])
    pred = logits[:, -1].argmax(-1)
    logits, _ = model(pred[:, None], hidden)
    valid = (pred >= 8) & (pred <= 12) & (logits[:, -1].argmax(-1) == EOS)
    correct = pred == rows[:, -2]
    return {'strict': float((correct & valid).float().mean()), 'format': float(valid.float().mean())}


def evaluate(model, split, train):
    # Primitive table is exhaustive training support, never a held-out claim.
    return {f'{lane}{depth}': score(model, train[lane, depth] if depth == 1 else split[lane, depth])
            for lane in LANES for depth in (1, 2, 3)}


def shortcut(train, split):
    out = {}
    for lane in LANES:
        tables = defaultdict(Counter)
        for depth in (1, 2, 3):
            for row in train[lane, depth].tolist():
                # Initial state and final two operation symbols, ignoring depth.
                tables[row[9 - 2 * depth], tuple(row[-5:-3])][row[-2]] += 1
        # The start position is 9 - 2*depth; last two operations precede QUERY.
        for depth in (2, 3):
            rows = split[lane, depth]
            correct = 0
            for row in rows.tolist():
                counts = tables[row[9 - 2 * depth], tuple(row[-5:-3])]
                pred = min(counts, key=lambda y: (-counts[y], y)) if counts else 8
                correct += pred == row[-2]
            out[f'{lane}{depth}'] = correct / len(rows)
    return out


def gate(scores, baseline, lane):
    return (scores[f'{lane}1']['strict'] >= .95
            and all(scores[f'{lane}{d}']['strict'] >= max(floor, baseline[f'{lane}{d}'] + .10)
                    for d, floor in ((2, .80), (3, .65))))


class Trainer:
    def __init__(self, model, train, arm, seed, state=None):
        self.model = copy.deepcopy(model)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=.003 if state is None else .0003)
        if state is not None:
            self.opt.load_state_dict(copy.deepcopy(state))
            for group in self.opt.param_groups:
                group['lr'] = .0003
        self.train, self.arm = train, arm
        self.rng = [torch.Generator().manual_seed(seed + 10000 * i) for i in range(2)]
        self.steps = 0
        self.counts = [[0] * 3 for _ in LANES]

    def extend(self, steps):
        for _ in range(steps):
            depth = 1 + self.steps % 3
            rows = []
            for i, lane in enumerate(LANES):
                n = (48 if lane == 'math' else 16) if self.arm in ('math', 'primitive_math') else (
                    (48 if lane == 'register' else 16) if self.arm == 'register' else 32)
                d = 3 if self.arm == 'endpoint' else depth
                if self.arm in ('uniform', 'math', 'register'):
                    d = 3  # all allocation comparators spend on complete tasks
                if self.arm == 'primitive_math':
                    d = depth if lane == 'math' else 3
                pool = self.train[lane, d]
                rows.append(pool[torch.randint(len(pool), (n,), generator=self.rng[i])])
                self.counts[i][d - 1] += n
            seq = torch.cat(rows)
            assert seq.shape == (BATCH, POSITIONS + 1)
            logits, _ = self.model(seq[:, :-1])
            loss = nn.functional.cross_entropy(logits.reshape(-1, VOCAB), seq[:, 1:].reshape(-1))
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            self.steps += 1
        assert sum(sum(c) for c in self.counts) == self.steps * BATCH


def run(seed, marks, doses):
    start = time.perf_counter()
    train, dev, test, counts = data()
    baseline = shortcut(train, dev)
    out = []
    for pilot in PILOTS:
        torch.manual_seed(seed)
        trainer = Trainer(LM(), train, pilot, seed + 100000)
        for mark in marks:
            trainer.extend(mark - trainer.steps)
            ds = evaluate(trainer.model, dev, train)
            gates = {lane: gate(ds, baseline, lane) for lane in LANES}
            # Gate-aware heuristic fixed before final scoring.
            selected = 'primitive_math' if not gates['math'] else ('register' if not gates['register'] else 'uniform')
            base = evaluate(trainer.model, test, train)
            branches = []
            for arm in ARMS:
                t = Trainer(trainer.model, train, arm, seed + 200000, trainer.opt.state_dict())
                for dose in doses:
                    t.extend(dose - t.steps)
                    branches.append({'arm': arm, 'steps': dose, 'tokens': dose * UNIT,
                                     'counts': copy.deepcopy(t.counts), 'test': evaluate(t.model, test, train)})
            out.append({'pilot': pilot, 'mark': mark, 'tokens': mark * UNIT,
                        'counts': copy.deepcopy(trainer.counts), 'dev': ds, 'gates': gates,
                        'selected': selected, 'base': base, 'branches': branches})
    assert len(out) == len(PILOTS) * len(marks)
    for r in out:
        assert sum(sum(c) for c in r['counts']) * POSITIONS == r['tokens']
        assert {(b['arm'], b['steps']) for b in r['branches']} == set(product(ARMS, doses))
        for b in r['branches']:
            assert b['tokens'] == b['steps'] * UNIT == sum(sum(c) for c in b['counts']) * POSITIONS
    return {'seed': seed, 'marks': marks, 'doses': doses, 'root_counts': counts, 'dev_shortcut': baseline,
            'test_shortcut': shortcut(train, test), 'params': sum(p.numel() for p in trainer.model.parameters()),
            'rows': out, 'audited_branches': sum(len(r['branches']) for r in out),
            'seconds': time.perf_counter() - start}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, default=1700)
    p.add_argument('--marks', type=int, nargs='+', default=[512, 2048])
    p.add_argument('--doses', type=int, nargs='+', default=[64, 256])
    a = p.parse_args()
    assert a.marks == sorted(set(a.marks)) and a.doses == sorted(set(a.doses)) and min(a.marks + a.doses) > 0
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(run(a.seed, a.marks, a.doses), allow_nan=False))


if __name__ == '__main__':
    main()
