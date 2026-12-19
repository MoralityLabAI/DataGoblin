"""SYNVAL-22: learned canonical maps, exact checks and amortized reuse."""
import argparse
import json
import random
import time
from itertools import product

import torch
from torch import nn

BATCH = 64
BOS, DIRECT, COMPILE, EOS, DUMMY = 25, 26, 27, 28, 29
VOCAB = 30
ARMS = ('direct', 'joint', 'sham', 'compiler')


def alphabet(family):
    return tuple((a - 1) * 5 + b for a in ((1, 4) if family == 'restricted' else range(1, 5)) for b in range(5))


def maps(words):
    # Inverse execution follows input order. Canonical token stores forward map.
    a = torch.ones(len(words), dtype=torch.long)
    b = torch.zeros_like(a)
    for op in reversed(words.T):
        aa, bb = op // 5 + 1, op % 5
        a, b = aa * a % 5, (aa * b + bb) % 5
    canonical = 5 * (a - 1) + b
    # Independent inverse-state enumeration checks all five points.
    inv = torch.tensor([0, 1, 3, 2, 4])
    points = torch.arange(5).expand(len(words), 5)
    x = points.clone()
    for op in words.T:
        x = (x - (op % 5)[:, None]) * inv[op // 5 + 1, None] % 5
    assert torch.equal(x, (points - b[:, None]) * inv[a, None] % 5)
    return canonical, x


def dataset(family):
    train, test = {}, {}
    ops = alphabet(family)
    for depth in (1, 2, 3, 4, 6, 8, 12):
        rng = random.Random(f'synval22-v1:{family}:{depth}')
        if depth <= 3:
            words = list(product(ops, repeat=depth))
            rng.shuffle(words)
            if depth == 1:
                train[depth] = torch.tensor(words)
                test[depth] = train[depth]  # exhaustive primitive support
            else:
                cut = len(words) * 3 // 4
                train[depth], test[depth] = torch.tensor(words[:cut]), torch.tensor(words[cut:cut + 256])
                assert not set(words[:cut]) & set(words[cut:cut + 256])
        else:
            words = set()
            while len(words) < 256:
                words.add(tuple(rng.choice(ops) for _ in range(depth)))
            test[depth] = torch.tensor(sorted(words))
    return train, test


def records(words, starts, compiler, sham=False):
    n = len(words)
    c, x = maps(words)
    labels = c if compiler else 20 + x[torch.arange(n), starts]
    if sham:
        labels = labels.roll(1)
    mode = COMPILE if compiler else DIRECT
    given = torch.full_like(starts, DUMMY) if compiler else starts + 20
    return torch.cat((torch.full((n, 1), BOS), given[:, None], words, torch.full((n, 1), mode),
                      labels[:, None], torch.full((n, 1), EOS)), 1)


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
def query(model, words, starts, compiler):
    n = len(words)
    mode = COMPILE if compiler else DIRECT
    given = torch.full_like(starts, DUMMY) if compiler else starts + 20
    prompt = torch.cat((torch.full((n, 1), BOS), given[:, None], words, torch.full((n, 1), mode)), 1)
    out, valid = [], []
    for chunk in prompt.split(256):
        logits, hidden = model(chunk)
        p = logits[:, -1].argmax(-1)
        logits, _ = model(p[:, None], hidden)
        ok = (p < 20) if compiler else ((p >= 20) & (p < 25))
        out.append(p if compiler else (p - 20).clamp(0, 4))
        valid.append(ok & (logits[:, -1].argmax(-1) == EOS))
    return torch.cat(out), torch.cat(valid)


@torch.no_grad()
def assess(model, words):
    n, depth = words.shape
    exact, truth = maps(words)
    w = words.repeat_interleave(5, 0)
    starts = torch.arange(5).repeat(n)
    direct, valid = query(model, w, starts, False)
    direct_ok = valid & (direct == truth.flatten())
    x, ok = starts.clone(), torch.ones(len(w), dtype=torch.bool)
    for j in range(depth):
        x, v = query(model, w[:, j:j + 1], x, False)
        ok &= v
    iterative = ok & (x == truth.flatten())
    learned, lv = query(model, words, torch.zeros(n, dtype=torch.long), True)
    # Check the proposed map on every point against independent inverse execution.
    _, proposed = maps(learned.clamp(0, 19)[:, None])
    verified = lv & (proposed == truth).all(1)
    assert torch.equal(verified, lv & (learned == exact))
    chosen = torch.where(verified, learned, exact)
    # Same neural one-step application for exact, learned, and fallback maps.
    def apply(canonical):
        p, v = query(model, canonical.repeat_interleave(5)[:, None], starts, False)
        return v & (p == truth.flatten())
    raw = apply(learned.clamp(0, 19)) & lv.repeat_interleave(5)
    exact_ok = apply(exact)
    certified = apply(chosen)
    assert torch.equal(exact_ok, certified)
    def acc(v):
        return float(v.float().mean())
    return {'words': n, 'direct': acc(direct_ok), 'iterative': acc(iterative),
            'compile': acc(verified), 'compile_format': acc(lv), 'raw_compiled': acc(raw),
            'certified': acc(certified), 'exact': acc(exact_ok), 'fallback_words': int((~verified).sum()),
            'cost': {'direct': n * 5 * (depth + 4), 'iterative': n * 5 * depth * 5,
                     'learned': n * (depth + 4) + n * 5 * 5, 'exact': n * 5 * 5,
                     'verification_points': n * 5 * depth, 'exact_map_updates': n * depth}}


def evaluate(model, test):
    return {str(n): assess(model, w) for n, w in test.items()}


def run(family, seed, marks):
    train, test = dataset(family)
    rows = []
    start = time.perf_counter()
    for arm in ARMS:
        torch.manual_seed(seed)
        model = LM()
        opt = torch.optim.AdamW(model.parameters(), lr=.003)
        rng = torch.Generator().manual_seed(seed + 100000)
        tokens = 0
        for j in range(marks[-1]):
            d = 1 + j % 3
            w = train[d][torch.randint(len(train[d]), (BATCH,), generator=rng)]
            x = torch.randint(5, (BATCH,), generator=rng)
            nd = 64 if arm == 'direct' else 0 if arm == 'compiler' else 32
            groups = []
            if nd:
                groups.append(records(w[:nd], x[:nd], False))
            if nd < BATCH:
                groups.append(records(w[nd:], x[nd:], True, arm == 'sham'))
            seq = torch.cat(groups)
            logits, _ = model(seq[:, :-1])
            loss = nn.functional.cross_entropy(logits.reshape(-1, VOCAB), seq[:, 1:].reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tokens += seq[:, 1:].numel()
            k = j + 1
            if k in marks:
                assert tokens == BATCH * sum((d + 4) * (k // 3 + (d <= k % 3)) for d in (1, 2, 3))
                rows.append({'arm': arm, 'steps': k, 'tokens': tokens, 'completion': 2 * BATCH * k,
                             'scores': evaluate(model, test)})
    assert len(rows) == len(ARMS) * len(marks)
    for row in rows:
        for d, s in row['scores'].items():
            assert 0 <= s['compile'] <= s['compile_format'] <= 1 and s['certified'] == s['exact']
            assert abs(s['compile'] - (1 - s['fallback_words'] / s['words'])) < 1e-6
            assert s['cost']['verification_points'] == s['words'] * 5 * int(d)
    return {'family': family, 'seed': seed, 'params': sum(p.numel() for p in model.parameters()),
            'marks': marks, 'rows': rows, 'audited': len(rows), 'seconds': time.perf_counter() - start}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--family', choices=('restricted', 'full'), required=True)
    p.add_argument('--seed', type=int, default=1800)
    p.add_argument('--marks', nargs='+', type=int, default=[1024, 4096])
    a = p.parse_args()
    assert a.marks == sorted(set(a.marks)) and min(a.marks) > 0
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(run(a.family, a.seed, a.marks), allow_nan=False))


if __name__ == '__main__':
    main()
