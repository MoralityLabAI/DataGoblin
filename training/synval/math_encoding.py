"""SYNVAL-20b: matched-capacity inverse-operation encoding control."""
import argparse
import json
import time

import torch
from competence_price import BATCH, EOS, PAD, POSITIONS, UNIT, data, gate, score, shortcut
from torch import nn

ENCODINGS = ('pair', 'atomic')
VOCAB = 32


class LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, 32)
        self.cell = nn.GRU(32, 64, batch_first=True)
        self.head = nn.Linear(64, VOCAB)

    def forward(self, x, hidden=None):
        h, hidden = self.cell(self.emb(x), hidden)
        return self.head(h), hidden


def encode(rows, depth, mode):
    out = rows.clone()
    if mode == 'atomic':
        for j in range(depth):
            a = 10 - 2 * depth + 2 * j
            assert ((rows[:, a] == 1) | (rows[:, a] == 4)).all()
            out[:, a] = 22 + 5 * (rows[:, a] == 4).long() + rows[:, a + 1]
            out[:, a + 1] = PAD
    assert out.shape == rows.shape
    assert torch.equal(out[:, -3:], rows[:, -3:])
    return out


@torch.no_grad()
def iterative(model, rows, depth, mode):
    x = rows[:, 9 - 2 * depth].clone()
    valid = torch.ones(len(rows), dtype=torch.bool)
    for j in range(depth):
        query = torch.full((len(rows), POSITIONS + 1), PAD, dtype=torch.long)
        query[:, :2] = rows[:, :2]
        query[:, 2] = 17
        query[:, 7] = x
        a = 10 - 2 * depth + 2 * j
        query[:, 8:10] = rows[:, a:a + 2]
        query[:, -3:] = rows[:, -3:]
        prompt = encode(query, 1, mode)[:, :-2]
        logits, hidden = model(prompt)
        token = logits[:, -1].argmax(-1)
        logits, _ = model(token[:, None], hidden)
        legal = (token >= 8) & (token <= 12) & (logits[:, -1].argmax(-1) == EOS)
        valid &= legal
        # Invalid state is replaced by a dummy state only for fixed accounting; strict outcome fails.
        x = (token - 8).clamp(0, 4)
    return {'strict': float((valid & (x == rows[:, -2] - 8)).float().mean()),
            'format': float(valid.float().mean()), 'positions': len(rows) * depth * POSITIONS,
            'generated': len(rows) * depth * 2}


def metrics(model, split, train, mode):
    out = {}
    for d in (1, 2, 3):
        rows = train['math', d] if d == 1 else split['math', d]
        out[f'math{d}'] = score(model, encode(rows, d, mode))
        if d > 1:
            out[f'iter{d}'] = iterative(model, rows, d, mode)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, default=1700)
    p.add_argument('--marks', type=int, nargs='+', default=[512, 2048])
    args = p.parse_args()
    assert args.marks == sorted(set(args.marks)) and min(args.marks) > 0
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = time.perf_counter()
    train, dev, test, _ = data()
    base = shortcut(train, dev)
    rows = []
    for mode in ENCODINGS:
        torch.manual_seed(args.seed)
        model = LM()
        opt = torch.optim.AdamW(model.parameters(), lr=.003)
        rng = torch.Generator().manual_seed(args.seed + 100000)
        pools = {d: encode(train['math', d], d, mode) for d in (1, 2, 3)}
        counts = [0] * 3
        for j in range(args.marks[-1]):
            d = 1 + j % 3
            pool = pools[d]
            seq = pool[torch.randint(len(pool), (BATCH,), generator=rng)]
            assert seq[:, 1:].numel() == UNIT
            logits, _ = model(seq[:, :-1])
            loss = nn.functional.cross_entropy(logits.reshape(-1, VOCAB), seq[:, 1:].reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
            counts[d - 1] += len(seq)
            k = j + 1
            if k in args.marks:
                dv = metrics(model, dev, train, mode)
                rows.append({'mode': mode, 'mark': k, 'tokens': k * UNIT, 'counts': counts.copy(),
                             'gate': gate(dv, base, 'math'), 'dev': dv, 'test': metrics(model, test, train, mode)})
    assert len(rows) == len(ENCODINGS) * len(args.marks)
    for r in rows:
        assert sum(r['counts']) * POSITIONS == r['tokens'] == r['mark'] * UNIT
        for d in (2, 3):
            q = r['test'][f'iter{d}']
            assert q['positions'] == len(test['math', d]) * d * POSITIONS
            assert q['generated'] == len(test['math', d]) * d * 2
    print(json.dumps({'seed': args.seed, 'marks': args.marks, 'rows': rows,
                      'params': sum(p.numel() for p in model.parameters()),
                      'seconds': time.perf_counter() - start}, allow_nan=False))


if __name__ == '__main__':
    main()
