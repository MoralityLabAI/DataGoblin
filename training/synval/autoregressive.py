"""SYNVAL-09: actual symbolic next-token training with free-running completions."""
import argparse
import hashlib
import json
import time
from itertools import product

import torch
from joint import NAMES, table
from torch import nn

F = len(NAMES)
PER = 8
DIRECT, COMPACT, TRACE, EOS = 27, 28, 29, 30
VOCAB = 31
ARMS = ('endpoint', 'compact', 'full', 'mixed', 'sham')
# Counts of each format per family per batch; every arm teaches DIRECT.
QUOTAS = {'endpoint': (8, 0, 0), 'compact': (4, 4, 0), 'full': (4, 0, 4),
          'mixed': (4, 2, 2), 'sham': (4, 0, 4)}
MODES = (DIRECT, COMPACT, TRACE)


def encode(roots):
    prompts, traces = [], []
    for i in range(F):
        maps = table(i)
        px, py = [], []
        for ops in roots:
            mapping = tuple(range(7))
            prefix = []
            for op in ops:
                mapping = tuple(maps[op][x] for x in mapping)
                prefix.append(mapping)
            for x in range(7):
                state, trace = x, []
                for op in ops:
                    state = maps[op][state]
                    trace.append(state)
                assert trace == [p[x] for p in prefix]
                px.append([i, x + 16, *[op + 23 for op in ops]])
                py.append([t + 16 for t in trace])
        prompts.append(px)
        traces.append(py)
    return torch.tensor(prompts), torch.tensor(traces)


def datasets():
    roots = sorted(product(range(4), repeat=4),
                   key=lambda g: hashlib.sha256(b'synval09-v1' + bytes(g)).digest())
    train, screen, test = roots[:192], roots[192:224], roots[224:]
    assert not (set(train) & set(test) or set(train) & set(screen) or set(screen) & set(test))
    long = [a + b for a in test for b in test[:4]]
    assert len(set(long)) == 128
    return encode(train), {'l4': encode(test), 'l8': encode(long)}


def targets(trace, mode):
    if mode == DIRECT:
        return trace[..., -1:]
    if mode == COMPACT:
        return trace[..., [trace.shape[-1] // 2 - 1, -1]]
    return trace


def serialize(prompt, trace, mode):
    col = torch.full((*prompt.shape[:-1], 1), mode, dtype=torch.long)
    end = torch.full_like(col, EOS)
    return torch.cat((prompt, col, targets(trace, mode), end), dim=-1)


def tokens_per_step(arm):
    return F * sum(n * k for n, k in zip(QUOTAS[arm], (8, 9, 11), strict=True))


class LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, 48)
        self.cell = nn.GRU(48, 96, batch_first=True)
        self.head = nn.Linear(96, VOCAB)

    def forward(self, x, hidden=None):
        h, hidden = self.cell(self.emb(x), hidden)
        return self.head(h), hidden


def generate(model, prompt, mode, n):
    mode_col = torch.full((len(prompt), 1), mode, dtype=torch.long)
    logits, hidden = model(torch.cat((prompt, mode_col), dim=1))
    outputs = []
    for _ in range(n + 1):
        token = logits[:, -1].argmax(-1)
        outputs.append(token)
        logits, hidden = model(token[:, None], hidden)
    return torch.stack(outputs, dim=1)


def evaluate(model, sets, arm):
    out = {}
    with torch.no_grad():
        for name, (x, y) in sets.items():
            for mode in MODES:
                if QUOTAS[arm][MODES.index(mode)] == 0:
                    continue
                yy = targets(y, mode)
                n = yy.shape[-1]
                pred = torch.cat([generate(model, a, mode, n) for a in x.flatten(0, 1).split(256)])
                pred = pred.reshape(F, x.shape[1], n + 1)
                output, stop = pred[..., :-1], pred[..., -1] == EOS
                ok = output == yy
                valid = ((output >= 16) & (output < 23)).all(-1) & stop
                out[f'{name}_{mode}'] = {'final': ok[..., -1].float().mean(1).tolist(),
                                          'all': (ok.all(-1) & stop).float().mean(1).tolist(),
                                          'format': valid.float().mean(1).tolist(),
                                          'state': ok.float().mean((1, 2)).tolist()}
    return out


def run_arm(model, train, test, arm, steps, seed):
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    rng = torch.Generator().manual_seed(seed + 20000)
    mrng = torch.Generator().manual_seed(seed + 120000)
    x, y = train
    per_step = tokens_per_step(arm)
    cap = steps * tokens_per_step('endpoint')
    capped_steps = cap // per_step
    assert capped_steps > 0
    rows = []
    seen = 0
    fmt_count = [0, 0, 0]
    loss_sum = 0.
    for j in range(steps):
        ids = torch.randint(x.shape[1], (F, PER), generator=rng)
        perm = torch.stack([torch.randperm(PER, generator=mrng) for _ in range(F)])
        ids = ids.gather(1, perm)
        family = torch.arange(F)[:, None]
        prompts, traces = x[family, ids], y[family, ids]
        offset = 0
        opt.zero_grad()
        n_tokens = 0
        for index, (mode, count) in enumerate(zip(MODES, QUOTAS[arm], strict=True)):
            if count == 0:
                continue
            xx = prompts[:, offset:offset + count]
            yy = traces[:, offset:offset + count].clone()
            offset += count
            if arm == 'sham' and mode == TRACE:
                yy[..., :-1] = yy[..., :-1].roll(1, dims=1)
            seq = serialize(xx, yy, mode).flatten(0, 1)
            logits, _ = model(seq[:, :-1])
            loss = nn.functional.cross_entropy(logits.reshape(-1, VOCAB), seq[:, 1:].reshape(-1), reduction='sum')
            (loss / per_step).backward()
            loss_sum += float(loss.detach())
            n_tokens += seq[:, 1:].numel()
            fmt_count[index] += len(seq)
        assert offset == PER and n_tokens == per_step
        opt.step()
        seen += n_tokens
        k = j + 1
        if k in {capped_steps, steps}:
            rows.append({'arm': arm, 'steps': k, 'tokens': seen, 'examples': k * F * PER,
                         'format_counts': fmt_count.copy(), 'train_ce': loss_sum / seen,
                         'matched_tokens': k == capped_steps, 'matched_examples': k == steps,
                         'scores': evaluate(model, test, arm)})
    return rows


def audit(report):
    steps = report['steps']
    cap = steps * tokens_per_step('endpoint')
    expected = {(a, k) for a in ARMS for k in {steps, cap // tokens_per_step(a)}}
    rows = report['rows']
    assert len(rows) == len(expected) and {(r['arm'], r['steps']) for r in rows} == expected
    for r in rows:
        a, k = r['arm'], r['steps']
        per = tokens_per_step(a)
        assert r['tokens'] == k * per and r['examples'] == F * PER * k
        assert r['format_counts'] == [q * F * k for q in QUOTAS[a]]
        assert r['matched_examples'] == (k == steps) and r['matched_tokens'] == (k == cap // per)
        if r['matched_tokens']:
            assert r['tokens'] <= cap < r['tokens'] + per
        keys = {f'{length}_{mode}' for length in ('l4', 'l8') for mode, q in zip(MODES, QUOTAS[a], strict=True) if q}
        assert set(r['scores']) == keys
        for metrics in r['scores'].values():
            assert set(metrics) == {'final', 'all', 'format', 'state'}
            assert all(len(v) == F and all(0 <= n <= 1 for n in v) for v in metrics.values())
            assert all(a <= b for a, b in zip(metrics['all'], metrics['final'], strict=True))
            assert all(a <= b for a, b in zip(metrics['all'], metrics['format'], strict=True))
    return len(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, default=500)
    p.add_argument('--steps', type=int, default=640)
    args = p.parse_args()
    assert args.steps >= 2
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = time.perf_counter()
    train, test = datasets()
    rows = []
    for arm in ARMS:
        torch.manual_seed(args.seed)
        model = LM()
        rows.extend(run_arm(model, train, test, arm, args.steps, args.seed))
    report = {'seed': args.seed, 'steps': args.steps, 'params': sum(p.numel() for p in model.parameters()),
              'rows': rows, 'seconds': time.perf_counter() - start}
    report['audited_rows'] = audit(report)
    print(json.dumps(report, allow_nan=False))


if __name__ == '__main__':
    main()
