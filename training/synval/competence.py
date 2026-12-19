"""SYNVAL-10: competence-gated, single-family causal next-token training."""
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
DIRECT, COMPACT, TRACE, EOS, BOS = 5, 6, 7, 8, 9
VOCAB = 10
MODES = (DIRECT, COMPACT, TRACE)
QUOTAS = {'endpoint': (64, 0, 0), 'compact': (32, 32, 0), 'full': (32, 0, 32),
          'mixed': (32, 16, 16), 'sham': (32, 0, 32)}
# S3: a 3-cycle and a transposition (noncommuting permutations).
MAPS = ((1, 2, 0), (1, 0, 2))
GATE_ARMS = ('endpoint', 'full')
BRANCH_ARMS = tuple(QUOTAS)


def roots(length):
    return sorted(product(range(2), repeat=length),
                  key=lambda g: hashlib.sha256(b'synval10-v1' + bytes(g)).digest())


def encode(groups):
    prompts, traces = [], []
    for ops in groups:
        mapping = (0, 1, 2)
        prefixes = []
        for op in ops:
            mapping = tuple(MAPS[op][s] for s in mapping)
            prefixes.append(mapping)
        for initial in range(3):
            x = initial
            trace = []
            for op in ops:
                x = (x + 1) % 3 if op == 0 else (1 - x if x < 2 else x)
                trace.append(x)
            assert trace == [m[initial] for m in prefixes]
            prompts.append([BOS, initial, *(op + 3 for op in ops)])
            traces.append(trace)
    return torch.tensor(prompts), torch.tensor(traces)


def datasets():
    train, dev, test = {}, {}, {}
    for length in range(1, 7):
        g = roots(length)
        if length < 3:
            train[length] = encode(g)
            continue
        a, b = 3 * len(g) // 4, 7 * len(g) // 8
        tr, sc, te = g[:a], g[a:b], g[b:]
        assert not (set(tr) & set(sc) or set(tr) & set(te) or set(sc) & set(te))
        train[length], dev[length], test[length] = encode(tr), encode(sc), encode(te)
    g = roots(8)
    dev[8], test[8] = encode(g[:128]), encode(g[128:])
    for length in (10, 12):
        test[length] = encode(roots(length)[:128])
    return train, dev, test


def completion(y, mode):
    if mode == DIRECT:
        return y[:, -1:]
    if mode == COMPACT and y.shape[1] > 1:
        return y[:, [(y.shape[1] - 1) // 2, -1]]
    return y


def serialize(x, y, mode):
    marker = torch.full((len(x), 1), mode, dtype=torch.long)
    return torch.cat((x, marker, completion(y, mode), torch.full_like(marker, EOS)), dim=1)


def costs(arm, length):
    # All shifted targets, all completion targets (states plus EOS), state targets.
    nstates = (1, min(2, length), length)
    states = sum(q * n for q, n in zip(QUOTAS[arm], nstates, strict=True))
    return BATCH * (length + 3) + states, states + BATCH, states


class LM(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, 24)
        self.cell = nn.GRU(24, width, batch_first=True)
        self.head = nn.Linear(width, VOCAB)

    def forward(self, x, hidden=None):
        h, hidden = self.cell(self.emb(x), hidden)
        return self.head(h), hidden


def generate(model, x, mode, n):
    query = torch.full((len(x), 1), mode, dtype=torch.long)
    logits, hidden = model(torch.cat((x, query), dim=1))
    out = []
    for _ in range(n + 1):
        token = logits[:, -1].argmax(-1)
        out.append(token)
        logits, hidden = model(token[:, None], hidden)
    return torch.stack(out, dim=1)


def evaluate(model, data, modes):
    out = {}
    with torch.no_grad():
        for length, (x, y) in data.items():
            for mode in modes:
                answer = completion(y, mode)
                n = answer.shape[1]
                pred = torch.cat([generate(model, chunk, mode, n) for chunk in x.split(256)])
                correct = pred[:, :-1] == answer
                valid = (pred[:, :-1] < 3).all(1) & (pred[:, -1] == EOS)
                out[f'{length}_{mode}'] = {'final': float(correct[:, -1].float().mean()),
                                           'strict': float((correct.all(1) & valid).float().mean()),
                                           'format': float(valid.float().mean()),
                                           'state': float(correct.float().mean())}
    return out


def shortcut(train, data):
    # Train-only conditional frequency; choose longest available suffix up to two ops.
    counts = defaultdict(Counter)
    for _, (x, y) in train.items():
        for prompt, trace in zip(x.tolist(), y.tolist(), strict=True):
            initial, ops = prompt[1], tuple(prompt[2:])
            for n in range(min(2, len(ops)) + 1):
                suffix = ops[-n:] if n else ()
                counts[(initial, suffix)][trace[-1]] += 1
    out = {}
    for length, (x, y) in data.items():
        preds = []
        for prompt in x.tolist():
            key = (prompt[1], tuple(prompt[-min(2, length):]))
            c = counts[key]
            assert c
            preds.append(min(c, key=lambda v: (-c[v], v)))
        out[str(length)] = float((torch.tensor(preds) == y[:, -1]).float().mean())
    return out


def gate_pass(scores, base):
    return all(scores[f'{n}_{DIRECT}']['strict'] >= max(floor, base[str(n)] + .15)
               for n, floor in ((6, .80), (8, .65)))


def train_curve(model, train, eval_data, arm, seed, caps, metric='processed', save=None):
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    rng = torch.Generator().manual_seed(seed + 20000)
    totals = [0, 0, 0]
    lengths = [0] * 6
    step = 0
    rows = []
    metric_index = {'processed': 0, 'completion': 1}[metric]
    modes = [m for m, count in zip(MODES, QUOTAS[arm], strict=True) if count]
    for cap in caps:
        while True:
            length = 1 + step % 6
            planned = costs(arm, length)
            if totals[metric_index] + planned[metric_index] > cap:
                break
            x, y = train[length]
            ids = torch.randint(len(x), (BATCH,), generator=rng)
            xx, yy = x[ids], y[ids]
            opt.zero_grad()
            offset = 0
            actual = [0, 0, 0]
            for mode, q in zip(MODES, QUOTAS[arm], strict=True):
                if not q:
                    continue
                target = yy[offset:offset + q].clone()
                if arm == 'sham' and mode == TRACE:
                    target[:, :-1] = target[:, :-1].roll(1, dims=0)
                seq = serialize(xx[offset:offset + q], target, mode)
                logits, _ = model(seq[:, :-1])
                loss = nn.functional.cross_entropy(logits.reshape(-1, VOCAB), seq[:, 1:].reshape(-1),
                                                   reduction='sum')
                (loss / planned[0]).backward()
                n = completion(target, mode).shape[1]
                actual[0] += seq[:, 1:].numel()
                actual[1] += q * (n + 1)
                actual[2] += q * n
                offset += q
            assert offset == BATCH and tuple(actual) == planned
            opt.step()
            totals = [a + b for a, b in zip(totals, actual, strict=True)]
            lengths[length - 1] += BATCH
            step += 1
        assert step > 0
        assert totals[metric_index] <= cap < totals[metric_index] + costs(arm, 1 + step % 6)[metric_index]
        assert totals == [sum((lengths[n - 1] // BATCH) * costs(arm, n)[i] for n in range(1, 7))
                          for i in range(3)]
        scores = evaluate(model, eval_data, modes)
        rows.append({'arm': arm, 'metric': metric, 'cap': cap, 'steps': step, 'processed': totals[0],
                     'completion': totals[1], 'states': totals[2], 'examples': step * BATCH,
                     'length_examples': lengths.copy(), 'scores': scores})
        if save is not None:
            torch.save(model.state_dict(), save / f'{arm}-{cap}.pt')
    return rows


def audit(rows):
    assert rows
    for row in rows:
        n, a = row['steps'], row['arm']
        counts = [(n // 6 + (i < n % 6)) * BATCH for i in range(6)]
        assert row['length_examples'] == counts and row['examples'] == n * BATCH
        for j, key in enumerate(('processed', 'completion', 'states')):
            assert row[key] == sum(counts[i] // BATCH * costs(a, i + 1)[j] for i in range(6))
        j = ('processed', 'completion').index(row['metric'])
        assert row[row['metric']] <= row['cap'] < row[row['metric']] + costs(a, 1 + n % 6)[j]
        assert row['scores']
        for v in row['scores'].values():
            assert all(0 <= a <= 1 for a in v.values())
            assert v['strict'] <= min(v['format'], v['final'])
    return len(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=('gate', 'branch'))
    p.add_argument('--seed', type=int, default=600)
    p.add_argument('--width', type=int, default=32)
    p.add_argument('--caps', type=int, nargs='+', default=[65536, 262144, 786432])
    p.add_argument('--save', type=Path)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--completion-cap', type=int, default=32768)
    a = p.parse_args()
    assert a.width > 0 and sorted(set(a.caps)) == a.caps
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = time.perf_counter()
    train, dev, test = datasets()
    baseline = shortcut(train, dev if a.phase == 'gate' else test)
    rows = []
    initial_scores = None
    if a.phase == 'gate':
        if a.save:
            a.save.mkdir(parents=True, exist_ok=True)
        for arm in GATE_ARMS:
            torch.manual_seed(a.seed)
            model = LM(a.width)
            rr = train_curve(model, train, dev, arm, a.seed, a.caps, save=a.save)
            for r in rr:
                r['pass'] = gate_pass(r['scores'], baseline)
            rows.extend(rr)
    else:
        assert a.checkpoint is not None
        model = LM(a.width)
        model.load_state_dict(torch.load(a.checkpoint, weights_only=True))
        assert gate_pass(evaluate(model, dev, (DIRECT,)), shortcut(train, dev))
        initial_scores = evaluate(model, test, (DIRECT,))
        for arm in BRANCH_ARMS:
            for metric, cap in (('processed', a.caps[-1]), ('completion', a.completion_cap)):
                rows.extend(train_curve(copy.deepcopy(model), train, test, arm, a.seed + 10000, [cap], metric))
    expected = ({(arm, 'processed', cap) for arm in GATE_ARMS for cap in a.caps} if a.phase == 'gate'
                else {(arm, metric, cap) for arm in BRANCH_ARMS
                      for metric, cap in (('processed', a.caps[-1]), ('completion', a.completion_cap))})
    assert len(rows) == len(expected) and {(r['arm'], r['metric'], r['cap']) for r in rows} == expected
    report = {'phase': a.phase, 'seed': a.seed, 'width': a.width, 'params': sum(p.numel() for p in model.parameters()),
              'baseline': baseline, 'initial_scores': initial_scores, 'rows': rows,
              'audited_rows': audit(rows), 'seconds': time.perf_counter() - start}
    print(json.dumps(report, allow_nan=False))


if __name__ == '__main__':
    main()
