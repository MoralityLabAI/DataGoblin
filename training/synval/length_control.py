"""SYNVAL-09b: isolate trace-format length exposure using matched token caps."""
import argparse
import hashlib
import json
import time
from itertools import product

import torch
from autoregressive import LM, MODES, PER, QUOTAS, VOCAB, F, encode, evaluate, serialize
from torch import nn

ARMS = ('endpoint', 'compact', 'full')


def data_sets():
    roots = sorted(product(range(4), repeat=4),
                   key=lambda g: hashlib.sha256(b'synval09-v1' + bytes(g)).digest())
    tr, te = roots[:192], roots[224:]
    assert not set(tr) & set(te)
    train = (encode(tr), encode([a + b for a in tr for b in tr[:4]]))
    test = {'l4': encode(te), 'l8': encode([a + b for a in te for b in te[:4]]),
            'l12': encode([a + b + b for a in te for b in te[:4]])}
    return train, test


def step_tokens(arm, length):
    # L+2 prompt symbols, mode, output state(s), EOS; shift removes one position.
    return F * sum(c * (length + 3 + n) for c, n in zip(QUOTAS[arm], (1, 2, length), strict=True))


def run_arm(train, test, arm, seed, cap):
    torch.manual_seed(seed)
    model = LM()
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    rng = torch.Generator().manual_seed(seed + 20000)
    mrng = torch.Generator().manual_seed(seed + 120000)
    tokens, steps = 0, 0
    exposures = [0, 0]
    fmt = [0, 0, 0]
    while True:
        phase = steps % 2
        per = step_tokens(arm, 4 + 4 * phase)
        if tokens + per > cap:
            break
        x, y = train[phase]
        ids = torch.randint(x.shape[1], (F, PER), generator=rng)
        perm = torch.stack([torch.randperm(PER, generator=mrng) for _ in range(F)])
        ids = ids.gather(1, perm)
        family = torch.arange(F)[:, None]
        xx, yy = x[family, ids], y[family, ids]
        opt.zero_grad()
        offset, used = 0, 0
        for k, (mode, count) in enumerate(zip(MODES, QUOTAS[arm], strict=True)):
            if not count:
                continue
            seq = serialize(xx[:, offset:offset + count], yy[:, offset:offset + count], mode).flatten(0, 1)
            offset += count
            logits, _ = model(seq[:, :-1])
            loss = nn.functional.cross_entropy(logits.reshape(-1, VOCAB), seq[:, 1:].reshape(-1), reduction='sum')
            (loss / per).backward()
            used += seq[:, 1:].numel()
            fmt[k] += len(seq)
        assert offset == PER and used == per
        opt.step()
        tokens += used
        steps += 1
        exposures[phase] += F * PER
    assert steps > 0 and tokens <= cap < tokens + step_tokens(arm, 4 + 4 * (steps % 2))
    return {'arm': arm, 'tokens': tokens, 'steps': steps, 'exposures': exposures,
            'formats': fmt, 'scores': evaluate(model, test, arm)}


def audit(rows, cap):
    assert len(rows) == len(ARMS) and {r['arm'] for r in rows} == set(ARMS)
    for r in rows:
        k, a = r['steps'], r['arm']
        count = [(k + 1) // 2, k // 2]
        assert r['exposures'] == [n * F * PER for n in count]
        assert r['formats'] == [q * F * k for q in QUOTAS[a]]
        assert r['tokens'] == sum(n * step_tokens(a, length) for n, length in zip(count, (4, 8), strict=True))
        assert r['tokens'] <= cap < r['tokens'] + step_tokens(a, 4 + 4 * (k % 2))
        keys = {f'{length}_{m}' for length in ('l4', 'l8', 'l12')
                for m, q in zip(MODES, QUOTAS[a], strict=True) if q}
        assert set(r['scores']) == keys
        for metrics in r['scores'].values():
            assert set(metrics) == {'final', 'all', 'format', 'state'}
            assert all(len(v) == F and all(0 <= n <= 1 for n in v) for v in metrics.values())
            assert all(x <= y for x, y in zip(metrics['all'], metrics['format'], strict=True))
            assert all(x <= y for x, y in zip(metrics['all'], metrics['final'], strict=True))
    return len(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, default=500)
    p.add_argument('--cap', type=int, default=655360)
    a = p.parse_args()
    assert a.cap >= max(step_tokens(arm, 4) for arm in ARMS)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = time.perf_counter()
    train, test = data_sets()
    rows = [run_arm(train, test, arm, a.seed, a.cap) for arm in ARMS]
    report = {'seed': a.seed, 'cap': a.cap, 'rows': rows, 'audited_rows': audit(rows, a.cap),
              'seconds': time.perf_counter() - start}
    print(json.dumps(report, allow_nan=False))


if __name__ == '__main__':
    main()
