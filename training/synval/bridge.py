"""SYNVAL-21: representation bridges, exact quotient and longer composition."""
import argparse
import copy
import json
import random
import time
from itertools import product

import torch
from competence_price import BATCH, POSITIONS, UNIT, data, gate, record, score, shortcut
from math_encoding import LM, VOCAB, encode, metrics
from torch import nn

ARMS = ('atomic', 'raw', 'mixed', 'primitive', 'endpoint', 'sham', 'expand')


def roots(depth, expanded, count, salt):
    rng = random.Random(f'synval21:{salt}:{depth}:{expanded}')
    alphabet = tuple(product(range(1, 5) if expanded else (1, 4), range(5)))
    words = set()
    while len(words) < count:
        word = tuple(rng.choice(alphabet) for _ in range(depth))
        if not expanded or any(a in (2, 3) for a, _ in word):
            words.add(word)
    words = sorted(words)
    rng.shuffle(words)
    return words


def rows(words):
    return torch.tensor([record('math', x, tuple(v for op in word for v in op))
                         for word in words for x in range(5)])


def extended():
    train, test = {}, {}
    for d, n in ((1, 10), (2, 300), (3, 1024)):
        words = roots(d, True, n, 'new')
        cut = n if d == 1 else 3 * n // 4
        train[d] = rows(words[:cut])
        test[d] = rows(words[cut:]) if d > 1 else train[d]
        assert not set(words[:cut]) & set(words[cut:])
    long = {}
    for expanded in (False, True):
        for d in (4, 6, 8):
            long[expanded, d] = torch.tensor(roots(d, expanded, 128, 'long')).repeat_interleave(5, 0)
    return train, test, long


def answer(model, prompt):
    logits, hidden = model(prompt)
    tok = logits[:, -1].argmax(-1)
    logits, _ = model(tok[:, None], hidden)
    valid = (tok >= 8) & (tok <= 12) & (logits[:, -1].argmax(-1) == 21)
    return (tok - 8).clamp(0, 4), valid


def query(initial, ops, mode):
    d = ops.shape[1]
    n = len(initial)
    prompt = torch.full((n, POSITIONS - 1), 7, dtype=torch.long)
    prompt[:, 0], prompt[:, 1], prompt[:, 2] = 14, 15, 16 + d
    prompt[:, 9 - 2 * d] = initial
    prompt[:, 10 - 2 * d:10] = ops.reshape(n, 2 * d)
    prompt[:, 10] = 20
    if mode == 'atomic':
        # Encode the prompt only; the published encoder also expects completion slots.
        fake = torch.cat((prompt, torch.zeros(n, 2, dtype=torch.long)), 1)
        prompt = encode(fake, d, mode)[:, :-2]
    return prompt


def target(initial, ops):
    x = initial.clone()
    inv = torch.tensor([0, 1, 3, 2, 4])
    for a, b in ops.transpose(0, 1).transpose(1, 2):
        x = (x - b) * inv[a] % 5
    # Independent forward reconstruction, including long words.
    check = x.clone()
    for a, b in reversed(ops.transpose(0, 1).transpose(1, 2)):
        check = (a * check + b) % 5
    assert torch.equal(initial, check)
    return x


@torch.no_grad()
def compose(model, ops, mode, chunk):
    n, depth, _ = ops.shape
    initial = torch.arange(5).repeat(n // 5)
    x = initial.clone()
    valid = torch.ones(n, dtype=torch.bool)
    sizes = [depth // chunk + (i < depth % chunk) for i in range(chunk)]
    assert max(sizes) <= 3 and min(sizes) > 0
    pos = 0
    for size in sizes:
        x, ok = answer(model, query(x, ops[:, pos:pos + size], mode))
        valid &= ok
        pos += size
    assert pos == depth
    return {'strict': float(((x == target(initial, ops)) & valid).float().mean()),
            'format': float(valid.float().mean()), 'positions': n * chunk * POSITIONS,
            'generated': n * chunk * 2}


@torch.no_grad()
def quotient(model, ops, mode):
    # Collapse the forward affine word in reverse order; no solution passed to the model.
    n = len(ops)
    a = torch.ones(n, dtype=torch.long)
    b = torch.zeros_like(a)
    for aa, bb in reversed(ops.transpose(0, 1).transpose(1, 2)):
        a, b = aa * a % 5, (aa * b + bb) % 5
    initial = torch.arange(5).repeat(n // 5)
    compact = torch.stack((a, b), 1)[:, None, :]
    truth = target(initial, ops)
    assert torch.equal(truth, target(initial, compact))
    supported = (a == 1) | (a == 4) if mode == 'atomic' else torch.ones(n, dtype=torch.bool)
    p, v = answer(model, query(initial[supported], compact[supported], mode))
    correct = (p == truth[supported]) & v
    return {'strict': int(correct.sum()) / n, 'coverage': float(supported.float().mean()),
            'positions': int(supported.sum()) * POSITIONS, 'generated': int(supported.sum()) * 2,
            'symbolic_steps': n * ops.shape[1]}


def evaluate(model, train, test, expanded, long):
    out = {mode: metrics(model, test, train, mode) for mode in ('pair', 'atomic')}
    out['expand'] = {str(d): score(model, v) for d, v in expanded.items()}
    for (new, depth), ops in long.items():
        key = f'{"new" if new else "old"}{depth}'
        modes = ('pair',) if new else ('pair', 'atomic')
        out[key] = {}
        for mode in modes:
            out[key][mode] = {'chunk': compose(model, ops, mode, (depth + 2) // 3),
                              'iter': compose(model, ops, mode, depth), 'quotient': quotient(model, ops, mode)}
        if new:
            out[key]['atomic'] = {'quotient': quotient(model, ops, 'atomic')}
    return out


def step(model, opt, seq):
    assert seq.shape == (BATCH, POSITIONS + 1) and seq[:, 1:].numel() == UNIT
    logits, _ = model(seq[:, :-1])
    loss = nn.functional.cross_entropy(logits.reshape(-1, VOCAB), seq[:, 1:].reshape(-1))
    opt.zero_grad()
    loss.backward()
    opt.step()


def run(seed, pilot_steps, marks):
    start = time.perf_counter()
    train, dev, test, _ = data()
    expanded, exp_test, long = extended()
    raw = {d: train['math', d] for d in (1, 2, 3)}
    atomic = {d: encode(raw[d], d, 'atomic') for d in raw}
    torch.manual_seed(seed)
    model = LM()
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    rng = torch.Generator().manual_seed(seed + 100000)
    for j in range(pilot_steps):
        d = 1 + j % 3
        pool = atomic[d]
        step(model, opt, pool[torch.randint(len(pool), (BATCH,), generator=rng)])
    dv = metrics(model, dev, train, 'atomic')
    passed = gate(dv, shortcut(train, dev), 'math')
    initial = evaluate(model, train, test, exp_test, long)
    state = copy.deepcopy(opt.state_dict())
    results = []
    for arm in ARMS:
        branch = copy.deepcopy(model)
        op = torch.optim.AdamW(branch.parameters(), lr=.001)
        op.load_state_dict(copy.deepcopy(state))
        for g in op.param_groups:
            g['lr'] = .001
        a_rng = torch.Generator().manual_seed(seed + 200000)
        b_rng = torch.Generator().manual_seed(seed + 300000)
        counts = {'atomic': [0] * 3, 'raw': [0] * 3, 'expand': [0] * 3}
        for j in range(marks[-1]):
            d = 1 + j % 3
            na = 64 if arm == 'atomic' else 0 if arm == 'raw' else 32
            groups = []
            if na:
                pool = atomic[d]
                groups.append(pool[torch.randint(len(pool), (na,), generator=a_rng)])
                counts['atomic'][d - 1] += na
            if na < 64:
                rd = 1 if arm == 'primitive' else 3 if arm == 'endpoint' else d
                pool = (expanded if arm == 'expand' else raw)[rd]
                seq = pool[torch.randint(len(pool), (64 - na,), generator=b_rng)].clone()
                if arm == 'sham':
                    seq[:, -2] = seq[:, -2].roll(1)
                groups.append(seq)
                counts['expand' if arm == 'expand' else 'raw'][rd - 1] += 64 - na
            step(branch, op, torch.cat(groups))
            k = j + 1
            if k in marks:
                assert sum(sum(v) for v in counts.values()) * POSITIONS == k * UNIT
                results.append({'arm': arm, 'mark': k, 'tokens': k * UNIT, 'counts': copy.deepcopy(counts),
                                'scores': evaluate(branch, train, test, exp_test, long)})
    assert len(results) == len(ARMS) * len(marks)
    return {'seed': seed, 'pilot_steps': pilot_steps, 'pilot_tokens': pilot_steps * UNIT, 'gate': passed,
            'dev': dv, 'initial': initial, 'rows': results, 'audited': len(results),
            'seconds': time.perf_counter() - start}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, default=1710)
    p.add_argument('--pilot', type=int, default=4096)
    p.add_argument('--marks', type=int, nargs='+', default=[256, 1024])
    a = p.parse_args()
    assert a.pilot > 0 and min(a.marks) > 0 and a.marks == sorted(set(a.marks))
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(run(a.seed, a.pilot, a.marks), allow_nan=False))


if __name__ == '__main__':
    main()
