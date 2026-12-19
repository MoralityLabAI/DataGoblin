"""SYNVAL-22b: learn binary canonical merges and reuse across initial states."""
import argparse
import json
import time
from itertools import product

import torch
from canonical import BATCH, LM, VOCAB, alphabet, dataset, maps, query, records
from torch import nn


@torch.no_grad()
def evaluate(model, words):
    n, depth = words.shape
    exact, truth = maps(words)
    current = words[:, 0].clone()
    legal = torch.ones(n, dtype=torch.bool)
    for j in range(1, depth):
        current, valid = query(model, torch.stack((current.clamp(0, 19), words[:, j]), 1), current, True)
        legal &= valid
    verified = legal & (current == exact)
    _, state_table = maps(current.clamp(0, 19)[:, None])
    assert torch.equal(verified, legal & (state_table == truth).all(1))
    start = torch.arange(5).repeat(n)
    def apply(canonical):
        x, ok = query(model, canonical.repeat_interleave(5)[:, None], start, False)
        return ok & (x == truth.flatten())
    raw = apply(current.clamp(0, 19)) & legal.repeat_interleave(5)
    reference = apply(exact)
    certified = apply(torch.where(verified, current, exact))
    assert torch.equal(reference, certified)
    return {'words': n, 'compile': float(verified.float().mean()), 'format': float(legal.float().mean()),
            'raw_compiled': float(raw.float().mean()), 'exact': float(reference.float().mean()),
            'certified': float(certified.float().mean()), 'fallback': int((~verified).sum()),
            'merge_positions': n * 6 * (depth - 1) + n * 25,
            'merge_generated': n * (2 * (depth - 1) + 10), 'exact_positions': n * 25,
            'verification_transitions': n * 5 * depth}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--family', choices=('restricted', 'full'), required=True)
    p.add_argument('--seed', type=int, default=1810)
    p.add_argument('--marks', nargs='+', type=int, default=[1024, 4096])
    a = p.parse_args()
    assert a.marks == sorted(set(a.marks)) and min(a.marks) > 0
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    start = time.perf_counter()
    _, test = dataset(a.family)
    ops = alphabet(a.family)
    one = torch.tensor(ops)[:, None]
    pairs = torch.tensor(list(product(ops, repeat=2)))
    # Full primitive tables are training support, not held-out generalization.
    test[2] = pairs
    model = LM()
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    rng = torch.Generator().manual_seed(a.seed + 100000)
    rows = []
    count = BATCH // 2
    cost = count * 11
    for j in range(a.marks[-1]):
        w = one[torch.randint(len(one), (count,), generator=rng)]
        x = torch.randint(5, (count,), generator=rng)
        v = pairs[torch.randint(len(pairs), (count,), generator=rng)]
        opt.zero_grad()
        used = 0
        for seq in (records(w, x, False), records(v, x, True)):
            logits, _ = model(seq[:, :-1])
            loss = nn.functional.cross_entropy(logits.reshape(-1, VOCAB), seq[:, 1:].reshape(-1), reduction='sum')
            (loss / cost).backward()
            used += seq[:, 1:].numel()
        assert used == cost
        opt.step()
        k = j + 1
        if k in a.marks:
            scores = {str(d): evaluate(model, w) for d, w in test.items()}
            for d, s in scores.items():
                assert s['compile'] <= s['format'] and s['certified'] == s['exact']
                assert s['merge_positions'] == s['words'] * (6 * (int(d) - 1) + 25)
            rows.append({'steps': k, 'tokens': k * cost, 'completion': k * BATCH * 2, 'scores': scores})
    print(json.dumps({'family': a.family, 'seed': a.seed, 'rows': rows, 'audited': len(rows),
                      'seconds': time.perf_counter() - start}, allow_nan=False))


if __name__ == '__main__':
    main()
