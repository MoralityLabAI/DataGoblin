"""SYNVAL-19b: dedicated-lane competence controls, matched total positions."""
import argparse
import json
import time

import torch
from cross_domain import BATCH, LM, UNIT, classification
from cross_world import VOCAB, data
from strategy_world import solve, transition
from torch import nn


def lookahead(pool, depth):
    rows, _, values = pool[3]
    earned = 0
    for row in rows.tolist():
        budget = row[2]
        offers = tuple(zip(row[3:9:2], row[4:9:2], strict=True))
        for j in range(3):
            action = solve('recharge', offers[j:j + depth], budget)[2][0]
            budget, reward = transition('recharge', budget, offers[j], action)
            earned += reward
    return earned / int(values.sum())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, default=1600)
    p.add_argument('--pilot', type=int, default=2048)
    p.add_argument('--steps', type=int, default=512)
    a = p.parse_args()
    assert a.pilot > 0 and a.steps > 0
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = time.perf_counter()
    (train, _, test), (_, _, game), _ = data()
    rows = []
    for domain in ('math', 'register'):
        torch.manual_seed(a.seed)
        model = LM()
        opt = torch.optim.AdamW(model.parameters(), lr=.003)
        rng = torch.Generator().manual_seed(a.seed + 100000)
        for j in range(a.pilot + a.steps):
            if j == a.pilot:
                for group in opt.param_groups:
                    group['lr'] = .0003
            seq = train[domain][torch.randint(len(train[domain]), (BATCH,), generator=rng)]
            assert seq[:, 1:].numel() == UNIT
            logits, _ = model(seq[:, :-1])
            loss = nn.functional.cross_entropy(logits.reshape(-1, VOCAB), seq[:, 1:].reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
            if j + 1 in (a.pilot, a.pilot + a.steps):
                rows.append({'domain': domain, 'steps': j + 1, 'tokens': UNIT * (j + 1),
                             'train': classification(model, train[domain]),
                             'test': classification(model, test[domain])})
    assert len(rows) == 4
    baselines = {str(d): lookahead(game, d) for d in (1, 2, 3)}
    assert baselines['3'] == 1.
    print(json.dumps({'seed': a.seed, 'rows': rows, 'game_baselines': baselines,
                      'seconds': time.perf_counter() - start}, allow_nan=False))


if __name__ == '__main__':
    main()
