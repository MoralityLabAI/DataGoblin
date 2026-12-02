"""Matched-position rare-transition enrichment across width, depth and RL reward."""
import argparse
import copy
import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from training.p2rl_tail import campaign as gym


class SizedPolicy(gym.Policy):
    def __init__(self, width):
        nn.Module.__init__(self)
        self.local = True
        self.init = nn.Linear(26, width)
        self.cell = nn.GRUCell(26, width)
        self.head = nn.Linear(width, 2)


def rare(data):
    bits, ops, labels = data
    previous = torch.cat((bits[:, :1], labels[:, :-1]), 1)
    return ((previous == 1) & (bits[:, 1:] == 1) & (ops == 2)).sum(1)


@torch.no_grad()
def features(model, data, depth):
    logits = gym.teacher(model, data, depth)
    p = logits.log_softmax(-1).gather(-1, data[2][:, :, None]).squeeze(-1)
    q = p.sum(1).exp()
    return dict(nll=float(-p.mean()), tail_q=float(torch.quantile(q, .1)), support=float(q.mean()),
                greedy=float(gym.rollout(model, data, depth=depth)[0].eq(data[2]).all(1).float().mean()))


def run():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    pools = {s: gym.dataset(s, partition=781223) for s in ('pre', 'post', 'dev', 'confirm')}
    count = rare(pools['pre'])
    rows = []
    for seed, width, depth, mixture in itertools.product(range(101, 105), (8, 24), (1, 2), ('uniform', 'enriched')):
        torch.manual_seed(seed)
        model = SizedPolicy(width)
        opt = torch.optim.AdamW(model.parameters(), lr=.005)
        rng = gym.gen(1000+seed)
        weights = torch.ones_like(count).float()
        if mixture == 'enriched':
            weights += 5*count
        presentations = 0
        for tick in range(1, 17):
            ix = torch.multinomial(weights, gym.B, replacement=True, generator=rng)
            sampled = tuple(t[ix] for t in pools['pre'])
            presentations += int(count[ix].sum())
            gym.sft(model, opt, sampled, depth)
            if tick not in (4, 16):
                continue
            dev = features(model, pools['dev'], depth)
            for arm in ('terminal', 'prefix'):
                child = copy.deepcopy(model)
                optimizer = torch.optim.AdamW(child.parameters(), lr=.003)
                r, a = gym.gen(2000+seed), gym.gen(3000+seed)
                for step in range(25):
                    if step in (0, 8, 24):
                        score = features(child, pools['confirm'], depth)
                        rows.append(dict(seed=seed, width=width, N=sum(p.numel() for p in model.parameters()),
                                         T=tick*gym.B*4, D=mixture, C=step*gym.B*gym.K*4, K=depth, M=arm,
                                         pre_rare=presentations, dev_pre=dev, confirmation=score))
                    if step < 24:
                        gym.rl(child, optimizer, gym.sample(pools['post'], r), arm, a, None, depth)
    return rows


def prediction(rows):
    # Predict final expected exact-trace success for an unseen mixture AND initialization.
    # Variables below are available before any RL. Fixed target budget, both controllers.
    final = [r for r in rows if r['C'] == 24*gym.B*gym.K*4]
    result = {}
    for names in (('nll',), ('nll', 'support', 'tail_q')):
        errors = []
        for d, seed in itertools.product(('uniform', 'enriched'), range(101, 105)):
            train = [r for r in final if r['D'] != d and r['seed'] != seed]
            test = [r for r in final if r['D'] == d and r['seed'] == seed]

            def design(group, predictors):
                return np.array([[r['dev_pre'][k] for k in predictors]+[r['K'], np.log(r['N']),
                                 np.log(r['T']), int(r['M'] == 'prefix')] for r in group])

            x, xx = design(train, names), design(test, names)
            center, scale = x.mean(0), x.std(0).clip(1e-9)
            x, xx = (x-center)/scale, (xx-center)/scale
            y = np.array([r['confirmation']['support'] for r in train])
            beta = np.linalg.solve(x.T@x+np.eye(x.shape[1]), x.T@(y-y.mean()))
            errors.extend((xx@beta+y.mean()-[r['confirmation']['support'] for r in test]).tolist())
        result['+'.join(names)] = float(np.sqrt(np.mean(np.square(errors))))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    records = run()
    with args.out.open('x') as dst:
        json.dump(dict(rows=records, predictive_rmse=prediction(records), wall_s=time.monotonic()-started,
                       source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                       dependency_sha256=hashlib.sha256(Path(gym.__file__).read_bytes()).hexdigest()), dst,
                  allow_nan=False)
