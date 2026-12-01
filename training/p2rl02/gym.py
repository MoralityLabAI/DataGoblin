"""P2RL-02: CPU Boolean trace completion and terminal-reward RL."""
import argparse
import copy
import hashlib
import json
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

B, K, H = 16, 4, 4
ARMS = ('rl', 'drift', 'shuffle', 'entropy', 'adaptive', 'sft')


def oracle(r):
    v = bool(r[0])
    trace = []
    for b, op in zip(r[1:5], r[5:], strict=True):
        v = (v and bool(b)) if op == 0 else (v or bool(b)) if op == 1 else v != bool(b)
        trace.append(int(v))
    return trace


def pools():
    x = torch.cartesian_prod(*([torch.arange(2)]*5+[torch.arange(3)]*H))
    keys = [min(tuple(r), tuple(1-b for b in r)) for r in x[:, :5].tolist()]
    groups = sorted(set(keys))
    random.Random(260716097).shuffle(groups)
    ids = torch.tensor([groups.index(k) for k in keys])
    y = torch.tensor([oracle(r) for r in x.tolist()])
    return {name: (x[(ids >= lo)&(ids < hi)], y[(ids >= lo)&(ids < hi)])
            for name, lo, hi in [('pre', 0, 5), ('sft', 5, 7), ('rl', 7, 11),
                                 ('dev', 11, 13), ('confirm', 13, 16)]}


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.init = nn.Linear(22, 24)
        self.cell = nn.GRUCell(22, 24)
        self.head = nn.Linear(24, 2)

    def forward(self, x, prev, s, depth):
        stage = F.one_hot(torch.full((len(x),), s), H)
        e = torch.cat((x[:, :5], F.one_hot(x[:, 5:], 3).flatten(1), prev, stage), 1).float()
        h0 = self.init(e).tanh()
        h1 = self.cell(e, h0)
        with torch.no_grad():
            p = self.head(h1).softmax(-1)
            entropy = -(p*p.clamp_min(1e-12).log()).sum(-1)
            order = entropy.argsort(descending=True, stable=True)
            drift = 1-F.cosine_similarity(h0, h1)
        if depth == 'adaptive':
            i = order[:len(x)//2]
            h = h1.index_copy(0, i, self.cell(e[i], self.cell(e[i], h1[i])))
        else:
            h = h1
            for _ in range(int(depth)-1):
                h = self.cell(e, h)
        return self.head(h), drift, entropy


def gen(seed):
    return torch.Generator().manual_seed(seed)


def batch(pool, rng):
    x, y = pool
    i = torch.randint(len(x), (B,), generator=rng)
    return x[i], y[i]


def rollout(model, x, y, depth, rng=None, teacher=False, greedy=False):
    prev = torch.full((len(x), 1), -1)
    logs, actions, drifts, entropies = [], [], [], []
    for s in range(H):
        logits, d, e = model(x, prev, s, depth)
        lp = logits.log_softmax(-1)
        if teacher:
            a = y[:, s]
        elif greedy:
            a = lp.argmax(-1)
        else:
            a = (torch.rand(len(x), generator=rng) >= lp[:, 0].detach().exp()).long()
        logs.append(lp.gather(1, a[:, None]).flatten())
        actions.append(a)
        drifts.append(d)
        entropies.append(e)
        prev = a[:, None]
    return tuple(torch.stack(z, 1) for z in (logs, actions, drifts, entropies))


def fit(model, opt, x, y, arm, rng, sh, repeat=K):
    x, y = x.repeat_interleave(repeat, 0), y.repeat_interleave(repeat, 0)
    opt.zero_grad()
    lp, a, d, e = rollout(model, x, y, 'adaptive' if arm == 'adaptive' else 2,
                          rng, teacher=arm == 'sft')
    if arm == 'sft':
        loss = -lp.mean()
    else:
        reward = (a == y).all(1).float().reshape(-1, K)
        adv = (reward-(reward.sum(1, keepdim=True)-reward)/(K-1)).flatten()
        if arm in ('drift', 'shuffle', 'entropy'):
            w = (e if arm == 'entropy' else d).mean(1)
            w = .5+w/w.mean().clamp_min(1e-8)
            w = w/w.mean()
            if arm == 'shuffle':
                w = w[torch.randperm(len(w), generator=sh)]
            adv = adv*w
        loss = -(lp.sum(1)*adv).mean()
    loss.backward()
    opt.step()


@torch.no_grad()
def evaluate(model, pool, depth=2):
    x, y = pool
    ok = rollout(model, x, y, depth, greedy=True)[1].eq(y).all(1)
    q = None if depth == 'adaptive' else rollout(model, x, y, depth, teacher=True)[0].sum(1).exp()
    return ok, q


def run(seed, smoke=False):
    torch.manual_seed(seed)
    data = pools()
    exposures = (0, 2, 4) if smoke else (0, 8, 32)
    steps = (0, 2, 4) if smoke else (0, 8, 16, 32)
    model = Policy()
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    g = gen(seed+1000)
    states = {}
    for s in range(max(exposures)+1):
        if s in exposures:
            states[s] = copy.deepcopy(model.state_dict())
        if s < max(exposures):
            fit(model, opt, *batch(data['pre'], g), 'sft', None, None, repeat=1)
    rows = []
    split = 'dev' if smoke else 'confirm'
    for pre, state in states.items():
        model.load_state_dict(state)
        _, q = evaluate(model, data['dev'])
        nll = float(-q.clamp_min(1e-12).log().mean()/H)
        opt = torch.optim.AdamW(model.parameters(), lr=.003)
        g = gen(seed+2000)
        for _ in range(2 if smoke else 8):
            fit(model, opt, *batch(data['sft'], g), 'sft', None, None, repeat=1)
        state = copy.deepcopy(model.state_dict())
        base = {d: evaluate(model, data[split], d) for d in (1, 2, 3, 'adaptive')}
        for arm in ARMS:
            model.load_state_dict(state)
            opt = torch.optim.AdamW(model.parameters(), lr=.003)
            g, a, sh = (gen(seed+k) for k in (3000, 4000, 5000))
            for step in range(max(steps)+1):
                if step in steps:
                    schedule = [('dev', 2)]
                    if step in (0, max(steps)) and not smoke:
                        schedule += [(split, d) for d in (1, 2, 3)]
                        if arm == 'adaptive':
                            schedule.append((split, 'adaptive'))
                    for sp, d in schedule:
                        ok, q = evaluate(model, data[sp], d)
                        row = dict(seed=seed, pre=pre, pre_positions=pre*B*H, pre_nll=nll,
                                   arm=arm, step=step, split=sp, depth=d, n=len(ok),
                                   pass1=float(ok.float().mean()),
                                   pass16=None if q is None else float((1-(1-q)**16).mean()),
                                   cell_calls=step*B*K*H*2)
                        if sp == split:
                            old, prior = base[d]
                            row.update(ok=ok.int().tolist(), recovered=int((ok&~old).sum()),
                                       regressed=int((old&~ok).sum()))
                            if q is not None:
                                tail = prior <= .01
                                row.update(tail_n=int(tail.sum()), tail_recovered=int((tail&ok).sum()))
                        rows.append(row)
                if step < max(steps):
                    fit(model, opt, *batch(data['rl'], g), arm, a, sh)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds', type=int, default=8)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if not 1 <= a.seeds <= 16:
        p.error('seeds must be in [1,16]')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t = time.monotonic()
    rows = [r for seed in range(a.seeds) for r in run(seed, a.smoke)]
    a.out.write_text(json.dumps(dict(schema='p2rl02-v1',
                                     source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                     torch_version=str(torch.__version__), device='cpu', paid_spend_usd=0,
                                     wall_seconds=time.monotonic()-t, rows=rows), allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
