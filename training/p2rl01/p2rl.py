"""CPU-only P2RL-01 synthetic completion and contextual bandit proxy."""
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

P = 11
B = 32
ARMS = ('frozen', 'sft', 'rl', 'drift_rl', 'shuffle_rl', 'adaptive_rl')


def oracle(x):
    a, b, c, u, v = x.T
    z = torch.where(u == 0, a + b, a * b) % P
    return torch.where(v == 0, z + c, z * c) % P


def pools():
    triples = torch.cartesian_prod(*(torch.arange(P) for _ in range(3)))
    triples = triples[torch.randperm(len(triples), generator=torch.Generator().manual_seed(1729))]
    ops = torch.cartesian_prod(torch.arange(2), torch.arange(2))
    return {name: torch.cat((triples[a:b].repeat_interleave(4, 0), ops.repeat(b-a, 1)), 1)
            for name, a, b in [('pre', 0, 384), ('sft', 384, 512), ('rl', 512, 896),
                               ('dev', 896, 1024), ('confirm', 1024, 1331)]}


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(P+2, 12)
        self.init = nn.Linear(60, 48)
        self.cell = nn.GRUCell(60, 48)
        self.head = nn.Linear(48, P)

    def forward(self, x, depth=2, adaptive=False):
        e = self.emb(torch.cat((x[:, :3], x[:, 3:]+P), 1)).flatten(1)
        h0 = self.init(e).tanh()
        h1 = self.cell(e, h0)
        h = h1
        if adaptive:
            if len(x) % 2:
                raise ValueError('even batch required')
            with torch.no_grad():
                p = self.head(h1).softmax(-1)
                ent = -(p * p.clamp_min(1e-12).log()).sum(-1)
                i = ent.argsort(descending=True, stable=True)[:len(x)//2]
            h = h1.index_copy(0, i, self.cell(e[i], self.cell(e[i], h1[i])))
        else:
            for _ in range(depth-1):
                h = self.cell(e, h)
        return self.head(h), (1-F.cosine_similarity(h0, h1)).detach()


def fit(model, opt, x, arm, rng, shuffle_rng):
    opt.zero_grad()
    logits, drift = model(x, adaptive=arm == 'adaptive_rl')
    y = oracle(x)
    if arm == 'sft':
        loss = F.cross_entropy(logits, y)
    else:
        logp = logits.log_softmax(-1)
        a = torch.multinomial(logp.detach().exp(), 4, replacement=True, generator=rng)
        r = (a == y[:, None]).float()
        adv = r - (r.sum(1, keepdim=True)-r)/3
        loss = -(logp.gather(1, a)*adv).mean(1)
        if arm in ('drift_rl', 'shuffle_rl'):
            w = .5 + drift/drift.mean().clamp_min(1e-8)
            w = w/w.mean()
            if arm == 'shuffle_rl':
                w = w[torch.randperm(len(w), generator=shuffle_rng)]
            loss = loss*w
        loss = loss.mean()
    loss.backward()
    opt.step()


@torch.no_grad()
def probs(model, x, depth):
    return torch.cat([model(b, depth=2 if depth == 'adaptive' else depth,
                            adaptive=depth == 'adaptive')[0].softmax(-1) for b in x.split(B)])


def metrics(p, base, y):
    q = p.gather(1, y[:, None]).flatten()
    prior = base.gather(1, y[:, None])
    correct = p.argmax(1) == y
    tail = (base > prior).sum(1) >= 8
    old = base.argmax(1, keepdim=True)
    wrong = old.flatten() != y
    gain = (p.gather(1, old)-base.gather(1, old)).flatten() > .05
    return dict(n=len(y), pass1=float(correct.float().mean()),
                expected_pass16=float((1-(1-q)**16).mean()), nll=float(-q.clamp_min(1e-12).log().mean()),
                tail_n=int(tail.sum()), tail_recovered=int((tail & correct).sum()),
                wrong_n=int(wrong.sum()), wrong_amplified=int((wrong & gain).sum()))


def generator(seed):
    return torch.Generator().manual_seed(seed)


def run(seed, smoke):
    torch.manual_seed(seed)
    data = pools()
    exposures = (0, 4, 16) if smoke else (0, 16, 64)
    steps = (0, 2, 8) if smoke else (0, 8, 32, 128)
    model = Policy()
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    pre_rng = generator(seed+1000)
    snapshots = {}
    for s in range(max(exposures)+1):
        if s in exposures:
            snapshots[s] = copy.deepcopy(model.state_dict())
        if s < max(exposures):
            x = data['pre'][torch.randint(len(data['pre']), (B,), generator=pre_rng)]
            fit(model, opt, x, 'sft', None, None)
    rows = []
    split = 'dev' if smoke else 'confirm'
    xeval = data[split]
    y = oracle(xeval)
    for pre, state in snapshots.items():
        model.load_state_dict(state)
        p = probs(model, data['dev'], 2)
        nll = metrics(p, p, oracle(data['dev']))['nll']
        opt = torch.optim.AdamW(model.parameters(), lr=.003)
        g = generator(seed+2000)
        for _ in range(4 if smoke else 16):
            x = data['sft'][torch.randint(len(data['sft']), (B,), generator=g)]
            fit(model, opt, x, 'sft', None, None)
        sft = copy.deepcopy(model.state_dict())
        base = {d: probs(model, xeval, d) for d in (1, 2, 3, 'adaptive')}
        for arm in ARMS:
            model.load_state_dict(sft)
            opt = torch.optim.AdamW(model.parameters(), lr=.003)
            g, a, sh = (generator(seed+k) for k in (3000, 4000, 5000))
            for step in range(max(steps)+1):
                if step in steps:
                    for d in ((1, 2, 3, 'adaptive') if arm == 'adaptive_rl' else (1, 2, 3)):
                        rows.append(dict(seed=seed, pre_updates=pre, pre_positions=pre*B, pre_dev_nll=nll,
                                         arm=arm, step=step, depth=d, split=split,
                                         train_cell_calls=0 if arm == 'frozen' else step*B*2,
                                         **metrics(probs(model, xeval, d), base[d], y)))
                if step < max(steps) and arm != 'frozen':
                    x = data['rl'][torch.randint(len(data['rl']), (B,), generator=g)]
                    fit(model, opt, x, arm, a, sh)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--seeds', type=int, default=4)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.seeds <= 16:
        parser.error('seeds must be in [1,16]')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t = time.monotonic()
    rows = [r for seed in range(args.seeds) for r in run(seed, args.smoke)]
    payload = dict(schema='p2rl01-v1', device='cpu', smoke=args.smoke,
                   source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   torch_version=str(torch.__version__), paid_spend_usd=0,
                   wall_seconds=time.monotonic()-t, rows=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, allow_nan=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
