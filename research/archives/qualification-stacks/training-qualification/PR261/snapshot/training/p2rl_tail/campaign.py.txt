"""P2RL-03/04: CPU structural transfer and verified reward shaping."""
import argparse
import copy
import hashlib
import itertools
import json
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

B, K = 24, 4
LENGTHS = (4, 8, 16, 32)
EXPOSURES = (0, 4, 16, 64)
ARMS = ('terminal', 'prefix', 'prefix_shuffle', 'sft')


def gen(seed):
    return torch.Generator().manual_seed(seed)


def motifs(seed):
    m = list(itertools.product(range(3), repeat=4))
    random.Random(seed).shuffle(m)
    return {name: m[a:b] for name, a, b in [('pre', 0, 32), ('post', 32, 56),
                                             ('dev', 56, 68), ('confirm', 68, 81)]}


def oracle(bits, ops):
    v = bits[:, 0]
    ys = []
    for i in range(ops.shape[1]):
        b, op = bits[:, i+1], ops[:, i]
        v = torch.where(op == 0, v & b, torch.where(op == 1, v | b, v ^ b))
        ys.append(v)
    return torch.stack(ys, 1)


def dataset(split, length=4, partition=260716098):
    ms = motifs(partition)['post' if split == 'iid' else split]
    if length == 4:
        ids = list(range(32))
        random.Random(21229).shuffle(ids)
        ids = ids[24:] if split == 'iid' else ids[:24] if split in ('pre', 'post') else ids
        bits = torch.tensor([[(i >> j) & 1 for j in range(5)] for _ in ms for i in ids])
        ops = torch.tensor([m for m in ms for _ in ids])
    else:
        g = gen(partition+length+100*('pre', 'post', 'iid', 'dev', 'confirm').index(split))
        ops = torch.tensor(ms).repeat_interleave(16, 0)
        ops = torch.cat((ops, torch.randint(3, (len(ops), length-4), generator=g)), 1)
        bits = torch.randint(2, (len(ops), length+1), generator=g)
    return bits, ops, oracle(bits, ops)


def sample(data, rng):
    ix = torch.randint(len(data[0]), (B,), generator=rng)
    return tuple(x[ix] for x in data)


class Policy(nn.Module):
    def __init__(self, local):
        super().__init__()
        self.local = local
        self.init = nn.Linear(26, 24)
        self.cell = nn.GRUCell(26, 24)
        self.head = nn.Linear(24, 2)

    def features(self, bits, ops, prev, stage):
        local = torch.cat((F.one_hot(prev, 2), F.one_hot(bits[:, stage+1], 2),
                           F.one_hot(ops[:, stage], 3)), 1).float()
        if self.local:
            extra = local.new_zeros((len(bits), 19))
        else:
            extra = torch.cat((bits[:, :5], F.one_hot(ops[:, :4], 3).flatten(1),
                               F.one_hot(torch.full((len(bits),), stage % 2), 2)), 1).float()
        return torch.cat((local, extra), 1)

    def forward(self, x, depth=2):
        h = self.init(x).tanh()
        for _ in range(depth):
            h = self.cell(x, h)
        return self.head(h)


def teacher(model, data, depth=2):
    bits, ops, y = data
    prev = torch.cat((bits[:, :1], y[:, :-1]), 1)
    x = torch.cat([model.features(bits, ops, prev[:, s], s) for s in range(ops.shape[1])])
    return model(x, depth).reshape(ops.shape[1], len(bits), 2).transpose(0, 1)


def rollout(model, data, rng=None, depth=2):
    bits, ops, _ = data
    prev = bits[:, 0]
    actions, lps = [], []
    for s in range(ops.shape[1]):
        lp = model(model.features(bits, ops, prev, s), depth).log_softmax(-1)
        a = lp.argmax(1) if rng is None else (torch.rand(len(bits), generator=rng) >= lp[:, 0].detach().exp()).long()
        actions.append(a)
        lps.append(lp.gather(1, a[:, None]).flatten())
        prev = a
    return torch.stack(actions, 1), torch.stack(lps, 1)


def sft(model, opt, data, depth=2, repeat=1):
    opt.zero_grad()
    d = tuple(x.repeat_interleave(repeat, 0) for x in data)
    logits = teacher(model, d, depth)
    loss = F.cross_entropy(logits.reshape(-1, 2), d[2].reshape(-1))
    loss.backward()
    opt.step()


def returns(good, arm, shuffle_rng):
    h = good.shape[1]
    prefix = good.float().cumprod(1)
    if arm == 'terminal':
        return prefix[:, -1:].expand(-1, h)
    if arm == 'prefix_shuffle':
        ix = torch.rand((len(good)//K, K), generator=shuffle_rng).argsort(1)
        prefix = prefix.reshape(-1, K, h).gather(1, ix[:, :, None].expand(-1, -1, h)).reshape(-1, h)
    return prefix.flip(1).cumsum(1).flip(1)/h


def rl(model, opt, data, arm, rng, shuffle_rng, depth=2):
    if arm == 'sft':
        sft(model, opt, data, depth, K)
        return
    opt.zero_grad()
    d = tuple(x.repeat_interleave(K, 0) for x in data)
    a, lp = rollout(model, d, rng, depth)
    r = returns(a.eq(d[2]), arm, shuffle_rng).reshape(-1, K, lp.shape[1])
    adv = (r-(r.sum(1, keepdim=True)-r)/(K-1)).reshape_as(lp)
    loss = -(lp*adv).sum(1).mean()
    loss.backward()
    opt.step()


@torch.no_grad()
def evaluate(model, d, depth=2):
    a, _ = rollout(model, d, depth=depth)
    y = d[2]
    ok = a.eq(y).all(1)
    logits = teacher(model, d, depth)
    q = logits.log_softmax(-1).gather(-1, y.unsqueeze(-1)).squeeze(-1).sum(1).exp()
    return dict(n=len(y), trace=float(ok.float().mean()), token=float(a.eq(y).float().mean()),
                teacher=float(logits.argmax(-1).eq(y).float().mean()),
                nll=float(F.cross_entropy(logits.reshape(-1, 2), y.reshape(-1))),
                pass16=float((1-(1-q)**16).mean()), exact=ok.int().tolist())


@torch.no_grad()
def truth_table(model, depth=2):
    x = torch.tensor(list(itertools.product(range(2), range(2), range(3))))
    prev, b, op = x.T
    feat = torch.cat((F.one_hot(prev, 2), F.one_hot(b, 2), F.one_hot(op, 3), torch.zeros((12, 19))), 1).float()
    y = torch.where(op == 0, prev & b, torch.where(op == 1, prev | b, prev ^ b))
    return int(model(feat, depth).argmax(1).eq(y).sum())


def stage03(seeds):
    rows = []
    for seed in seeds:
        for local in (False, True):
            torch.manual_seed(seed)
            m = Policy(local)
            opt = torch.optim.AdamW(m.parameters(), lr=.005)
            g = gen(seed+1000)
            train = dataset('post')
            for step in range(129):
                if step in (0, 16, 64, 128):
                    for split, lens in [('post', (4,)), ('iid', (4,)), ('dev', (4, 8)), ('confirm', LENGTHS)]:
                        for length in lens:
                            rows.append(dict(seed=seed, local=local, step=step, split=split, length=length,
                                             truth12=truth_table(m) if local else None,
                                             **evaluate(m, dataset(split, length))))
                if step < 128:
                    sft(m, opt, sample(train, g))
    return rows


def stage04(seeds):
    part = 260716099
    rows = []
    pre, post, dev = (dataset(s, partition=part) for s in ('pre', 'post', 'dev'))
    for seed in seeds:
        torch.manual_seed(seed+100)
        m = Policy(True)
        opt = torch.optim.AdamW(m.parameters(), lr=.005)
        g = gen(seed+1000)
        snapshots = {}
        for step in range(65):
            if step in EXPOSURES:
                snapshots[step] = copy.deepcopy(m.state_dict())
            if step < 64:
                sft(m, opt, sample(pre, g))
        for exposure, state in snapshots.items():
            m.load_state_dict(state)
            nll = evaluate(m, dev)['nll']
            opt = torch.optim.AdamW(m.parameters(), lr=.003)
            g = gen(seed+2000)
            for _ in range(4):
                sft(m, opt, sample(post, g))
            start = copy.deepcopy(m.state_dict())
            for arm in ARMS:
                m.load_state_dict(start)
                opt = torch.optim.AdamW(m.parameters(), lr=.003)
                g, a, sh = (gen(seed+k) for k in (3000, 4000, 5000))
                for step in range(33):
                    schedule = []
                    if step in (0, 8, 16, 32):
                        schedule.append(('dev', 4, 2))
                    if step in (0, 32):
                        schedule.extend(('confirm', n, d) for n, d in [(4, 1), (4, 2), (4, 3), (16, 2), (32, 2)])
                    for split, length, depth in schedule:
                        rows.append(dict(seed=seed, exposure=exposure, positions=exposure*B*4,
                                         pre_dev_nll=nll, arm=arm, step=step, split=split, length=length, depth=depth,
                                         truth12=truth_table(m, depth), cell_calls=step*B*K*4*2,
                                         **evaluate(m, dataset(split, length, part), depth)))
                    if step < 32:
                        rl(m, opt, sample(post, g), arm, a, sh)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', type=int, choices=[3, 4], required=True)
    p.add_argument('--seeds', type=int, choices=range(1, 9), default=8)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t = time.monotonic()
    rows = (stage03 if a.stage == 3 else stage04)(range(a.seeds))
    payload = dict(stage=a.stage, device='cpu', paid_spend_usd=0, seed_count=a.seeds,
                   source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   torch_version=str(torch.__version__), wall_seconds=time.monotonic()-t, rows=rows)
    a.out.write_text(json.dumps(payload, allow_nan=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
