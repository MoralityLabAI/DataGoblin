"""P2RL-05: target deficient transitions with equal action budgets."""
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from training.p2rl_tail.campaign import B, K, Policy, dataset, evaluate, gen, rl, rollout, sample, sft, truth_table

PART = 260716100
ARMS = ('uniform_prefix', 'target_prefix', 'shuffled_target', 'local_reward', 'target_sft')


def gate_ids(data):
    bits, ops, y = data
    prev = torch.cat((bits[:, :1], y[:, :-1]), 1)
    return prev*6+bits[:, 1:]*3+ops


@torch.no_grad()
def gate_probs(model):
    i = torch.arange(12)
    prev, b, op = i//6, (i//3)%2, i%3
    x = torch.cat((F.one_hot(prev, 2), F.one_hot(b, 2), F.one_hot(op, 3), torch.zeros((12, 19))), 1).float()
    y = torch.where(op == 0, prev & b, torch.where(op == 1, prev | b, prev ^ b))
    return model(x).softmax(1).gather(1, y[:, None]).flatten()


def targeted(data, ids, gate, rng):
    candidates = (ids == gate).any(1).nonzero().flatten()
    if not len(candidates):
        raise ValueError('gate missing from training pool')
    # Half of the batch preserves ordinary training coverage.
    ix = torch.cat((candidates[torch.randint(len(candidates), (B//2,), generator=rng)],
                    torch.randint(len(ids), (B-B//2,), generator=rng)))
    return tuple(x[ix] for x in data)


def local_reward(model, opt, data, rng):
    opt.zero_grad()
    d = tuple(x.repeat_interleave(K, 0) for x in data)
    a, lp = rollout(model, d, rng)
    bits, ops, _ = d
    prev = torch.cat((bits[:, :1], a[:, :-1]), 1)
    b = bits[:, 1:]
    correct = torch.where(ops == 0, prev & b, torch.where(ops == 1, prev | b, prev ^ b))
    r = a.eq(correct).float().reshape(-1, K, a.shape[1])
    adv = (r-(r.sum(1, keepdim=True)-r)/(K-1)).reshape_as(lp)
    loss = -(lp*adv).mean()
    loss.backward()
    opt.step()


def run(seeds):
    rows = []
    pre, post, dev = (dataset(s, partition=PART) for s in ('pre', 'post', 'dev'))
    ids = gate_ids(post)
    assert len(ids.unique()) == 12
    confirm = {n: dataset('confirm', n, PART) for n in (4, 32)}
    for seed in seeds:
        torch.manual_seed(seed+200)
        model = Policy(True)
        opt = torch.optim.AdamW(model.parameters(), lr=.005)
        g = gen(seed+1100)
        for _ in range(16):
            sft(model, opt, sample(pre, g))
        opt = torch.optim.AdamW(model.parameters(), lr=.003)
        g = gen(seed+2100)
        for _ in range(4):
            sft(model, opt, sample(post, g))
        g, a, sh = (gen(seed+k) for k in (3100, 4100, 5100))
        opt = torch.optim.AdamW(model.parameters(), lr=.003)
        for _ in range(32):
            rl(model, opt, sample(post, g), 'prefix', a, sh)
        state = copy.deepcopy(model.state_dict())
        for arm in ARMS:
            model.load_state_dict(state)
            opt = torch.optim.AdamW(model.parameters(), lr=.003)
            g, a, sh, sel = (gen(seed+k) for k in (3200, 4200, 5200, 6200))
            selected = []
            for step in range(49):
                if step in (0, 8, 16, 32, 48):
                    probs = gate_probs(model)
                    for split, n, d in [('dev', 4, dev)] + ([('confirm', n, d) for n, d in confirm.items()]
                                                              if step in (0, 48) else []):
                        rows.append(dict(seed=seed, arm=arm, step=step, split=split, length=n,
                                         gate_probs=probs.tolist(), truth12=truth_table(model),
                                         worst_gate=int(probs.argmin()), selected=selected.copy(),
                                         cell_calls=step*B*K*4*2, **evaluate(model, d)))
                if step == 48:
                    break
                if arm in ('target_prefix', 'target_sft', 'shuffled_target'):
                    gate = int(gate_probs(model).argmin())
                    if arm == 'shuffled_target':
                        gate = (gate+int(torch.randint(1, 12, (), generator=sel)))%12
                    selected.append(gate)
                    data = targeted(post, ids, gate, g)
                else:
                    data = sample(post, g)
                if arm == 'local_reward':
                    local_reward(model, opt, data, a)
                else:
                    rl(model, opt, data, 'sft' if arm == 'target_sft' else 'prefix', a, sh)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds', type=int, choices=range(1, 9), default=8)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t = time.monotonic()
    rows = run(range(args.seeds))
    args.out.write_text(json.dumps(dict(stage=5, device='cpu', paid_spend_usd=0,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        dependency_sha256=hashlib.sha256(Path(__file__).with_name('campaign.py').read_bytes()).hexdigest(),
        torch_version=str(torch.__version__), wall_seconds=time.monotonic()-t, rows=rows), allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
