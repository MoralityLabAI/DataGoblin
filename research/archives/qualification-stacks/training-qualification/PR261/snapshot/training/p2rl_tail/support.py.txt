"""P2RL-06: action-support repair with verified local-transition queries."""
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from training.p2rl_tail.campaign import B, K, Policy, dataset, evaluate, gen, rl, sample, sft, truth_table
from training.p2rl_tail.repair import PART, gate_probs

ARMS = ('onpolicy', 'epsilon_is', 'verified_replay', 'shuffle_replay', 'oracle_ce')


def gate_batch(ids):
    prev, b, op = ids//6, (ids//3)%2, ids%3
    x = torch.cat((F.one_hot(prev, 2), F.one_hot(b, 2), F.one_hot(op, 3),
                   torch.zeros((len(ids), 19))), 1).float()
    y = torch.where(op == 0, prev & b, torch.where(op == 1, prev | b, prev ^ b))
    return x, y


def update(model, opt, arm, g, a, sh):
    # 96 root contexts x 4 actions = same local-action budget as one P2RL-05 update.
    roots = B*4
    gate = int(gate_probs(model).argmin())
    ids = torch.cat((torch.full((roots//2,), gate), torch.randint(12, (roots-roots//2,), generator=g)))
    x, y = gate_batch(ids.repeat_interleave(K))
    opt.zero_grad()
    logits = model(x)
    lp = logits.log_softmax(-1)
    p = lp.detach().exp()
    eps = 0.0 if arm == 'onpolicy' else .2
    q = (1-eps)*p+eps/2
    acts = (torch.rand(len(x), generator=a) >= q[:, 0]).long()
    good = acts.eq(y).float()
    pa = p.gather(1, acts[:, None]).flatten()
    qa = q.gather(1, acts[:, None]).flatten()
    # Exact conditional reward baseline. Privileged oracle probabilities are available for every query.
    baseline = p.gather(1, y[:, None]).flatten()
    selected = lp.gather(1, acts[:, None]).flatten()
    if arm in ('onpolicy', 'epsilon_is'):
        loss = -(selected*(good-baseline)*(pa/qa)).mean()
    elif arm == 'oracle_ce':
        loss = F.cross_entropy(logits, y)
    else:
        if arm == 'shuffle_replay':
            ix = torch.rand((roots, K), generator=sh).argsort(1)
            weights = good.reshape(roots, K).gather(1, ix).flatten()
        else:
            weights = good
        # Deliberately biased success-conditioned policy fitting. No importance correction.
        loss = -(selected*weights).mean()
    loss.backward()
    opt.step()
    mask = ids.repeat_interleave(K).eq(gate)
    return int(good[mask].sum()), int(mask.sum())


def plateau(seed):
    pre, post = (dataset(s, partition=PART) for s in ('pre', 'post'))
    torch.manual_seed(seed+200)
    m = Policy(True)
    opt = torch.optim.AdamW(m.parameters(), lr=.005)
    g = gen(seed+1100)
    for _ in range(16):
        sft(m, opt, sample(pre, g))
    opt = torch.optim.AdamW(m.parameters(), lr=.003)
    g = gen(seed+2100)
    for _ in range(4):
        sft(m, opt, sample(post, g))
    g, a, sh = (gen(seed+k) for k in (3100, 4100, 5100))
    opt = torch.optim.AdamW(m.parameters(), lr=.003)
    for _ in range(32):
        rl(m, opt, sample(post, g), 'prefix', a, sh)
    return m


def run(seeds):
    rows = []
    # New length samples; fresh motifs relative to each run are not globally disjoint across stages.
    tests = {n: dataset('confirm', n, PART+1) for n in (4, 32)}
    for seed in seeds:
        model = plateau(seed)
        state = copy.deepcopy(model.state_dict())
        for arm in ARMS:
            model.load_state_dict(state)
            opt = torch.optim.AdamW(model.parameters(), lr=.003)
            g, a, sh = (gen(seed+k) for k in (7000, 8000, 9000))
            successes, queries = 0, 0
            for step in range(49):
                if step in (0, 8, 16, 32, 48):
                    p = gate_probs(model)
                    for n, data in tests.items():
                        rows.append(dict(seed=seed, arm=arm, step=step, length=n, truth12=truth_table(model),
                                         gate_probs=p.tolist(), xor11_prob=float(p[11]),
                                         targeted_successes=successes, targeted_queries=queries,
                                         cell_calls=step*B*K*4*2, **evaluate(model, data)))
                if step < 48:
                    s, q = update(model, opt, arm, g, a, sh)
                    successes += s
                    queries += q
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds', type=int, choices=range(1, 9), default=8)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t = time.monotonic()
    rows = run(range(a.seeds))
    a.out.write_text(json.dumps(dict(stage=6, device='cpu', paid_spend_usd=0, wall_seconds=time.monotonic()-t,
        torch_version=str(torch.__version__), source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        dependency_sha256={n: hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
                           for n in ('campaign.py', 'repair.py')}, rows=rows), allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
