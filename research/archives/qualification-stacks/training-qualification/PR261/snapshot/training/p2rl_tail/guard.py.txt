"""P2RL-07: transactional repair with previously verified gate preservation."""
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from training.p2rl_tail.campaign import B, K, dataset, evaluate, gen, truth_table
from training.p2rl_tail.repair import PART, gate_probs
from training.p2rl_tail.support import gate_batch, plateau

ARMS = ('replay', 'guarded_replay', 'anchored_replay', 'anchored_guard', 'guarded_ce')


def update(model, opt, arm, g, a, protected):
    before = gate_probs(model)
    target = int(before.argmin())
    roots = B*4
    ids = torch.cat((torch.full((roots//2,), target), torch.randint(12, (roots-roots//2,), generator=g)))
    x, y = gate_batch(ids.repeat_interleave(K))
    xx, yy = gate_batch(torch.arange(12))
    opt.zero_grad()
    logits = model(x)
    lp = logits.log_softmax(-1)
    q = .8*lp.detach().exp()+.1
    actions = (torch.rand(len(x), generator=a) >= q[:, 0]).long()
    good = actions.eq(y).float()
    loss = (F.cross_entropy(logits, y) if arm == 'guarded_ce'
            else -(lp.gather(1, actions[:, None]).flatten()*good).mean())
    anchor_logits = model(xx)
    anchor = F.cross_entropy(anchor_logits, yy, reduction='none')
    weight = .5 if arm in ('anchored_replay', 'anchored_guard') else 0.0
    loss = loss + weight*(anchor*protected).sum()/protected.sum().clamp_min(1)
    loss.backward()
    opt.step()
    after = gate_probs(model)
    # Ties count as unsafe regardless of argmax convention.
    safe = bool((after[protected] > .5).all())
    return after, safe


def run(seeds):
    rows = []
    tests = {n: dataset('confirm', n, PART+2) for n in (4, 32)}
    for seed in seeds:
        model = plateau(seed)
        init = copy.deepcopy(model.state_dict())
        for arm in ARMS:
            model.load_state_dict(init)
            opt = torch.optim.AdamW(model.parameters(), lr=.003)
            g, a = gen(seed+10000), gen(seed+11000)
            protected = gate_probs(model) > .5
            initial = protected.clone()
            rejected = accepted = 0
            first_solve = None
            regressions = 0
            for step in range(97):
                if step in (0, 16, 32, 64, 96):
                    p = gate_probs(model)
                    for n, data in tests.items():
                        rows.append(dict(seed=seed, arm=arm, step=step, length=n,
                                         truth12=truth_table(model), gate_probs=p.tolist(), rejected=rejected,
                                         accepted=accepted, first_solve=first_solve, regression_steps=regressions,
                                         initial_protected=int(initial.sum()), retained=int((initial & (p>.5)).sum()),
                                         **evaluate(model, data)))
                if step == 96 or first_solve is not None:
                    continue
                old_state = copy.deepcopy(model.state_dict())
                old_opt = copy.deepcopy(opt.state_dict())
                p, safe = update(model, opt, arm, g, a, protected)
                if not safe and arm in ('guarded_replay', 'anchored_guard', 'guarded_ce'):
                    model.load_state_dict(old_state)
                    opt.load_state_dict(old_opt)
                    rejected += 1
                else:
                    accepted += 1
                    regressions += int(not safe)
                    protected |= p > .5
                if bool((gate_probs(model) > .5).all()):
                    first_solve = step+1
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, choices=range(1, 9), default=8)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t = time.monotonic()
    rows = run(range(8, 8+args.seeds))
    args.out.write_text(json.dumps(dict(stage=7, device='cpu', paid_spend_usd=0, wall_seconds=time.monotonic()-t,
        torch_version=str(torch.__version__), source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        dependency_sha256={n: hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
                           for n in ('campaign.py', 'repair.py', 'support.py')}, rows=rows), allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
