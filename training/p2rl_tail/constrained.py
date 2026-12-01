"""P2RL-09: adaptive margin protection and bounded transactional backtracking."""
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from training.p2rl_tail.campaign import gen
from training.p2rl_tail.modular import N, P, Q, pretrain, probe, table, traces

ARMS = ('anchor_guard', 'anchor_linesearch', 'margin_guard', 'margin_linesearch')
SCALES = (1.0, .5, .25, .125, .0625)


def update(model, opt, arm, g, a, protected):
    p, _ = probe(model)
    target = int(p.argmin())
    ids = torch.cat((torch.full((Q//2,), target), torch.randint(N, (Q-Q//2,), generator=g)))
    x, y = table(ids)
    xx, yy = table(torch.arange(N))
    opt.zero_grad()
    lp = model(x).log_softmax(1)
    q = .8*lp.detach().exp()+.2/P
    act = torch.multinomial(q, 1, generator=a).flatten()
    good = act.eq(y).float()
    loss = -(lp.gather(1, act[:, None]).flatten()*good).mean()
    logits = model(xx)
    ce = F.cross_entropy(logits, yy, reduction='none')
    loss = loss + .5*(ce*protected).sum()/protected.sum().clamp_min(1)
    if arm.startswith('margin'):
        yc = logits.gather(1, yy[:, None]).flatten()
        yw = logits.masked_fill(F.one_hot(yy, P).bool(), -torch.inf).max(1).values
        # Protect the weakest previously certified state, not only average retention.
        margin = yc-yw
        barrier = F.softplus((.5-margin[protected])*4)/4
        if len(barrier):
            loss = loss+barrier.max()
    loss.backward()
    opt.step()


def transaction(model, opt, arm, g, a, protected):
    old = copy.deepcopy(model.state_dict())
    old_opt = copy.deepcopy(opt.state_dict())
    update(model, opt, arm, g, a, protected)
    new = copy.deepcopy(model.state_dict())
    scales = SCALES if arm.endswith('linesearch') else (1.0,)
    for trial, scale in enumerate(scales, 1):
        if scale != 1:
            model.load_state_dict({k: old[k]+scale*(new[k]-old[k]) for k in old})
        _, ok = probe(model)
        if bool(ok[protected].all()):
            # AdamW moment updates are independent of learning rate; interpolating a
            # single parameter update corresponds to scaling that step's learning rate.
            return ok, scale, trial
    model.load_state_dict(old)
    opt.load_state_dict(old_opt)
    return probe(model)[1], 0.0, len(scales)


def run(seeds):
    rows = []
    for seed in seeds:
        model, omitted = pretrain(seed)
        state = copy.deepcopy(model.state_dict())
        for arm in ARMS:
            model.load_state_dict(state)
            opt = torch.optim.AdamW(model.parameters(), lr=.003)
            _, protected = probe(model)
            initial = protected.clone()
            first_solve = 0 if bool(initial.all()) else None
            g, a = gen(seed+13000), gen(seed+14000)
            accepted = rejected = fractional = checks = 0
            for step in range(129):
                if step in (0, 32, 64, 128):
                    p, ok = probe(model)
                    rows.append(dict(seed=seed, arm=arm, step=step, table_correct=int(ok.sum()),
                                     initial_protected=int(initial.sum()), retained=int((initial & ok).sum()),
                                     gate_probs=p.tolist(), accepted=accepted, rejected=rejected,
                                     fractional=fractional, guard_checks=checks, first_solve=first_solve,
                                     omitted_correct=int(ok[omitted].sum()), trace32=traces(model, seed)))
                if step == 128 or first_solve is not None:
                    continue
                ok, scale, trials = transaction(model, opt, arm, g, a, protected)
                checks += trials
                if scale:
                    accepted += 1
                    fractional += int(scale < 1)
                    protected |= ok
                else:
                    rejected += 1
                assert bool(ok[protected].all())
                if bool(ok.all()):
                    first_solve = step+1
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds', type=int, choices=range(1, 9), default=8)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t = time.monotonic()
    rows = run([16]+list(range(24, 24+a.seeds)))
    a.out.write_text(json.dumps(dict(stage=9, device='cpu', paid_spend_usd=0, wall_seconds=time.monotonic()-t,
        torch_version=str(torch.__version__), source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        dependency_sha256={n: hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
                           for n in ('campaign.py', 'modular.py')}, rows=rows), allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
