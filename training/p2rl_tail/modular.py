"""P2RL-08: transfer retained-skill repair to a 75-transition machine."""
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from training.p2rl_tail.campaign import gen

P, N, Q = 5, 75, 384
ARMS = ('replay', 'guarded_replay', 'anchored_replay', 'anchored_guard', 'guarded_ce')


def table(ids):
    a, b, op = ids//15, (ids//3)%5, ids%3
    x = torch.cat((F.one_hot(a, P), F.one_hot(b, P), F.one_hot(op, 3)), 1).float()
    y = torch.where(op == 0, a+b, torch.where(op == 1, a*b, a-b))%P
    return x, y


class Machine(nn.Module):
    def __init__(self):
        super().__init__()
        self.init = nn.Linear(13, 32)
        self.cell = nn.GRUCell(13, 32)
        self.head = nn.Linear(32, P)

    def forward(self, x):
        h = self.init(x).tanh()
        for _ in range(2):
            h = self.cell(x, h)
        return self.head(h)


@torch.no_grad()
def probe(model):
    x, y = table(torch.arange(N))
    logits = model(x)
    correct = logits.gather(1, y[:, None]).flatten()
    wrong = logits.masked_fill(F.one_hot(y, P).bool(), -torch.inf).max(1).values
    return logits.softmax(1).gather(1, y[:, None]).flatten(), correct > wrong


@torch.no_grad()
def traces(model, seed, length=32, roots=256):
    g = gen(seed+600000+length)
    a = torch.randint(P, (roots,), generator=g)
    b = torch.randint(P, (roots, length), generator=g)
    ops = torch.randint(3, (roots, length), generator=g)
    pred, oracle = a, a
    exact = torch.ones(roots, dtype=torch.bool)
    for t in range(length):
        x, _ = table(pred*15+b[:, t]*3+ops[:, t])
        pred = model(x).argmax(1)
        _, oracle = table(oracle*15+b[:, t]*3+ops[:, t])
        exact &= pred.eq(oracle)
    return exact.int().tolist()


def pretrain(seed):
    torch.manual_seed(seed+300)
    m = Machine()
    opt = torch.optim.AdamW(m.parameters(), lr=.005)
    g = gen(seed+12000)
    # Fixed omitted table entries shared across arms, chosen before training.
    ids = torch.randperm(N, generator=g)
    omit, train = ids[:10], ids[10:]
    for _ in range(256):
        ix = train[torch.randint(len(train), (64,), generator=g)]
        x, y = table(ix)
        opt.zero_grad()
        F.cross_entropy(m(x), y).backward()
        opt.step()
    return m, omit.tolist()


def candidate(model, opt, arm, g, a, protected):
    p, _ = probe(model)
    target = int(p.argmin())
    ids = torch.cat((torch.full((Q//2,), target), torch.randint(N, (Q-Q//2,), generator=g)))
    x, y = table(ids)
    xx, yy = table(torch.arange(N))
    opt.zero_grad()
    logits = model(x)
    lp = logits.log_softmax(1)
    q = .8*lp.detach().exp()+.2/P
    acts = torch.multinomial(q, 1, generator=a).flatten()
    good = acts.eq(y).float()
    loss = F.cross_entropy(logits, y) if arm == 'guarded_ce' else -(lp.gather(1, acts[:, None]).flatten()*good).mean()
    anchor = F.cross_entropy(model(xx), yy, reduction='none')
    weight = .5 if arm in ('anchored_replay', 'anchored_guard') else 0.0
    loss = loss + weight*(anchor*protected).sum()/protected.sum().clamp_min(1)
    loss.backward()
    opt.step()
    _, ok = probe(model)
    return ok, bool(ok[protected].all())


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
            accepted = rejected = regressions = 0
            g, a = gen(seed+13000), gen(seed+14000)
            for step in range(129):
                if step in (0, 32, 64, 128):
                    p, ok = probe(model)
                    rows.append(dict(seed=seed, arm=arm, step=step, table_correct=int(ok.sum()),
                                     omitted=omitted, omitted_correct=int(ok[omitted].sum()),
                                     initial_protected=int(initial.sum()), retained=int((initial & ok).sum()),
                                     gate_probs=p.tolist(), accepted=accepted, rejected=rejected,
                                     regressions=regressions, first_solve=first_solve,
                                     trace32=traces(model, seed)))
                if step == 128 or first_solve is not None:
                    continue
                old = copy.deepcopy(model.state_dict())
                old_opt = copy.deepcopy(opt.state_dict())
                ok, safe = candidate(model, opt, arm, g, a, protected)
                if not safe and arm in ('guarded_replay', 'anchored_guard', 'guarded_ce'):
                    model.load_state_dict(old)
                    opt.load_state_dict(old_opt)
                    rejected += 1
                else:
                    protected |= ok
                    accepted += 1
                    regressions += int(not safe)
                if bool(probe(model)[1].all()):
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
    rows = run(range(16, 16+a.seeds))
    a.out.write_text(json.dumps(dict(stage=8, device='cpu', paid_spend_usd=0, wall_seconds=time.monotonic()-t,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), torch_version=str(torch.__version__),
        dependency_sha256=hashlib.sha256(Path(__file__).with_name('campaign.py').read_bytes()).hexdigest(),
        rows=rows), allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
