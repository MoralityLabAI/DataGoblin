"""Synthetic sparse dictionary and counterfactual-ablation optimizer pilot."""
import argparse
import itertools
import json
import math
import statistics

import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F

D, K, H, TOP, BATCH, STEPS = 32, 24, 48, 3, 128, 128
DEV = (5101, 5107)
CONF = (5209, 5227, 5231)
FITS = (6101, 6113)
ARMS = ('adamw', 'native', 'inc_fp16', 'default_fp16')
MATCH = 'matched'
GRID = (.001, .003, .01, .03)
FAST = (3.4445, -4.775, 2.0315)
DEFAULT = ((4.0848, -6.8946, 2.9270), (3.9505, -6.3029, 2.6377),
           (3.7418, -5.5913, 2.3037), (2.8769, -3.1427, 1.2046),
           (2.8366, -3.0525, 1.2012))


def direction(g, arm):
    coeffs = DEFAULT if arm == 'default_fp16' else (FAST,)*5
    if arm == 'native':
        x = g.bfloat16()
        x = x/x.norm().clamp_min(1e-7)
    else:
        n = g.norm()
        x = (g/(n+1e-8 if arm == 'default_fp16' else n.clamp_min(1e-7))).half()
    tall = x.shape[0] > x.shape[1]
    if tall:
        x = x.T
    for a, b, c in coeffs:
        gram = x@x.T
        poly = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.addmm(x, poly, x, beta=a)
    return (x.T if tall else x).float()


def rms_match(g):
    x = direction(g, 'default_fp16')
    target = direction(g, 'native').square().mean().sqrt()
    norm = x.square().mean().sqrt()
    if norm == 0:
        assert target == 0
        return x
    y = x*(target/norm)
    torch.testing.assert_close(y.square().mean().sqrt(), target, rtol=2e-6, atol=1e-10)
    return y


def dictionary(world):
    gen = torch.Generator().manual_seed(world)
    q = torch.linalg.qr(torch.randn(D, K, generator=gen)).Q
    # Mildly correlated true atoms, including nuisance correlations.
    a = q + .25*torch.roll(q, 1, dims=1)
    return F.normalize(a, dim=0)


def sample(a, seed, n):
    gen = torch.Generator().manual_seed(seed)
    weights = torch.logspace(0, -1.2, K)
    support = torch.multinomial(weights.expand(n, -1), TOP, replacement=False, generator=gen)
    values = .4+1.6*torch.rand(n, TOP, generator=gen)
    z = torch.zeros(n, K).scatter_(1, support, values)
    x = z@a.T+.03*torch.randn(n, D, generator=gen)
    return x, z


class SAE(nn.Module):
    def __init__(self, seed):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        dec = F.normalize(torch.randn(D, H, generator=gen), dim=0)
        self.dec = nn.Parameter(dec)
        self.enc = nn.Parameter(dec.T.contiguous().clone())
        self.bias = nn.Parameter(torch.zeros(H))

    def encode(self, x):
        v, i = F.linear(x, self.enc, self.bias).topk(TOP, dim=-1)
        return torch.zeros(x.shape[0], H).scatter_(1, i, v.relu())

    def forward(self, x):
        return self.encode(x)@self.dec.T


def assignment(a, d):
    cosine = a.T@F.normalize(d, dim=0)
    row, col = linear_sum_assignment(-cosine.detach().numpy())
    assert list(row) == list(range(K)) and len(set(col)) == K
    return torch.tensor(col)


@torch.no_grad()
def evaluate(model, a, x, true):
    z = model.encode(x)
    recon = z@model.dec.T
    idx = assignment(a, model.dec)
    learned = model.dec[:, idx]
    delta = true[:, :2]@a[:, :2].T
    predicted = z[:, idx[:2]]@learned[:, :2].T
    active = true[:, :2].sum(-1)>0
    # A frozen synthetic downstream linear readout with unit weight on target latents.
    w = torch.linalg.pinv(a.T)@torch.tensor([1., 1.]+[0.]*(K-2))
    gold = delta[active]@w
    effect = predicted[active]@w
    # Matched-norm, fixed control direction from two other assigned atoms.
    control = F.normalize(learned[:, 2]+learned[:, 3], dim=0)
    sham = predicted[active].norm(dim=-1)*(control@w)
    q1 = torch.linalg.qr(a[:, :2]).Q
    q2 = torch.linalg.qr(learned[:, :2]).Q
    return dict(nmse=float((recon-x).square().sum()/x.square().sum()),
                l0=float((z>0).sum(-1).float().mean()),
                dead=float((z.count_nonzero(dim=0)==0).float().mean()),
                atom_cos=float((a*learned).sum(0).mean()),
                target_overlap=float((q1.T@q2).square().sum()/2),
                ablation_error=float((predicted[active]-delta[active]).norm()/delta[active].norm()),
                readout_error=float((effect-gold).abs().sum()/gold.abs().sum()),
                effect_ratio=float(effect.mean()/gold.mean()),
                sham_ratio=float(sham.mean()/gold.mean()),
                false_ablation=float(predicted[~active].norm()/delta[active].norm()),
                target_count=int(active.sum()))


def fit(world, seed, arm, lr):
    a = dictionary(world)
    x, _ = sample(a, world*100+1, STEPS*BATCH)
    test, true = sample(a, world*100+2, 2048)
    model = SAE(seed)
    matrices = (model.enc, model.dec)
    mom = [torch.zeros_like(p) for p in matrices]
    opt = torch.optim.AdamW([{'params': [model.bias], 'lr': .003},
                             {'params': matrices, 'lr': lr}] if arm == 'adamw' else
                            [{'params': [model.bias], 'lr': .003}],
                            betas=(.9,.95), weight_decay=0., foreach=False)
    for step, b in enumerate(x.split(BATCH), 1):
        model.zero_grad(set_to_none=True)
        F.mse_loss(model(b), b).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if arm != 'adamw':
            with torch.no_grad():
                for p, m in zip(matrices, mom, strict=True):
                    m.lerp_(p.grad, .05)
                    g = p.grad.lerp(m, .95)
                    u = rms_match(g) if arm == MATCH else direction(g, arm)
                    p.add_(u, alpha=-lr*.2*math.sqrt(max(p.shape)))
        opt.step()
        with torch.no_grad():
            model.dec.copy_(F.normalize(model.dec, dim=0))
            assert all(torch.isfinite(p).all() for p in model.parameters())
        if step == 40:
            early = evaluate(model, a, test, true)
    return dict(early=early, final=evaluate(model, a, test, true)), model.dec.detach().clone()


def select(rows):
    expected = set(itertools.product(DEV, (FITS[0],), ARMS, GRID))
    keyed = {(r['world'],r['seed'],r['arm'],r['lr']):r['final']['nmse'] for r in rows}
    if len(rows)!=len(expected) or set(keyed)!=expected or not all(math.isfinite(v) for v in keyed.values()):
        raise ValueError('development inventory')
    scores = {a:{lr:statistics.mean(keyed[w,FITS[0],a,lr] for w in DEV) for lr in GRID} for a in ARMS}
    return {a:min(GRID,key=lambda lr:(scores[a][lr],lr)) for a in ARMS}, scores


def run(phase, frozen=None):
    rows, stability = [], []
    worlds, seeds = (DEV,(FITS[0],)) if phase=='dev' else (CONF,FITS)
    configs = list(itertools.product(ARMS,GRID)) if phase=='dev' else list(frozen.items())+[(MATCH,frozen['native'])]
    for world in worlds:
        for arm,lr in configs:
            ds=[]
            for seed in seeds:
                metrics, dec = fit(world,seed,arm,lr)
                rows.append(dict(world=world,seed=seed,arm=arm,lr=lr,**metrics))
                ds.append(dec)
            if phase=='confirm':
                cos = ds[0].T@ds[1]
                i,j=linear_sum_assignment(-cos.numpy())
                stability.append(dict(world=world,arm=arm,cos=float(cos[i,j].mean())))
    return rows, stability


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--phase',choices=('dev','confirm'),required=True)
    p.add_argument('--dev-json')
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.phase=='dev':
        rows,_=run('dev')
        picked,scores=select(rows)
        print(json.dumps(dict(rows=rows,picked=picked,scores=scores),allow_nan=False))
    else:
        with open(args.dev_json,encoding='utf-8') as f:
            picked,_=select(json.load(f)['rows'])
        rows,stability=run('confirm',picked)
        print(json.dumps(dict(rows=rows,stability=stability,picked=picked),allow_nan=False))


if __name__=='__main__':
    main()
