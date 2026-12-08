"""SAE-MUON-03C: oracle observability and label-informed sampling."""
import argparse
import itertools
import json
import math
import statistics as stats
from pathlib import Path

import torch
from torch.nn import functional as F
from sae_muon03b import SAE, D, K, TOP, BATCH, STEPS, assignment, direction, readout

WORLDS = (8501, 8510, 8521, 8530)
RHOS = (.6, .9)
WEIGHTS = (.032, .16)
ARMS = {'adamw': .02, 'native': .03}
MODES = ('natural', 'enriched')
RARE = (34, 35)
N_TEST = 1024
N_RARE = 512


def dictionary(world, rho):
    rng = torch.Generator().manual_seed(world)
    a = F.normalize(torch.randn(D, K, generator=rng), dim=0)
    for j, i in ((34, 0), (35, 1)):
        r = a[:, j] - a[:, i]*(a[:, i] @ a[:, j])
        a[:, j] = rho*a[:, i] + math.sqrt(1-rho*rho)*F.normalize(r, dim=0)
    return a


def draws(a, weight, rng, n):
    weights = torch.logspace(0, -1.5, K)
    weights[list(RARE)] = weight
    support = torch.multinomial(weights.expand(n, -1), TOP, replacement=False, generator=rng)
    z = torch.zeros(n, K).scatter_(1, support, .4+1.6*torch.rand(n, TOP, generator=rng))
    return z@a.T+.03*torch.randn(n, D, generator=rng), z


def conditional(a, weight, seed, n):
    rng = torch.Generator().manual_seed(seed)
    xx, zz, count = [], [], 0
    for _ in range(512):
        x, z = draws(a, weight, rng, 4096)
        keep = z[:, list(RARE)].sum(1)>0
        xx.append(x[keep]); zz.append(z[keep]); count += int(keep.sum())
        if count >= n:
            return torch.cat(xx)[:n], torch.cat(zz)[:n]
    raise RuntimeError('conditional sampler exhausted')


def panels(a, weight, world):
    n = STEPS*BATCH
    nat, nz = draws(a, weight, torch.Generator().manual_seed(world*100+1), n)
    rx, rz = conditional(a, weight, world*100+2, n//4)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(world*100+3))
    enriched, ez = torch.cat((rx, nat[n//4:])), torch.cat((rz, nz[n//4:]))
    x, z = draws(a, weight, torch.Generator().manual_seed(world*100+4), N_TEST)
    rare_x, rare_z = conditional(a, weight, world*100+5, N_RARE)
    train = {'natural': (nat[perm], nz[perm]), 'enriched': (enriched[perm], ez[perm])}
    return train, (x, z), (rare_x, rare_z)


def oracle(a, x):
    """Enumerate all nonnegative LS interiors for supports of size <=3."""
    a, x = a.double(), x.double()
    dots = x@a
    norm2 = x.square().sum(1)
    best = norm2.clone()
    out = torch.zeros(x.shape[0], K, dtype=torch.float64)
    for size in (1, 2, 3):
        supports = torch.tensor(list(itertools.combinations(range(K), size)))
        atoms = a.T[supports]
        inv = torch.linalg.inv(atoms@atoms.mT)
        for lo in range(0, len(supports), 256):
            ix = supports[lo:lo+256]
            xy = dots[:, ix]
            coeff = torch.einsum('bsk,skj->bsj', xy, inv[lo:lo+256])
            score = norm2[:, None]-(xy*coeff).sum(-1)
            score.masked_fill_((coeff < 0).any(-1), float('inf'))
            val, arg = score.min(1)
            improve = val < best
            if bool(improve.any()):
                b = torch.where(improve)[0]
                out[b] = 0
                out[b[:, None], ix[arg[b]]] = coeff[b, arg[b]]
                best[b] = val[b]
    return out.float()


def known_support(a, x, z):
    indices = z.topk(TOP, dim=1).indices
    atoms = a.T[indices].double()
    coeff = torch.linalg.solve(atoms@atoms.mT, atoms@x.double().unsqueeze(-1)).squeeze(-1)
    return torch.zeros_like(z).scatter_(1, indices, coeff.clamp_min(0).float())


def measure(a, dec, enc, truth, x, recon, rare_enc, rare_truth):
    ids = list(RARE)
    target = truth[:, ids] > 0
    predicted = enc[:, ids] > 0
    tp = int((target & predicted).sum()); fp = int((~target & predicted).sum())
    fn = int((target & ~predicted).sum()); tn = int((~target & ~predicted).sum())
    active = rare_truth[:, ids]>0
    gold = rare_truth[:, ids]@a[:, ids].T
    delta = rare_enc[:, ids]@dec[:, ids].T
    read = readout(a, RARE)
    effect, true_effect = delta@read, gold@read
    return dict(nmse=float((recon-x).square().sum()/x.square().sum()),
                tp=tp, fp=fp, fn=fn, tn=tn,
                recall=tp/max(tp+fn, 1), precision=tp/max(tp+fp, 1), fpr=fp/max(fp+tn, 1),
                conditional_recall=float((active & (rare_enc[:, ids]>0)).sum()/active.sum()),
                ablation=float((delta-gold).norm()/gold.norm()),
                readout=float((effect-true_effect).abs().sum()/true_effect.abs().sum()),
                effect_ratio=float(effect.mean()/true_effect.mean()),
                amplitude_error=float((rare_enc[:, ids][active]-rare_truth[:, ids][active]).abs().sum()/rare_truth[:, ids][active].sum()))


def fit(a, train, test, rare, world, arm):
    model = SAE(world+10000)
    matrices = (model.enc, model.dec)
    mom = [torch.zeros_like(p) for p in matrices]
    lr = ARMS[arm]
    groups = [{'params': [model.bias], 'lr': .003}]
    if arm == 'adamw':
        groups.append({'params': matrices, 'lr': lr})
    opt = torch.optim.AdamW(groups, betas=(.9,.95), weight_decay=0., foreach=False)
    for b in train.split(BATCH):
        model.zero_grad(set_to_none=True)
        F.mse_loss(model(b), b).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if arm == 'native':
            with torch.no_grad():
                for p, m in zip(matrices, mom, strict=True):
                    m.lerp_(p.grad,.05)
                    p.add_(direction(p.grad.lerp(m,.95), arm), alpha=-lr*.2*math.sqrt(max(p.shape)))
        opt.step()
        with torch.no_grad():
            model.dec.copy_(F.normalize(model.dec, dim=0))
            assert all(torch.isfinite(p).all() for p in model.parameters())
    with torch.no_grad():
        x, truth = test
        rx, rz = rare
        idx = assignment(a, model.dec)
        e = model.encode(x)
        re = model.encode(rx)
        result = measure(a, model.dec[:, idx], e[:, idx], truth, x, e@model.dec.T, re[:, idx], rz)
        result['l0'] = float((e>0).sum(1).float().mean())
    return result


def run(world):
    for rho, weight in itertools.product(RHOS, WEIGHTS):
        a = dictionary(world, rho)
        train, test, rare = panels(a, weight, world)
        x, z = test; rx, rz = rare
        for kind, decoder in [('known_support', known_support), ('enumerated', oracle)]:
            if kind == 'known_support':
                enc, re = decoder(a,x,z), decoder(a,rx,rz)
            else:
                enc, re = decoder(a,x), decoder(a,rx)
            result = measure(a,a,enc,z,x,enc@a.T,re,rz)
            print(json.dumps(dict(world=world,rho=rho,weight=weight,arm=kind,mode='oracle',**result),allow_nan=False),flush=True)
        for arm, mode in itertools.product(ARMS, MODES):
            tx, tz = train[mode]
            result = fit(a,tx,test,rare,world,arm)
            print(json.dumps(dict(world=world,rho=rho,weight=weight,arm=arm,mode=mode,
                             exposure=float((tz[:,list(RARE)].sum(1)>0).float().mean()),**result),allow_nan=False),flush=True)


def summarize(rows):
    configs = list(itertools.product(ARMS,MODES))+[(a,'oracle') for a in ('known_support','enumerated')]
    expected = {(w,r,f,a,m) for w,r,f in itertools.product(WORLDS,RHOS,WEIGHTS) for a,m in configs}
    keyed = {(v['world'],v['rho'],v['weight'],v['arm'],v['mode']):v for v in rows}
    if len(rows)!=len(expected) or set(keyed)!=expected:
        raise ValueError('incomplete or duplicate inventory')
    def avg(rr):
        return {k:stats.mean(r[k] for r in rr) for k in ('nmse','conditional_recall','ablation','readout','effect_ratio','amplitude_error','fpr','precision','recall')}
    result = {'overall':{},'cells':{},'gates':{}}
    for a,m in configs:
        result['overall'][a+'/'+m] = avg([keyed[w,r,f,a,m] for w,r,f in itertools.product(WORLDS,RHOS,WEIGHTS)])
    for rho,weight in itertools.product(RHOS,WEIGHTS):
        result['cells'][f'{rho}/{weight}'] = {a+'/'+m:avg([keyed[w,rho,weight,a,m] for w in WORLDS]) for a,m in configs}
    for a in ARMS:
        n,e = (result['overall'][a+'/'+m] for m in MODES)
        wins = sum(stats.mean(keyed[w,r,f,a,'natural']['ablation']-keyed[w,r,f,a,'enriched']['ablation'] for r,f in itertools.product(RHOS,WEIGHTS))>0 for w in WORLDS)
        result['gates'][a] = dict(world_wins=wins,ablation_gain=n['ablation']-e['ablation'],recall_gain=e['conditional_recall']-n['conditional_recall'],nmse_ratio=e['nmse']/n['nmse'],fpr_gain=e['fpr']-n['fpr'],
                                 gate=wins>=3 and n['ablation']-e['ablation']>=.15 and e['conditional_recall']-n['conditional_recall']>=.2 and e['nmse']<=1.1*n['nmse'] and e['fpr']<=n['fpr']+.05)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--world',type=int,choices=WORLDS)
    p.add_argument('--summary',type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.summary:
        print(json.dumps(summarize([json.loads(l) for l in args.summary.read_text().splitlines()]),allow_nan=False,indent=2))
    elif args.world is not None:
        run(args.world)
    else:
        p.error('world or summary required')


if __name__ == '__main__':
    main()
