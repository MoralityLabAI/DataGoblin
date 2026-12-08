"""SAE-MUON-03B: overcomplete sparse recovery with rare causal features."""
import argparse
import itertools
import json
import math
import statistics as stats
from pathlib import Path

import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F

D, K, H, TOP, BATCH, STEPS = 24, 36, 72, 3, 128, 128
DEV = (7103, 7207, 7309)
CONF = (7411, 7517, 7603, 7723)
DEV_SEED = 8101
CONF_SEEDS = (8209, 8311)
ARMS = ('adamw', 'native', 'inc_fp16', 'default_fp16')
MATCH = 'matched'
GRID = (.003, .01, .02, .03, .06, .1, .18)
FAST = (3.4445, -4.775, 2.0315)
DEFAULT = ((4.0848, -6.8946, 2.9270), (3.9505, -6.3029, 2.6377),
           (3.7418, -5.5913, 2.3037), (2.8769, -3.1427, 1.2046),
           (2.8366, -3.0525, 1.2012))
PAIRS = {'common': (0, 1), 'rare': (34, 35)}


def direction(g, arm):
    coeffs = DEFAULT if arm == 'default_fp16' else (FAST,) * 5
    if arm == 'native':
        x = g.bfloat16()
        x = x / x.norm().clamp_min(1e-7)
    else:
        n = g.norm()
        x = (g / (n + 1e-8 if arm == 'default_fp16' else n.clamp_min(1e-7))).half()
    tall = x.shape[0] > x.shape[1]
    if tall:
        x = x.T
    for a, b, c in coeffs:
        gram = x @ x.T
        poly = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.addmm(x, poly, x, beta=a)
    return (x.T if tall else x).float()


def match(g):
    z = direction(g, 'default_fp16')
    target = direction(g, 'native').square().mean().sqrt()
    norm = z.square().mean().sqrt()
    if norm == 0:
        assert target == 0
        return z
    z = z * (target / norm)
    torch.testing.assert_close(z.square().mean().sqrt(), target, rtol=2e-6, atol=1e-10)
    return z


def dictionary(world):
    gen = torch.Generator().manual_seed(world)
    a = F.normalize(torch.randn(D, K, generator=gen), dim=0)
    rho = .75 if world % 2 else .60
    for j, i in ((34, 0), (35, 1), (12, 2), (13, 3)):
        r = a[:, j] - a[:, i] * (a[:, i] @ a[:, j])
        a[:, j] = rho * a[:, i] + math.sqrt(1-rho*rho) * F.normalize(r, dim=0)
    return a


def sample(a, seed, n):
    gen = torch.Generator().manual_seed(seed)
    weights = torch.logspace(0, -1.5, K)
    support = torch.multinomial(weights.expand(n, -1), TOP, replacement=False, generator=gen)
    values = .4 + 1.6 * torch.rand(n, TOP, generator=gen)
    z = torch.zeros(n, K).scatter_(1, support, values)
    return z @ a.T + .03 * torch.randn(n, D, generator=gen), z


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
        return self.encode(x) @ self.dec.T


def assignment(a, d):
    cosine = a.T @ F.normalize(d, dim=0)
    row, col = linear_sum_assignment(-cosine.detach().numpy())
    assert list(row) == list(range(K)) and len(set(col)) == K
    return torch.tensor(col)


def readout(a, pair):
    # Target-specific readout; nuisance effects are allowed in overcomplete space.
    t = a[:, list(pair)]
    return t @ torch.linalg.solve(t.T @ t, torch.ones(2))


@torch.no_grad()
def evaluate(model, a, x, true):
    z = model.encode(x)
    recon = z @ model.dec.T
    idx = assignment(a, model.dec)
    learned = model.dec[:, idx]
    pairs = {}
    for name, pair in PAIRS.items():
        cols = list(pair)
        delta = true[:, cols] @ a[:, cols].T
        pred = z[:, idx[cols]] @ learned[:, cols].T
        active = true[:, cols].sum(-1) > 0
        assert int(active.sum()) >= 20 and bool((~active).any())
        w = readout(a, pair)
        gold, effect = delta[active] @ w, pred[active] @ w
        q1 = torch.linalg.qr(a[:, cols]).Q
        q2 = torch.linalg.qr(learned[:, cols]).Q
        sham = pred[active].norm(dim=-1) * (F.normalize(learned[:, 4] + learned[:, 5], dim=0) @ w)
        pairs[name] = dict(count=int(active.sum()), ablation=float((pred[active]-delta[active]).norm()/delta[active].norm()),
                           readout=float((effect-gold).abs().sum()/gold.abs().sum()),
                           effect_ratio=float(effect.mean()/gold.mean()), sham_ratio=float(sham.mean()/gold.mean()),
                           false_ablation=float(pred[~active].norm()/delta[active].norm()),
                           overlap=float((q1.T @ q2).square().sum()/2),
                           cosine=float((a[:, cols]*learned[:, cols]).sum(0).mean()))
    return dict(nmse=float((recon-x).square().sum()/x.square().sum()),
                l0=float((z>0).sum(-1).float().mean()), dead=float((z.count_nonzero(dim=0)==0).float().mean()),
                cosine=float((a*learned).sum(0).mean()), pairs=pairs)


def spectral(g):
    s = torch.linalg.svdvals(g.double())
    if float(s[0]) == 0:
        return 0., 0.
    r = s / s[0]
    return float(r.square().sum()), float((r>1e-3).double().mean())


def fit(world, seed, arm, lr):
    a = dictionary(world)
    x, _ = sample(a, world*100+1, STEPS*BATCH)
    test, true = sample(a, world*100+2, 4096)
    model = SAE(seed)
    matrices = (model.enc, model.dec)
    mom = [torch.zeros_like(p) for p in matrices]
    opt = torch.optim.AdamW([{'params': [model.bias], 'lr': .003},
                             {'params': matrices, 'lr': lr}] if arm == 'adamw' else
                            [{'params': [model.bias], 'lr': .003}],
                            betas=(.9, .95), weight_decay=0., foreach=False)
    spectra, rms = [], []
    for step, b in enumerate(x.split(BATCH), 1):
        model.zero_grad(set_to_none=True)
        F.mse_loss(model(b), b).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if arm != 'adamw':
            with torch.no_grad():
                for site, (p, m) in enumerate(zip(matrices, mom, strict=True)):
                    m.lerp_(p.grad, .05)
                    g = p.grad.lerp(m, .95)
                    u = match(g) if arm == MATCH else direction(g, arm)
                    factor = lr*.2*math.sqrt(max(p.shape))
                    if step in (1, 64, STEPS):
                        sr, rf = spectral(g)
                        spectra.append(dict(step=step, site=site, stable_rank=sr, rank_fraction=rf))
                    rms.append(factor*float(u.square().mean().sqrt()))
                    p.add_(u, alpha=-factor)
        opt.step()
        with torch.no_grad():
            model.dec.copy_(F.normalize(model.dec, dim=0))
            assert all(torch.isfinite(p).all() for p in model.parameters())
    metrics = evaluate(model, a, test, true)
    metrics['spectra'] = spectra
    metrics['update_rms'] = stats.mean(rms) if rms else None
    return metrics, model.dec.detach().clone()


def select(rows):
    expected = set(itertools.product(DEV, ARMS, GRID))
    keyed = {(r['world'], r['arm'], r['lr']): r['metrics']['nmse'] for r in rows}
    if len(rows) != len(expected) or set(keyed) != expected or not all(math.isfinite(v) for v in keyed.values()):
        raise ValueError('invalid development inventory')
    scores = {a: {lr: stats.mean(keyed[w, a, lr] for w in DEV) for lr in GRID} for a in ARMS}
    picked = {a: min(GRID, key=lambda lr: (scores[a][lr], lr)) for a in ARMS}
    return dict(picked=picked, scores=scores, interior=all(v not in (GRID[0], GRID[-1]) for v in picked.values()))


def summarize(rows, frozen):
    configs = frozen['picked'] | {MATCH: frozen['picked']['native']}
    expected = {(w, s, a, lr) for w, s in itertools.product(CONF, CONF_SEEDS) for a, lr in configs.items()}
    keyed = {(r['world'], r['seed'], r['arm'], r['lr']): r['metrics'] for r in rows}
    if len(rows) != len(expected) or set(keyed) != expected:
        raise ValueError('invalid confirmation inventory')
    result = {}
    for a, lr in configs.items():
        rr = [keyed[w, s, a, lr] for w, s in itertools.product(CONF, CONF_SEEDS)]
        result[a] = {k: stats.mean(r[k] for r in rr) for k in ('nmse', 'l0', 'dead', 'cosine')}
        result[a]['pairs'] = {p: {k: stats.mean(r['pairs'][p][k] for r in rr) for k in rr[0]['pairs'][p]} for p in PAIRS}
        ss = [v for r in rr for v in r['spectra']]
        if ss:
            result[a]['spectra'] = {k: stats.mean(v[k] for v in ss) for k in ('stable_rank', 'rank_fraction')}
            result[a]['update_rms'] = stats.mean(r['update_rms'] for r in rr)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=('dev', 'select', 'confirm', 'summarize'), required=True)
    p.add_argument('--world', type=int)
    p.add_argument('--dev-rows', type=Path)
    p.add_argument('--confirm-rows', type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.phase != 'dev':
        frozen = select([json.loads(line) for line in args.dev_rows.read_text().splitlines()])
    if args.phase == 'select':
        print(json.dumps(frozen, allow_nan=False))
        return
    if args.phase == 'summarize':
        rows = [json.loads(line) for line in args.confirm_rows.read_text().splitlines()]
        print(json.dumps(summarize(rows, frozen), allow_nan=False))
        return
    if args.world not in (DEV if args.phase == 'dev' else CONF):
        p.error('world outside selected phase')
    configs = list(itertools.product(ARMS, GRID)) if args.phase == 'dev' else list(frozen['picked'].items()) + [(MATCH, frozen['picked']['native'])]
    seeds = (DEV_SEED,) if args.phase == 'dev' else CONF_SEEDS
    for arm, lr in configs:
        atoms = []
        for seed in seeds:
            metrics, dec = fit(args.world, seed, arm, lr)
            atoms.append(dec[:, assignment(dictionary(args.world), dec)])
            print(json.dumps(dict(world=args.world, seed=seed, arm=arm, lr=lr, metrics=metrics), allow_nan=False), flush=True)
        if len(atoms) == 2:
            stability = (atoms[0]*atoms[1]).sum(0)
            print(json.dumps(dict(world=args.world, arm=arm, matched_stability=float(stability.mean()),
                                  rare_stability=float(stability[list(PAIRS['rare'])].mean())), allow_nan=False), file=__import__('sys').stderr, flush=True)


if __name__ == '__main__':
    main()
