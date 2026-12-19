"""03E: positive-cone coverage, exhaustive inference, and atom insertion."""
import argparse
import itertools
import json
import statistics as st
from pathlib import Path

import torch
from torch.nn import functional as F

from sae_muon03b import SAE, TOP, assignment, readout
from sae_muon03c import ARMS, RARE, conditional, dictionary, draws
from sae_muon03d import optimizer, pursuit, rng, train

WORLDS = (8713, 8720, 8731, 8740)
RHOS = (.6, .9)
MODES = ('original', 'random', 'planted')
KEYS = ('nmse', 'ablation', 'readout', 'pair_fpr', 'pair_recall', 'false_energy', 'l0')


class Cone:
    """Enumerate independent positive LS supports of sizes 1 through 3."""

    def __init__(self, d):
        self.d = d.double().contiguous()
        self.blocks = []
        self.skipped = 0
        self.total = 0
        for size in range(1, TOP+1):
            s = torch.tensor(list(itertools.combinations(range(d.shape[1]), size)))
            a = self.d.T[s]
            gram = a @ a.mT
            eig = torch.linalg.eigvalsh(gram)
            valid = eig[:, 0] > 1e-10*eig[:, -1]
            self.total += len(s)
            self.skipped += int((~valid).sum())
            self.blocks.append((s[valid], torch.linalg.inv(gram[valid])))

    def solve(self, x, ladder=False):
        x = x.double()
        dots = x @ self.d
        norm = x.square().sum(1)
        best = norm.clone()
        z = torch.zeros(len(x), self.d.shape[1], dtype=torch.float64)
        history = []
        for supports, inverse in self.blocks:
            for lo in range(0, len(supports), 512):
                s = supports[lo:lo+512]
                xy = dots[:, s]
                coef = torch.einsum('bsk,skj->bsj', xy, inverse[lo:lo+512])
                energy = norm[:, None]-(xy*coef).sum(-1)
                energy.masked_fill_((coef < 0).any(-1), float('inf'))
                val, arg = energy.min(1)
                ix = torch.where(val < best)[0]
                z[ix] = 0
                z[ix[:, None], s[arg[ix]]] = coef[ix, arg[ix]]
                best[ix] = val[ix]
            if ladder:
                history.append(z.clone())
        return history if ladder else z.float()


@torch.no_grad()
def coverage(d, a, solver):
    targets = a[:, list(RARE)].T.double()
    ladder = solver.solve(targets, ladder=True)
    errors = [((targets-z@d.double().T).norm(dim=1)/targets.norm(dim=1)).tolist() for z in ladder]
    union = torch.where(ladder[-1].count_nonzero(0)>0)[0]
    return errors, union


@torch.no_grad()
def evaluate(d, z, rz, x, truth, rtruth, ix, a):
    ids = list(RARE)
    inactive = truth[:, ids].sum(1)==0
    pred = z[:, ix]@d[:, ix].T
    rare_pred = rz[:, ix]@d[:, ix].T
    gold = rtruth[:, ids]@a[:, ids].T
    w = readout(a, RARE)
    return dict(nmse=float((x-z@d.T).square().sum()/x.square().sum()),
                ablation=float((rare_pred-gold).norm()/gold.norm()),
                readout=float(((rare_pred-gold)@w).abs().sum()/(gold@w).abs().sum()),
                pair_fpr=float((z[inactive][:, ix].sum(1)>0).float().mean()),
                pair_recall=float((rz[:, ix].sum(1)>0).float().mean()),
                false_energy=float(pred[inactive].square().sum(1).mean()/gold.square().sum(1).mean()),
                l0=float(z.count_nonzero(1).float().mean()))


def insertion(d, slots, a, world, mode):
    out = d.clone()
    if mode=='planted':
        out[:, slots] = a[:, list(RARE)]
    elif mode=='random':
        out[:, slots] = F.normalize(torch.randn(d.shape[0], 2, generator=rng(world, 9)), dim=0)
    elif mode!='original':
        raise ValueError(mode)
    return out


def run(world, rho, arm):
    a = dictionary(world, rho)
    tx, _ = draws(a, .032, rng(world, 1), 16384)
    cal, _ = draws(a, .032, rng(world, 2), 2048)
    x, truth = draws(a, .032, rng(world, 3), 256)
    rx, rtruth = conditional(a, .032, world*100+4, 128)
    model = SAE(world+30000)
    train(model, optimizer(model, arm), [torch.zeros_like(model.enc), torch.zeros_like(model.dec)], tx, arm)
    with torch.no_grad():
        orig = model.dec.detach().clone()
        e, re = model.encode(x), model.encode(rx)
        usage = model.encode(cal).count_nonzero(0)
        slots = torch.argsort(usage, stable=True)[:2]
        gold = rtruth[:, list(RARE)]@a[:, list(RARE)].T
        for mode in MODES:
            d = insertion(orig, slots, a, world, mode)
            solver = Cone(d)
            errors, union = coverage(d, a, solver)
            z = solver.solve(torch.cat((x, rx, rx-gold)))
            nz, rz, cf = z.split((len(x), len(rx), len(rx)))
            ix = assignment(a, d)[list(RARE)]
            metrics = {name:evaluate(d,nz,rz,x,truth,rtruth,indices,a)
                       for name,indices in [('exact',ix),('union',union),('slots',slots)]}
            if mode=='original':
                p, rp = pursuit(d,x,e), pursuit(d,rx,re)
                metrics['encoder'] = evaluate(d,e,re,x,truth,rtruth,ix,a)
                metrics['pursuit'] = evaluate(d,p,rp,x,truth,rtruth,ix,a)
                for xx,q,ref in ((x,nz,p),(rx,rz,rp)):
                    assert ((xx-q@d.T).square().sum(1) <= (xx-ref@d.T).square().sum(1)+2e-5).all()
            print(json.dumps(dict(world=world,rho=rho,arm=arm,mode=mode,metrics=metrics,
                                  cone_errors=errors,union_size=len(union),skipped=solver.skipped,
                                  total_supports=solver.total,slots=slots.tolist(),slot_usage=usage[slots].tolist(),
                                  paired_cf_error=float((((rz-cf)@d.T)-gold).norm()/gold.norm())),allow_nan=False),flush=True)
        solver = Cone(a)
        nz,rz = solver.solve(torch.cat((x,rx))).split((len(x),len(rx)))
        m = evaluate(a,nz,rz,x,truth,rtruth,torch.tensor(RARE),a)
        print(json.dumps(dict(world=world,rho=rho,arm=arm,mode='oracle',metrics={'exact':m},
                              skipped=solver.skipped,total_supports=solver.total),allow_nan=False),flush=True)


def summarize(rows):
    expected = set(itertools.product(WORLDS,RHOS,ARMS,(*MODES,'oracle')))
    keyed = {(r['world'],r['rho'],r['arm'],r['mode']):r for r in rows}
    if len(rows)!=len(expected) or set(keyed)!=expected:
        raise ValueError('invalid inventory')
    out = {}
    for arm in ARMS:
        result = {}
        for mode in (*MODES,'oracle'):
            rr = [keyed[w,r,arm,mode] for w,r in itertools.product(WORLDS,RHOS)]
            result[mode] = {k:{m:st.mean(v['metrics'][k][m] for v in rr) for m in KEYS} for k in rr[0]['metrics']}
            if mode!='oracle':
                result[mode]['coverage'] = [st.mean(e for v in rr for e in v['cone_errors'][i]) for i in range(TOP)]
                result[mode]['paired_cf_error'] = st.mean(v['paired_cf_error'] for v in rr)
        o,r,p = (result[m]['exact'] for m in MODES)
        def gain(w,rho):
            return keyed[w,rho,arm,'original']['metrics']['exact']['ablation']-keyed[w,rho,arm,'planted']['metrics']['exact']['ablation']
        wins = sum(st.mean(gain(w,rho) for rho in RHOS)>0 for w in WORLDS)
        by_rho = {str(rho):st.mean(gain(w,rho) for w in WORLDS) for rho in RHOS}
        gate = o['ablation']-p['ablation']>=.15 and r['ablation']-p['ablation']>=.15 and wins>=3 and p['nmse']<=1.1*o['nmse'] and p['pair_fpr']<=o['pair_fpr']+.05 and all(v>0 for v in by_rho.values())
        result['gate'] = dict(pass_gate=gate,gain_original=o['ablation']-p['ablation'],gain_random=r['ablation']-p['ablation'],world_wins=wins,by_rho=by_rho,nmse_ratio=p['nmse']/o['nmse'],fpr_change=p['pair_fpr']-o['pair_fpr'])
        out[arm]=result
    out['skipped_supports']=sum(r['skipped'] for r in rows)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--world',type=int,choices=WORLDS)
    p.add_argument('--summary',type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.summary:
        print(json.dumps(summarize([json.loads(l) for l in args.summary.read_text().splitlines()]),indent=2,allow_nan=False))
    elif args.world is not None:
        for rho,arm in itertools.product(RHOS,ARMS):
            run(args.world,rho,arm)
    else:
        p.error('world or summary required')


if __name__=='__main__':
    main()
