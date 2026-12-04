"""Bounded CPU development experiments PKM-05..14. No live model mutation."""
import argparse
import hashlib
import itertools
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from Agonist import pkm01, pkm_route

SEEDS = (41, 53, 67)


def acc(pred, gold):
    return float((pred == gold).float().mean())


def facts(seed):
    train, test = pkm01.world(seed)
    table = torch.arange(64).repeat(8, 1)
    for x, a, _, _, mid in train[train[:, 2] == 0]:
        table[a, x] = mid
    x, r = torch.meshgrid(torch.arange(64), torch.arange(8), indexing='ij')
    return table, torch.stack((x.flatten(), r.flatten(), table[r, x].flatten()), 1), test


def route(model, x, r, dense=False):
    q, s = model.query(torch.cat((model.entities(x), model.relations(r)), -1)).chunk(2, -1)
    left_logits, right_logits = q @ model.left.T, s @ model.right.T
    if dense:
        p = (left_logits.softmax(-1)[:, :, None] * right_logits.softmax(-1)[:, None, :]).flatten(1)
        return p @ model.values.weight, left_logits, right_logits, p.topk(model.top).indices, p.topk(model.top).values
    la, ia = left_logits.topk(model.top)
    lb, ib = right_logits.topk(model.top)
    v, j = (la[:, :, None] + lb[:, None, :]).flatten(1).topk(model.top)
    ids = (ia[:, :, None] * 8 + ib[:, None, :]).flatten(1).gather(1, j)
    w = v.softmax(-1)
    return (model.values(ids) * w[..., None]).sum(1), left_logits, right_logits, ids, w


def train_router(seed, arm, steps=300):
    torch.manual_seed(seed)
    _, data, test = facts(seed)
    model = pkm_route.Hop('cold', seed=seed)
    nn.init.zeros_(model.values.weight)
    opt = torch.optim.AdamW(model.parameters(), lr=.01)
    gen = torch.Generator().manual_seed(seed + 900)
    shuffled = torch.randperm(512, generator=gen)
    touched = set()
    start = time.process_time()
    for i in range(steps):
        x, r, y = data[torch.randint(len(data), (64,), generator=gen)].T
        pred, left_logits, right_logits, ids, _ = route(model, x, r, arm == 'soft_warmup' and i < steps // 3)
        loss = F.cross_entropy(pred, y)
        if arm in ('metadata', 'shuffled', 'anneal') and (arm != 'anneal' or i < steps // 2):
            a, b = x, r
            if arm == 'shuffled':
                addr = shuffled[x * 8 + r]
                a, b = addr // 8, addr % 8
            for z, labels in ((left_logits, a), (right_logits, b)):
                z = F.normalize(z, dim=-1)
                loss = loss + F.binary_cross_entropy_with_logits(5 * (z @ z.T), (labels[:, None] == labels).float())
        if arm == 'balance':
            for z in (left_logits, right_logits):
                p = z.softmax(-1).mean(0)
                loss = loss + .2 * (p * (p.clamp_min(1e-9).log() + np.log(len(p)))).sum()
        if arm == 'canonical':
            loss = loss + F.cross_entropy(left_logits, x) + F.cross_entropy(right_logits, r)
        opt.zero_grad()
        loss.backward()
        opt.step()
        touched.update(ids.detach().flatten().tolist())
    with torch.no_grad():
        x, a, b, y, _ = test.T
        p, _, _, _, _ = route(model, x, a)
        second = route(model, p.argmax(-1), b)[0]
        fp, _, _, fi, _ = route(model, data[:, 0], data[:, 1])
        hist = torch.bincount(fi.flatten(), minlength=512).float()
        prob = hist / hist.sum()
        entropy = float(-(prob * prob.clamp_min(1e-12).log()).sum())
    row = dict(seed=seed, arm=arm, steps=steps, fact=acc(fp.argmax(-1), data[:, 2]),
               composition=acc(second.argmax(-1), y), occupancy=int((hist > 0).sum()),
               train_top_rows=len(touched), effective_rows=float(np.exp(entropy)), cpu_s=time.process_time()-start)
    return model, row


@torch.no_grad()
def causal(model, seed):
    table, _, test = facts(seed)
    x, a, b, y, _ = test.T
    p, _, _, first_ids, _ = route(model, x, a)
    second, _, _, ids, w = route(model, p.argmax(-1), b)
    novel = ~(ids[:, :, None] == first_ids[:, None, :]).any(-1)
    mixed = novel.any(-1) & (~novel).any(-1)
    gen = torch.Generator().manual_seed(seed+81)
    replacements = model.values((ids + torch.randint(1, 512, ids.shape, generator=gen)) % 512)
    values = model.values(ids)
    chosen = torch.rand(ids.shape, generator=gen).argsort(-1).argsort(-1) < novel.sum(-1, keepdim=True)
    def intervene(mask):
        return (torch.where(mask[..., None], replacements, values)*w[..., None]).sum(1).argmax(-1)
    eligible = mixed & (second.argmax(-1) == y)
    def conditional(pred):
        return acc(pred[eligible], y[eligible]) if eligible.any() else None
    paths = {}
    for n in (1, 2, 3, 4):
        r = torch.randint(1, 8, (256, n), generator=gen)
        gold = torch.randint(64, (256,), generator=gen)
        pred = gold.clone()
        for j in range(n):
            gold = table[r[:, j], gold]
            pred = route(model, pred, r[:, j])[0].argmax(-1)
        paths[str(n)] = acc(pred, gold)
    return dict(seed=seed, clean=acc(second.argmax(-1), y), novel_fraction=float(novel.float().mean()),
                mixed=int(mixed.sum()), eligible=int(eligible.sum()), novel_all=acc(intervene(novel), y),
                random_all=acc(intervene(chosen), y), novel_mixed_success=conditional(intervene(novel)),
                random_mixed_success=conditional(intervene(chosen)), novel_mass=float((w*novel).sum(-1).mean()),
                random_mass=float((w*chosen).sum(-1).mean()), paths=paths)


def interference(seed, arm):
    torch.manual_seed(seed)
    _, a, _ = facts(seed)
    _, b, _ = facts(seed+999)
    gen = torch.Generator().manual_seed(seed+66)
    bank = nn.Embedding(1024 if arm == 'disjoint' else 512, 64)
    nn.init.zeros_(bank.weight)
    opt = torch.optim.AdamW(bank.parameters(), lr=.04)
    def ids(x, r, d):
        return x*8+r+(512*d if arm == 'disjoint' else 0)
    def fit(data, domain, replay=False):
        for _ in range(160):
            x, r, y = data[torch.randint(len(data), (64,), generator=gen)].T
            loss = F.cross_entropy(bank(ids(x, r, domain)), y)
            if replay:
                x, r, y = a[torch.randint(len(a), (64,), generator=gen)].T
                loss = (loss+F.cross_entropy(bank(ids(x, r, 0)), y))/2
            opt.zero_grad()
            loss.backward()
            opt.step()
    def score(data, domain):
        x, r, y = data.T
        return acc(bank(ids(x, r, domain)).argmax(-1), y)
    fit(a, 0)
    before = score(a, 0)
    fit(b, 1, arm == 'replay')
    return dict(seed=seed, arm=arm, before=before, old=score(a, 0), new=score(b, 1),
                bank_bytes=bank.weight.numel()*4, examples=160*64*(3 if arm == 'replay' else 2),
                optimizer_bytes=sum(v.numel()*v.element_size() for s in opt.state.values()
                                    for v in s.values() if torch.is_tensor(v)))


def scaling():
    rows = [pkm01.run('pkm', s, w, k, 4, p, 60, 64, 'ordered', 1.0)
            for s, w, k, p in itertools.product(SEEDS[:2], (16, 32), (8, 16), (2, 4))]
    held = (32, 16, 4)
    def features(r):
        return [1, np.log(r['width']), np.log(r['keys']**2*r['width']), np.log(r['passes'])]
    fit = [r for r in rows if (r['width'], r['keys'], r['passes']) != held]
    test = [r for r in rows if (r['width'], r['keys'], r['passes']) == held]
    coef = np.linalg.lstsq([features(r) for r in fit], np.log([r['test_loss'] for r in fit]), rcond=None)[0]
    return dict(rows=rows, held_cell=held, observed=[r['test_loss'] for r in test],
                predicted=float(np.exp(np.dot(features(test[0]), coef))), coefficients=coef.tolist(),
                scope='fixed updates; log-linear diagnostic only')


def curriculum(seed):
    rng = np.random.default_rng(seed)
    samples = []
    for root in range(24):
        kind = root % 4
        a, b, c = map(int, rng.integers(0, 16, 3))
        spec = dict(a=a, b=b, c=c)
        if kind == 0:
            y = (a+b*c)%17
            oracle = sum([a]+[b]*c)%17
        elif kind == 1:
            p, q = rng.permutation(16), rng.permutation(16)
            spec.update(p=p.tolist(), q=q.tolist())
            y = int(q[p[a]])
            oracle = dict(enumerate(q))[dict(enumerate(p))[a]]
        elif kind == 2:
            y = len(('ab'*a+'b'*b).replace('ab', 'x'))
            oracle = a+b
        else:
            y = int(a >= b and c%2 == 0)
            oracle = int(not(a < b or c%2 == 1))
        assert y == oracle
        samples.append(dict(root=f'{seed}:{root}', kind=kind, split='train' if root < 16 else 'dev',
                            spec=spec, gold=int(y), oracle=int(oracle), training_ready=False))
    return dict(seed=seed, verified=len(samples), train=16, dev=8, rows=samples,
                scope='generator/oracle wiring only; no learner transfer claim')


def quantize(t):
    scale = t.abs().amax(-1, keepdim=True).clamp_min(1e-8)/127
    return (t/scale).round().clamp(-127, 127).to(torch.int8), scale


def runtime(seed):
    rng = np.random.default_rng(seed)
    values = rng.standard_normal((16384, 64), dtype=np.float32)
    ids = rng.integers(0, len(values), (256, 16))
    scale = np.maximum(np.max(np.abs(values), axis=1, keepdims=True), 1e-8)/127
    q = np.rint(values/scale).clip(-127, 127).astype(np.int8)
    gold = values[ids].sum(1)
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        for mode, arr in [('fp32', values), ('fp16', values.astype(np.float16)), ('int8', q)]:
            path = Path(folder)/mode
            arr.tofile(path)
            bank = np.memmap(path, dtype=arr.dtype, mode='r', shape=arr.shape)
            def gather(bank=bank, mode=mode):
                out = bank[ids].astype(np.float32)
                if mode == 'int8':
                    out *= scale[ids]
                return out.sum(1)
            t = time.perf_counter()
            out = gather()
            first = time.perf_counter()-t
            times = []
            for _ in range(25):
                t = time.perf_counter()
                gather()
                times.append(time.perf_counter()-t)
            rows.append(dict(mode=mode, bytes=int(arr.nbytes+(scale.nbytes if mode=='int8' else 0)),
                             logical_read_bytes=int(ids.size*64*arr.itemsize+(4*ids.size if mode=='int8' else 0)),
                             first_ms=first*1000, p50_ms=float(np.median(times)*1000),
                             p95_ms=float(np.percentile(times,95)*1000), max_abs=float(np.max(np.abs(out-gold))),
                             argmax_agreement=float(np.mean(out.argmax(-1)==gold.argmax(-1)))))
    return dict(seed=seed, rows=rows, scope='first read not guaranteed cold; no cache eviction or hardware counters')


def adapter(seed, arm):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed+11)
    x = torch.randn(1024, 16, generator=g)
    teacher = torch.randn(16, 8, generator=g)
    frozen = torch.randn(16, 8, generator=g)
    y = (x@teacher).argmax(-1)
    if arm == 'dense':
        mod = nn.Sequential(nn.Linear(16, 16), nn.GELU(), nn.Linear(16, 8))
    elif arm == 'lora':
        mod = nn.Sequential(nn.Linear(16, 4, bias=False), nn.Linear(4, 8, bias=False))
    elif arm == 'moe':
        mod = nn.ModuleList([nn.Linear(16, 8) for _ in range(4)])
    elif arm == 'hash':
        mod = nn.Embedding(16, 8)
    else:
        mod = nn.ModuleList([nn.Linear(16, 8), nn.Embedding(16, 8)])
    def pred(z):
        base = z@frozen
        if arm == 'moe':
            allv = torch.stack([m(z) for m in mod], 1)
            v = allv[torch.arange(len(z)), z[:, :4].argmax(-1)]
        elif arm == 'pkm':
            a, b = mod[0](z).chunk(2, -1)
            p = (a.softmax(-1)[:, :, None]*b.softmax(-1)[:, None, :]).flatten(1)
            w, ids = p.topk(4)
            v = (mod[1](ids)*(w/w.sum(-1, keepdim=True))[..., None]).sum(1)
        elif arm == 'hash':
            v = mod((z[:, :4]>0).long()@torch.tensor([1,2,4,8]))
        else:
            v = mod(z)
        return base+v
    opt = torch.optim.AdamW(mod.parameters(), lr=.02)
    for _ in range(150):
        idx = torch.randint(768, (64,), generator=g)
        loss = F.cross_entropy(pred(x[idx]), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return dict(seed=seed, arm=arm, base=acc((x[768:]@frozen).argmax(-1), y[768:]),
                accuracy=acc(pred(x[768:]).argmax(-1), y[768:]),
                parameters=sum(p.numel() for p in mod.parameters()),
                scope='synthetic frozen linear backbone; unequal parameter counts')


@torch.no_grad()
def halt(model, seed):
    table, _, _ = facts(seed)
    g = torch.Generator().manual_seed(seed+789)
    n = 512
    length = torch.randint(1,5,(n,),generator=g)
    rels = torch.randint(1,8,(n,4),generator=g)
    x = torch.randint(64,(n,),generator=g)
    gold = x.clone()
    pred = x.clone()
    outs, confidence = [], []
    for j in range(4):
        gold = torch.where(length>j, table[rels[:,j],gold],gold)
        logits = route(model,pred,rels[:,j])[0]
        pred = logits.argmax(-1)
        outs.append(pred)
        confidence.append(logits.softmax(-1).amax(-1))
    out, conf = torch.stack(outs,1), torch.stack(confidence,1)
    def policy(t):
        return torch.where(conf>=t,torch.arange(4)[None,:],4).amin(-1).clamp_max(3)
    def evaluate(idx,stop):
        return dict(accuracy=acc(out[idx,stop[idx]],gold[idx]),passes=float((stop[idx]+1).float().mean()))
    dev, test = torch.arange(256), torch.arange(256,512)
    threshold = max([.25,.5,.75,.9,.99],
                    key=lambda t: evaluate(dev,policy(t))['accuracy'] - .05*evaluate(dev,policy(t))['passes'])
    random_stop = length[torch.randperm(n,generator=g)]-1
    return dict(seed=seed,threshold=threshold,adaptive=evaluate(test,policy(threshold)),
                fixed={str(k):evaluate(test,torch.full((n,),k-1)) for k in (1,2,3,4)},
                known_length=evaluate(test,length-1),shuffled_length=evaluate(test,random_stop),
                scope='confidence-only stopping lacks task-length input; known-length baseline uses visible length')


@torch.no_grad()
def quant(model, seed):
    _, _, test = facts(seed)
    x,a,b,y,_ = test.T
    clean,_,_,ids,_ = route(model,x,a)
    rows = []
    orig = {k:v.detach().clone() for k,v in model.named_parameters()}
    for mode,names in [('keys',['left','right']), ('values',['values.weight']),
                       ('joint',['left','right','values.weight'])]:
        for k,v in model.named_parameters():
            v.copy_(orig[k])
            if k in names:
                q,s = quantize(v)
                v.copy_(q.float()*s)
        p,_,_,new,_ = route(model,x,a)
        final = route(model,p.argmax(-1),b)[0]
        rows.append(dict(mode=mode,rank_exact=float((ids==new).all(-1).float().mean()),
                         top1_agreement=acc(p.argmax(-1),clean.argmax(-1)),composition=acc(final.argmax(-1),y),
                         max_logit_error=float((p-clean).abs().max())))
    for k,v in model.named_parameters():
        v.copy_(orig[k])
    return dict(seed=seed,rows=rows,scope='simulated dequantization; not an integer kernel')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.out.exists():
        p.error('output exists')
    out = {k:[] for k in ('05','06','07','08','10','11','12','13','14')}
    start = time.process_time()
    for seed in SEEDS:
        for arm in ('cold','metadata','shuffled','anneal','balance','soft_warmup','canonical'):
            model,row = train_router(seed,arm)
            out['05' if arm in ('cold','metadata','shuffled','anneal','canonical') else '06'].append(row)
            if arm == 'canonical':
                out['07'].append(causal(model,seed))
                out['13'].append(halt(model,seed))
                out['14'].append(quant(model,seed))
        out['08'].extend(interference(seed,arm) for arm in ('shared','disjoint','replay'))
        out['10'].append(curriculum(seed))
        out['11'].append(runtime(seed))
        out['12'].extend(adapter(seed,arm) for arm in ('dense','lora','moe','pkm','hash'))
        print('completed root',seed,flush=True)
    out['09'] = scaling()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x') as f:
        json.dump(dict(scope='development proxies only',torch=torch.__version__,numpy=np.__version__,
                       source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                       cpu_seconds=time.process_time()-start,results=out),f,indent=2,allow_nan=False)


if __name__=='__main__':
    main()
