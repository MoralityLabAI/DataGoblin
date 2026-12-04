"""Offline checkpoint geometry atlas. Probe metrics are not causal patch metrics."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ridge(x, y, lam=.1):
    if x.shape[1] <= len(x):
        return np.linalg.solve(x.T @ x + lam*np.eye(x.shape[1]), x.T @ y)
    return x.T @ np.linalg.solve(x @ x.T + lam*np.eye(len(x)), y)


def probe(x, y, classes):
    center = x.mean(0)
    target = (y[:, None] == classes).astype(float)
    bias = target.mean(0)
    w = ridge(x-center, target-bias)
    return lambda h: classes[((h-center)@w+bias).argmax(1)]


def fit_maps(x, y, ranks, seed):
    a, b = x.mean(0), y.mean(0)
    xc, yc = x-a, y-b
    w = ridge(xc, yc)
    shuffled = ridge(xc, yc[np.random.default_rng(seed).permutation(len(y))])
    yield 'ridge', lambda h: (h-a)@w+b
    yield 'shuffled_ridge', lambda h: (h-a)@shuffled+b
    yield 'mean', lambda h: np.broadcast_to(b, (len(h), len(b)))
    _, _, vx = np.linalg.svd(xc, full_matrices=False)
    _, _, vy = np.linalg.svd(yc, full_matrices=False)
    for r in ranks:
        if not 0 < r <= min(len(x)-1, x.shape[1], y.shape[1]):
            continue
        px, py = vx[:r].T, vy[:r].T
        u, _, vh = np.linalg.svd((xc@px).T @ (yc@py))
        rot = u@vh
        yield f'pca_procrustes_{r}', lambda h, px=px, py=py, rot=rot: (h-a)@px@rot@py.T+b


def load_manifest(path):
    m = json.loads(path.read_text())
    if m['schema'] != 'plato-dev-atlas-v0' or m['evidence_kind'] not in ('fixture', 'checkpoint_cache'):
        raise ValueError('unsupported manifest')
    base = path.parent
    def load(entry):
        p = (base/entry['file']).resolve()
        if not p.is_relative_to(base.resolve()) or sha(p) != entry['sha256']:
            raise ValueError('cache path or digest mismatch')
        with np.load(p, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    cases = load(m['cases'])
    ids, roots, splits, labels = (cases[k] for k in ('case_id','root_id','split','label'))
    if any(v.ndim != 1 or len(v) != len(ids) for v in (ids, roots, splits, labels)) or len(set(ids.tolist())) != len(ids):
        raise ValueError('invalid case rows')
    if set(splits.tolist()) != {'cal','test'}:
        raise ValueError('need both cal and test')
    cal, test = splits == 'cal', splits == 'test'
    if set(roots[cal]) & set(roots[test]):
        raise ValueError('root leakage')
    if set(labels[test]) - set(labels[cal]):
        raise ValueError('test class absent from calibration')
    cps = m['checkpoints']
    if len(cps) < 2 or len({c['id'] for c in cps}) != len(cps):
        raise ValueError('need distinct checkpoints')
    tokens = [c['tokens'] for c in cps]
    if any(not isinstance(t,int) or t < 0 for t in tokens) or tokens != sorted(set(tokens)):
        raise ValueError('tokens must increase strictly')
    arrays = {}
    for c in cps:
        if m['evidence_kind'] == 'checkpoint_cache':
            for key in ('weights_sha256','adapter_sha256','tokenizer_sha256'):
                v = c[key]
                if len(v)!=64 or any(ch not in '0123456789abcdef' for ch in v):
                    raise ValueError(f'invalid {key}')
            if not c['site']:
                raise ValueError('missing capture site')
        z = load(c)
        h = z['hidden'].astype(np.float64)
        if not np.array_equal(z['case_id'], ids) or h.ndim != 2 or len(h)!=len(ids) or h.shape[1]==0 or not np.isfinite(h).all():
            raise ValueError('case alignment or activation failure')
        arrays[c['id']] = h
    return m, arrays, cal, test, labels, roots


def run(path, ranks=(1,2,4,8,16), seed=20261130):
    m, hs, cal, test, labels, roots = load_manifest(path)
    classes = np.unique(labels[cal])
    result = {'schema':'plato-dev-atlas-result-v0','evidence_kind':m['evidence_kind'], 'manifest_sha256':sha(path), 'ranks':list(ranks), 'seed':seed, 'cal_rows':int(cal.sum()), 'test_rows':int(test.sum()), 'cal_roots':len(set(roots[cal])), 'test_roots':len(set(roots[test])), 'native_probes':{}, 'pairs':{}}
    probes = {k:probe(v[cal],labels[cal],classes) for k,v in hs.items()}
    for k,v in hs.items():
        result['native_probes'][k] = int((probes[k](v[test])==labels[test]).sum())
    for i,(a,x) in enumerate(hs.items()):
        for j,(b,y) in enumerate(hs.items()):
            if a==b:
                continue
            arms = {}
            denom = max(np.mean((y[test]-y[cal].mean(0))**2),1e-12)
            for name,f in fit_maps(x[cal],y[cal],ranks,seed+100*i+j):
                pred = f(x[test])
                arms[name] = {'probe_correct':int((probes[b](pred)==labels[test]).sum()), 'normalized_mse':float(np.mean((pred-y[test])**2)/denom)}
            result['pairs'][f'{a}->{b}'] = arms
    return result


def fixture(base):
    base.mkdir(parents=True,exist_ok=True)
    rng = np.random.default_rng(184)
    roots = np.repeat(np.arange(128),4)
    labels = np.tile(np.arange(4),128)
    ids = np.arange(len(roots))
    splits = np.where(roots<64,'cal','test')
    np.savez(base/'cases.npz',case_id=ids,root_id=roots,split=splits,label=labels)
    m = {'schema':'plato-dev-atlas-v0','evidence_kind':'fixture','cases':{'file':'cases.npz','sha256':sha(base/'cases.npz')},'checkpoints':[]}
    signal = np.eye(4)[labels] - .25
    nuisance = rng.normal(size=(len(ids),4))
    for i,(strength,width) in enumerate(((.2,12),(1.,16),(2.,20))):
        latent = np.concatenate((strength*signal,nuisance*.4),axis=1)
        h = latent @ rng.normal(size=(8,width)) + rng.normal(size=(len(ids),width))*.2
        name=f'fixture_{i}'
        f=f'{name}.npz'
        np.savez(base/f,case_id=ids,hidden=h)
        m['checkpoints'].append({'id':name,'tokens':100_000_000*(i+1),'file':f,'sha256':sha(base/f)})
    p=base/'manifest.json'
    p.write_text(json.dumps(m,indent=2)+'\n')
    return p


def main():
    p=argparse.ArgumentParser()
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--manifest',type=Path)
    mode.add_argument('--fixture-dir',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    path=a.manifest if a.manifest else fixture(a.fixture_dir)
    a.out.write_text(json.dumps(run(path),indent=2)+'\n')


if __name__=='__main__':
    main()
