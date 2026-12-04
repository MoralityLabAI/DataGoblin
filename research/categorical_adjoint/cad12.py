"""CAD-12: readout-only Adam screening before constructing full proposals."""
import argparse
import hashlib
import json
import time

import torch
from cad10 import (
    ACTIONS,
    BATCH,
    DEPTH,
    GATE,
    REGIMES,
    TASKS,
    WARM,
    WIDTH,
    batches,
    data,
    evaluate,
    initial,
    step,
    world,
)

CAL, TEST = (7901, 8209), (8501, 8803, 9103)
ROUNDS, TAU, INFLATE = 4, 0.0001, 1.25
N = len(ACTIONS)
TRAIN = 3 * BATCH * DEPTH
GATE_COST = GATE * DEPTH
SCREEN = 7 * BATCH * DEPTH + GATE_COST
CAP = 9 * TRAIN + (N + 1) * GATE_COST + SCREEN


def advance_features(p, h, depth):
    _, q, k, v, _ = p
    for _ in range(depth):
        z = h * (h.square().mean(-1, keepdim=True) + 1e-5).rsqrt()
        a = ((z @ q) @ (z @ k).transpose(-1, -2) / WIDTH**0.5).softmax(-1)
        h = h + 0.3 * (a @ (z @ v)).tanh()
    return h


def read_grad(h, y, w):
    f = h[:, -1]
    return f.T @ ((f @ w).softmax(-1) - torch.nn.functional.one_hot(y, 2)) / len(y)


@torch.no_grad()
def screen(s, b, gate):
    p, m, v, t = s
    w = p[-1]
    t += 1
    h = advance_features(p, torch.cat([x for x, _ in b[:6]]) @ p[0], DEPTH).split(BATCH)
    mixed = torch.cat((h[0][:BATCH//2], h[2][:BATCH//2]))
    deep = advance_features(p, h[1], DEPTH)
    gh = advance_features(p, gate[0] @ p[0], DEPTH)
    g = read_grad(gh, gate[1], w)
    base = float(torch.nn.functional.cross_entropy(gh[:, -1] @ w, gate[1]))
    pred, read = [], []
    for hi, (_, y) in zip((*h, mixed, deep), b, strict=True):
        a = read_grad(hi, y, w)
        mm = 0.9*m[-1] + 0.1*a
        vv = 0.999*v[-1] + 0.001*a.square()
        new = w - 0.003*mm/(1-0.9**t)/(vv/(1-0.999**t)+1e-12).sqrt()
        pred.append(-float((g*(new-w)).sum()))
        read.append(new)
    return base, pred, read


def construct(s, b, i):
    return step(s, b[i], DEPTH*2 if i == N-1 else DEPTH)


def best(values):
    i = max(values, key=lambda j: (values[j], -j), default=-1)
    return i if i >= 0 and values[i] > TAU else -1


def top(pred, k):
    return sorted(range(N), key=lambda i: (-pred[i], i))[:k]


def lazy(pred, radius, oracle):
    upper = [x + r for x, r in zip(pred, radius, strict=True)]
    checked = {}
    for i in top(upper, N):
        if upper[i] < max(TAU, max(checked.values(), default=TAU)):
            break
        checked[i] = oracle(i)
    return best(checked), list(checked)


def setup(task, regime, seed):
    sets, manifest = data(task, 'matched' if regime == 'mismatch' else regime, seed)
    if regime == 'mismatch':
        seen = {x for keys in manifest.values() for x in keys}
        g = torch.Generator().manual_seed(seed+1200001)
        xs, ys, keys = [], [], []
        for _ in range(50000):
            x, y = world(task, g, False)
            k = hashlib.sha256(x.numpy().tobytes()).hexdigest()
            if k not in seen:
                seen.add(k)
                xs.append(x)
                ys.append(y)
                keys.append(k)
            if len(xs) == GATE:
                break
        assert len(xs) == GATE
        sets['gate'], manifest['gate'] = (torch.stack(xs), torch.tensor(ys)), keys
    bs = batches(sets, seed)
    s = initial(seed)
    for b in bs[:WARM]:
        s = construct(s, b, 0)
    return s, sets, manifest, bs[WARM:]


def audit(task, regime, seed, radius=None):
    s, sets, manifest, bs = setup(task, regime, seed)
    rows = []
    for b in bs[:ROUNDS]:
        start = time.process_time()
        base, pred, read = screen(s, b, sets['gate'])
        screen_seconds = time.process_time()-start
        z = [construct(s, b, i) for i in range(N)]
        err = max(float((p-q[0][-1]).abs().max()) for p, q in zip(read, z, strict=True))
        assert err < 1e-12
        full = {i: base-evaluate(a, sets['gate'])[0] for i, a in enumerate(z)}
        target_base = evaluate(s, sets['target'])[0]
        target = [target_base-evaluate(a, sets['target'])[0] for a in z]
        row = dict(pred=pred, exact=list(full.values()), target=target,
                   readout_error=err, screen_seconds=screen_seconds)
        if radius is not None:
            choice = best(full)
            gain = full.get(choice, 0.)
            row.update(exact_choice=choice, topk=[best({i:full[i] for i in top(pred,k)}) for k in (1,2,4)],
                       covered=[abs(pred[i]-full[i])<=radius[i] for i in range(N)])
            selected, checked = lazy(pred,radius,full.__getitem__)
            unsafe, _ = lazy(pred,[0.]*N,full.__getitem__)
            row.update(lazy_choice=selected, checked=checked, zero_radius_choice=unsafe,
                       regret=gain-full.get(selected,0.))
        rows.append(row)
        s = z[2]
    return dict(task=task, regime=regime, seed=seed, manifest=manifest, rows=rows)


def rollout(task, regime, seed, radius):
    s0, sets, _, bs = setup(task, regime, seed)
    rng = torch.Generator().manual_seed(seed+99)
    orders = [torch.randperm(N,generator=rng).tolist() for _ in range(ROUNDS)]
    rows, deployed = {}, {}
    for policy in ('exact','top1','top2','top4','random2','lazy','ordinary','repair','mixed','stop'):
        s, work, constructed, extra, choices = s0, 0, 0, 0, []
        start = time.process_time()
        for r in range(ROUNDS):
            if policy == 'stop':
                break
            b = bs[r]
            charged, i = 0, -1
            if policy not in ('ordinary','repair','mixed'):
                if policy in ('exact','random2'):
                    base = evaluate(s, sets['gate'])[0]
                    charged += GATE_COST
                    pred = [0.]*N
                else:
                    base, pred, _ = screen(s,b,sets['gate'])
                    charged += SCREEN
                states = {}

                counters = [charged, 0]

                def oracle(j, state=s, batch=b, base_loss=base, cache=states, counts=counters, gate=sets['gate']):
                    cache[j] = construct(state,batch,j)
                    counts[0] += TRAIN*(2 if j == N-1 else 1) + GATE_COST
                    counts[1] += 1
                    return base_loss-evaluate(cache[j],gate)[0]

                if policy == 'lazy':
                    i, _ = lazy(pred,radius,oracle)
                else:
                    if policy == 'exact':
                        indices = range(N)
                    elif policy == 'random2':
                        indices = orders[r][:2]
                    else:
                        indices = top(pred, int(policy[-1]))
                    i = best({j:oracle(j) for j in indices})
                charged, num = counters
                constructed += num
                if i >= 0:
                    s = states[i]
            # Selection arms reinvest savings in mixed training; fixed arms train their own type.
            fill = (CAP-charged)//TRAIN
            assert fill >= 0
            fixed = {'ordinary':0,'repair':2,'mixed':6}.get(policy,6)
            for j in range(fill):
                s = construct(s,bs[4+(r*24+j)%(len(bs)-4)],fixed)
            extra += fill
            work += charged + fill*TRAIN
            choices.append(i)
        rows[policy] = dict(seconds=time.process_time()-start, work=work, constructed=constructed, extra_updates=extra,
                            choices=choices, updates=s[3]-s0[3])
        deployed[policy] = s
    for name, s in deployed.items():
        rows[name]['target'] = evaluate(s,sets['target'])
    return dict(task=task,regime=regime,seed=seed,policies=rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--rollout-seeds', nargs='+', type=int, default=[TEST[0]])
    args = parser.parse_args()
    torch.set_num_threads(1)
    start = time.perf_counter()
    calibration = [audit(t,r,s) for t in TASKS for r in REGIMES for s in CAL]
    radius = [INFLATE*max(abs(row['pred'][i]-row['exact'][i]) for p in calibration for row in p['rows'])
              for i in range(N)]
    holdout = [audit(t,r,s,radius) for t in TASKS for r in (*REGIMES,'mismatch') for s in TEST]
    runs = [] if args.audit_only else [rollout(t,r,s,radius) for t in TASKS for r in (*REGIMES,'mismatch')
                                      for s in args.rollout_seeds]
    print(json.dumps(dict(torch=torch.__version__,calibration_seeds=CAL,test_seeds=TEST,radius=radius,
                          budget_per_round=CAP,calibration=calibration,holdout=holdout,runs=runs,
                          seconds=time.perf_counter()-start),indent=2))


if __name__ == '__main__':
    main()
