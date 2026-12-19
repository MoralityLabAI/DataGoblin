"""CAD-11: empirical trust envelopes and selective exact gate evaluation."""
import itertools
import json
import time

import torch
from cad10 import REGIMES, TASKS, WARM, batches, data, evaluate, initial, loss, proposals, step

CAL = (6413, 6673)
TEST = (7001, 7307, 7603)
SCALES = (1., 4., 16.)
THRESHOLD = 0.0001
INFLATION = 1.25
ROUNDS = 4


def warm(task, regime, seed):
    sets, manifest = data(task, regime, seed)
    bs = batches(sets, seed)
    s = initial(seed)
    for b in bs[:WARM]:
        s = step(s, b[0])
    return s, sets, manifest, bs[WARM:]


def displacement_scores(s, states, gate):
    p = tuple(x.detach().requires_grad_() for x in s[0])
    value = loss(p, gate)[0]
    grad = torch.autograd.grad(value, p)
    linear, norms = [], []
    for z in states:
        d = tuple(b-a for b, a in zip(z[0], s[0], strict=True))
        linear.append(-float(sum((g*v).sum() for g, v in zip(grad, d, strict=True))))
        norms.append(float(sum(v.square().sum() for v in d)))
    return float(value.detach()), linear, norms


def choose(values):
    i = max(range(len(values)), key=values.__getitem__)
    return i if values[i] > THRESHOLD else -1


def trust(linear, radii, exact):
    """Branch-and-bound with an empirical (not certified) interval for each arm.

    Query optimistic arms in descending upper-bound order. Stop if the
    incumbent exact gain dominates all remaining upper bounds. Ties favor
    smaller action index; equality is conservatively evaluated.
    """
    upper = [a+b for a, b in zip(linear, radii, strict=True)]
    order = sorted(range(len(linear)), key=lambda i: (-upper[i], i))
    best, value, queried = -1, THRESHOLD, []
    for i in order:
        if upper[i] < value:
            break
        v = exact(i)
        queried.append(i)
        if v > value or (v == value and best >= 0 and i < best):
            best, value = i, v
    return best, queried


def check_trust():
    # Exhaust small interval configurations, including ties and the stop threshold.
    count = 0
    for values in itertools.product((-1., 0., THRESHOLD, 0.125, 1.), repeat=3):
        for offsets in itertools.product((-0.125, 0., 0.125), repeat=3):
            linear = [v+d for v,d in zip(values,offsets,strict=True)]
            radii = [abs(d)+1e-12 for d in offsets]
            result, _ = trust(linear, radii, values.__getitem__)
            assert result == choose(values), (values, offsets, result)
            count += 1
    return count


def scaled(s, z, scale):
    # Stress only: interpolate/extrapolate parameters; do not deploy optimizer state.
    p = tuple(a+scale*(b-a) for a, b in zip(s[0], z[0], strict=True))
    return p, z[1], z[2], z[3]


def audit_panel(task, regime, seed):
    s, sets, manifest, bs = warm(task, regime, seed)
    gate = sets['gate']
    rows = []
    for r, b in enumerate(bs[:ROUNDS]):
        candidates = proposals(s, b)
        base, lin, norm2 = displacement_scores(s, candidates, gate)
        for scale in SCALES:
            zz = [scaled(s, z, scale) for z in candidates]
            exact = [base-evaluate(z, gate)[0] for z in zz]
            a = [scale*v for v in lin]
            n = [scale**2*v for v in norm2]
            rows.append(dict(round=r, scale=scale, linear=a, norm2=n, exact=exact,
                             curvature=[2*abs(x-y)/max(v, 1e-30) for x,y,v in zip(exact,a,n,strict=True)]))
        s = candidates[2]
    return dict(task=task, regime=regime, seed=seed, manifest=manifest, rows=rows)


def certify_audit(panel, bound):
    for row in panel['rows']:
        radii = [0.5*bound*v for v in row['norm2']]
        a, queried = trust(row['linear'], radii, row['exact'].__getitem__)
        row.update(trust=a, queried=queried, linear_choice=choose(row['linear']), exact_choice=choose(row['exact']),
                   covered=[abs(x-y)<=b+1e-15 for x,y,b in zip(row['linear'],row['exact'],radii,strict=True)])


def rollout(task, regime, seed, bound):
    s0, sets, manifest, bs = warm(task, regime, seed)
    gate, target = sets['gate'], sets['target']
    deployed, rows = {'stop':s0}, {'stop':dict(actions=[], seconds=0., forward=0, backward=0, proposal_steps=0)}
    for policy in ('exact', 'linear', 'trust', 'ordinary', 'repair', 'mixed'):
        s = s0
        start = time.process_time()
        actions, fw, bw, ps = [], 0, 0, 0
        for b in bs[:ROUNDS]:
            if policy in ('ordinary','repair','mixed'):
                i = {'ordinary':0,'repair':2,'mixed':6}[policy]
                s = step(s,b[i])
                ps += 1
            else:
                states = proposals(s,b)
                ps += len(states)
                if policy == 'exact':
                    base = evaluate(s,gate)[0]
                    i = choose([base-evaluate(z,gate)[0] for z in states])
                    fw += len(states)+1
                else:
                    base, lin, n = displacement_scores(s,states,gate)
                    bw += 1
                    fw += 1
                    if policy == 'linear':
                        i = choose(lin)
                    else:
                        i, queried = trust(lin, [0.5*bound*v for v in n],
                                           lambda j, base=base, states=states: base-evaluate(states[j],gate)[0])
                        fw += len(queried)
                if i >= 0:
                    s = states[i]
            actions.append(i)
            if i < 0:
                break
        rows[policy] = dict(actions=actions, seconds=time.process_time()-start, forward=fw, backward=bw,
                            proposal_steps=ps, updates=s[3]-s0[3])
        deployed[policy] = s
    for name,s in deployed.items():
        rows[name]['target'] = evaluate(s,target)
    return dict(task=task, regime=regime, seed=seed, manifest=manifest, policies=rows)


def main():
    torch.set_num_threads(1)
    start = time.perf_counter()
    interval_cases = check_trust()
    calibration = [audit_panel(t,r,s) for t in TASKS for r in REGIMES for s in CAL]
    bound = INFLATION*max(v for p in calibration for row in p['rows'] for v in row['curvature'])
    # Freeze bound before holdout. Calibration and test sets use disjoint seed indices.
    holdout = [audit_panel(t,r,s) for t in TASKS for r in REGIMES for s in TEST]
    for panel in holdout:
        certify_audit(panel,bound)
    runs = [rollout(t,r,s,bound) for t in TASKS for r in REGIMES for s in TEST]
    print(json.dumps(dict(torch=torch.__version__, calibration_seeds=CAL, test_seeds=TEST, inflation=INFLATION,
                          empirical_L=bound, interval_cases=interval_cases, calibration=calibration,
                          holdout=holdout, runs=runs,
                          seconds=time.perf_counter()-start),indent=2))


if __name__ == '__main__':
    main()
