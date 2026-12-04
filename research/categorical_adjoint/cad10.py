"""CAD-10: shared-adjoint action selection under process CPU budgets."""
import argparse
import hashlib
import json
import statistics
import time

import torch

TASKS = ('pointer', 'program')
REGIMES = ('matched', 'mixed', 'noisy')
SEEDS = (5413, 5701, 6007)
BATCH, DEPTH, WIDTH, GATE, WARM = 8, 4, 12, 24, 32
ACTIONS = ('ordinary0', 'ordinary1', 'repair0', 'repair1', 'repair2', 'repair3', 'mixed', 'deep')
POLICIES = ('exact', 'linear', 'random_shadow', 'ordinary', 'repair', 'mixed', 'deep')


def world(task, g, shifted):
    x = torch.zeros(10, 12, dtype=torch.float64)
    if task == 'pointer':
        f = torch.randint(8, (8,), generator=g)
        q = int(torch.randint(8, (), generator=g))
        hops = 3 if shifted else 1
        dest = q
        for _ in range(hops):
            dest = int(f[dest])
        x[:8, :8] = torch.nn.functional.one_hot(f, 8)
        x[8, q] = 1
        x[8, 8] = hops / 3
        y = dest % 2
    else:
        y = int(torch.randint(2, (), generator=g))
        x[0, 0] = y
        n = 8 if shifted else 4
        ops = torch.randint(3 if shifted else 2, (n,), generator=g)
        values = torch.randint(2, (n,), generator=g)
        for i in range(n):
            op, v = int(ops[i]), int(values[i])
            x[i+1, op+1] = 1
            x[i+1, 4] = v
            y = (y ^ v) if op == 0 else (v if op == 1 else (y & v))
    x[-1, 9] = 1
    x[:, 10] = torch.arange(10) / 9
    x[:, 11] = 1
    return x, y


def data(task, regime, seed):
    seen, sets, ids = set(), {}, {}
    for offset, (name, n) in enumerate((('train', 128), ('repair', 128), ('gate', GATE), ('target', 96))):
        g = torch.Generator().manual_seed(seed + 100003 * (offset+1))
        xs, ys, keys = [], [], []
        for _ in range(50000):
            shifted = name != 'train'
            if regime == 'mixed' and name in ('gate', 'target'):
                shifted = bool(torch.rand((), generator=g) < 0.5)
            x, y = world(task, g, shifted)
            key = hashlib.sha256(x.numpy().tobytes()).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            if regime == 'noisy' and name == 'repair' and torch.rand((), generator=g) < 0.65:
                y = 1-y
            xs.append(x)
            ys.append(y)
            keys.append(key)
            if len(xs) == n:
                break
        assert len(xs) == n
        sets[name] = torch.stack(xs), torch.tensor(ys)
        ids[name] = keys
    assert len(seen) == sum(map(len, ids.values()))
    return sets, ids


def initial(seed):
    g = torch.Generator().manual_seed(seed)
    p = tuple(torch.randn(s, generator=g, dtype=torch.float64) * 0.2
              for s in ((12, WIDTH), (WIDTH, WIDTH), (WIDTH, WIDTH), (WIDTH, WIDTH), (WIDTH, 2)))
    return p, tuple(torch.zeros_like(x) for x in p), tuple(torch.zeros_like(x) for x in p), 0


def loss(p, batch, depth=DEPTH):
    e, q, k, v, read = p
    x, y = batch
    h = x @ e
    for _ in range(depth):
        z = h * (h.square().mean(-1, keepdim=True) + 1e-5).rsqrt()
        a = ((z @ q) @ (z @ k).transpose(-1, -2) / WIDTH**0.5).softmax(-1)
        h = h + 0.3 * (a @ (z @ v)).tanh()
    logits = h[:, -1] @ read
    return torch.nn.functional.cross_entropy(logits, y), logits


def step(s, batch, depth=DEPTH):
    p, m, v, t = s
    t += 1
    p = tuple(x.detach().requires_grad_() for x in p)
    grad = torch.autograd.grad(loss(p, batch, depth)[0], p)
    mm = tuple(0.9*a + 0.1*b for a,b in zip(m,grad,strict=True))
    vv = tuple(0.999*a + 0.001*b.square() for a,b in zip(v,grad,strict=True))
    pp = tuple(a - 0.003*b/(1-0.9**t)/(c/(1-0.999**t)+1e-12).sqrt()
               for a,b,c in zip(p,mm,vv,strict=True))
    return tuple(x.detach() for x in pp), mm, vv, t


@torch.no_grad()
def evaluate(s, batch):
    value, logits = loss(s[0], batch)
    return float(value), float((logits.argmax(-1) == batch[1]).double().mean())


def batches(sets, seed):
    g = torch.Generator().manual_seed(seed+800000)
    result = []
    for _ in range(96):
        def draw(name):
            x,y = sets[name]
            i = torch.randint(len(x), (BATCH,), generator=g)
            return x[i], y[i]
        o = [draw('train') for _ in range(2)]
        r = [draw('repair') for _ in range(4)]
        mix = tuple(torch.cat((a[:BATCH//2],b[:BATCH//2])) for a,b in zip(o[0],r[0],strict=True))
        result.append([*o,*r,mix,o[1]])
    return result


def proposals(s, batch_list):
    return [step(s,b,DEPTH*2 if a=='deep' else DEPTH) for a,b in zip(ACTIONS,batch_list,strict=True)]


def scores(s, states, gate, linear):
    if linear:
        p = tuple(x.detach().requires_grad_() for x in s[0])
        grad = torch.autograd.grad(loss(p,gate)[0],p)
        return [-float(sum((g*(b-a)).sum() for g,b,a in zip(grad,z[0],s[0],strict=True))) for z in states]
    base = evaluate(s,gate)[0]
    return [base-evaluate(z,gate)[0] for z in states]


def choose(values):
    i = max(range(len(values)),key=values.__getitem__)
    return i if values[i]>0.0001 else -1


def calibrate():
    g = torch.Generator().manual_seed(101)
    batch = torch.randn(BATCH,10,12,generator=g,dtype=torch.float64),torch.randint(2,(BATCH,),generator=g)
    s=initial(101)
    elapsed=[]
    for k in range(7):
        start=time.process_time()
        for _ in range(12):
            s=step(s,batch)
        if k>=2:
            elapsed.append(time.process_time()-start)
    return 4*statistics.median(elapsed),elapsed


def panel(task, regime, seed, cap):
    t0=time.process_time()
    sets,ids=data(task,regime,seed)
    bs=batches(sets,seed)
    gen_cost=time.process_time()-t0
    s0=initial(seed)
    start=time.process_time()
    for b in bs[:WARM]:
        s0=step(s0,b[0])
    warm_cost=time.process_time()-start
    s=s0
    probes=[]
    for b in bs[WARM:WARM+4]:
        z=proposals(s,b)
        start=time.process_time()
        approx=scores(s,z,sets['gate'],True)
        linear_seconds=time.process_time()-start
        start=time.process_time()
        exact=scores(s,z,sets['gate'],False)
        exact_seconds=time.process_time()-start
        probes.append((s,z,approx,exact,linear_seconds,exact_seconds))
        s=z[2]
    deployed={'stop':s0}
    rows={'stop':dict(seconds=0.,updates=0,attempted=0,choices=[],overshoot=0.)}
    rng=torch.Generator().manual_seed(seed+99)
    random_actions=torch.randint(-1,len(ACTIONS),(64,),generator=rng).tolist()
    fixed={'ordinary':0,'repair':2,'mixed':6,'deep':7}
    order=torch.randperm(len(POLICIES),generator=rng).tolist()
    for policy in (POLICIES[i] for i in order):
        s=s0
        start=time.process_time()
        choices=[]
        attempted=0
        for r,b in enumerate(bs[WARM:]):
            if time.process_time()-start>=cap:
                break
            attempted+=1
            if policy in fixed:
                i=fixed[policy]
                new=step(s,b[i],DEPTH*2 if i==7 else DEPTH)
            else:
                z=proposals(s,b)
                values=scores(s,z,sets['gate'],policy!='exact')
                i=random_actions[r] if policy=='random_shadow' else choose(values)
                new=s if i==-1 else z[i]
            if time.process_time()-start>cap:
                break
            s=new
            choices.append(i)
            if i==-1 and policy!='random_shadow':
                break
        elapsed=time.process_time()-start
        deployed[policy]=s
        rows[policy]=dict(seconds=elapsed,updates=s[3]-s0[3],attempted=attempted,choices=choices,
                          overshoot=max(0.,elapsed-cap))
    for k,s in deployed.items():
        rows[k]['target']=evaluate(s,sets['target'])
    audit=[]
    for s,z,approx,exact,ls,es in probes:
        base=evaluate(s,sets['target'])[0]
        target=[base-evaluate(v,sets['target'])[0] for v in z]
        audit.append(dict(linear=approx,exact=exact,target=target,linear_seconds=ls,exact_seconds=es))
    return dict(task=task,regime=regime,seed=seed,manifest=ids,generation_seconds=gen_cost,
                warm_seconds=warm_cost,rows=rows,audit=audit)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS))
    args=parser.parse_args()
    torch.set_num_threads(1)
    start=time.perf_counter()
    cap,calibration=calibrate()
    panels=[panel(t,r,s,cap) for t in TASKS for r in REGIMES for s in args.seeds]
    print(json.dumps(dict(torch=torch.__version__,cap_seconds=cap,calibration=calibration,panels=panels,
                          seconds=time.perf_counter()-start),indent=2))


if __name__=='__main__':
    main()
