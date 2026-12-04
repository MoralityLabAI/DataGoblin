"""CAD-05: deterministic budget matching; projected native gym tasks or local fixtures."""
import argparse
import hashlib
import json
import random
import time

import torch

FAMILIES = ('arithmetic_program', 'table_transform', 'evidence_retrieval')
POLICIES = ('uniform', 'random', 'hard', 'alignment', 'hyper1', 'hyper3', 'adaptive', 'gate_mix', 'oracle3')
COLORS = ('red', 'blue', 'green', 'amber', 'violet', 'silver')
N, ROUNDS, H, BATCH, DEV, BUDGET, WARM = 4, 4, 3, 8, 16, 576, 32


def encode(family, world, answer):
    """Inputs use public world only; output is a projected six-class label."""
    x = torch.zeros(14, 13, dtype=torch.float64)
    if family == 'arithmetic_program':
        x[0, 0] = world['initial'] / 40
        for i, ins in enumerate(world['instructions'], 1):
            x[i, 1 + ('add', 'subtract', 'multiply', 'if_even_add').index(ins['op'])] = 1
            x[i, 5] = ins['operand'] / 5
        y = answer['value'] % 6
    elif family == 'table_transform':
        groups = sorted(world['multipliers'])
        x[0, 0] = world['minimum_amount'] / 8
        for i, group in enumerate(groups):
            x[0, 1+i] = world['multipliers'][group] / 5
        for i, row in enumerate(world['records'], 1):
            x[i, 4+groups.index(row['group'])] = 1
            x[i, 7] = row['amount'] / 20
            x[i, 8] = row['keep']
        y = sum(row['count'] for row in answer['rows']) % 6
    else:
        q = world['query']
        x[0, 0] = q['resolve_alias']
        subjects = sorted({d['subject'] for d in world['documents']} | {q['subject']})
        x[0, 1+subjects.index(q['subject'])] = 1
        for i, doc in enumerate(world['documents'], 1):
            x[i, 1+subjects.index(doc['subject'])] = 1
            x[i, 4] = doc['active']
            x[i, 5] = doc['epoch'] == q['epoch']
            if doc['attribute'] == 'alias_of':
                x[i, 0] = 1
                x[i, 6+subjects.index(doc['value'])] = 1
            else:
                x[i, 6+COLORS.index(doc['value'])] = 1
        y = COLORS.index(answer['value'])
    x[-1, 11] = 1
    x[:, 12] = torch.arange(14) / 13
    return x, int(y)


def local_world(family, rng, ood):
    """Independent fixtures inspired by the public DataGoblin generator."""
    if family == 'arithmetic_program':
        ops = ['add', 'subtract', 'multiply'] + (['if_even_add'] if ood else [])
        ins = [{'op': rng.choice(ops), 'operand': rng.randint(-5, 5)} for _ in range(8 if ood else 4)]
        if ood:
            ins[1]['op'] = 'if_even_add'
        initial = rng.randint(-40, 40)
        value = initial
        for s in ins:
            op, n = s['op'], s['operand']
            if op == 'add':
                value += n
            elif op == 'subtract':
                value -= n
            elif op == 'multiply':
                value *= n
            else:
                value += n if value % 2 == 0 else -n
        return {'initial': initial, 'instructions': ins}, {'value': value}
    if family == 'table_transform':
        groups = ['a', 'b', 'c']
        rows = [dict(group=rng.choice(groups), amount=rng.randint(-5, 20), keep=rng.random() < .7)
                for _ in range(12 if ood else 7)]
        rows[0].update(amount=15, keep=True)
        threshold = rng.randint(0, 8)
        mult = {g: rng.randint(2, 5) if ood else 1 for g in groups}
        count = sum(r['keep'] and r['amount'] >= threshold for r in rows)
        return dict(records=rows, minimum_amount=threshold, multipliers=mult), {'rows': [{'count': count}]}
    vals = rng.sample(COLORS, 4)
    docs = [dict(subject='s', attribute='color', value=v, epoch=1 if i != 1 else 0, active=i < 2)
            for i, v in enumerate(vals[:3])]
    docs.append(dict(subject='t', attribute='color', value=vals[3], epoch=1, active=True))
    if ood:
        docs.append(dict(subject='a', attribute='alias_of', value='s', epoch=1, active=True))
    rng.shuffle(docs)
    return dict(documents=docs, query=dict(subject='a' if ood else 's', epoch=1, resolve_alias=ood)), {'value': vals[0]}


def data(family, seed, native):
    sizes = dict(train=96, candidate=N*ROUNDS, dev=DEV, gate=DEV, confirm=64, ood=64)
    if native:
        from datagoblin.training_gym.rlt_gym.tasks import generate_tasks, reference_answer, verify
        tasks = [t for t in generate_tasks(seed, 128) if t['family'] == family]
        by = {s: [t for t in tasks if t['split'] == s] for s in ('train','calibration','ordinary_test','ood_test')}
        sources = dict(train=by['train'][:96], candidate=by['train'][96:], dev=by['calibration'][:64],
                       gate=by['calibration'][64:], confirm=by['ordinary_test'], ood=by['ood_test'])
    rng = random.Random(seed)
    seen, result, manifests = set(), {}, {}
    for split, size in sizes.items():
        xs, ys, ids = [], [], []
        for j in range(10000):
            if native:
                if j >= len(sources[split]):
                    break
                t = sources[split][j]
                world, answer = t['input'], reference_answer(t)
                assert verify(t, answer)['passed']
                ident = t['task_digest']
            else:
                world, answer = local_world(family, rng, split == 'ood')
                ident = hashlib.sha256(json.dumps(world, sort_keys=True).encode()).hexdigest()
            x, y = encode(family, world, answer)
            key = hashlib.sha256(x.numpy().tobytes()).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            xs.append(x)
            ys.append(y)
            ids.append({'world': ident, 'encoded': key})
            if len(xs) == size:
                break
        if len(xs) != size:
            raise RuntimeError(f'insufficient unique inputs: {family}/{split}: {len(xs)}')
        result[split] = torch.stack(xs), torch.tensor(ys)
        manifests[split] = ids
    return result, manifests


def model(seed):
    g = torch.Generator().manual_seed(seed)
    return tuple(torch.randn(s, generator=g, dtype=torch.float64) * .2
                 for s in ((13,8),(8,8),(8,8),(8,8),(8,6)))


def losses(p, batch):
    emb, q, k, v, read = p
    x, y = batch
    h = x @ emb
    for _ in range(2):
        z = h * (h.square().mean(-1, keepdim=True)+1e-5).rsqrt()
        a = ((z@q)@(z@k).transpose(-1,-2)/8**.5).softmax(-1)
        h = h + .3*(a@(z@v)).tanh()
    logits = h[:,-1]@read
    return torch.nn.functional.cross_entropy(logits,y,reduction='none'), logits


def leaf(p):
    return tuple(x.detach().requires_grad_() for x in p)


def update(state, batch, t, cand=None, w=None, graph=False):
    p,m,v = state
    if not graph:
        p = leaf(p)
    loss = losses(p,batch)[0].mean()
    if cand is not None:
        loss = .5*loss+.5*(losses(p,cand)[0]@w)
    g = torch.autograd.grad(loss,p,create_graph=graph)
    mm = tuple(.9*a+.1*b for a,b in zip(m,g,strict=True))
    vv = tuple(.999*a+.001*b.square() for a,b in zip(v,g,strict=True))
    pp = tuple(a-.003*b/(1-.9**t)/(c/(1-.999**t)+1e-12).sqrt()
               for a,b,c in zip(p,mm,vv,strict=True))
    out = pp,mm,vv
    return out if graph else tuple(tuple(x.detach() for x in part) for part in out)


def roll(s, schedule, t, cand, w, graph=False):
    if graph:
        s = leaf(s[0]),s[1],s[2]
    for j,b in enumerate(schedule):
        s = update(s,b,t+j,cand if j==0 else None,w,graph)
    return s


def evaluate(s, batch):
    with torch.no_grad():
        loss,logits = losses(s[0],batch)
        return float(loss.mean()),float((logits.argmax(-1)==batch[1]).double().mean())


def select(policy,s,sched,t,cand,dev,gate,draw):
    # Work proxy: forward/example=1, forward+gradient=3, extra meta HVP=6.
    eye = torch.eye(N,dtype=torch.float64)
    u = eye.mean(0)

    def hyper(h):
        w = u.clone().requires_grad_()
        p = roll(s,sched[:h],t,cand,w,True)[0]
        score = torch.autograd.grad(losses(p,dev)[0].mean(),w)[0]
        assert torch.isfinite(score).all()
        return score.detach(), 9*(h*BATCH+N)+3*DEV
    if policy == 'uniform':
        return u,0,0
    if policy == 'random':
        return eye[draw],0,0
    if policy == 'hard':
        with torch.no_grad():
            return eye[losses(s[0],cand)[0].argmax()],N,0
    if policy == 'alignment':
        p = leaf(s[0])
        d = torch.autograd.grad(losses(p,dev)[0].mean(),p)
        scores=[]
        for i in range(N):
            g = torch.autograd.grad(losses(p,(cand[0][i:i+1],cand[1][i:i+1]))[0].mean(),p)
            scores.append(sum((a*b).sum() for a,b in zip(d,g,strict=True)))
        return eye[torch.stack(scores).argmax()],3*(DEV+N),0
    if policy == 'oracle3':
        scores=[evaluate(roll(s,sched,t,cand,w),dev)[0] for w in eye]
        return eye[min(range(N),key=scores.__getitem__)],N*(3*(H*BATCH+N)+DEV),H
    h=H if policy=='hyper3' else 1
    score,cost=hyper(h)
    if policy=='adaptive':
        z=score.sort().values
        if float(z[1]-z[0]) <= .2*float(z[-1]-z[0]):
            score,extra=hyper(H)
            cost+=extra
            h=H
    w=eye[score.argmin()]
    if policy=='gate_mix':
        options=[u,(u+w)/2,w]
        val=[evaluate(roll(s,sched[:1],t,cand,a),gate)[0] for a in options]
        w=options[min(range(3),key=val.__getitem__)]
        cost+=3*(3*(BATCH+N)+DEV)
    return w,cost,h


def panel(family,seed,native):
    sets,manifest=data(family,seed,native)
    train=sets['train']
    g=torch.Generator().manual_seed(seed+100)
    idx=torch.randint(len(train[0]),(WARM+ROUNDS*32,BATCH),generator=g)
    batches=[(train[0][i],train[1][i]) for i in idx]
    draws=torch.randint(N,(ROUNDS,),generator=g).tolist()
    p=model(seed)
    s=p,tuple(torch.zeros_like(x) for x in p),tuple(torch.zeros_like(x) for x in p)
    for t,b in enumerate(batches[:WARM],1):
        s=update(s,b,t)
    baseline={k:evaluate(s,sets[k]) for k in ('confirm','ood')}
    rows=[]
    for policy in POLICIES:
        state,t,work,sel_sec,choices,extra_steps=s,WARM+1,0,0.,[],0
        start=time.process_time()
        for r in range(ROUNDS):
            offset=WARM+r*32
            schedule=batches[offset:offset+H]
            cand=tuple(x[r*N:(r+1)*N] for x in sets['candidate'])
            a=time.process_time()
            w,cost,h=select(policy,state,schedule,t,cand,sets['dev'],sets['gate'],draws[r])
            sel_sec+=time.process_time()-a
            state=roll(state,schedule,t,cand,w)
            t+=H
            spent=cost+3*(H*BATCH+N)
            assert spent<=BUDGET,(policy,spent)
            fill=(BUDGET-spent)//(3*BATCH)
            for b in batches[offset+H:offset+H+fill]:
                state=update(state,b,t)
                t+=1
            extra_steps+=fill
            work+=spent+fill*3*BATCH
            choices.append(dict(weights=w.tolist(),horizon=h,selector_work=cost,extra_updates=fill,
                                candidate_worlds=[manifest['candidate'][r*N+i]['world'] for i in range(N)]))
        elapsed=time.process_time()-start
        rows.append(dict(policy=policy,work=work,updates=t-WARM-1,extra_updates=extra_steps,
                         cpu_seconds=elapsed,selection_seconds=sel_sec,choices=choices,
                         confirm=evaluate(state,sets['confirm']),ood=evaluate(state,sets['ood'])))
    return dict(family=family,seed=seed,baseline=baseline,manifest=manifest,rows=rows)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--native',action='store_true')
    parser.add_argument('--seeds',type=int,nargs='+',default=[613,827,1091])
    args=parser.parse_args()
    torch.set_num_threads(1)
    start=time.perf_counter()
    panels=[panel(f,s,args.native) for f in FAMILIES for s in args.seeds]
    print(json.dumps(dict(torch=torch.__version__,native=args.native,budget_per_round=BUDGET,rounds=ROUNDS,
                          warmup=WARM,panels=panels,seconds=time.perf_counter()-start),indent=2))


if __name__=='__main__':
    main()
