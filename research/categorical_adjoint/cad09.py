"""CAD-09: target-proxy lookahead with charged rejected branches and stop."""
import argparse
import hashlib
import json
import random
import time

import torch
from cad05 import BATCH, FAMILIES, WARM, data, encode, local_world
from cad07 import DEPTH, WIDTH, initial

SEEDS = (4303, 4603, 4903, 5209)
ROUNDS, VISITS, PROXY_SIZE, REPAIR_SIZE = 4, 16, 16, 128
DELTA = 0.002
ACTIONS = ('ordinary', 'repair', 'deep')
# Identical example*loop work for each proposal (includes forward + backward).
BRANCH_WORK = 3 * BATCH * VISITS
ROUND_WORK = 3 * BRANCH_WORK + 4 * PROXY_SIZE * DEPTH


def shifted_set(family, seed, size, seen):
    rng = random.Random(seed)
    xs, ys, ids = [], [], []
    for _ in range(100000):
        world, answer = local_world(family, rng, True)
        x, y = encode(family, world, answer)
        key = hashlib.sha256(x.numpy().tobytes()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        xs.append(x)
        ys.append(y)
        ids.append(dict(world=hashlib.sha256(json.dumps(world, sort_keys=True).encode()).hexdigest(), encoded=key))
        if len(xs) == size:
            break
    if len(xs) != size:
        raise RuntimeError(f'insufficient shifted inputs {family}: {len(xs)}/{size}')
    return (torch.stack(xs), torch.tensor(ys)), ids


def losses(p, batch, depth=DEPTH):
    emb, q, k, v, read = p
    x, y = batch
    h = x @ emb
    for _ in range(depth):
        z = h * (h.square().mean(-1, keepdim=True) + 1e-5).rsqrt()
        a = ((z @ q) @ (z @ k).transpose(-1, -2) / WIDTH**0.5).softmax(-1)
        h = h + 0.3 * (a @ (z @ v)).tanh()
    logits = h[:, -1] @ read
    return torch.nn.functional.cross_entropy(logits, y), logits


def step(state, batch, depth):
    p, m, v, t = state
    t += 1
    p = tuple(x.detach().requires_grad_() for x in p)
    g = torch.autograd.grad(losses(p, batch, depth)[0], p)
    mm = tuple(0.9 * a + 0.1 * b for a, b in zip(m, g, strict=True))
    vv = tuple(0.999 * a + 0.001 * b.square() for a, b in zip(v, g, strict=True))
    pp = tuple(a - 0.003 * b / (1 - 0.9**t) / (c / (1 - 0.999**t) + 1e-12).sqrt()
               for a, b, c in zip(p, mm, vv, strict=True))
    return (*(tuple(x.detach() for x in part) for part in (pp, mm, vv)), t)


def evaluate(s, batch):
    with torch.no_grad():
        loss, logits = losses(s[0], batch)
        return float(loss), float((logits.argmax(-1) == batch[1]).double().mean())


def panel(family, seed, native):
    start = time.process_time()
    sets, manifest = data(family, seed, native)
    seen = {x['encoded'] for rows in manifest.values() for x in rows}
    proxy, manifest['sentinel'] = shifted_set(family, seed + 910000, PROXY_SIZE, seen)
    repair, manifest['repair'] = shifted_set(family, seed + 920000, REPAIR_SIZE, seen)
    assert len(seen) == sum(map(len, manifest.values()))
    gen_seconds = time.process_time() - start
    train = sets['train']
    rng = torch.Generator().manual_seed(seed + 930000)
    # Every policy receives identical pre-sampled batch streams.
    n = WARM + ROUNDS * (ROUND_WORK // (3 * BATCH * DEPTH) + 4)
    ordinary_ids = torch.randint(len(train[0]), (n, BATCH), generator=rng)
    repair_ids = torch.randint(len(repair[0]), (n, BATCH), generator=rng)
    ordinary_batches = [(train[0][i], train[1][i]) for i in ordinary_ids]
    repair_batches = [(repair[0][i], repair[1][i]) for i in repair_ids]
    random_ids = torch.randint(4, (2, ROUNDS), generator=rng).tolist()
    s0 = (*initial(seed), 0)
    start = time.process_time()
    for b in ordinary_batches[:WARM]:
        s0 = step(s0, b, DEPTH)
    warm_seconds = time.process_time() - start

    def advance(s, action, offset, units):
        depth = DEPTH * 2 if action == 'deep' else DEPTH
        batches = repair_batches if action == 'repair' else ordinary_batches
        for b in batches[offset:offset + units // depth]:
            s = step(s, b, depth)
        return s

    def branches(s, r, gate):
        offset = WARM + r * 4
        states = {'stop': s, **{a: advance(s, a, offset, VISITS) for a in ACTIONS}}
        scores = {a: evaluate(z, gate)[0] for a, z in states.items()}
        return states, scores

    deployed, rows, diagnostic = {'stop0': s0}, {}, []
    rows['stop0'] = dict(work=0, updates=0, deployed_visits=0, cpu_seconds=0., choices=[])

    def lookahead(name, gate):
        s = s0
        choices, visits = [], 0
        start = time.process_time()
        for r in range(ROUNDS):
            states, scores = branches(s, r, gate)
            action = min(ACTIONS, key=scores.__getitem__)
            if scores['stop'] - scores[action] <= DELTA:
                action = 'stop'
            if name == 'sentinel':
                diagnostic.append((r, states, scores, action))
            choices.append(dict(action=action, gate_losses=scores))
            s = states[action]
            if action == 'stop':
                break
            visits += VISITS
        rows[name] = dict(work=len(choices) * ROUND_WORK, updates=s[3]-WARM, deployed_visits=visits,
                          cpu_seconds=time.process_time()-start, choices=choices)
        deployed[name] = s

    lookahead('sentinel', proxy)
    lookahead('ordinary_gate', sets['gate'])
    count = len(rows['sentinel']['choices'])
    committed = rows['sentinel']['deployed_visits'] // VISITS
    budget = rows['sentinel']['work']

    # Shadow controls charge the same branch computations and evaluation work,
    # ignore the proxy scores and draw actions. Stop is a no-op in a shadow round.
    for rep in range(len(random_ids)):
        s, choices, visits = s0, [], 0
        start = time.process_time()
        for r in range(count):
            states, scores = branches(s, r, proxy)
            action = ('stop', *ACTIONS)[random_ids[rep][r]]
            s = states[action]
            visits += VISITS if action != 'stop' else 0
            choices.append(dict(action=action, gate_losses=scores))
        name = f'random_shadow{rep}'
        rows[name] = dict(work=budget, updates=s[3]-WARM, deployed_visits=visits,
                          cpu_seconds=time.process_time()-start, choices=choices)
        deployed[name] = s

    # Controls: hold committed visit count fixed, or reinvest the full selector
    # work allowance into training. The latter can leave < one step unused.
    for action in ACTIONS:
        for mode in ('matched_visits', 'reinvest'):
            s = s0
            start = time.process_time()
            depth = DEPTH * 2 if action == 'deep' else DEPTH
            if mode == 'matched_visits':
                for r in range(committed):
                    s = advance(s, action, WARM+r*4, VISITS)
                visits = committed * VISITS
            else:
                visits = budget // (3 * BATCH * depth) * depth
                s = advance(s, action, WARM, visits)
            name = f'{action}_{mode}'
            rows[name] = dict(work=3 * BATCH * visits, updates=s[3]-WARM, deployed_visits=visits,
                              cpu_seconds=time.process_time()-start, choices=[])
            deployed[name] = s
    # Confirmation opens after all actions and control schedules are frozen.
    for name, s in deployed.items():
        rows[name].update(confirm=evaluate(s, sets['confirm']), ood=evaluate(s, sets['ood']))
    probes = []
    for r, states, scores, action in diagnostic:
        target = {a: evaluate(s, sets['ood'])[0] for a, s in states.items()}
        probes.append(dict(round=r, chosen=action, gate_losses=scores, target_losses=target))
    return dict(family=family, seed=seed, manifest=manifest, generation_seconds=gen_seconds,
                warmup_seconds=warm_seconds, rows=rows, probes=probes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--native', action='store_true')
    parser.add_argument('--seeds', nargs='+', type=int, default=list(SEEDS))
    args = parser.parse_args()
    torch.set_num_threads(1)
    start = time.perf_counter()
    panels = [panel(f, s, args.native) for f in FAMILIES for s in args.seeds]
    print(json.dumps(dict(torch=torch.__version__, native=args.native, seeds=args.seeds, delta=DELTA,
                          round_work=ROUND_WORK, panels=panels, seconds=time.perf_counter()-start), indent=2))


if __name__ == '__main__':
    main()
