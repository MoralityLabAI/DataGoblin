"""CAD-08: prospective structural-shift sentinel stopping, projected tasks."""
import argparse
import hashlib
import json
import random
import time

import torch
from cad05 import BATCH, FAMILIES, WARM, N, data, encode, local_world
from cad07 import BLOCK, MAX_UPDATES, evaluate, initial, update

SEEDS = (3109, 3407, 3701, 4001)
SENTINEL_SIZE, PATIENCE, DELTA = 16, 2, 0.002
RULES = ('ordinary', 'sentinel', 'mixed')


def sentinel(family, seed, manifest):
    # Separate proxy seed; no access to confirmation labels. Hash exclusion only.
    seen = {x['encoded'] for rows in manifest.values() for x in rows}
    rng = random.Random(seed + 810000)
    xs, ys, ids = [], [], []
    for _ in range(10000):
        world, answer = local_world(family, rng, True)
        x, y = encode(family, world, answer)
        key = hashlib.sha256(x.numpy().tobytes()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        xs.append(x)
        ys.append(y)
        ids.append(dict(world=hashlib.sha256(json.dumps(world, sort_keys=True).encode()).hexdigest(), encoded=key))
        if len(xs) == SENTINEL_SIZE:
            break
    assert len(xs) == SENTINEL_SIZE
    return (torch.stack(xs), torch.tensor(ys)), ids


def panel(family, seed, native):
    start = time.process_time()
    sets, manifest = data(family, seed, native)
    proxy, ids = sentinel(family, seed, manifest)
    manifest['sentinel'] = ids
    assert len({x['encoded'] for rows in manifest.values() for x in rows}) == sum(map(len, manifest.values()))
    gen_seconds = time.process_time() - start
    g = torch.Generator().manual_seed(seed + 8100)
    train = sets['train']
    idx = torch.randint(len(train[0]), (WARM + MAX_UPDATES, BATCH), generator=g)
    batches = [(train[0][i], train[1][i]) for i in idx]
    uniform = torch.full((N,), 1 / N, dtype=torch.float64)
    s0 = initial(seed)
    start = time.process_time()
    for t, batch in enumerate(batches[:WARM], 1):
        s0 = update(s0, batch, t)
    warm_seconds = time.process_time() - start

    def advance(s, j):
        if j % 24 == 0:
            r = j // 24
            cand = tuple(x[r*N:(r+1)*N] for x in sets['candidate'])
            return update(s, batches[WARM+j], WARM+j+1, cand, uniform)
        return update(s, batches[WARM+j], WARM+j+1)

    # Reference trajectory: record gate curves before confirmation scoring.
    s = s0
    states, points = [], []
    for j in range(MAX_UPDATES + 1):
        if j % BLOCK == 0:
            states.append(s)
            points.append(dict(updates=j, ordinary_gate=evaluate(s, sets['gate'])[0], proxy_gate=evaluate(s, proxy)[0]))
        if j < MAX_UPDATES:
            s = advance(s, j)

    # Execute each rule online; no target labels enter decisions.
    decisions = {}
    deployed = {}
    for rule in RULES:
        s = s0
        best_state = s
        best, best_step, stale, evaluations = float('inf'), 0, 0, 0
        start = time.process_time()
        for j in range(MAX_UPDATES + 1):
            if j % BLOCK == 0:
                val = 0.
                if rule in ('ordinary', 'mixed'):
                    val += evaluate(s, sets['gate'])[0]
                    evaluations += len(sets['gate'][0])
                if rule in ('sentinel', 'mixed'):
                    val += evaluate(s, proxy)[0]
                    evaluations += len(proxy[0])
                if rule == 'mixed':
                    val *= .5
                if val < best - DELTA:
                    best, best_step, best_state, stale = val, j, s, 0
                else:
                    stale += 1
                if stale >= PATIENCE:
                    break
            if j < MAX_UPDATES:
                s = advance(s, j)
        elapsed = time.process_time() - start
        ref = states[best_step // BLOCK]
        assert all(torch.equal(a, b) for a, b in zip(best_state[0], ref[0], strict=True))
        decisions[rule] = dict(charged_updates=j, deployed_updates=best_step, cpu_seconds=elapsed,
                               gate_examples=evaluations, gate_loss=best)
        deployed[rule] = best_state

    # Fixed-duration baselines with actual training cost, no gate evaluations.
    for limit in (0, 16, 32, 64, 96):
        s = s0
        start = time.process_time()
        for j in range(limit):
            s = advance(s, j)
        decisions[f'fixed{limit}'] = dict(charged_updates=limit, deployed_updates=limit,
                                         cpu_seconds=time.process_time()-start, gate_examples=0)
        deployed[f'fixed{limit}'] = s

    # Only now open both confirmation objectives. Oracle is retrospective only.
    for point, s in zip(points, states, strict=True):
        point['confirm'] = evaluate(s, sets['confirm'])
        point['ood'] = evaluate(s, sets['ood'])
    oracle = min(points, key=lambda p: p['ood'][0])
    for name, s in deployed.items():
        decisions[name].update(confirm=evaluate(s, sets['confirm']), ood=evaluate(s, sets['ood']))
        decisions[name]['ood_regret'] = decisions[name]['ood'][0] - oracle['ood'][0]
    return dict(family=family, seed=seed, manifest=manifest, generation_seconds=gen_seconds,
                warmup_seconds=warm_seconds, points=points, decisions=decisions, oracle=oracle)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--native', action='store_true')
    parser.add_argument('--seeds', nargs='+', type=int, default=list(SEEDS))
    args = parser.parse_args()
    torch.set_num_threads(1)
    start = time.perf_counter()
    panels = [panel(f, s, args.native) for f in FAMILIES for s in args.seeds]
    print(json.dumps(dict(torch=torch.__version__, native=args.native, sentinel_size=SENTINEL_SIZE,
                          patience=PATIENCE, delta=DELTA, seeds=args.seeds, panels=panels,
                          seconds=time.perf_counter()-start), indent=2))


if __name__ == '__main__':
    main()
