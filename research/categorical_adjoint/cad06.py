"""CAD-06: matched update-count interventions for CAD-05 selection policies."""
import argparse
import json
import time

import torch
from cad05 import BATCH, BUDGET, FAMILIES, ROUNDS, WARM, H, N, data, evaluate, model, roll, select, update

POLICIES = ('alignment', 'hyper1', 'hyper3', 'adaptive', 'gate_mix', 'oracle3')
RANDOM_REPEATS = 3


def panel(family, seed, native=False):
    sets, manifest = data(family, seed, native)
    train = sets['train']
    gen = torch.Generator().manual_seed(seed + 100)
    idx = torch.randint(len(train[0]), (WARM + ROUNDS * 32, BATCH), generator=gen)
    batches = [(train[0][i], train[1][i]) for i in idx]
    draws = torch.randint(N, (ROUNDS,), generator=gen).tolist()
    random_draws = [draws, *torch.randint(N, (RANDOM_REPEATS - 1, ROUNDS), generator=gen).tolist()]
    p = model(seed)
    initial = p, tuple(torch.zeros_like(x) for x in p), tuple(torch.zeros_like(x) for x in p)
    for t, batch in enumerate(batches[:WARM], 1):
        initial = update(initial, batch, t)
    eye = torch.eye(N, dtype=torch.float64)
    uniform = eye.mean(0)
    full_fill = (BUDGET - 3 * (H * BATCH + N)) // (3 * BATCH)
    cache = {}

    def run(policy, fills=None, random_index=0):
        # A matched control uses the exact per-round update schedule from its paired selector.
        key = (policy, tuple(fills) if fills is not None else None, random_index)
        if key in cache:
            return cache[key]
        state, t, choices = initial, WARM + 1, []
        start = time.process_time()
        selection_seconds = 0.0
        for r in range(ROUNDS):
            offset = WARM + r * 32
            sched = batches[offset:offset+H]
            cand = tuple(x[r*N:(r+1)*N] for x in sets['candidate'])
            start_select = time.process_time()
            if policy == 'uniform':
                w, cost, horizon = uniform, 0, 0
            elif policy == 'random':
                w, cost, horizon = eye[random_draws[random_index][r]], 0, 0
            else:
                w, cost, horizon = select(policy, state, sched, t, cand, sets['dev'], sets['gate'], draws[r])
            selection_seconds += time.process_time() - start_select
            state = roll(state, sched, t, cand, w)
            t += H
            fill = fills[r] if fills is not None else (BUDGET-cost-3*(H*BATCH+N))//(3*BATCH)
            assert 0 <= fill <= full_fill
            for batch in batches[offset+H:offset+H+fill]:
                state = update(state, batch, t)
                t += 1
            choices.append(dict(extra_updates=fill, weights=w.tolist(), selector_work=cost, horizon=horizon))
        out = dict(policy=policy, random_index=random_index, updates=t-WARM-1, choices=choices,
                   confirm=evaluate(state, sets['confirm']), ood=evaluate(state, sets['ood']),
                   cpu_seconds=time.process_time()-start, selection_seconds=selection_seconds)
        cache[key] = out
        return out

    full = run('uniform', [full_fill]*ROUNDS)
    comparisons = []
    for policy in POLICIES:
        arm = run(policy)
        fills = [c['extra_updates'] for c in arm['choices']]
        matched = run('uniform', fills)
        random = [run('random', fills, i) for i in range(RANDOM_REPEATS)]
        assert all(r['updates'] == arm['updates'] for r in [matched, *random])
        comparisons.append(dict(arm=arm, uniform_matched=matched, random_matched=random))
    return dict(family=family, seed=seed, manifest=manifest, uniform_full=full,
                comparisons=comparisons, unique_runs=len(cache))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--native', action='store_true')
    parser.add_argument('--seeds', nargs='+', type=int, default=[1409, 1613, 1973])
    args = parser.parse_args()
    torch.set_num_threads(1)
    start = time.perf_counter()
    panels = [panel(f, s, args.native) for f in FAMILIES for s in args.seeds]
    print(json.dumps(dict(torch=torch.__version__, native=args.native, seeds=args.seeds,
                          random_repeats=RANDOM_REPEATS, panels=panels, seconds=time.perf_counter()-start), indent=2))


if __name__ == '__main__':
    main()
