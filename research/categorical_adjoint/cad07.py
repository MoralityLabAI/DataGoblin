"""CAD-07: prospective stopping rules on recurrent training trajectories."""
import argparse
import json
import statistics
import time

import torch
from cad05 import BATCH, FAMILIES, WARM, N, data

WIDTH, DEPTH, BLOCK, MAX_UPDATES = 16, 4, 8, 96
MIN_DELTA, PATIENCE = 0.002, 2
POLICIES = ('uniform', 'random', 'hyper1')


def initial(seed):
    gen = torch.Generator().manual_seed(seed)
    shapes = ((13, WIDTH), (WIDTH, WIDTH), (WIDTH, WIDTH), (WIDTH, WIDTH), (WIDTH, 6))
    p = tuple(torch.randn(s, generator=gen, dtype=torch.float64) * 0.2 for s in shapes)
    return p, tuple(torch.zeros_like(x) for x in p), tuple(torch.zeros_like(x) for x in p)


def losses(p, batch):
    emb, q, k, v, read = p
    x, y = batch
    h = x @ emb
    for _ in range(DEPTH):
        z = h * (h.square().mean(-1, keepdim=True) + 1e-5).rsqrt()
        a = ((z @ q) @ (z @ k).transpose(-1, -2) / WIDTH**0.5).softmax(-1)
        h = h + 0.3 * (a @ (z @ v)).tanh()
    logits = h[:, -1] @ read
    return torch.nn.functional.cross_entropy(logits, y, reduction='none'), logits


def leaf(p):
    return tuple(x.detach().requires_grad_() for x in p)


def update(state, batch, t, candidate=None, weights=None, graph=False):
    p, m, v = state
    if not graph:
        p = leaf(p)
    loss = losses(p, batch)[0].mean()
    if candidate is not None:
        loss = 0.5 * loss + 0.5 * (losses(p, candidate)[0] @ weights)
    g = torch.autograd.grad(loss, p, create_graph=graph)
    mm = tuple(0.9 * a + 0.1 * b for a, b in zip(m, g, strict=True))
    vv = tuple(0.999 * a + 0.001 * b.square() for a, b in zip(v, g, strict=True))
    pp = tuple(a - 0.003 * b / (1 - 0.9**t) / (c / (1 - 0.999**t) + 1e-12).sqrt()
               for a, b, c in zip(p, mm, vv, strict=True))
    out = pp, mm, vv
    return out if graph else tuple(tuple(x.detach() for x in part) for part in out)


def evaluate(state, batch):
    with torch.no_grad():
        loss, logits = losses(state[0], batch)
        return float(loss.mean()), float((logits.argmax(-1) == batch[1]).double().mean())


def calibrate():
    # Synthetic training-only timing calibration, frozen before task panels.
    g = torch.Generator().manual_seed(707)
    batch = torch.randn(BATCH, 14, 13, generator=g, dtype=torch.float64), torch.randint(6, (BATCH,), generator=g)
    gate = torch.randn(16, 14, 13, generator=g, dtype=torch.float64), torch.randint(6, (16,), generator=g)
    s = initial(707)
    durations = []
    for b in range(8):
        start = time.process_time()
        for j in range(BLOCK):
            s = update(s, batch, b * BLOCK + j + 1)
        evaluate(s, gate)
        if b >= 2:
            durations.append(time.process_time() - start)
    return dict(block_seconds=durations, cap_seconds=8 * statistics.median(durations))


def select(policy, state, batch, candidate, dev, t, draw):
    eye = torch.eye(N, dtype=torch.float64)
    if policy == 'uniform':
        return eye.mean(0)
    if policy == 'random':
        return eye[draw]
    w = eye.mean(0).requires_grad_()
    next_state = update((leaf(state[0]), state[1], state[2]), batch, t, candidate, w, True)
    score = torch.autograd.grad(losses(next_state[0], dev)[0].mean(), w)[0]
    assert torch.isfinite(score).all()
    return eye[score.argmin()]


def decision_rules(points, cap):
    # Read gate losses and prefix costs only.
    best = 0
    last = 0
    for i in range(1, len(points)):
        last = i
        if points[i]['gate_loss'] < points[best]['gate_loss'] - MIN_DELTA:
            best = i
        if i - best >= PATIENCE:
            break
    slope_stop = len(points) - 1
    for i in range(2, len(points)):
        improvement = (points[i-2]['gate_loss'] - points[i]['gate_loss']) / 2
        if improvement <= MIN_DELTA:
            slope_stop = i
            break
    within = max((i for i, p in enumerate(points) if p['cpu_seconds'] <= cap), default=0)
    return dict(fixed32=(4, 4), fixed64=(8, 8), full=(12, 12), cpu_cap=(within, within),
                patience=(last, best), marginal=(slope_stop, slope_stop))


def panel(family, seed, native, cap):
    start = time.process_time()
    sets, manifest = data(family, seed, native)
    generation_seconds = time.process_time() - start
    train = sets['train']
    g = torch.Generator().manual_seed(seed + 7000)
    idx = torch.randint(len(train[0]), (WARM + MAX_UPDATES, BATCH), generator=g)
    batches = [(train[0][i], train[1][i]) for i in idx]
    draws = torch.randint(N, (4,), generator=g).tolist()
    s0 = initial(seed)
    start = time.process_time()
    for t, batch in enumerate(batches[:WARM], 1):
        s0 = update(s0, batch, t)
    warm_seconds = time.process_time() - start
    trajectories = []
    for policy in POLICIES:
        s = s0
        points, states, choices = [], [], []
        start = time.process_time()
        selection_seconds = 0.0
        for j in range(MAX_UPDATES + 1):
            if j % BLOCK == 0:
                loss, acc = evaluate(s, sets['gate'])
                points.append(dict(updates=j, gate_loss=loss, gate_accuracy=acc,
                                   cpu_seconds=time.process_time()-start, selection_seconds=selection_seconds))
                states.append(s)
            if j == MAX_UPDATES:
                break
            batch = batches[WARM+j]
            if j % 24 == 0:
                r = j // 24
                cand = tuple(x[r*N:(r+1)*N] for x in sets['candidate'])
                t0 = time.process_time()
                w = select(policy, s, batch, cand, sets['dev'], WARM+j+1, draws[r])
                selection_seconds += time.process_time() - t0
                choices.append(dict(updates=j, weights=w.tolist()))
                s = update(s, batch, WARM+j+1, cand, w)
            else:
                s = update(s, batch, WARM+j+1)
        rules = decision_rules(points, cap)
        # All stopping choices are frozen before inspecting confirmation.
        for point, state in zip(points, states, strict=True):
            point['confirm'] = evaluate(state, sets['confirm'])
            point['ood'] = evaluate(state, sets['ood'])
        decisions = {}
        for name, (charged, deployed) in rules.items():
            decisions[name] = dict(charged_updates=points[charged]['updates'],
                                   deployed_updates=points[deployed]['updates'],
                                   charged_seconds=points[charged]['cpu_seconds'], confirm=points[deployed]['confirm'],
                                   ood=points[deployed]['ood'], gate_loss=points[deployed]['gate_loss'])
        trajectories.append(dict(policy=policy, points=points, choices=choices, decisions=decisions))
    return dict(family=family, seed=seed, manifest=manifest, generation_seconds=generation_seconds,
                warmup_seconds=warm_seconds, trajectories=trajectories)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--native', action='store_true')
    parser.add_argument('--seeds', nargs='+', type=int, default=[2203, 2503, 2801])
    args = parser.parse_args()
    torch.set_num_threads(1)
    start = time.perf_counter()
    calibration = calibrate()
    panels = [panel(f, seed, args.native, calibration['cap_seconds']) for f in FAMILIES for seed in args.seeds]
    print(json.dumps(dict(torch=torch.__version__, native=args.native, seeds=args.seeds, width=WIDTH, depth=DEPTH,
                          block=BLOCK, max_updates=MAX_UPDATES, min_delta=MIN_DELTA, patience=PATIENCE,
                          calibration=calibration, panels=panels, seconds=time.perf_counter()-start), indent=2))


if __name__ == '__main__':
    main()
