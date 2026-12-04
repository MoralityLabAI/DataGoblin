"""CAD-03: optimizer hyperadjoints and finite data-selection interventions."""
import json
import math
import time

import torch
from cad02 import params, step

B1, B2, LR, EPS = 0.9, 0.999, 0.003, 1e-6
WARMUP, DEPTH, MASS = 40, 4, 0.5


def examples(worlds, task):
    f = (worlds[:, None] // (4 ** torch.arange(4))) % 4
    f = f.repeat_interleave(4, dim=0)
    q = torch.arange(4).repeat(len(worlds))[:, None]
    ids = torch.cat((4 * torch.arange(4)[None, :] + f, q), dim=1)
    if task == 'pointer':
        y = f.gather(1, f.gather(1, q))
    elif task == 'xor_repair':
        y = f.gather(1, (q + 1) % 4) ^ f.gather(1, (q + 2) % 4)
    else:
        raise ValueError(task)
    return ids, y.flatten()


def split(task):
    worlds = torch.randperm(256, generator=torch.Generator().manual_seed(603))
    train, candidates, dev, confirm = worlds.split((128, 32, 48, 48))
    a, b = examples(candidates[:16], task)
    pick = 4 * torch.arange(16) + torch.arange(16) % 4
    return examples(train, task), (a[pick], b[pick]), examples(dev, task), examples(confirm, task)


def losses(p, batch, auxiliary=True):
    x, y = batch
    h = p['embed'][x]
    total = h.new_zeros(len(x))
    for t in range(DEPTH):
        h, _ = step(h, p)
        if auxiliary or t == DEPTH - 1:
            weight = 1.0 if t == DEPTH - 1 else 0.1 / DEPTH
            total = total + weight * torch.nn.functional.cross_entropy(h[:, -1] @ p['read'], y, reduction='none')
    return total


def leaf(p):
    return {k: v.detach().requires_grad_() for k, v in p.items()}


def grads(loss, p, graph=False):
    return dict(zip(p, torch.autograd.grad(loss, tuple(p.values()), create_graph=graph), strict=True))


def adam(p, m, v, g, t):
    mm = {k: B1 * m[k] + (1 - B1) * g[k] for k in p}
    vv = {k: B2 * v[k] + (1 - B2) * g[k].square() for k in p}
    # Smooth epsilon inside the square root, including at zero second moment.
    pp = {k: p[k] - LR * (mm[k] / (1 - B1**t)) / (vv[k] / (1 - B2**t) + EPS**2).sqrt() for k in p}
    return pp, mm, vv


def detached(state):
    return tuple({k: x.detach() for k, x in part.items()} for part in state)


def objective(p, batch, candidate, w, first):
    base = losses(p, batch).mean()
    return (1 - MASS) * base + MASS * (losses(p, candidate) @ w) if first else base


def warm(seed, batch):
    p = params(seed, d=8, m=12)
    m, v = ({k: torch.zeros_like(x) for k, x in p.items()} for _ in range(2))
    gen = torch.Generator().manual_seed(seed + 5000)
    x, y = batch
    idx = torch.randint(len(x), (WARMUP + 4, 32), generator=gen)
    batches = [(x[i], y[i]) for i in idx]
    for t, b in enumerate(batches[:WARMUP], 1):
        p = leaf(p)
        g = grads(losses(p, b).mean(), p)
        p, m, v = detached(adam(p, m, v, g, t))
    return (p, m, v), batches[WARMUP:]


def unroll(initial, batches, candidate, w, graph=False, keep=False):
    p, m, v = initial
    records = []
    p = leaf(p)
    for j, batch in enumerate(batches):
        t = WARMUP + j + 1
        if not graph:
            p = leaf(p)
        g = grads(objective(p, batch, candidate, w, j == 0), p, graph)
        pp, mm, vv = adam(p, m, v, g, t)
        if keep:
            records.append((detached((p, m, v)), {k: z.detach() for k, z in g.items()}, detached((pp, mm, vv))))
        p, m, v = (pp, mm, vv) if graph else detached((pp, mm, vv))
    return p, records


def hyper_reference(initial, batches, candidate, w, dev):
    w = w.detach().requires_grad_()
    p, _ = unroll(initial, batches, candidate, w, graph=True)
    loss = losses(p, dev, False).mean()
    return torch.autograd.grad(loss, w)[0].detach()


def hyper_explicit(initial, batches, candidate, w, dev):
    """Analytic optimizer pullback; local mixed HVPs via autograd, no full meta tape."""
    p, records = unroll(initial, batches, candidate, w, keep=True)
    p = leaf(p)
    a = grads(losses(p, dev, False).mean(), p)
    b, c = ({k: torch.zeros_like(x) for k, x in p.items()} for _ in range(2))
    dw = torch.zeros_like(w)
    for j in reversed(range(len(batches))):
        (p, _, _), g, (_, mm, vv) = records[j]
        t = WARMUP + j + 1
        c1, c2 = 1 / (1 - B1**t), 1 / (1 - B2**t)
        d = {k: (c2 * vv[k] + EPS**2).sqrt() for k in p}
        bm = {k: b[k] - LR * c1 * a[k] / d[k] for k in p}
        cv = {k: c[k] + LR * c1 * c2 * a[k] * mm[k] / (2 * d[k]**3) for k in p}
        ag = {k: (1 - B1) * bm[k] + 2 * (1 - B2) * g[k] * cv[k] for k in p}
        p = leaf(p)
        ww = w.detach().requires_grad_()
        gg = grads(objective(p, batches[j], candidate, ww, j == 0), p, True)
        dot = sum((gg[k] * ag[k]).sum() for k in p)
        inputs = tuple(p.values()) + ((ww,) if j == 0 else ())
        hv = torch.autograd.grad(dot, inputs)
        a = {k: a[k] + z for k, z in zip(p, hv[:len(p)], strict=True)}
        b = {k: B1 * bm[k] for k in p}
        c = {k: B2 * cv[k] for k in p}
        if j == 0:
            dw = hv[-1]
    return dw.detach()


def evaluate(initial, batches, candidate, w, dev, confirm):
    p, _ = unroll(initial, batches, candidate, w)
    with torch.no_grad():
        return torch.stack((losses(p, dev, False).mean(), losses(p, confirm, False).mean()))


def rank_correlation(x, y):
    # Continuous losses; rank averaging for ties.
    def rank(z):
        return ((z[:, None] > z).sum(1) + 0.5 * ((z[:, None] == z).sum(1) - 1)).double()
    return torch.corrcoef(torch.stack((rank(x), rank(y))))[0, 1].item()


def trial(seed, task):
    train, candidate, dev, confirm = split(task)
    initial, schedule = warm(seed, train)
    n = len(candidate[0])
    w = torch.full((n,), 1 / n, dtype=torch.float64)
    directions = torch.eye(n, dtype=w.dtype) - w
    rows = []
    for horizon in (1, 4):
        batches = schedule[:horizon]
        ref = hyper_reference(initial, batches, candidate, w, dev)
        adj = hyper_explicit(initial, batches, candidate, w, dev)
        assert torch.isfinite(adj).all()
        parity = (ref - adj).abs().max().item()
        assert parity < 1e-10
        base = evaluate(initial, batches, candidate, w, dev, confirm)
        predicted = directions @ adj
        # Verify all tangent directions using central differences within simplex.
        eps = 1e-3
        finite = torch.stack([(evaluate(initial, batches, candidate, w + eps*d, dev, confirm)[0]
                               - evaluate(initial, batches, candidate, w - eps*d, dev, confirm)[0])
                              / (2*eps) for d in directions])
        fd = (predicted - finite).abs().max().item()
        assert fd < 1e-6
        actual = torch.stack([evaluate(initial, batches, candidate, e, dev, confirm)
                              for e in torch.eye(n, dtype=w.dtype)]) - base
        chosen = predicted.argmin().item()
        oracle = actual[:, 0].argmin().item()  # Dev-only discrete oracle.
        with torch.no_grad():
            hard = losses(initial[0], candidate).argmax().item()
        # Matched mass, same number of updates; lower change is better.
        rows.append(dict(seed=seed, task=task, horizon=horizon, parity_max_abs=parity,
                         finite_difference_max_abs=fd, base=base.tolist(), predicted=predicted.tolist(),
                         exact_changes=actual.tolist(), spearman_dev=rank_correlation(predicted, actual[:, 0]),
                         spearman_confirm=rank_correlation(predicted, actual[:, 1]),
                         chosen=chosen, dev_oracle=oracle, hard_example=hard,
                         chosen_change=actual[chosen].tolist(), oracle_change=actual[oracle].tolist(),
                         hard_change=actual[hard].tolist(), random_mean_change=actual.mean(0).tolist(),
                         selected_dev_rank=int((actual[:, 0] < actual[chosen, 0]).sum().item())+1))
    return rows


def main():
    torch.set_num_threads(1)
    start = time.perf_counter()
    rows = [r for task in ('pointer', 'xor_repair') for seed in (11, 23, 37) for r in trial(seed, task)]
    assert all(math.isfinite(r['spearman_dev']) for r in rows)
    print(json.dumps(dict(torch=torch.__version__, warmup=WARMUP, depth=DEPTH, mass=MASS,
                          split_seed=603, rows=rows, seconds=time.perf_counter()-start), indent=2))


if __name__ == '__main__':
    main()
