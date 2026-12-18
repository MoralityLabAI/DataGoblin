"""CAD-04: repeated finite-world curriculum selection."""
import json
import time

import torch

POLICIES = ('random', 'hard', 'diverse', 'alignment', 'hyper1', 'hyper4', 'oracle4')
TASKS = ('pointer', 'xor', 'pointer3')
N, ROUNDS, HORIZON, WARM = 8, 4, 4, 40


def model(seed):
    g = torch.Generator().manual_seed(seed)
    shapes = [(16, 8), (8, 8), (8, 8), (8, 8), (8, 4)]
    return tuple(torch.randn(s, generator=g, dtype=torch.float64) * 0.25 for s in shapes)


def losses(p, batch, aux=True):
    emb, q, k, v, read = p
    x, y = batch
    h = emb[x]
    mask = torch.ones(5, 5, dtype=torch.bool).triu(1)
    loss = h.new_zeros(len(x))
    for t in range(4):
        z = h * (h.square().mean(-1, keepdim=True) + 1e-5).rsqrt()
        a = ((z @ q) @ (z @ k).transpose(-1, -2) / 8**0.5).masked_fill(mask, -torch.inf).softmax(-1)
        h = h + 0.2 * (a @ (z @ v)).tanh()
        logits = h[:, -1] @ read
        if aux or t == 3:
            loss = loss + (1 if t == 3 else 0.025) * torch.nn.functional.cross_entropy(logits, y, reduction='none')
    return loss, logits


def examples(worlds, task):
    f = ((worlds[:, None] // (4 ** torch.arange(4))) % 4).repeat_interleave(4, 0)
    q = torch.arange(4).repeat(len(worlds))[:, None]
    ids = torch.cat((4 * torch.arange(4)[None, :] + f, q), 1)
    y = f.gather(1, f.gather(1, q))
    if task == 'pointer3':
        y = f.gather(1, y)
    elif task == 'xor':
        y = f.gather(1, (q + 1) % 4) ^ f.gather(1, (q + 2) % 4)
    return ids, y.flatten()


def leaf(p):
    return tuple(x.detach().requires_grad_() for x in p)


def update(state, batch, t, candidate=None, w=None, graph=False):
    p, m, v = state
    if not graph:
        p = leaf(p)
    loss = losses(p, batch)[0].mean()
    if candidate is not None:
        loss = 0.5 * loss + 0.5 * (losses(p, candidate)[0] @ w)
    g = torch.autograd.grad(loss, p, create_graph=graph)
    mm = tuple(0.9 * a + 0.1 * b for a, b in zip(m, g, strict=True))
    vv = tuple(0.999 * a + 0.001 * b.square() for a, b in zip(v, g, strict=True))
    pp = tuple(a - 0.003 * b / (1 - 0.9**t) / (c / (1 - 0.999**t) + 1e-12).sqrt()
               for a, b, c in zip(p, mm, vv, strict=True))
    result = pp, mm, vv
    return result if graph else tuple(tuple(x.detach() for x in part) for part in result)


def roll(state, schedule, t, candidate, w, graph=False):
    if graph:
        state = leaf(state[0]), state[1], state[2]
    for j, batch in enumerate(schedule):
        state = update(state, batch, t + j, candidate if j == 0 else None, w, graph)
    return state


def evaluate(state, batch):
    with torch.no_grad():
        loss, logits = losses(state[0], batch, False)
        return float(loss.mean()), float((logits.argmax(-1) == batch[1]).double().mean())


def select(policy, state, schedule, t, cand, dev, train, draw):
    if policy == 'random':
        return draw, 0, 0
    if policy == 'hard':
        with torch.no_grad():
            return int(losses(state[0], cand)[0].argmax()), 0, 0
    if policy == 'diverse':
        dist = (cand[0][:, None, :4] != train[0][None, :, :4]).sum(-1).double()
        return int(dist.mean(1).argmax()), 0, 0
    if policy == 'alignment':
        p = leaf(state[0])
        d = torch.autograd.grad(losses(p, dev, False)[0].mean(), p)
        scores = []
        for j in range(N):
            g = torch.autograd.grad(losses(p, (cand[0][j:j+1], cand[1][j:j+1]))[0].mean(), p)
            scores.append(sum((a*b).sum() for a, b in zip(d, g, strict=True)))
        return int(torch.stack(scores).argmax()), N+1, 0
    if policy == 'oracle4':
        scores = [evaluate(roll(state, schedule, t, cand, w), dev)[0] for w in torch.eye(N, dtype=torch.float64)]
        return min(range(N), key=scores.__getitem__), N*HORIZON, 0
    h = 1 if policy == 'hyper1' else HORIZON
    w = torch.full((N,), 1/N, dtype=torch.float64, requires_grad=True)
    p = roll(state, schedule[:h], t, cand, w, True)[0]
    s = torch.autograd.grad(losses(p, dev, False)[0].mean(), w)[0]
    assert torch.isfinite(s).all()
    return int(s.argmin()), h+1, h


def panel(task, seed, model_seed):
    gen = torch.Generator().manual_seed(seed)
    tr, pool, dv, cf = torch.randperm(256, generator=gen).split((128, 32, 48, 48))
    train, dev, confirm = (examples(z, task) for z in (tr, dv, cf))
    x, y = examples(pool, task)
    pick = 4*torch.arange(32) + torch.randint(4, (32,), generator=gen)
    candidates = [(x[pick[j:j+N]], y[pick[j:j+N]]) for j in range(0, 32, N)]
    idx = torch.randint(len(train[0]), (WARM+ROUNDS*HORIZON, 32), generator=gen)
    batches = [(train[0][i], train[1][i]) for i in idx]
    draws = torch.randint(N, (ROUNDS,), generator=gen).tolist()
    p = model(model_seed)
    state = p, tuple(torch.zeros_like(z) for z in p), tuple(torch.zeros_like(z) for z in p)
    for t, batch in enumerate(batches[:WARM], 1):
        state = update(state, batch, t)
    rows = []
    for policy in POLICIES:
        s, sec, ng, nh, picks = state, 0., 0, 0, []
        for r, cand in enumerate(candidates):
            off = WARM+r*HORIZON
            schedule = batches[off:off+HORIZON]
            start = time.perf_counter()
            i, g, h = select(policy, s, schedule, off+1, cand, dev, train, draws[r])
            sec += time.perf_counter()-start
            ng += g
            nh += h
            picks.append(int(pool[r*N+i]))
            s = roll(s, schedule, off+1, cand, torch.eye(N, dtype=torch.float64)[i])
        rows.append(dict(policy=policy, selection_seconds=sec, selector_grad_calls=ng, selector_hvp_steps=nh,
                         selected_worlds=picks, dev=evaluate(s, dev), confirm=evaluate(s, confirm)))
    return dict(task=task, split_seed=seed, model_seed=model_seed, baseline=evaluate(state, confirm), rows=rows,
                split=dict(train=tr.tolist(), candidate=pool.tolist(), dev=dv.tolist(), confirm=cf.tolist()))


def main():
    torch.set_num_threads(1)
    start = time.perf_counter()
    panels = [panel(task, seed, 11+j*12) for task in TASKS for j, seed in enumerate((603, 719, 881))]
    print(json.dumps(dict(torch=torch.__version__, panels=panels, rounds=ROUNDS, horizon=HORIZON,
                          warmup=WARM, candidate_mass=0.5, seconds=time.perf_counter()-start), indent=2))


if __name__ == '__main__':
    main()
