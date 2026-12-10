"""SYNVAL-04: joint-family causal prefix state prediction."""
import argparse
import copy
import hashlib
import json
import random
import time
from itertools import product

import torch
from torch import nn

N = 7
# Four maps per family; table definitions frozen before training.
RULES = (
    ((1, 1), (1, 2), (1, 3), (1, 4)),
    ((1, 1), (1, 2), (2, 0), (3, 0)),
    ((2, 0), (3, 0), (4, 0), (5, 0)),
    ((2, 1), (3, 2), (4, 3), (6, 4)),
    ('shift', 'swap', 'inv', 'mul3'),
    (101, 102, 103, 104),
    ('shift', 'reverse', 'shift2', 'reflect2'),
    (201, 202, 203, 204),
    ('inc', 'dec', 'halve', 'doublecap'),
    ('shift', 'mul3', 'zero', 'one'),
    ('square', 'halve', 'reverse', 'shift2'),
    (301, 302, 303, 304),
    ((1, 1), (1, 2), (2, 0), (3, 0)),
    ('evenstep', 'oddstep', 'swap', 'square'),
    ((1, 1), (1, 2), (1, 3), (1, 4)),
    ('shift', 'inv', 'halve', 'evenstep'),
)
NAMES = ('additive', 'affine_original', 'multiplicative', 'affine_mixed', 'swap_cycle', 'random_perm_a',
         'dihedral', 'random_perm_b', 'clamp', 'reset_mix', 'fold', 'random_maps', 'conjugate_affine',
         'conditional', 'conjugate_add', 'mixed_maps')
ARMS = ('endpoint', 'uniform', 'gap', 'low_l8', 'random', 'full')


def table(i):
    maps = []
    for r in RULES[i]:
        if isinstance(r, tuple):
            m = [(r[0] * x + r[1]) % N for x in range(N)]
        elif isinstance(r, int):
            rng = random.Random(r)
            m = list(range(N))
            if i in (5, 7):
                rng.shuffle(m)
            else:
                m = [rng.randrange(N) for _ in m]
        else:
            m = [{'shift': (x + 1) % N, 'shift2': (x + 2) % N,
                  'swap': 1 - x if x < 2 else x, 'inv': pow(x, -1, N) if x else 0,
                  'mul3': 3 * x % N, 'reverse': (-x) % N, 'reflect2': (2 - x) % N,
                  'inc': min(6, x + 1), 'dec': max(0, x - 1), 'halve': x // 2,
                  'doublecap': min(6, 2 * x), 'zero': 0, 'one': 1, 'square': x * x % N,
                  'evenstep': (x + 1) % N if x % 2 == 0 else x,
                  'oddstep': (x + 2) % N if x % 2 else x}[r] for x in range(N)]
        if i in (12, 14):
            p = [3, 0, 5, 1, 6, 2, 4]
            m = [p[m[p.index(x)]] for x in range(N)]
        maps.append(m)
    return maps


def encode(roots):
    rows = []
    for i in range(16):
        maps = table(i)
        frows = []
        for g in roots:
            comp = list(range(N))
            prefixes = []
            for op in g:
                comp = [maps[op][v] for v in comp]
                prefixes.append(comp)
            for x in range(N):
                y, trace = x, []
                for op in g:
                    y = maps[op][y]
                    trace.append(y)
                assert trace == [p[x] for p in prefixes]
                frows.append(([i, x + 16, *[op + 23 for op in g]], trace))
        rows.append(frows)
    return (torch.tensor([[x for x, y in r] for r in rows]),
            torch.tensor([[y for x, y in r] for r in rows]))


def datasets():
    roots = sorted(product(range(4), repeat=4), key=lambda g: hashlib.sha256(bytes(g)).digest())
    tr, sc, te = roots[:192], roots[192:224], roots[224:]
    assert not (set(tr) & set(sc) or set(tr) & set(te) or set(sc) & set(te))
    # Eight suffix partners per root, fixed before training, to limit CPU work.
    return encode(tr), [(encode(r), encode([a + b for a in r for b in r[:8]])) for r in (sc, te)]


class Model(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.emb = nn.Embedding(27, 48)
        if kind == 'gru':
            self.cell = nn.GRU(48, 64, batch_first=True)
            self.head = nn.Linear(64, 7)
        else:
            # Independent causal token mixer: GRU replaced by stacked causal convolutions.
            self.layers = nn.ModuleList(nn.Conv1d(48, 48, 3, dilation=d) for d in (1, 2, 4, 8))
            self.proj = nn.Linear(48, 7)

    def forward(self, x):
        h = self.emb(x)
        if self.kind == 'gru':
            h, _ = self.cell(h)
            return self.head(h[:, 2:])
        h = h.transpose(1, 2)
        for layer in self.layers:
            h = h + torch.relu(layer(nn.functional.pad(h, (2 * layer.dilation[0], 0))))
        return self.proj(h.transpose(1, 2)[:, 2:])


def measure(model, sets):
    result = []
    with torch.no_grad():
        for x, y in sets:
            pred = []
            for a in x.flatten(0, 1).split(512):
                pred.append(model(a).argmax(-1))
            ok = torch.cat(pred).reshape_as(y) == y
            result.append(ok[:, :, -1].float().mean(1).tolist())
    return result


def train(model, data, arm, steps, seed, selected, per_family):
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    gen = torch.Generator().manual_seed(seed)
    maskgen = torch.Generator().manual_seed(seed + 100000)
    x, y = data
    labels = 0
    for _ in range(steps):
        ids = torch.randint(x.shape[1], (16, per_family), generator=gen)
        idx = torch.arange(16)[:, None]
        xx, yy = x[idx, ids].flatten(0, 1), y[idx, ids].flatten(0, 1)
        mask = torch.zeros((16, per_family, 4), dtype=torch.bool)
        mask[:, :, -1] = True
        if arm == 'uniform':
            for i in range(16):
                mask[i, torch.randperm(per_family, generator=maskgen)[:per_family // 2], :3] = True
        elif arm == 'full':
            mask.fill_(True)
        elif arm != 'endpoint':
            mask[selected, :, :3] = True
        mask = mask.flatten(0, 1)
        loss = nn.functional.cross_entropy(model(xx)[mask], yy[mask])
        opt.zero_grad()
        loss.backward()
        opt.step()
        labels += int(mask.sum())
    examples = steps * per_family * 16
    assert labels == examples * (1 if arm == 'endpoint' else 4 if arm == 'full' else 2.5)
    return {'examples': examples, 'input_tokens': 6 * examples, 'labels': labels}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kind', choices=('gru', 'conv'), default='gru')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--warmup', type=int, default=480)
    p.add_argument('--repair', type=int, default=320)
    p.add_argument('--per-family', type=int, default=8)
    a = p.parse_args()
    assert a.per_family > 0 and a.per_family % 2 == 0 and min(a.warmup, a.repair) > 0
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    start = time.perf_counter()
    data, (screen, test) = datasets()
    model = Model(a.kind)
    pilot_cost = train(model, data, 'endpoint', a.warmup, a.seed, [], a.per_family)
    p4, p8 = measure(model, screen)
    base = measure(model, test)
    ranking = {'gap': sorted(range(16), key=lambda i: (-(p4[i] - p8[i]), i))[:8],
               'low_l8': sorted(range(16), key=lambda i: (p8[i], i))[:8],
               'random': sorted(random.Random(a.seed + 300000).sample(range(16), 8))}
    rows = []
    for arm in ARMS:
        branch = copy.deepcopy(model)
        cost = train(branch, data, arm, a.repair, a.seed + 20000, ranking.get(arm, []), a.per_family)
        l4, l8 = measure(branch, test)
        rows.append({'arm': arm, 'l4': l4, 'l8': l8, **cost})
    print(json.dumps({'kind': a.kind, 'seed': a.seed, 'pilot_cost': pilot_cost, 'p4': p4, 'p8': p8,
                      'base': base, 'selected': ranking, 'rows': rows, 'seconds': time.perf_counter() - start}))


if __name__ == '__main__':
    main()
