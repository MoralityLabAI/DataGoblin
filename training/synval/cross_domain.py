"""SYNVAL-19: shared causal learner and token-priced cross-domain allocation."""
import argparse
import copy
import json
import time
from collections import Counter, defaultdict

import torch
from cross_world import ANSWER, DOMAINS, EOS, POSITIONS, VOCAB, data
from torch import nn

BATCH = 64
UNIT = BATCH * POSITIONS
ARMS = ('uniform', *DOMAINS)
LR = .0003


class LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, 32)
        self.cell = nn.GRU(32, 64, batch_first=True)
        self.head = nn.Linear(64, VOCAB)

    def forward(self, x, hidden=None):
        h, hidden = self.cell(self.emb(x), hidden)
        return self.head(h), hidden


def quota(arm):
    return [16] * 4 if arm == 'uniform' else [40 if d == arm else 8 for d in DOMAINS]


def snapshot(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


class Trainer:
    def __init__(self, model, train, game, arm, seed, state=None):
        self.model = copy.deepcopy(model)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=.003 if state is None else LR)
        if state is not None:
            self.opt.load_state_dict(copy.deepcopy(state))
            for g in self.opt.param_groups:
                g['lr'] = LR
        self.train, self.game, self.arm = train, game, arm
        self.rng = [torch.Generator().manual_seed(seed + 10000 * i) for i in range(4)]
        self.steps = 0
        self.counts = [0] * 4

    def extend(self, steps):
        for _ in range(steps):
            rows = []
            for i, (d, n) in enumerate(zip(DOMAINS, quota(self.arm), strict=True)):
                pool = self.game[1 + self.steps % 3][0] if d == 'game' else self.train[d]
                ids = torch.randint(len(pool), (n,), generator=self.rng[i])
                rows.append(pool[ids])
                self.counts[i] += n
            seq = torch.cat(rows)
            assert seq.shape == (BATCH, POSITIONS + 1)
            logits, _ = self.model(seq[:, :-1])
            loss = nn.functional.cross_entropy(logits.reshape(-1, VOCAB), seq[:, 1:].reshape(-1))
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            self.steps += 1
        assert self.counts == [n * self.steps for n in quota(self.arm)]


@torch.no_grad()
def answer(model, prompts):
    preds, oks = [], []
    for x in prompts.split(256):
        logits, hidden = model(x)
        token = logits[:, -1].argmax(-1)
        logits, _ = model(token[:, None], hidden)
        pred = token - ANSWER
        preds.append(pred)
        oks.append((pred >= 0) & (pred < 6) & (logits[:, -1].argmax(-1) == EOS))
    return torch.cat(preds), torch.cat(oks)


def classification(model, rows):
    p, valid = answer(model, rows[:, :-2])
    target = rows[:, -2] - ANSWER
    ok = valid & (p == target)
    counts = torch.bincount(target)
    hits = torch.bincount(target[ok], minlength=len(counts))
    present = counts > 0
    result = {'utility': float(ok.float().mean()), 'macro': float((hits[present] / counts[present]).mean()),
              'format': float(valid.float().mean()), 'n': len(rows), 'queries': len(rows)}
    if (rows[:, 1] == 18).all():
        unchanged = rows[:, 8] == target
        result.update(retained_correct=float(ok[unchanged].float().mean()),
                      corrected=float(ok[~unchanged].float().mean()))
    return result


def gameplay(model, pool):
    rows, q, optimum = pool
    x = rows[:, :-2].clone()
    n = len(rows)
    budget = x[:, 2].clone()
    score = torch.zeros(n, dtype=torch.long)
    alive = torch.ones(n, dtype=torch.bool)
    first = None
    for j in range(3):
        p, valid = answer(model, x)
        cost, gain = x[:, 3], x[:, 4]
        legal = valid & ((p == 0) | ((p == 1) & (budget >= cost)))
        if j == 0:
            first = float((legal & (q.gather(1, p.clamp(0, 1)[:, None]).squeeze(1) == optimum)).float().mean())
        alive &= legal
        take = alive & (p == 1)
        score += gain * take
        budget = torch.where(take, budget - cost, torch.where(alive & (p == 0), (budget + 1).clamp_max(5), budget))
        x[:, 2] = budget
        x[:, 3:7] = x[:, 5:9].clone()
        x[:, 7:9] = 0
    assert (score <= optimum).all()
    return {'utility': float(score.sum()) / max(1, int(optimum.sum())),
            'first': first, 'format': float(alive.float().mean()),
            'optimal': float(((score == optimum) & alive).float().mean()), 'n': n, 'queries': 3 * n}


def evaluate(model, plain, game):
    result = {d: classification(model, plain[d]) for d in DOMAINS if d != 'game'}
    result['game'] = gameplay(model, game[3])
    return result


def mean(scores):
    return sum(scores[d]['utility'] for d in DOMAINS) / len(DOMAINS)


def acceptable(scores, base, best):
    return mean(scores) >= mean(best) + .002 and all(scores[d]['utility'] >= base[d]['utility'] - .02 for d in DOMAINS)


def screen_pool(dev, game, roots):
    # Full variants of a fixed prefix of calibration roots; final test is untouched.
    return ({d: dev[d][:roots * k] for d, k in (('math', 5), ('register', 4), ('repair', 6))},
            {3: tuple(x[:roots * 6] for x in game[3])})


def score_cost(scores):
    return POSITIONS * sum(v['queries'] for v in scores.values())


def shortcut(train, dev, test):
    """Training-only marginal/single-field/two-field frequency baselines; choose on dev."""
    candidates = [(), *((i,) for i in range(7)), *((i, j) for i in range(7) for j in range(i + 1, 7))]
    out = {}
    for d in ('math', 'register', 'repair'):
        tr = train[d].tolist()
        fallback = Counter(r[-2] for r in tr)
        majority = min(fallback, key=lambda y: (-fallback[y], y))
        best = None
        for fields in candidates:
            counts = defaultdict(Counter)
            for r in tr:
                counts[tuple(r[2 + i] for i in fields)][r[-2]] += 1
            table = {k: min(c, key=lambda y: (-c[y], y)) for k, c in counts.items()}
            def acc(rows, table=table, fields=fields, majority=majority):
                return sum(table.get(tuple(r[2 + i] for i in fields), majority) == r[-2] for r in rows) / len(rows)
            score = acc(dev[d].tolist())
            if best is None or score > best[0]:
                best = (score, fields, table)
        score, fields, table = best
        actual = sum(table.get(tuple(r[2 + i] for i in fields), majority) == r[-2]
                     for r in test[d].tolist()) / len(test[d])
        out[d] = {'dev': score, 'test': actual, 'fields': fields}
    return out


def greedy(game):
    rows, _, values = game[3]
    budget = rows[:, 2].clone()
    score = torch.zeros(len(rows), dtype=torch.long)
    for j in range(3):
        cost, reward = rows[:, 3 + 2 * j], rows[:, 4 + 2 * j]
        take = budget >= cost
        score += reward * take
        budget = torch.where(take, budget - cost, (budget + 1).clamp_max(5))
    return float(score.sum()) / max(1, int(values.sum()))


def run(seed, pilot_steps, steps, probe, roots, smoke):
    start = time.perf_counter()
    (train, dev, test), (gt, gd, ge), counts = data()
    torch.manual_seed(seed)
    initial = LM()
    pilot = Trainer(initial, train, gt, 'uniform', seed + 100000)
    pilot.extend(pilot_steps)
    initial = pilot.model
    state = pilot.opt.state_dict()
    sd, sg = screen_pool(dev, gd, roots)
    base = evaluate(initial, sd, sg)
    charge = score_cost(base)
    cap = steps * UNIT
    initial_cost = 4 * probe * UNIT + 5 * charge
    final_steps = probe + (cap - initial_cost - charge) // UNIT
    assert final_steps > probe and final_steps < steps
    headroom_steps = (cap - charge) // UNIT
    assert final_steps <= headroom_steps <= steps
    dev_rows, weights, static, shorter = {}, {}, {}, {}
    for arm in ARMS:
        t = Trainer(initial, train, gt, arm, seed + 200000, state)
        if arm != 'uniform':
            t.extend(probe)
            dev_rows[arm] = evaluate(t.model, sd, sg)
            weights[arm, probe] = snapshot(t.model)
            t.extend(final_steps - probe)
            # For the simulation, only the selected branch's later score is consulted.
            weights[arm, final_steps] = snapshot(t.model)
        t.extend(headroom_steps - t.steps)
        shorter[arm] = snapshot(t.model)
        t.extend(steps - t.steps)
        static[arm] = snapshot(t.model)
    eligible = [a for a in DOMAINS if acceptable(dev_rows[a], base, base)]
    selected = max(eligible, key=lambda a: (mean(dev_rows[a]), -DOMAINS.index(a))) if eligible else None
    retained = 0
    ledger = {'train': 4 * probe * UNIT, 'screen': 5 * charge, 'selected': selected, 'retained': 0,
              'dev_base': base, 'dev_probe': dev_rows}
    adaptive_weights = snapshot(initial)
    if selected is not None:
        adaptive_weights = weights[selected, probe]
        retained = probe
        check = LM()
        check.load_state_dict(weights[selected, final_steps])
        later = evaluate(check, sd, sg)
        ledger['dev_final'] = later
        ledger['train'] += (final_steps - probe) * UNIT
        ledger['screen'] += charge
        if acceptable(later, base, dev_rows[selected]):
            adaptive_weights = weights[selected, final_steps]
            retained = final_steps
    ledger['retained'] = retained
    charged = ledger['train'] + ledger['screen']
    assert charged <= cap
    if selected is not None:
        assert charged + UNIT > cap
    matched = Trainer(initial, train, gt, 'uniform', seed + 200000, state)
    matched.extend(charged // UNIT)
    assert 0 <= charged - matched.steps * UNIT < UNIT
    # Freeze all policies before opening test labels.
    models = {'no_update': snapshot(initial), **static, 'adaptive': adaptive_weights,
              'uniform_at_adaptive_cost': snapshot(matched.model)}
    headroom = max(DOMAINS, key=lambda d: (1 - base[d]['utility'], -DOMAINS.index(d)))
    models['headroom'] = shorter[headroom]
    results = {}
    check = LM()
    for arm, w in models.items():
        check.load_state_dict(w)
        scores = evaluate(check, test, ge)
        for r in scores.values():
            assert 0 <= r['utility'] <= 1 and 0 <= r['format'] <= 1
        positions = (0 if arm == 'no_update' else charged if arm == 'adaptive' else
                     matched.steps * UNIT if arm == 'uniform_at_adaptive_cost' else
                     headroom_steps * UNIT + charge if arm == 'headroom' else cap)
        results[arm] = {'scores': scores, 'mean': mean(scores), 'charged': positions}
    assert len(results) == 9
    if retained == 0:
        assert results['adaptive']['scores'] == results['no_update']['scores']
    assert results['headroom']['charged'] <= cap < results['headroom']['charged'] + UNIT
    return {'seed': seed, 'pilot_steps': pilot_steps, 'steps': steps, 'probe': probe, 'roots': roots,
            'params': sum(p.numel() for p in initial.parameters()), 'root_counts': counts,
            'data_counts': {d: [len(z[d]) for z in (train, dev, test)] for d in DOMAINS if d != 'game'},
            'game_counts': [{n: len(v[0]) for n, v in z.items()} for z in (gt, gd, ge)],
            'ledger': ledger, 'headroom': headroom, 'results': results,
            'shortcuts': {} if smoke else shortcut(train, dev, test), 'greedy': {'dev': greedy(gd), 'test': greedy(ge)},
            'audited_rows': len(results), 'seconds': time.perf_counter() - start}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, default=1600)
    p.add_argument('--pilot', type=int, default=2048)
    p.add_argument('--steps', type=int, default=512)
    p.add_argument('--probe', type=int, default=32)
    p.add_argument('--roots', type=int, default=16)
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    assert a.pilot > 0 and a.probe > 0 and 0 < a.roots <= 60
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(run(a.seed, a.pilot, a.steps, a.probe, a.roots, a.smoke), allow_nan=False))


if __name__ == '__main__':
    main()
