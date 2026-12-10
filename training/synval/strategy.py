"""SYNVAL-14: exact finite-horizon resource decisions, full next-token loss."""
import argparse
import json
import time
from itertools import product

import torch
from strategy_world import ACT0, ACT1, ARMS, BATCH, CAPS, EOS, FAMILIES, MARKERS, MAX_BUDGET, VOCAB, datasets
from torch import nn


class LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, 32)
        self.cell = nn.GRU(32, 64, batch_first=True)
        self.head = nn.Linear(64, VOCAB)

    def forward(self, x, hidden=None):
        h, hidden = self.cell(self.emb(x), hidden)
        return self.head(h), hidden


@torch.no_grad()
def answer(model, x):
    marker = torch.full((len(x), 1), MARKERS['decision'], dtype=torch.long)
    logits, hidden = model(torch.cat((x, marker), dim=1))
    pred = logits[:, -1].argmax(-1)
    logits, _ = model(pred[:, None], hidden)
    return pred - ACT0, ((pred == ACT0) | (pred == ACT1)) & (logits[:, -1].argmax(-1) == EOS)


def outcomes(family, x, actions, valid, q, values):
    legal = valid & (actions >= 0) & (actions <= 1)
    chosen = q.gather(1, actions.clamp(0, 1)[:, None]).squeeze(1)
    legal &= chosen >= 0
    opt = legal & (chosen == values)
    hard = (q[:, 1] >= 0) & (q[:, 0] != q[:, 1])
    # Strict counterfactual pair: adjacent budget rows, both unique feasible optima flip.
    pair = hard[:-1] & hard[1:] & (x[1:, 1] == x[:-1, 1] + 1)
    pair &= (x[:-1, 3:] == x[1:, 3:]).all(1) & (q[:-1].argmax(1) != q[1:].argmax(1))
    return {'n': len(x), 'optimal': float(opt.float().mean()), 'legal': float(legal.float().mean()),
            'hard_n': int(hard.sum()), 'hard_optimal': float(opt[hard].float().mean()) if hard.any() else None,
            'pair_n': int(pair.sum()),
            'pair_both': float((opt[:-1] & opt[1:])[pair].float().mean()) if pair.any() else None,
            'opportunity_regret': float((values - torch.where(legal, chosen, 0)).sum()) / max(1, int(values.sum()))}


@torch.no_grad()
def evaluate(family, model, pool):
    result = {}
    for length, (x, q, value) in pool.items():
        actions, valid = zip(*(answer(model, xx) for xx in x.split(256)), strict=True)
        actions, valid = torch.cat(actions), torch.cat(valid)
        row = outcomes(family, x, actions, valid, q, value)
        b = x[:, 1].clone()
        score = torch.zeros(len(x), dtype=torch.long)
        alive = torch.ones(len(x), dtype=torch.bool)
        for j in range(length):
            suffix = x[:, 3 + 2 * j:]
            xx = torch.cat((x[:, :1], b[:, None], torch.full_like(b[:, None], length - j), suffix), dim=1)
            a, ok = zip(*(answer(model, z) for z in xx.split(256)), strict=True)
            a, ok = torch.cat(a), torch.cat(ok)
            cost, reward = suffix[:, 0], suffix[:, 1]
            legal = ok & ((a == 0) | ((a == 1) & (b >= cost)))
            alive &= legal
            take = alive & (a == 1)
            score += reward * take
            b = torch.where(take, b - cost, torch.where(alive & (a == 0) & (family == 'recharge'),
                                                         (b + 1).clamp_max(MAX_BUDGET), b))
        assert (score <= value).all()
        row.update(rollout_fraction=float(score.sum()) / max(1, int(value.sum())),
                   rollout_optimal=float(((score == value) & alive).float().mean()),
                   rollout_legal=float(alive.float().mean()),
                   rollout_positions=len(x) * sum(2 * n + 5 for n in range(1, length + 1)),
                   rollout_generated=len(x) * 2 * length)
        result[str(length)] = row
    return result


def greedy(family, pool):
    result = {}
    for length, (x, q, value) in pool.items():
        b = x[:, 1].clone()
        first = (b >= x[:, 3]).long()
        row = outcomes(family, x, first, torch.ones_like(first, dtype=torch.bool), q, value)
        score = torch.zeros(len(x), dtype=torch.long)
        for j in range(length):
            c, r = x[:, 3 + 2 * j], x[:, 4 + 2 * j]
            take = b >= c
            score += r * take
            b = torch.where(take, b - c, (b + (family == 'recharge')).clamp_max(MAX_BUDGET))
        row.update(rollout_fraction=float(score.sum()) / max(1, int(value.sum())),
                   rollout_optimal=float((score == value).float().mean()), rollout_legal=1.)
        result[str(length)] = row
    return result


def train_arm(family, model, arm, train, test, seed, caps):
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    rng = torch.Generator().manual_seed(seed + 20000)
    arng = torch.Generator().manual_seed(seed + 120000)
    step = tokens = targets = examples = direct_n = aux_n = 0
    by_length = [0] * 4
    rows = []
    for cap in caps:
        while True:
            length = step % 4 + 1
            base, aux = train[length]
            n_base = BATCH if length == 1 else BATCH // 2
            n_aux = BATCH - n_base
            cost = n_base * (base.shape[1] - 1) + (n_aux * (aux[arm].shape[1] - 1) if n_aux else 0)
            if tokens + cost > cap:
                break
            batches = [base[torch.randint(len(base), (n_base,), generator=rng)]]
            if n_aux:
                batches.append(aux[arm][torch.randint(len(aux[arm]), (n_aux,), generator=arng)])
            opt.zero_grad()
            used = 0
            for seq in batches:
                logits, _ = model(seq[:, :-1])
                loss = nn.functional.cross_entropy(logits.reshape(-1, VOCAB), seq[:, 1:].reshape(-1), reduction='sum')
                (loss / cost).backward()
                used += seq[:, 1:].numel()
            assert used == cost
            opt.step()
            tokens += used
            examples += BATCH
            direct_n += n_base + (n_aux if arm == 'decision' else 0)
            aux_n += n_aux if arm != 'decision' else 0
            targets += n_base * 2 + n_aux * (2 if arm in ('decision', 'value') else 3 if arm == 'counterfactual'
                                              else length + 1 if arm == 'trajectory' else length)
            by_length[length - 1] += BATCH
            step += 1
        assert step > 0 and tokens <= cap < tokens + cost and direct_n + aux_n == examples == step * BATCH
        rows.append({'arm': arm, 'cap': cap, 'tokens': tokens, 'steps': step, 'examples': examples,
                     'direct': direct_n, 'aux': aux_n, 'completion': targets, 'length_examples': by_length.copy(),
                     'scores': evaluate(family, model, test)})
    return rows


def audit(rows, caps):
    assert {(r['arm'], r['cap']) for r in rows} == set(product(ARMS, caps)) and len(rows) == len(ARMS) * len(caps)
    for r in rows:
        step, arm = r['steps'], r['arm']
        counts = [(step // 4 + (i < step % 4)) * BATCH for i in range(4)]
        assert counts == r['length_examples'] and sum(counts) == r['examples']
        total, completion = 0, 0
        for n, count in enumerate(counts, 1):
            na = count // 2 if n > 1 else 0
            c = (2 if arm in ('decision', 'value') else 3 if arm == 'counterfactual'
                 else n + 1 if arm == 'trajectory' else n)
            total += (count - na) * (2 * n + 5) + na * (2 * n + 3 + c + (arm == 'repair'))
            completion += (count - na) * 2 + na * c
        assert total == r['tokens'] and completion == r['completion']
        next_n = 1 + step % 4
        next_c = (2 if arm in ('decision', 'value') else 3 if arm == 'counterfactual'
                  else next_n + 1 if arm == 'trajectory' else next_n)
        next_aux = BATCH // 2 if next_n > 1 else 0
        next_cost = ((BATCH - next_aux) * (2 * next_n + 5)
                     + next_aux * (2 * next_n + 3 + next_c + (arm == 'repair')))
        assert total <= r['cap'] < total + next_cost
        assert r['direct'] == (r['examples'] if arm == 'decision' else counts[0] + sum(counts[1:]) // 2)
        assert r['direct'] + r['aux'] == r['examples']
        assert all(0 <= v <= 1 for s in r['scores'].values() for k, v in s.items()
                   if k in ('optimal', 'legal', 'hard_optimal', 'pair_both', 'opportunity_regret',
                            'rollout_fraction', 'rollout_optimal', 'rollout_legal') and v is not None)
    return len(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--family', choices=FAMILIES, required=True)
    p.add_argument('--seed', type=int, default=1000)
    p.add_argument('--caps', type=int, nargs='+', default=CAPS)
    a = p.parse_args()
    assert list(a.caps) == sorted(set(a.caps)) and min(a.caps) >= 1024
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = time.perf_counter()
    train, cal, test, checked, digests = datasets(a.family)
    rows = []
    for arm in ARMS:
        torch.manual_seed(a.seed)
        model = LM()
        rows.extend(train_arm(a.family, model, arm, train, test, a.seed, a.caps))
    print(json.dumps({'family': a.family, 'seed': a.seed, 'caps': list(a.caps), 'oracle_checks': checked,
                      'split_hashes': digests, 'baseline': greedy(a.family, test),
                      'cal_baseline': greedy(a.family, cal),
                      'rows': rows, 'audited_rows': audit(rows, a.caps), 'seconds': time.perf_counter() - start},
                     allow_nan=False))


if __name__ == '__main__':
    main()
