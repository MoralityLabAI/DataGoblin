"""SYNVAL-17: retention-constrained replay with carried or fresh AdamW."""
import argparse
import copy
import json
import random
import time
from itertools import product

import torch
from diversity import new_test
from mistakes import checked, collect, fresh_test, offers_of
from strategy import LM, evaluate
from strategy_baselines import assess
from strategy_world import BATCH, FAMILIES, MAX_BUDGET, datasets, prompt, world_pools
from torch import nn

DOSES = (0, 4, 32)
RATES = (.003, .001, .0003)
STATES = ('fresh', 'carry')
ARMS = tuple(product(STATES, RATES, DOSES))


def make_pools(family, cal, old_test):
    dev = {4: cal[4]}
    test = {4: old_test[4]}
    for n, count in ((6, 128), (8, 64)):
        forbidden = {offers_of(row) for row in new_test(family, n, count)[0].tolist()}
        # new_test also excludes older worlds; explicitly carry their exclusions forward.
        forbidden.update(offers_of(row) for row in fresh_test(family, n, count)[0].tolist())
        if n == 6:
            forbidden.update(set().union(*map(set, world_pools(n))))
        rng = random.Random(f'synval17-public-v1:{n}')
        words = set()
        while len(words) < 2 * count:
            w = tuple((rng.randrange(1, 4), rng.randrange(1, 6)) for _ in range(n))
            if w not in forbidden:
                words.add(w)
        words = sorted(words)
        rng.shuffle(words)
        assert not set(words[:count]) & set(words[count:])
        for group, destination in ((words[:count], dev), (words[count:], test)):
            xs, qs, vs = [], [], []
            for w in group:
                for b in range(MAX_BUDGET + 1):
                    row = prompt(w, b)
                    q, v, _ = checked(family, row)
                    xs.append(row)
                    qs.append([-1 if x is None else x for x in q])
                    vs.append(v)
            destination[n] = (torch.tensor(xs), torch.tensor(qs), torch.tensor(vs))
    # L8 remains an unseen assessment horizon; do not use its development labels for selection.
    return {n: dev[n] for n in (4, 6)}, test


def pilot(model, data, seed, cap):
    """Replicate strategy.train_arm(decision) with optimizer state retained."""
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    rng = torch.Generator().manual_seed(seed + 20000)
    arng = torch.Generator().manual_seed(seed + 120000)
    tokens = step = 0
    while True:
        n = 1 + step % 4
        base, aux = data[n]
        cost = BATCH * (2 * n + 5)
        if tokens + cost > cap:
            break
        n_base = BATCH if n == 1 else BATCH // 2
        batches = [base[torch.randint(len(base), (n_base,), generator=rng)]]
        if n_base < BATCH:
            batches.append(aux['decision'][torch.randint(len(aux['decision']), (BATCH - n_base,), generator=arng)])
        opt.zero_grad()
        used = 0
        for seq in batches:
            logits, _ = model(seq[:, :-1])
            loss = nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), seq[:, 1:].reshape(-1),
                                               reduction='sum')
            (loss / cost).backward()
            used += seq[:, 1:].numel()
        assert used == cost
        opt.step()
        tokens += cost
        step += 1
    assert step and tokens <= cap < tokens + cost
    return copy.deepcopy(opt.state_dict()), {'tokens': tokens, 'steps': step, 'completion': step * BATCH * 2}


def cost_at(step):
    return sum(BATCH * (2 * n + 5) * (step // 4 + (n <= step % 4)) for n in range(1, 5))


def reward(scores, length):
    return scores[str(length)]['rollout_fraction']


def snapshot(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def run_branch(family, model, optimizer_state, base, errors, state, lr, dose, seed, marks, dev):
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    if state == 'carry':
        opt.load_state_dict(copy.deepcopy(optimizer_state))
        for group in opt.param_groups:
            group['lr'] = lr
    rng = torch.Generator().manual_seed(seed + 30000)
    arng = torch.Generator().manual_seed(seed + 130000)
    rows, weights = [], []
    selected = fallback = 0
    for j in range(marks[-1]):
        n = 1 + j % 4
        seq = base[n][torch.randint(len(base[n]), (BATCH,), generator=rng)].clone()
        if dose and len(errors[n]):
            rank = torch.randint(len(errors[n]), (dose,), generator=arng)
            seq[-dose:] = base[n][errors[n][rank]]
            selected += dose
        else:
            fallback += dose
        assert seq[:, 1:].numel() == BATCH * (2 * n + 5)
        logits, _ = model(seq[:, :-1])
        loss = nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), seq[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        k = j + 1
        if k in marks:
            assert selected + fallback == k * dose
            rows.append({'state': state, 'lr': lr, 'dose': dose, 'steps': k, 'tokens': cost_at(k),
                         'completion': k * BATCH * 2, 'selected': selected, 'fallback': fallback,
                         'dev': evaluate(family, model, dev)})
            weights.append(snapshot(model))
    return rows, weights


def select(rows, base, limit=None, dose=None):
    """Maximize dev L6 reward; retain pilot as candidate; cheaper checkpoint wins ties."""
    indices = [i for i, r in enumerate(rows) if (dose is None or r['dose'] == dose or i == 0)
               and (limit is None or reward(r['dev'], 4) >= reward(base, 4) - limit)]
    assert 0 in indices
    return max(indices, key=lambda i: (reward(rows[i]['dev'], 6), -rows[i]['tokens'], -i))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--family', choices=FAMILIES, required=True)
    p.add_argument('--seed', type=int, default=1400)
    p.add_argument('--pilot-cap', type=int, default=1572864)
    p.add_argument('--marks', type=int, nargs='+', default=[32, 128, 410])
    a = p.parse_args()
    assert a.pilot_cap >= 1024 and a.marks == sorted(set(a.marks)) and min(a.marks) > 0
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    start = time.perf_counter()
    train, old_cal, old_test, _, _ = datasets(a.family)
    initial = LM()
    state, pilot_counts = pilot(initial, train, a.seed, a.pilot_cap)
    gate_scores = evaluate(a.family, initial, old_cal)
    greedy = assess(a.family, {6: old_cal[6]}, 1)['6']['rollout_fraction']
    passed = reward(gate_scores, 4) >= .85 and reward(gate_scores, 6) >= greedy
    base, pools, _, evidence = collect(a.family, initial, train)
    errors = {n: torch.tensor(pools[n]['mistake'], dtype=torch.long) for n in range(1, 5)}
    dev, test = make_pools(a.family, old_cal, old_test)
    baseline = evaluate(a.family, initial, dev)
    rows = [{'state': 'none', 'lr': 0., 'dose': 0, 'steps': 0, 'tokens': 0, 'completion': 0,
             'selected': 0, 'fallback': 0, 'dev': baseline}]
    weights = [snapshot(initial)]
    for opt_state, lr, dose in ARMS:
        rr, ww = run_branch(a.family, copy.deepcopy(initial), state, base, errors, opt_state, lr, dose,
                            a.seed, a.marks, dev)
        rows.extend(rr)
        weights.extend(ww)
    assert len(rows) == 1 + len(ARMS) * len(a.marks)
    assert {(r['state'], r['lr'], r['dose'], r['steps']) for r in rows[1:]} == {
        (*arm, k) for arm in ARMS for k in a.marks}
    choices = {'no_update': 0, 'unconstrained': select(rows, baseline), 'retention': select(rows, baseline, .01)}
    choices.update({f'dose_{d}': select(rows, baseline, .01, d) for d in DOSES})
    # Freeze selections before scoring final-test labels; assess all terminal marks as fixed-budget controls.
    indices = set(choices.values()) | {i for i, r in enumerate(rows) if r['steps'] == a.marks[-1]}
    model = LM()
    for i in sorted(indices):
        model.load_state_dict(weights[i])
        rows[i]['test'] = evaluate(a.family, model, test)
    for r in rows:
        k = r['steps']
        assert r['tokens'] == cost_at(k) and r['completion'] == k * BATCH * 2
        assert r['selected'] + r['fallback'] == k * r['dose']
    for key in ('retention', *(f'dose_{d}' for d in DOSES)):
        assert reward(rows[choices[key]]['dev'], 4) >= reward(baseline, 4) - .01
    result = {'family': a.family, 'seed': a.seed, 'pilot': pilot_counts, 'gate': passed,
              'gate_scores': gate_scores, 'cal_greedy': greedy, 'evidence': evidence,
              'marks': a.marks, 'choices': choices, 'rows': rows,
              'audited_rows': len(rows), 'seconds': time.perf_counter() - start}
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
