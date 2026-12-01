"""SYNVAL-18: budgeted replay probes, selection and rollback."""
import argparse
import copy
import json
import random
import time
from collections import Counter

import torch
from diversity import new_test
from mistakes import checked, fresh_test, offers_of
from retention import cost_at, make_pools, pilot, reward, snapshot
from strategy import LM, answer, evaluate
from strategy_baselines import assess
from strategy_world import ACT0, BATCH, FAMILIES, MAX_BUDGET, datasets, prompt, transition
from torch import nn

LR = .0003
DOSE = 4
MIN_GAIN = .002
RETENTION = .01
DEV_ROOTS = 16
COLLECT_ROOTS = 64
POLICIES = ('no_update', 'fixed_uniform', 'fixed_repair', 'seq_uniform', 'seq_dual', 'uniform_at_dual_cost')


def encode(family, words):
    xs, qs, vs = [], [], []
    for word in words:
        for b in range(MAX_BUDGET + 1):
            row = prompt(word, b)
            q, v, _ = checked(family, row)
            xs.append(row)
            qs.append([-1 if z is None else z for z in q])
            vs.append(v)
    return torch.tensor(xs), torch.tensor(qs), torch.tensor(vs)


def pools(family, cal, old_test, dev_roots):
    old_dev, previous = make_pools(family, cal, old_test)
    dev = {4: tuple(a[:6 * dev_roots] for a in cal[4])}
    test = {4: old_test[4]}
    for n, count in ((6, 128), (8, 64)):
        forbidden = {offers_of(row) for row in new_test(family, n, count)[0].tolist()}
        forbidden.update(offers_of(row) for row in fresh_test(family, n, count)[0].tolist())
        forbidden.update(offers_of(row) for row in previous[n][0].tolist())
        if n in old_dev:
            forbidden.update(offers_of(row) for row in old_dev[n][0].tolist())
        if n in cal:
            forbidden.update(offers_of(row) for row in cal[n][0].tolist())
            forbidden.update(offers_of(row) for row in old_test[n][0].tolist())
        rng = random.Random(f'synval18-public-v1:{n}')
        words = []
        seen = set(forbidden)
        while len(words) < count + (dev_roots if n == 6 else 0):
            word = tuple((rng.randrange(1, 4), rng.randrange(1, 6)) for _ in range(n))
            if word not in seen:
                seen.add(word)
                words.append(word)
        if n == 6:
            dev[n] = encode(family, words[:dev_roots])
            words = words[dev_roots:]
        test[n] = encode(family, words)
    assert set(dev) == {4, 6} and all(len(v[0]) == 6 * dev_roots for v in dev.values())
    for n in dev:
        assert not {offers_of(row) for row in dev[n][0].tolist()} & {offers_of(row) for row in test[n][0].tolist()}
    return dev, test


@torch.no_grad()
def collect_small(family, model, base, seed, roots):
    indexes = {n: {tuple(x[:-3]): i for i, x in enumerate(base[n].tolist())} for n in range(1, 5)}
    rng = random.Random(seed + 400000)
    ids = [6 * i + b for i in rng.sample(range(len(base[4]) // 6), roots) for b in range(6)]
    x = base[4][ids, :-3].clone()
    budget = x[:, 1].clone()
    alive = torch.ones(len(x), dtype=torch.bool)
    errors = {n: set() for n in range(1, 5)}
    stats = Counter()
    for j in range(4):
        n = 4 - j
        live = torch.where(alive)[0]
        if not len(live):
            break
        rows = torch.cat((x[live, :1], budget[live, None], torch.full_like(budget[live, None], n),
                          x[live, 3 + 2 * j:]), 1)
        actions, valid = zip(*(answer(model, z) for z in rows.split(256)), strict=True)
        for root, row, a, ok in zip(live.tolist(), rows.tolist(), torch.cat(actions).tolist(),
                                    torch.cat(valid).tolist(), strict=True):
            q, value, path = checked(family, row)
            idx = indexes[n].get(tuple(row))
            if idx is not None:
                assert int(base[n][idx, -2]) == ACT0 + path[0]
            else:
                stats['excluded_suffix'] += 1
            legal = ok and a in (0, 1) and q[a] is not None
            if not legal or q[a] != value:
                stats['errors'] += 1
                if idx is not None:
                    errors[n].add(idx)
            stats['queries'] += 1
            stats['positions'] += 2 * n + 5
            if not legal:
                alive[root] = False
                stats['invalid'] += 1
            else:
                budget[root] = transition(family, int(budget[root]), offers_of(row)[0], a)[0]
    stats['oracle_contexts'] = stats['queries']
    assert stats['queries'] <= roots * 24 and stats['positions'] <= roots * 6 * 40
    return {n: torch.tensor(sorted(v), dtype=torch.long) for n, v in errors.items()}, dict(stats)


class Trainer:
    def __init__(self, model, state, base, errors, seed, dose):
        self.model = copy.deepcopy(model)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=LR)
        self.opt.load_state_dict(copy.deepcopy(state))
        for g in self.opt.param_groups:
            g['lr'] = LR
        self.base, self.errors, self.dose = base, errors, dose
        self.rng = torch.Generator().manual_seed(seed + 30000)
        self.aux = torch.Generator().manual_seed(seed + 130000)
        self.steps = self.selected = 0

    def extend(self, count):
        for _ in range(count):
            n = 1 + self.steps % 4
            seq = self.base[n][torch.randint(len(self.base[n]), (BATCH,), generator=self.rng)].clone()
            err = self.errors[n]
            if self.dose and len(err):
                rank = torch.randint(len(err), (self.dose,), generator=self.aux)
                seq[-self.dose:] = self.base[n][err[rank]]
                self.selected += self.dose
            assert seq[:, 1:].numel() == BATCH * (2 * n + 5)
            logits, _ = self.model(seq[:, :-1])
            loss = nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), seq[:, 1:].reshape(-1))
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            self.steps += 1


def scoring_cost(dev):
    return sum(len(x) * (2 * n + 5 + sum(2 * k + 5 for k in range(1, n + 1))) for n, (x, _, _) in dev.items())


def short_score(family, model, dev):
    scores = evaluate(family, model, dev)
    return [reward(scores, n) for n in (4, 6)]


def acceptable(score, original, incumbent):
    return score[0] >= original[0] - RETENTION and score[1] >= incumbent[1] + MIN_GAIN


def fixed(make, cap, dose, collect_cost):
    t = make(dose)
    steps = 0
    while cost_at(steps + 1) + collect_cost <= cap:
        steps += 1
    t.extend(steps)
    return snapshot(t.model), {'train_positions': cost_at(steps), 'screen_positions': 0,
                               'collection_positions': collect_cost, 'retained_steps': steps,
                               'retained_dose': dose, 'selected': t.selected, 'events': []}


def sequential(family, make, initial, baseline, dev, cap, collection, dual, probe, block):
    charge = scoring_cost(dev)
    ledger = {'train_positions': 0, 'screen_positions': charge, 'collection_positions': collection,
              'retained_steps': 0, 'retained_dose': 0, 'selected': 0, 'events': []}
    def used():
        return total(ledger)
    keep, best = snapshot(initial), baseline
    assert used() <= cap
    arms = (0, DOSE) if dual else (0,)
    candidates = []
    # Pay for both complete probes before choosing, or stop without starting either.
    if used() + len(arms) * (cost_at(probe) + charge) > cap:
        ledger['stop'] = 'budget_before_probe'
        return keep, ledger
    for dose in arms:
        t = make(dose)
        t.extend(probe)
        score = short_score(family, t.model, dev)
        ledger['train_positions'] += cost_at(probe)
        ledger['screen_positions'] += charge
        event = {'dose': dose, 'from': 0, 'to': probe, 'dev': score, 'accepted': False}
        ledger['events'].append(event)
        if acceptable(score, baseline, baseline):
            candidates.append((score[1], -dose, t, event))
    if not candidates:
        ledger['stop'] = 'probe_rejected'
        return keep, ledger
    _, _, t, event = max(candidates, key=lambda x: x[:2])
    event['accepted'] = True
    best = event['dev']
    keep = snapshot(t.model)
    ledger.update(retained_steps=t.steps, retained_dose=t.dose, selected=t.selected)
    while True:
        # A complete scored block, including the evaluation, must fit.
        before = t.steps
        delta = cost_at(before + block) - cost_at(before)
        if used() + delta + charge > cap:
            ledger['stop'] = 'budget'
            break
        t.extend(block)
        score = short_score(family, t.model, dev)
        ledger['train_positions'] += delta
        ledger['screen_positions'] += charge
        accept = acceptable(score, baseline, best)
        ledger['events'].append({'dose': t.dose, 'from': before, 'to': t.steps, 'dev': score, 'accepted': accept})
        if not accept:
            ledger['stop'] = 'rollback'
            break
        keep, best = snapshot(t.model), score
        ledger.update(retained_steps=t.steps, retained_dose=t.dose, selected=t.selected)
    return keep, ledger


def total(row):
    return sum(row[k] for k in ('train_positions', 'screen_positions', 'collection_positions'))


def audit(rows, cap, charge, baseline, collection):
    assert set(rows) == set(POLICIES)
    for name, r in rows.items():
        assert 0 <= total(r) <= cap and cost_at(r['retained_steps']) <= r['train_positions']
        assert 0 <= r['selected'] <= r['retained_steps'] * r['retained_dose']
        assert r['collection_positions'] == (collection if name in ('fixed_repair', 'seq_dual') else 0)
        if name.startswith('seq_'):
            events = r['events']
            assert r['screen_positions'] == charge * (1 + len(events))
            assert r['train_positions'] == sum(cost_at(e['to']) - cost_at(e['from']) for e in events)
            best, retained = baseline, 0
            for e in events:
                if e['accepted']:
                    assert acceptable(e['dev'], baseline, best)
                    best, retained = e['dev'], e['to']
            assert retained == r['retained_steps']
        else:
            assert r['screen_positions'] == 0 and not r['events']
            if name != 'no_update':
                bound = total(rows['seq_dual']) if name == 'uniform_at_dual_cost' else cap
                assert total(r) <= bound < cost_at(r['retained_steps'] + 1) + r['collection_positions']
    return len(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--family', choices=FAMILIES, required=True)
    p.add_argument('--seed', type=int, default=1500)
    p.add_argument('--pilot-cap', type=int, default=1572864)
    p.add_argument('--budget', type=int, default=262144)
    p.add_argument('--dev-roots', type=int, default=DEV_ROOTS)
    p.add_argument('--collect-roots', type=int, default=COLLECT_ROOTS)
    p.add_argument('--probe', type=int, default=32)
    p.add_argument('--block', type=int, default=64)
    a = p.parse_args()
    assert 1 <= a.dev_roots <= 64 and 1 <= a.collect_roots <= 768 and min(a.probe, a.block) > 0
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    start = time.perf_counter()
    train, cal, old_test, _, _ = datasets(a.family)
    initial = LM()
    opt_state, pilot_counts = pilot(initial, train, a.seed, a.pilot_cap)
    gate = evaluate(a.family, initial, cal)
    greedy = assess(a.family, {6: cal[6]}, 1)['6']['rollout_fraction']
    passed = reward(gate, 4) >= .85 and reward(gate, 6) >= greedy
    base = {n: train[n][0] for n in range(1, 5)}
    errors, collection = collect_small(a.family, initial, base, a.seed, a.collect_roots)
    dev, test = pools(a.family, cal, old_test, a.dev_roots)
    baseline = short_score(a.family, initial, dev)
    charge = scoring_cost(dev)
    assert a.budget >= collection['positions'] + charge

    def make(dose):
        return Trainer(initial, opt_state, base, errors, a.seed, dose)

    choices = {'no_update': (snapshot(initial), {'train_positions': 0, 'screen_positions': 0,
               'collection_positions': 0, 'retained_steps': 0, 'retained_dose': 0, 'selected': 0, 'events': []})}
    choices['fixed_uniform'] = fixed(make, a.budget, 0, 0)
    choices['fixed_repair'] = fixed(make, a.budget, DOSE, collection['positions'])
    choices['seq_uniform'] = sequential(a.family, make, initial, baseline, dev, a.budget, 0, False, a.probe, a.block)
    choices['seq_dual'] = sequential(a.family, make, initial, baseline, dev, a.budget, collection['positions'],
                                     True, a.probe, a.block)
    choices['uniform_at_dual_cost'] = fixed(make, total(choices['seq_dual'][1]), 0, 0)
    # All decisions frozen before final-test scoring.
    rows = {k: v[1] for k, v in choices.items()}
    audited = audit(rows, a.budget, charge, baseline, collection['positions'])
    model = LM()
    for weights, row in choices.values():
        model.load_state_dict(weights)
        row['test'] = evaluate(a.family, model, test)
    print(json.dumps({'family': a.family, 'seed': a.seed, 'gate': passed, 'pilot': pilot_counts,
                      'gate_scores': gate, 'baseline_dev': baseline, 'collection': collection,
                      'pool_counts': {n: len(v) for n, v in errors.items()}, 'budget': a.budget,
                      'screen_cost': charge, 'rows': rows, 'audited': audited,
                      'seconds': time.perf_counter() - start}, allow_nan=False))


if __name__ == '__main__':
    main()
