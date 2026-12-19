"""SYNVAL-15: budget-matched replay of a frozen student's observed errors."""
import argparse
import copy
import json
import random
import time
from collections import Counter
from itertools import product

import torch
from strategy import LM, answer, evaluate, train_arm
from strategy_baselines import assess
from strategy_world import ACT0, BATCH, FAMILIES, MAX_BUDGET, brute, datasets, prompt, solve, transition, world_pools
from torch import nn

ARMS = ('uniform', 'visited', 'hard', 'mistake', 'regret', 'recovery', 'counterfactual')
LENGTHS = (1, 2, 3, 4)


def offers_of(row):
    return tuple(zip(row[3::2], row[4::2], strict=True))


def checked(family, row):
    offers, budget = offers_of(row), row[1]
    result = solve(family, offers, budget)
    assert result == brute(family, offers, budget)
    return result


def fresh_test(family, length, count):
    rng = random.Random(f'synval15-public-v1:{length}')
    previous = set().union(*map(set, world_pools(6))) if length == 6 else set()
    words = set()
    while len(words) < count:
        word = tuple((rng.randrange(1, 4), rng.randrange(1, 6)) for _ in range(length))
        if word not in previous:
            words.add(word)
    xs, qs, vs = [], [], []
    for word in sorted(words):
        for b in range(MAX_BUDGET + 1):
            row = prompt(word, b)
            q, value, _ = checked(family, row)
            xs.append(row)
            qs.append([-1 if v is None else v for v in q])
            vs.append(value)
    return torch.tensor(xs), torch.tensor(qs), torch.tensor(vs)


def collect(family, model, train):
    base = {n: train[n][0] for n in LENGTHS}
    indexes = {n: {tuple(x[:-3]): i for i, x in enumerate(base[n].tolist())} for n in LENGTHS}
    truths, hard = {}, {}
    for n in LENGTHS:
        truths[n], hard[n] = [], []
        for i, row in enumerate(base[n].tolist()):
            q, value, path = checked(family, row[:-3])
            assert row[-2] == ACT0 + path[0]
            truths[n].append((q, value, path[0]))
            if q[1] is not None and q[0] != q[1]:
                hard[n].append(i)
    visited = {n: set() for n in LENGTHS}
    errors = {n: {} for n in LENGTHS}
    recovery = {n: set() for n in LENGTHS}
    stats = Counter()
    # Only start on length-4 train worlds, including all initial budgets.
    x = base[4][:, :-3].clone()
    b = x[:, 1].clone()
    alive = torch.ones(len(x), dtype=torch.bool)
    past = torch.zeros(len(x), dtype=torch.bool)
    for j in range(4):
        n = 4 - j
        ids = torch.where(alive)[0]
        if not len(ids):
            break
        rows = torch.cat((x[ids, :1], b[ids, None], torch.full_like(b[ids, None], n), x[ids, 3 + 2 * j:]), 1)
        acts, valid = zip(*(answer(model, z) for z in rows.split(256)), strict=True)
        for root, row, act, valid_format in zip(ids.tolist(), rows.tolist(), torch.cat(acts).tolist(),
                                                torch.cat(valid).tolist(), strict=True):
            idx = indexes[n].get(tuple(row))
            if idx is None:
                q, value, _ = checked(family, row)
                stats['excluded_suffix'] += 1
            else:
                q, value, _ = truths[n][idx]
                visited[n].add(idx)
                if past[root]:
                    recovery[n].add(idx)
            stats['queries'] += 1
            stats['positions'] += 2 * n + 5
            legal = valid_format and act in (0, 1) and q[act] is not None
            bad = not legal or q[act] != value
            if bad:
                stats['error_visits'] += 1
                if idx is not None:
                    errors[n][idx] = max(1, value - (q[act] if legal else 0))
            if not legal:
                alive[root] = False
                stats['invalid_visits'] += 1
                continue
            state, _ = transition(family, int(b[root]), offers_of(row)[0], act)
            b[root] = state
            past[root] |= bad
    pairs = {n: [] for n in LENGTHS}
    for n in LENGTHS:
        for i in sorted(errors[n]):
            q, _, a = truths[n][i]
            if q[1] is None or q[0] == q[1]:
                continue
            row = base[n][i, :-3].tolist()
            for delta in (-1, 1):
                neighbor = row.copy()
                neighbor[1] += delta
                other = indexes[n].get(tuple(neighbor))
                if other is not None:
                    oq, _, oa = truths[n][other]
                    if oq[1] is not None and oq[0] != oq[1] and a != oa:
                        pairs[n].append((i, other))
    pools = {n: {'uniform': list(range(len(base[n]))), 'visited': sorted(visited[n]), 'hard': hard[n],
                 'mistake': sorted(errors[n]), 'regret': sorted(errors[n]), 'recovery': sorted(recovery[n]),
                 'counterfactual': pairs[n]} for n in LENGTHS}
    counts = {str(n): {a: len(v) for a, v in pools[n].items()} for n in LENGTHS}
    return base, pools, errors, {'counts': counts, 'rollout': dict(stats)}


def choose(pool, weights, arm, n, rng):
    actual = arm
    candidates = pool[n][arm]
    # Missing evidence falls back to visited examples, then uniform.
    if not candidates:
        actual = 'mistake' if arm == 'counterfactual' and pool[n]['mistake'] else 'visited'
        candidates = pool[n][actual]
    if not candidates:
        actual = 'uniform'
        candidates = pool[n][actual]
    if actual == 'counterfactual':
        ids = torch.randint(len(candidates), (BATCH // 4,), generator=rng).tolist()
        return [x for i in ids for x in candidates[i]], actual
    if actual == 'regret':
        w = torch.tensor([weights[n][i] for i in candidates], dtype=torch.float)
        ids = torch.multinomial(w, BATCH // 2, replacement=True, generator=rng).tolist()
    else:
        ids = torch.randint(len(candidates), (BATCH // 2,), generator=rng).tolist()
    return [candidates[i] for i in ids], actual


def branch(family, model, base, pools, weights, arm, seed, caps, test):
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    rng = torch.Generator().manual_seed(seed + 30000)
    aux_rng = torch.Generator().manual_seed(seed + 130000)
    tokens = step = 0
    exposures = [0] * 4
    selections = Counter()
    unique = set()
    rows = []
    for cap in caps:
        while True:
            n = 1 + step % 4
            cost = BATCH * (2 * n + 5)
            if tokens + cost > cap:
                break
            first = torch.randint(len(base[n]), (BATCH // 2,), generator=rng)
            selected, actual = choose(pools, weights, arm, n, aux_rng)
            assert len(selected) == BATCH // 2
            seq = torch.cat((base[n][first], base[n][selected]))
            assert seq[:, 1:].numel() == cost
            logits, _ = model(seq[:, :-1])
            loss = nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), seq[:, 1:].reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            tokens += cost
            exposures[n - 1] += BATCH
            selections[actual] += len(selected)
            unique.update((n, i) for i in selected)
        assert tokens <= cap < tokens + cost
        assert sum(exposures) == BATCH * step
        assert tokens == sum(v * (2 * n + 5) for n, v in enumerate(exposures, 1))
        assert sum(selections.values()) == step * BATCH // 2
        rows.append({'arm': arm, 'cap': cap, 'steps': step, 'tokens': tokens, 'examples': step * BATCH,
                     'completion': step * BATCH * 2, 'lengths': exposures.copy(), 'selections': dict(selections),
                     'unique_aux': len(unique), 'scores': evaluate(family, model, test)})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--family', choices=FAMILIES, required=True)
    p.add_argument('--seed', type=int, default=1200)
    p.add_argument('--pilot-cap', type=int, default=1572864)
    p.add_argument('--caps', type=int, nargs='+', default=[131072, 262144])
    a = p.parse_args()
    assert min(a.caps) >= 1024 and a.caps == sorted(set(a.caps)) and a.pilot_cap >= 1024
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    start = time.perf_counter()
    train, cal, old_test, _, _ = datasets(a.family)
    model = LM()
    pilot = train_arm(a.family, model, 'decision', train, cal, a.seed, [a.pilot_cap])[0]
    cal_scores = pilot['scores']
    greedy = assess(a.family, {6: cal[6]}, 1)['6']['rollout_fraction']
    passed = cal_scores['4']['rollout_fraction'] >= .85 and cal_scores['6']['rollout_fraction'] >= greedy
    test = {4: old_test[4], 6: fresh_test(a.family, 6, 128), 8: fresh_test(a.family, 8, 64)}
    initial = evaluate(a.family, model, test)
    base, pools, weights, evidence = collect(a.family, model, train)
    rows = []
    for arm in ARMS:
        rows.extend(branch(a.family, copy.deepcopy(model), base, pools, weights, arm, a.seed, a.caps, test))
    assert {(r['arm'], r['cap']) for r in rows} == set(product(ARMS, a.caps))
    assert len(rows) == len(ARMS) * len(a.caps)
    for cap in a.caps:
        subset = [r for r in rows if r['cap'] == cap]
        counts = {(r['steps'], r['tokens'], r['examples'], r['completion'], tuple(r['lengths'])) for r in subset}
        assert len(counts) == 1
    controls = {str(depth): assess(a.family, test, depth) for depth in (1, 2, 3, 8)}
    assert all(r['rollout_fraction'] == 1 for r in controls['8'].values())
    print(json.dumps({'family': a.family, 'seed': a.seed, 'pilot_cap': a.pilot_cap, 'caps': a.caps,
                      'pilot': pilot, 'gate': passed, 'cal_greedy': greedy, 'initial': initial, 'evidence': evidence,
                      'controls': controls, 'rows': rows, 'audited_rows': len(rows),
                      'seconds': time.perf_counter() - start}, allow_nan=False))


if __name__ == '__main__':
    main()
