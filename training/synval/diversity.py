"""SYNVAL-16: dose, repetition-matched controls and verified novel errors."""
import argparse
import copy
import json
import random
import time
from collections import Counter, defaultdict
from itertools import product

import torch
from mistakes import checked, collect, fresh_test, offers_of
from strategy import LM, answer, evaluate, train_arm
from strategy_baselines import assess
from strategy_world import ACT0, BATCH, EOS, FAMILIES, MARKERS, MAX_BUDGET, datasets, prompt, world_pools
from torch import nn

DOSES = (4, 8, 16, 32)
KINDS = ('mistake', 'matched', 'analogue')
ARMS = (('uniform', 0), *product(KINDS, DOSES))
LENGTHS = (1, 2, 3, 4)


def new_test(family, length, count):
    old = fresh_test(family, length, 128 if length == 6 else 64)[0]
    forbidden = {offers_of(row) for row in old.tolist()}
    if length == 6:
        forbidden.update(set().union(*map(set, world_pools(length))))
    rng = random.Random(f'synval16-public-v1:{length}')
    words = set()
    while len(words) < count:
        w = tuple((rng.randrange(1, 4), rng.randrange(1, 6)) for _ in range(length))
        if w not in forbidden:
            words.add(w)
    x, q, v = [], [], []
    for w in sorted(words):
        for budget in range(MAX_BUDGET + 1):
            row = prompt(w, budget)
            values, best, _ = checked(family, row)
            x.append(row)
            q.append([-1 if a is None else a for a in values])
            v.append(best)
    return torch.tensor(x), torch.tensor(q), torch.tensor(v)


def signature(row):
    return int(row[-2]), bool(row[1] >= row[3])


def matching(base, errors, seed):
    rng = random.Random(seed + 400000)
    result = {}
    for n in LENGTHS:
        rows = base[n].tolist()
        groups = defaultdict(list)
        overlap = defaultdict(list)
        for i, row in enumerate(rows):
            (overlap if i in errors[n] else groups)[signature(row)].append(i)
        for group in (*groups.values(), *overlap.values()):
            rng.shuffle(group)
        matched = []
        for i in sorted(errors[n]):
            group = groups[signature(rows[i])]
            matched.append(group.pop() if group else overlap[signature(rows[i])].pop())
        assert len(set(matched)) == len(errors[n])
        result[n] = matched
    return result


def semantic_signature(q, value, path):
    return q[1] is not None, tuple(a == value for a in q), path[0]


def novel_errors(family, model, base, errors, seed):
    rng = random.Random(seed + 500000)
    stats = Counter()
    result = {}
    for n in LENGTHS:
        novel = []
        if n >= 3:
            forbidden = set().union(*map(set, world_pools(n)))
            used = set()
            for i in sorted(errors[n]):
                row = base[n][i, :-3].tolist()
                w = offers_of(row)
                sig = semantic_signature(*checked(family, row))
                accepted = 0
                for _ in range(16):
                    candidate = list(w)
                    j = rng.randrange(1, n)
                    candidate[j] = (rng.randrange(1, 4), rng.randrange(1, 6))
                    candidate = tuple(candidate)
                    stats['proposals'] += 1
                    key = (candidate, row[1])
                    if candidate in forbidden or key in used:
                        continue
                    query = prompt(candidate, row[1])
                    truth = checked(family, query)
                    stats['oracle_checks'] += 1
                    if semantic_signature(*truth) != sig:
                        continue
                    used.add(key)
                    novel.append((query, truth))
                    accepted += 1
                    if accepted == 4:
                        break
            assert not ({offers_of(x) for x, _ in novel} & forbidden)
        kept = []
        if novel:
            x = torch.tensor([r for r, _ in novel])
            actions, valid = zip(*(answer(model, z) for z in x.split(256)), strict=True)
            for (row, (q, value, path)), a, ok in zip(novel, torch.cat(actions).tolist(),
                                                     torch.cat(valid).tolist(), strict=True):
                stats['model_queries'] += 1
                stats['model_positions'] += 2 * n + 5
                if not (ok and a in (0, 1) and q[a] == value):
                    kept.append([*row, MARKERS['decision'], ACT0 + path[0], EOS])
        stats[f'eligible_{n}'] = len(novel)
        stats[f'errors_{n}'] = len(kept)
        result[n] = kept
    return result, dict(stats)


def run_arm(family, model, base, pools, matched, novel, kind, dose, seed, caps, test):
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    rng = torch.Generator().manual_seed(seed + 30000)
    arng = torch.Generator().manual_seed(seed + 130000)
    errors = {n: sorted(pools[n]['mistake']) for n in LENGTHS}
    candidates = {}
    for n in LENGTHS:
        original = base[n][errors[n]]
        if kind == 'matched':
            candidates[n] = base[n][matched[n]]
        elif kind == 'analogue' and novel[n]:
            candidates[n] = torch.cat((original, torch.tensor(novel[n])))
        else:
            candidates[n] = original
    seen = Counter()
    rank_seen = Counter()
    tokens = step = selected = fallback = novel_count = 0
    out = []
    for cap in caps:
        while True:
            n = 1 + step % 4
            cost = BATCH * (2 * n + 5)
            if tokens + cost > cap:
                break
            ids = torch.randint(len(base[n]), (BATCH,), generator=rng)
            seq = base[n][ids].clone()
            pool = candidates[n]
            if dose and len(pool):
                rank = torch.randint(len(pool), (dose,), generator=arng)
                seq[-dose:] = pool[rank]
                selected += dose
                for k, row in zip(rank.tolist(), seq[-dose:].tolist(), strict=True):
                    seen[(n, tuple(row))] += 1
                    rank_seen[n, k] += 1
                    novel_count += int(kind == 'analogue' and k >= len(errors[n]))
            else:
                fallback += dose
            logits, _ = model(seq[:, :-1])
            assert seq[:, 1:].numel() == cost
            loss = nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), seq[:, 1:].reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            tokens += cost
        assert tokens <= cap < tokens + cost and selected + fallback == step * dose
        out.append({'kind': kind, 'dose': dose, 'cap': cap, 'steps': step, 'tokens': tokens,
                    'examples': step * BATCH, 'completion': step * BATCH * 2, 'selected': selected,
                    'fallback': fallback, 'novel_selected': novel_count, 'unique': len(seen),
                    'max_repeats': max(seen.values(), default=0),
                    'sum_squared_counts': sum(v * v for v in seen.values()),
                    'rank_histogram': sorted((n, k, v) for (n, k), v in rank_seen.items()),
                    'scores': evaluate(family, model, test)})
    return out


def audit(rows, caps):
    assert len(rows) == len(ARMS) * len(caps)
    assert {(r['kind'], r['dose'], r['cap']) for r in rows} == {(a, d, c) for a, d in ARMS for c in caps}
    for cap in caps:
        by = {(r['kind'], r['dose']): r for r in rows if r['cap'] == cap}
        assert len({(r['steps'], r['tokens'], r['examples'], r['completion']) for r in by.values()}) == 1
        for r in by.values():
            k = r['steps']
            tokens = sum(BATCH * (2 * n + 5) * (k // 4 + (n <= k % 4)) for n in LENGTHS)
            assert tokens == r['tokens'] <= cap < tokens + BATCH * (2 * (1 + k % 4) + 5)
            assert r['selected'] + r['fallback'] == k * r['dose']
            assert sum(v for _, _, v in r['rank_histogram']) == r['selected']
            assert r['unique'] == len(r['rank_histogram'])
            assert 0 <= r['novel_selected'] <= r['selected']
        for d in DOSES:
            a, b = by['mistake', d], by['matched', d]
            for key in ('rank_histogram', 'unique', 'selected', 'fallback', 'max_repeats', 'sum_squared_counts'):
                assert a[key] == b[key]
    return len(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--family', choices=FAMILIES, required=True)
    p.add_argument('--seed', type=int, default=1300)
    p.add_argument('--pilot-cap', type=int, default=1572864)
    p.add_argument('--caps', nargs='+', type=int, default=[131072, 262144])
    a = p.parse_args()
    assert a.caps == sorted(set(a.caps)) and min(a.caps) >= 1024 and a.pilot_cap >= 1024
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    start = time.perf_counter()
    train, cal, old_test, _, _ = datasets(a.family)
    model = LM()
    pilot = train_arm(a.family, model, 'decision', train, cal, a.seed, [a.pilot_cap])[0]
    greedy = assess(a.family, {6: cal[6]}, 1)['6']['rollout_fraction']
    passed = pilot['scores']['4']['rollout_fraction'] >= .85 and pilot['scores']['6']['rollout_fraction'] >= greedy
    base, pools, weights, evidence = collect(a.family, model, train)
    matched = matching(base, weights, a.seed)
    evidence['matched_overlap'] = {n: len(set(matched[n]) & set(weights[n])) for n in LENGTHS}
    novel, generation = novel_errors(a.family, model, base, weights, a.seed)
    test = {4: old_test[4], 6: new_test(a.family, 6, 128), 8: new_test(a.family, 8, 64)}
    initial = evaluate(a.family, model, test)
    rows = []
    for kind, dose in ARMS:
        rows.extend(run_arm(a.family, copy.deepcopy(model), base, pools, matched, novel,
                            kind, dose, a.seed, a.caps, test))
    result = {'family': a.family, 'seed': a.seed, 'pilot': pilot, 'gate': passed, 'cal_greedy': greedy,
              'initial': initial, 'evidence': evidence, 'generation': generation, 'rows': rows,
              'audited_rows': audit(rows, a.caps), 'seconds': time.perf_counter() - start}
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
