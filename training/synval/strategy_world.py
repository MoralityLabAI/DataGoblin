"""SYNVAL-14: finite resource games and independently enumerated optimal outcomes."""
import hashlib
import random
from itertools import product

import torch

FAMILIES = ('consume', 'recharge')
ARMS = ('decision', 'trajectory', 'counterfactual', 'value', 'repair')
BATCH, MAX_BUDGET = 64, 5
ILLEGAL, ACT0, ACT1, BOS, EOS = 41, 42, 43, 44, 45
MARKERS = dict(zip(ARMS, range(46, 51), strict=True))
VOCAB = 51
CAPS = (262144, 786432)


def transition(family, budget, offer, action):
    cost, reward = offer
    if action == 1:
        return None if budget < cost else (budget - cost, reward)
    return min(MAX_BUDGET, budget + (family == 'recharge')), 0


def solve(family, offers, budget):
    """Backward Bellman recursion with deterministic tie breaking."""
    values = [0] * (MAX_BUDGET + 1)
    paths = [()] * (MAX_BUDGET + 1)
    for offer in reversed(offers):
        nxt, next_paths = [], []
        for b in range(MAX_BUDGET + 1):
            candidates = []
            for action in (0, 1):
                outcome = transition(family, b, offer, action)
                if outcome is not None:
                    rest, immediate = outcome
                    candidates.append((immediate + values[rest], action, (action, *paths[rest])))
            best = max(candidates, key=lambda row: (row[0], -row[1]))
            nxt.append(best[0])
            next_paths.append(best[2])
        q = [None if (z := transition(family, budget, offer, a)) is None else z[1] + values[z[0]]
             for a in (0, 1)]
        values, paths = nxt, next_paths
    return q, values[budget], paths[budget]


def brute(family, offers, budget):
    """Independent full action enumeration; no call to transition or solve."""
    q = [None, None]
    best_path = None
    best_value = -1
    for actions in product((0, 1), repeat=len(offers)):
        b, score = budget, 0
        for (cost, reward), action in zip(offers, actions, strict=True):
            if action:
                b -= cost
                if b < 0:
                    break
                score += reward
            elif family == 'recharge':
                b = min(5, b + 1)
        else:
            a = actions[0]
            q[a] = score if q[a] is None else max(q[a], score)
            if score > best_value:
                best_value, best_path = score, actions
    return q, best_value, best_path


def world_pools(length):
    rng = random.Random(f'synval14-v1:{length}')
    population = 15**length
    words = rng.sample(range(population), min(population, 1024 if length <= 4 else 256))
    worlds = []
    for num in words:
        offers = []
        for _ in range(length):
            num, v = divmod(num, 15)
            offers.append((1 + v // 5, 1 + v % 5))
        worlds.append(tuple(offers))
    if length == 1:
        return worlds, [], []
    if length <= 4:
        a, b = 3 * len(worlds) // 4, 7 * len(worlds) // 8
    else:
        a, b = 0, len(worlds) // 2
    tr, cal, te = worlds[:a], worlds[a:b], worlds[b:]
    assert not (set(tr) & set(cal) or set(tr) & set(te) or set(cal) & set(te))
    return tr, cal, te


def prompt(offers, budget):
    return [BOS, budget, len(offers), *(v for offer in offers for v in offer)]


def record(family, offers, budget):
    q, value, path = solve(family, offers, budget)
    assert (q, value, path) == brute(family, offers, budget)
    x = prompt(offers, budget)
    out = {'decision': [*x, MARKERS['decision'], ACT0 + path[0], EOS]}
    eligible = len(offers) > 1 and q[1] is not None and q[0] != q[1]
    if eligible:
        bad = 1 - path[0]
        b, immediate = transition(family, budget, offers[0], bad)
        suffix = solve(family, offers[1:], b)
        assert suffix == brute(family, offers[1:], b)
        _, remaining, repair = suffix
        assert immediate + remaining == q[bad] < value
        out.update(trajectory=[*x, MARKERS['trajectory'], *[ACT0 + a for a in path], EOS],
                   counterfactual=[*x, MARKERS['counterfactual'], *q, EOS],
                   value=[*x, MARKERS['value'], value, EOS],
                   repair=[*x, MARKERS['repair'], ACT0 + bad, *[ACT0 + a for a in repair], EOS])
    return out, q, value


def datasets(family):
    train, test, cal = {}, {}, {}
    checked = 0
    digests = {}
    for length in (1, 2, 3, 4, 6):
        tr, sc, te = world_pools(length)
        digests[str(length)] = {key: hashlib.sha256(repr(v).encode()).hexdigest()
                                for key, v in (('train', tr), ('cal', sc), ('test', te))}
        if tr:
            base, aux = [], {a: [] for a in ARMS}
            for offers in tr:
                for b in range(MAX_BUDGET + 1):
                    r, _, _ = record(family, offers, b)
                    checked += 1
                    base.append(r['decision'])
                    if len(r) == len(ARMS):
                        for arm in ARMS:
                            aux[arm].append(r[arm])
            train[length] = (torch.tensor(base), {a: torch.tensor(v) for a, v in aux.items()})
        for group, destination in ((sc, cal), (te, test)):
            if not group:
                continue
            xs, qs, vs = [], [], []
            for offers in group:
                for b in range(MAX_BUDGET + 1):
                    _, q, value = record(family, offers, b)
                    checked += 1
                    xs.append(prompt(offers, b))
                    qs.append([v if v is not None else -1 for v in q])
                    vs.append(value)
            destination[length] = (torch.tensor(xs), torch.tensor(qs), torch.tensor(vs))
    return train, cal, test, checked, digests
