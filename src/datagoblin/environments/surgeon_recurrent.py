"""CPU-only shared-weight slate scheduler with independently admitted recipes."""
from __future__ import annotations

import json
from itertools import product
from random import Random
from time import perf_counter

import numpy as np

from datagoblin.environments import surgeon_multistep as sm
from datagoblin.environments import surgeon_recipes as sr
from datagoblin.environments import surgeon_reuse as su
from datagoblin.environments import surgeon_total as st

HIDDEN = 12
ROUNDS = 3
BUDGETS = (256, 1024, 4096)


def fixture(n, seed, strength, family):
    if family == 'pairs':
        return sr.fixture(n, strength, seed, family)
    if family in ('triple', 'overlap', 'hard_proxy'):
        return sm.challenge(n, strength, seed, family)
    if family == 'fan':
        def first(w):
            return w & 7 == 7 or w & 25 == 25

        def second(w):
            return w & 18 == 16 or w & 40 == 40
    elif family == 'xor_proxy':
        def first(w):
            return bool(w & 1) != bool(w & 2) and bool(w & 4)

        def second(w):
            return w & 24 == 24
    else:
        raise ValueError('unknown family')
    masks = tuple(sum(1 << w for w in range(1 << n) if pred(w)) for pred in (first, second))
    rng = Random(seed)
    weights = []
    for w in range(1 << n):
        match = bool(w & (1 << (n - 1))) == bool(masks[0] & (1 << w))
        weights.append((strength if match else int(family != 'xor_proxy')) * rng.randrange(1, 4))
    return sr.Problem(n, masks, weights)


def slate(p, s, h, edges, receipts, result, base, static, options):
    scale = p.b * p.mass(s)
    return np.asarray([su.global_features(static[i], h, i, r, edges, receipts, result, base, scale)
                       for i, r in options], dtype=float)


def training_data():
    examples = []
    for family, seed, strength in product(('pairs', 'triple', 'overlap', 'hard_proxy'), range(3), (1, 4)):
        p = fixture(6, seed, strength, family)
        s = p.support
        for h in (2, 3):
            edges, base = p.edges(s), p.base(s, h)[1]
            static = {i: sr.feature(p, s, h, e, 0, 0, base) for i, e in edges.items()}
            outcomes, costs = {}, {}
            for i, edge in edges.items():
                for d in range(1, h + 1):
                    ledger = st.Ledger(100000)
                    low, high = st.evaluate(st.Engine(p, 8, ledger, 'search'), s, h, d, edge, base)
                    r = sr.Recipe(i, d, low, high)
                    st.admit(p, 8, ledger, s, h, edge, r, base)
                    outcomes[i, d], costs[i, d] = r, ledger.used + 1
            rng = Random(132 + 31 * seed + h + strength)
            for _ in range(3):
                receipts = {}
                while True:
                    result = sr.root_bounds(p, s, h, receipts)
                    options = su.eligible(h, edges, receipts, result, base)
                    if result[0] == result[1] or not options:
                        break
                    x = slate(p, s, h, edges, receipts, result, base, static, options)
                    values = np.asarray([sm.returns(p, s, h, receipts, edges, base, outcomes, costs, i, r,
                                                    beta=0.25)[1] for i, r in options])
                    # Soft relative teacher targets preserve ties and avoid giving zero labels arbitrary ranks.
                    y = np.exp(4 * (values / max(1e-12, float(values.max())) - 1))
                    y /= y.sum()
                    examples.append((x, y))
                    i, r = rng.choice(options)
                    receipts[i] = outcomes[i, r.depth + 1]
    x = np.zeros((len(examples), 6, 15))
    y = np.zeros(x.shape[:2])
    mask = np.zeros(x.shape[:2], dtype=bool)
    for j, (features, labels) in enumerate(examples):
        k = len(labels)
        x[j, :k], y[j, :k], mask[j, :k] = features, labels, True
    return x, y, mask


class SlateRNN:
    """One shared update per candidate, with mean-pooled messages from the whole slate."""

    def __init__(self, seed=19):
        rng = np.random.default_rng(seed)
        self.params = [rng.normal(0, 0.2, (15, HIDDEN)), rng.normal(0, 0.2, (HIDDEN, HIDDEN)),
                       rng.normal(0, 0.2, (HIDDEN, HIDDEN)), np.zeros(HIDDEN),
                       rng.normal(0, 0.2, HIDDEN)]

    def forward(self, x, mask, rounds):
        w, r, c, b, v = self.params
        m = mask[..., None]
        count = np.maximum(1, m.sum(axis=1, keepdims=True))
        hidden = [np.zeros((*x.shape[:2], HIDDEN))]
        logits = []
        for _ in range(rounds):
            prev = hidden[-1]
            pooled = prev.sum(axis=1, keepdims=True) / count
            new = np.tanh(x @ w + prev @ r + pooled @ c + b) * m
            hidden.append(new)
            logits.append(np.where(mask, new @ v, -1e30))
        return hidden, logits

    def predict(self, x, rounds):
        if not 1 <= rounds <= ROUNDS:
            raise ValueError('invalid recurrent depth')
        return self.forward(x[None], np.ones((1, len(x)), dtype=bool), rounds)[1][-1][0]

    def fit(self, x, y, mask, epochs=28):
        rng = np.random.default_rng(611)
        _w, r, c, _b, v = self.params
        # Adam; train against all three exits, so the depth-one arm is a trained exit.
        means = [np.zeros_like(a) for a in self.params]
        variances = [np.zeros_like(a) for a in self.params]
        step = 0
        for _ in range(epochs):
            for ids in np.array_split(rng.permutation(len(x)), max(1, len(x) // 64)):
                a, target, valid = x[ids], y[ids], mask[ids]
                hidden, logits = self.forward(a, valid, ROUNDS)
                m = valid[..., None]
                count = np.maximum(1, m.sum(axis=1, keepdims=True))
                grad = [np.zeros_like(p) for p in self.params]
                future = np.zeros_like(hidden[0])
                for t in range(ROUNDS - 1, -1, -1):
                    z = logits[t] - logits[t].max(axis=1, keepdims=True)
                    probs = np.exp(z) * valid
                    probs /= probs.sum(axis=1, keepdims=True)
                    delta = (probs - target) / (len(ids) * ROUNDS)
                    ht, prev = hidden[t + 1], hidden[t]
                    grad[4] += np.einsum('bi,bik->k', delta, ht)
                    dz = (future + delta[..., None] * v) * (1 - ht * ht) * m
                    pooled = prev.sum(axis=1) / count[:, 0]
                    grad[0] += np.einsum('bif,bik->fk', a, dz)
                    grad[1] += np.einsum('bif,bik->fk', prev, dz)
                    grad[2] += pooled.T @ dz.sum(axis=1)
                    grad[3] += dz.sum(axis=(0, 1))
                    future = (dz @ r.T + (dz @ c.T).sum(axis=1, keepdims=True) / count) * m
                step += 1
                for p, g, avg, var in zip(self.params, grad, means, variances, strict=True):
                    avg *= 0.9
                    avg += 0.1 * g
                    var *= 0.999
                    var += 0.001 * g * g
                    p -= 0.003 * (avg / (1 - 0.9 ** step)) / (np.sqrt(var / (1 - 0.999 ** step)) + 1e-8)
        return self.loss(x, y, mask)

    def loss(self, x, y, mask):
        losses = []
        for logits in self.forward(x, mask, ROUNDS)[1]:
            z = logits - logits.max(axis=1, keepdims=True)
            losses.append(float(np.mean(np.log(np.exp(z).sum(axis=1)) - (y * z).sum(axis=1))))
        return losses


def search(p, h, cap, budget, model, rounds=3, threshold=None):
    """Model may rank eligible queries, but cannot admit claims or set the stopping bounds."""
    if type(budget) is not int or budget < 2 or not 1 <= rounds <= ROUNDS:
        raise ValueError('invalid budget or rounds')
    if threshold == float('inf'):
        return su.search(p, p.support, h, cap, budget, 'gap')
    s = p.support
    ledger = st.Ledger(budget)
    ledger.charge('setup')
    base = p.base(s, h)
    ledger.charge('setup')
    edges = p.edges(s)
    engine, admission = st.Engine(p, cap, ledger, 'search'), su.Admission(p, cap, ledger, True)
    receipts, static, result = {}, {}, base
    accepted = deviations = rejected = 0
    try:
        while result[0] < result[1]:
            for _ in edges:
                ledger.charge('schedule')
            options = su.eligible(h, edges, receipts, result, base[1])
            if not options:
                break
            fallback = max(range(len(options)), key=lambda j, options=options: (
                options[j][1].upper, -options[j][1].depth, -options[j][0]))
            for i, _ in options:
                if i not in static:
                    ledger.charge('features')
                    static[i] = sr.feature(p, s, h, edges[i], 0, 0, base[1])
                ledger.charge('global_features')
            x = slate(p, s, h, edges, receipts, result, base[1], static, options)
            # Charge a vector update per eligible candidate per round and one output score per candidate.
            for _ in range((rounds + 1) * len(options)):
                ledger.charge('recurrent')
            chosen = fallback
            try:
                logits = np.asarray(model.predict(x, rounds), dtype=float)
                if logits.shape != (len(options),) or not np.all(np.isfinite(logits)):
                    raise ValueError('invalid model scores')
                best = int(np.argmax(logits))
                if threshold is None or logits[best] - logits[fallback] >= threshold:
                    chosen = best
            except Exception:
                rejected += 1
            deviations += int(chosen != fallback)
            i, r = options[chosen]
            a, b = st.evaluate(engine, s, h, r.depth + 1, edges[i], base[1])
            candidate = sr.Recipe(i, r.depth + 1, a, b)
            admission.admit(s, h, edges[i], candidate, base[1])
            ledger.charge('aggregate')
            updated = {**receipts, i: candidate}
            new = sr.root_bounds(p, s, h, updated)
            assert result[0] <= new[0] <= new[1] <= result[1]
            receipts, result = updated, new
            accepted += 1
    except sr.Exhausted:
        pass
    return result, tuple(receipts.values()), {'used': ledger.used, 'phases': dict(ledger.counts),
                                              'accepted': accepted, 'deviations': deviations, 'rejected': rejected,
                                              'peak_search': engine.stats.get('peak', 0),
                                              'peak_check_replay': admission.peak}


def audit(p, h, cap, budget, output, optimum):
    result, receipts, stats = output
    assert result == sr.check(p, p.support, h, receipts, 0)[0]
    assert result[0] == sr.replay(p, p.support, h, receipts, 0)
    assert result[0] <= optimum <= result[1]
    assert stats['used'] == sum(stats['phases'].values()) <= budget
    assert stats['peak_search'] <= cap and stats['peak_check_replay'] <= 2 * cap
    scale = p.b * p.mass(p.support)
    return (result[1] - result[0]) / scale, (optimum - result[0]) / scale


def calibrate(model):
    # Freeze thresholds on training-family calibration seeds, separate from evaluation families.
    cases = tuple(product(('triple', 'overlap', 'hard_proxy'), (7,), (12, 13), (2,)))
    candidates = (0.0, 0.5, 1.0, 2.0, float('inf'))
    scores = {}
    for budget in BUDGETS:
        for threshold in candidates:
            rows = []
            for family, n, seed, strength in cases:
                p = fixture(n, seed, strength, family)
                opt = sr.Engine(p, 4096).solve(p.support, 3, 3)[0]
                rows.append(audit(p, 3, 8, budget, search(p, 3, 8, budget, model, 3, threshold), opt))
            scores[budget, threshold] = tuple(np.mean(rows, axis=0))
    thresholds = {b: min(candidates, key=lambda t, b=b: (*scores[b, t], -t)) for b in BUDGETS}
    return thresholds, [{'budget': b, 'threshold': str(t), 'gap': float(g), 'regret': float(r)}
                        for (b, t), (g, r) in scores.items()]


def campaign():
    start = perf_counter()
    x, y, mask = training_data()
    models = [SlateRNN(seed) for seed in (19, 29, 43)]
    losses = []
    for model in models:
        initial = model.loss(x, y, mask)
        final = model.fit(x, y, mask)
        losses.append({'initial': initial, 'final': final})
    old, _ = sr.fit()
    thresholds, calibration = calibrate(models[0])
    fit_s = perf_counter() - start
    rows = []
    # Frozen public family/seed split: fan and xor_proxy were absent from training and calibration.
    for family, n, seed, strength in product(('fan', 'xor_proxy'), (6, 7), (40, 41, 42), (2, 8)):
        p = fixture(n, seed, strength, family)
        s, h, cap = p.support, 3, 8
        opt = sr.Engine(p, 4096).solve(s, h, h)[0]
        for budget, mode in product(BUDGETS, ('gap', 'old', 'rnn1', 'rnn3', 'rnn29', 'rnn43', 'guarded')):
            start = perf_counter()
            if mode in ('gap', 'old'):
                output = su.search(p, s, h, cap, budget, 'gap' if mode == 'gap' else 'learned', old)
            else:
                index = {'rnn29': 1, 'rnn43': 2}.get(mode, 0)
                output = search(p, h, cap, budget, models[index], 1 if mode == 'rnn1' else 3,
                                thresholds[budget] if mode == 'guarded' else None)
            seconds = perf_counter() - start
            gap, regret = audit(p, h, cap, budget, output, opt)
            rows.append({'family': family, 'width': n, 'seed': seed, 'strength': strength, 'budget': budget,
                         'mode': mode, 'gap': gap, 'regret': regret, 'seconds': seconds, **output[2]})
    return {'train_slates': len(x), 'train_candidates': int(mask.sum()),
            'parameters': sum(a.size for a in models[0].params),
            'losses': losses, 'fit_calibrate_s': fit_s, 'thresholds': {b: str(t) for b, t in thresholds.items()},
            'calibration': calibration, 'rows': rows}


if __name__ == '__main__':
    print(json.dumps(campaign(), indent=2))
