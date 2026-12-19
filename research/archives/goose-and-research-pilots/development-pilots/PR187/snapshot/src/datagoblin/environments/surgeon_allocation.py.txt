"""Joint depth allocation, transactional cost gates and a small exact warm-cache oracle."""
from __future__ import annotations

import json
import os
from collections import Counter, OrderedDict
from itertools import product
from math import exp, log1p
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from datagoblin.environments import surgeon_jump as j
from datagoblin.environments import surgeon_teacher as t

BUDGETS = (128, 256, 512, 1024)
FAMILIES = ('pairs', 'triple', 'overlap', 'xor_proxy')


class Exhausted(Exception):
    pass


class Ledger:
    def __init__(self, budget):
        if type(budget) is not int or budget < 0:
            raise ValueError('invalid budget')
        self.budget, self.used = budget, 0
        self.phases = Counter()

    def charge(self, phase):
        if self.used >= self.budget:
            raise Exhausted
        self.used += 1
        self.phases[phase] += 1


class Engine(t.Engine):
    """Identical recurrence with a hard shared operation ledger, including cache hits."""
    def __init__(self, p, cap, ledger, phase, memo=()):
        super().__init__(p, cap)
        self.ledger, self.phase = ledger, phase
        self.memo = OrderedDict(memo)

    @property
    def work(self):
        return self._work

    @work.setter
    def work(self, value):
        old = getattr(self, '_work', 0)
        if value > old:
            self.ledger.charge(self.phase)
        self._work = value


def execute(p, h, i, d, cap, ledger, caches=None):
    """Complete a transaction or raise before admitting anything; memo tables are private copies."""
    s = p.support
    edges = tuple(p.edges(s).values())
    for _ in edges:
        ledger.charge('scan')
    caches = ((), (), ()) if caches is None else caches
    search, verify, witness = (Engine(p, cap, ledger, phase, memo)
                               for phase, memo in zip(('search', 'check', 'replay'), caches, strict=True))
    if type(i) is not int or not 0 <= i < len(edges) or type(d) is not int or not 1 <= d <= h <= p.n:
        raise ValueError('invalid transaction')
    edge = edges[i]
    low, high = search.alternative(s, h, d, edge)
    if verify.alternative(s, h, d, edge) != (low, high):
        raise ValueError('candidate mismatch')
    if low:
        witness.work += 1
        value = sum(witness.replay(child, h - 1, d - 1) for child in edge) - p.mass(s)
        if value != low:
            raise ValueError('unsafe witness')
    ledger.charge('aggregate')
    return (low, min(p.base(s, h)[1], max(0, high))), tuple(tuple(e.memo.items()) for e in (search, verify, witness))


def root(receipts):
    return max(v.lower for v in receipts), max(v.upper for v in receipts)


def small_problem(seed, n=4):
    rng = Random(seed)
    masks = (sum(1 << w for w in range(1 << n) if w & 3 == 3),
             sum(1 << w for w in range(1 << n) if w & 6 == 4))
    return t.Domain(n, masks, tuple(rng.randrange(1, 5) for _ in range(1 << n)))


def warm_exact(p, h, budget, cap=4, node_cap=50000):
    """Offline exhaustive history search. Exact only if the state cap is not reached."""
    if p.n > 4 or h > 3 or budget < 0:
        raise ValueError('small-instance oracle only')
    s = p.support
    base = p.base(s, h)
    count = len(p.edges(s))
    if base[0] == base[1]:
        return t.Plan((0,), 0, *base[:2]), (), 1
    menu = j.direct_menu(t.make_menu(p, h, cap))
    best = t.evaluate(menu, (0,) * count)
    best_trace = ()
    seen = {}

    def visit(ds, caches, spent, trace):
        nonlocal best, best_trace
        key = ds, caches
        if seen.get(key, budget + 1) <= spent:
            return
        seen[key] = spent
        if len(seen) > node_cap:
            raise RuntimeError('warm exact state cap exceeded')
        low, high = root([row[d] for row, d in zip(menu, ds, strict=True)])
        candidate = t.Plan(ds, spent, low, high)
        if candidate.key < best.key:
            best, best_trace = candidate, trace
        if low == high:
            return
        for i, old in enumerate(ds):
            # Include apparently dominated alternatives: they can prime a shared cache.
            for d in range(old + 1, h + 1):
                ledger = Ledger(budget - spent)
                try:
                    bounds, new_caches = execute(p, h, i, d, cap, ledger, caches)
                except Exhausted:
                    continue
                assert bounds == (menu[i][d].lower, menu[i][d].upper)
                visit((*ds[:i], d, *ds[i + 1:]), new_caches, spent + ledger.used, (*trace, (i, d)))

    visit((0,) * count, ((), (), ()), 0, ())
    return best, best_trace, len(seen)


def replay_trace(p, h, cap, trace, budget):
    ledger = Ledger(budget)
    base = p.base(p.support, h)
    if base[0] == base[1]:
        if trace:
            raise ValueError('closed root')
        return t.Plan((0,), 0, *base[:2])
    levels = [t.Level(0, *base[:2]) for _ in p.edges(p.support)]
    ds = [0] * len(levels)
    caches = ((), (), ())
    for i, d in trace:
        if not 0 <= i < len(ds) or not ds[i] < d <= h:
            raise ValueError('invalid trace')
        bounds, caches = execute(p, h, i, d, cap, ledger, caches)
        levels[i] = t.Level(0, *bounds)
        ds[i] = d
    return t.Plan(tuple(ds), ledger.used, *root(levels))


def static_features(p, h, edge, d):
    s = p.support
    mass = p.mass(s)
    scale = 20 * mass
    children = [p.base(c, h - 1) for c in edge]
    return (1, p.n / 8, h / 4, d / 4, d / h, s.bit_count() / (1 << p.n),
            min(p.mass(c) for c in edge) / mass, sum(v[0] for v in children) / scale,
            sum(v[1] for v in children) / scale, sum(len(p.edges(c)) for c in edge) / (2 * p.n),
            d * d / 16, d * p.n / 32)


def features(p, h, edge, d, old, receipts, budget):
    scale = 20 * p.mass(p.support)
    low, high = root(receipts)
    r = receipts[old[0]]
    return (*static_features(p, h, edge, d), old[1] / h, r.lower / scale, r.upper / scale,
            low / scale, high / scale, min(2, budget / 512))


def residual(menu, ds):
    return tuple((t.Level(0, row[d].lower, row[d].upper), *row[d + 1:])
                 for row, d in zip(menu, ds, strict=True))


def training_data():
    costs_x, costs_y, slates = [], [], []
    for family, seed in product(FAMILIES, range(3)):
        p = t.fixture(6, seed, family)
        h = 3
        edges = tuple(p.edges(p.support).values())
        menu = j.direct_menu(t.make_menu(p, h, 8))
        for i, edge in enumerate(edges):
            for d in range(1, h + 1):
                costs_x.append(static_features(p, h, edge, d))
                costs_y.append(log1p(menu[i][d].cost))
        rng = Random(64 + seed)
        for budget in BUDGETS:
            for _ in range(4):
                ds = tuple(rng.randrange(2) if rng.random() < .35 else 0 for _ in edges)
                m = residual(menu, ds)
                receipts = [row[0] for row in m]
                plan = j.exact(m, budget)
                options = [(i, d) for i in range(len(edges)) for d in range(ds[i] + 1, h + 1)]
                y = np.asarray([float(plan.depths[i] > 0 and ds[i] + plan.depths[i] == d)
                                for i, d in options])
                if not y.sum():
                    continue
                x = np.asarray([features(p, h, edges[i], d, (i, ds[i]), receipts, budget) for i, d in options])
                slates.append((x, y / y.sum()))
    return np.asarray(costs_x), np.asarray(costs_y), slates


def ridge(x, y):
    return np.linalg.solve(x.T @ x + .01 * np.eye(x.shape[1]), x.T @ y)


def predict_cost(coef, p, h, edge, d):
    return max(1, exp(float(np.clip(np.asarray(static_features(p, h, edge, d)) @ coef, 0, 18))) - 1)


class RNN:
    """Two shared slate-message passes, trained on exact teacher allocation choices."""
    def __init__(self):
        rng = np.random.default_rng(68)
        self.w = rng.normal(0, .2, (18, 8))
        self.r = rng.normal(0, .2, (8, 8))
        self.c = rng.normal(0, .2, (8, 8))
        self.v = rng.normal(0, .2, 8)

    def forward(self, x):
        a = np.tanh(x @ self.w)
        b = np.tanh(x @ self.w + a @ self.r + a.mean(axis=0) @ self.c)
        return a, b, b @ self.v

    def predict(self, x):
        return self.forward(x)[2]

    def fit(self, slates, epochs=20):
        rng = np.random.default_rng(69)

        def loss():
            values = []
            for x, y in slates:
                z = self.predict(x)
                z -= z.max()
                values.append(float(np.log(np.exp(z).sum()) - y @ z))
            return float(np.mean(values))
        initial = loss()
        for _ in range(epochs):
            for k in rng.permutation(len(slates)):
                x, y = slates[k]
                a, b, z = self.forward(x)
                z -= z.max()
                q = np.exp(z)
                delta = q / q.sum() - y
                db = delta[:, None] * self.v * (1 - b * b)
                da = (db @ self.r.T + (db @ self.c.T).mean(axis=0)) * (1 - a * a)
                grads = (x.T @ (da + db), a.T @ db, np.outer(a.mean(axis=0), db.sum(axis=0)), b.T @ delta)
                for param, grad in zip((self.w, self.r, self.c, self.v), grads, strict=True):
                    param -= .01 * np.clip(grad, -5, 5)
        return initial, loss()


def fit():
    x, y, slates = training_data()
    cost = ridge(x, y)
    linear = ridge(np.concatenate([a for a, _ in slates]), np.concatenate([b for _, b in slates]))
    model = RNN()
    losses = model.fit(slates)
    # Max ratio on separate calibration roots; empirical margin, not a worst-case guarantee.
    ratios = []
    for family, seed in product(FAMILIES, (10, 11)):
        p = t.fixture(7, seed, family)
        h = 3
        menu = j.direct_menu(t.make_menu(p, h, 8))
        for i, edge in enumerate(p.edges(p.support).values()):
            for d in range(1, h + 1):
                ratios.append(menu[i][d].cost / predict_cost(cost, p, h, edge, d))
    return cost, linear, model, max(ratios), {'cost_labels': len(y), 'slates': len(slates),
                                              'candidate_labels': sum(len(b) for _, b in slates),
                                              'calibration_costs': len(ratios), 'losses': losses}


def online(p, h, budget, mode, cost=None, linear=None, model=None, margin=1, gate=512, cap=8):
    if mode not in ('gap', 'linear', 'rnn', 'gated', 'shortlist') or budget < 2:
        raise ValueError('invalid mode or budget')
    ledger = Ledger(budget)
    ledger.charge('setup')
    base = p.base(p.support, h)
    ledger.charge('setup')
    edges = tuple(p.edges(p.support).values())
    if base[0] == base[1]:
        return t.Plan((0,), 0, *base[:2]), (), ledger, 'closed'
    receipts = [t.Level(0, *base[:2]) for _ in edges]
    ds, trace, committed = [0] * len(edges), [], 0
    geometry = {}
    reason = 'closed'
    try:
        while root(receipts)[0] < root(receipts)[1]:
            low, _ = root(receipts)
            options = [i for i, d in enumerate(ds) if d < h and receipts[i].upper > low]
            if not options:
                reason = 'no_options'
                break
            i = max(options, key=lambda k: (receipts[k].upper, -ds[k], -k))
            depth = ds[i] + 1
            if mode != 'gap':
                if mode == 'shortlist':
                    # Rank at most two optimistic queries and at most two next depths.
                    options = sorted(options, key=lambda k: (-receipts[k].upper, ds[k], k))[:2]
                candidates, xs, estimates = [], [], []
                for k in options:
                    for d in range(ds[k] + 1, min(h, ds[k] + 2) + 1 if mode == 'shortlist' else h + 1):
                        ledger.charge('feature_cost')
                        if mode == 'shortlist':
                            if (k, d) not in geometry:
                                ledger.charge('static_geometry')
                                geometry[k, d] = (static_features(p, h, edges[k], d),
                                                  margin * predict_cost(cost, p, h, edges[k], d))
                            static, estimate = geometry[k, d]
                            scale = 20 * p.mass(p.support)
                            low, high = root(receipts)
                            estimates.append(estimate)
                            xs.append((*static, ds[k] / h, receipts[k].lower / scale,
                                       receipts[k].upper / scale, low / scale, high / scale,
                                       min(2, (budget - ledger.used) / 512)))
                        else:
                            estimates.append(margin * predict_cost(cost, p, h, edges[k], d))
                            xs.append(features(p, h, edges[k], d, (k, ds[k]), receipts, budget - ledger.used))
                        candidates.append((k, d))
                a = np.asarray(xs)
                remaining = budget - ledger.used
                eligible = [k for k, e in enumerate(estimates) if e + len(candidates) <= remaining]
                if not eligible:
                    reason = 'cost_gate'
                    break
                for _ in candidates:
                    ledger.charge('linear_score')
                scores = a @ linear
                recurrent = mode == 'rnn' or (mode in ('gated', 'shortlist') and remaining >= gate
                                             and len(eligible) > 1)
                charge = 3 * len(eligible)
                if recurrent and min(estimates[k] for k in eligible) + charge <= budget - ledger.used:
                    for _ in range(charge):
                        ledger.charge('recurrent')
                    eligible = [k for k in eligible if estimates[k] <= budget - ledger.used]
                    if eligible:
                        try:
                            values = np.asarray(model.predict(a[eligible]), dtype=float)
                            if values.shape != (len(eligible),) or not np.all(np.isfinite(values)):
                                raise ValueError('invalid scores')
                            scores[eligible] = values
                        except Exception:
                            pass  # retain causal linear scores; external model cannot admit a claim
                if not eligible:
                    reason = 'cost_gate'
                    break
                k = max(eligible, key=lambda k: (scores[k], -estimates[k], -k))
                i, depth = candidates[k]
            before = ledger.used
            bounds, _ = execute(p, h, i, depth, cap, ledger)
            committed += ledger.used - before
            assert receipts[i].lower <= bounds[0] <= bounds[1] <= receipts[i].upper
            receipts[i] = t.Level(0, *bounds)
            ds[i] = depth
            trace.append((i, depth))
    except Exhausted:
        reason = 'budget'
    return t.Plan(tuple(ds), committed, *root(receipts)), tuple(trace), ledger, reason


def checkpoint_preflight(checkpoint=None, wrapper=None):
    """Never load weights or run a wrapper automatically; readiness is not qualification."""
    model = bool(checkpoint and Path(checkpoint).is_file())
    runner = bool(wrapper and Path(wrapper).is_file() and os.access(wrapper, os.X_OK))
    return {'checkpoint_present': model, 'wrapper_present': runner,
            'status': 'operator_review_required' if model and runner else 'blocked_missing_inputs',
            'real_inference_executed': False}


def campaign():
    start = perf_counter()
    cost, linear, model, margin, train = fit()
    train_s = perf_counter() - start
    rows, cost_errors = [], []
    for family, seed, width in product(FAMILIES, (70, 71), (6, 7)):
        p = t.fixture(width, seed, family)
        h = 3
        menu = j.direct_menu(t.make_menu(p, h, 8))
        scale = 20 * p.mass(p.support)
        opt = t.Engine(p, 4096).solve(p.support, h, h)[0]
        for i, edge in enumerate(p.edges(p.support).values()):
            for d in range(1, h + 1):
                actual = menu[i][d].cost
                pred = predict_cost(cost, p, h, edge, d)
                cost_errors.append((abs(pred - actual) / actual, int(pred * margin >= actual)))
        for budget in BUDGETS:
            teacher = j.exact(menu, budget - 2)
            for mode in ('gap', 'linear', 'rnn', 'gated', 'shortlist'):
                tick = perf_counter()
                plan, trace, ledger, reason = online(p, h, budget, mode, cost, linear, model, margin)
                elapsed = perf_counter() - tick
                assert plan.lower <= opt <= plan.upper and ledger.used <= budget
                assert sum(menu[i][d].cost for i, d in trace) == plan.cost
                assert j.replay(p, h, 8, menu, plan)
                assert teacher.key <= plan.key
                rows.append({'family': family, 'seed': seed, 'width': width, 'budget': budget, 'mode': mode,
                             'gap': (plan.upper - plan.lower) / scale, 'regret': (opt - plan.lower) / scale,
                             'teacher_gap': (teacher.upper - teacher.lower) / scale, 'used': ledger.used,
                             'committed': plan.cost, 'phases': dict(ledger.phases), 'reason': reason,
                             'seconds': elapsed, 'transactions': len(trace)})
    warm = []
    for seed, budget in product(range(4), (32, 64, 128)):
        p = small_problem(seed)
        menu = j.direct_menu(t.make_menu(p, 2, 4))
        cold = j.exact(menu, budget)
        tick = perf_counter()
        best, trace, states = warm_exact(p, 2, budget)
        elapsed = perf_counter() - tick
        assert replay_trace(p, 2, 4, trace, budget) == best
        assert best.lower <= t.Engine(p, 4096).solve(p.support, 2, 2)[0] <= best.upper
        warm.append({'seed': seed, 'budget': budget, 'states': states, 'cold_gap': cold.upper - cold.lower,
                     'warm_gap': best.upper - best.lower, 'cold_cost': cold.cost, 'warm_cost': best.cost,
                     'trace': trace, 'seconds': elapsed})
    # One deeper conjunction, with a verified warm-cache history that reuses nonterminal subproblems.
    p = t.Domain(3, (128,), (1,) * 8)
    menu = j.direct_menu(t.make_menu(p, 3, 16))
    best, trace, states = warm_exact(p, 3, 128, 16)
    assert replay_trace(p, 3, 16, trace, 128) == best
    cold = j.exact(menu, 128)
    p4 = t.Domain(4, (sum(1 << w for w in range(16) if w & 7 == 7),), (1,) * 16)
    shared_trace = ((0, 3), (1, 3), (2, 2))
    menu4 = j.direct_menu(t.make_menu(p4, 3, 32))
    shared = replay_trace(p4, 3, 32, shared_trace, 1000)
    shared_cold = sum(menu4[i][d].cost for i, d in shared_trace)
    assert shared.cost < shared_cold
    return {'training': train, 'train_s': train_s, 'margin': margin,
            'mean_relative_cost_error': float(np.mean([a for a, _ in cost_errors])),
            'calibrated_coverage': float(np.mean([b for _, b in cost_errors])), 'cost_audits': len(cost_errors),
            'rows': rows, 'warm': warm, 'deeper_warm': {'states': states, 'cold_cost': cold.cost,
                    'warm_cost': best.cost, 'cold_gap': cold.upper - cold.lower, 'warm_gap': best.upper - best.lower,
                    'shared_trace_cold': shared_cold, 'shared_trace_warm': shared.cost},
            'checkpoint': checkpoint_preflight()}


if __name__ == '__main__':
    print(json.dumps(campaign(), indent=2))
