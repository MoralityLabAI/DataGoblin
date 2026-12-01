"""SYNVAL-13: primitive-query curriculum and calibrated non-group composition."""
import argparse
import json
import time

import numpy as np
import torch
from decompose import execute
from decompose_risk import query
from machines import FAMILIES, LENGTHS, SCHEDULES, Machine
from prefix import BATCH, LM, serial, shortcut
from torch import nn

KS = (2, 3, 4, 6)
POLICIES = ('balanced', 'random', 'length_dp', 'state_dp')


def train(task, model, data, arm, seed, caps):
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    rng = torch.Generator().manual_seed(seed + 20000)
    schedule = SCHEDULES[arm]
    lengths = [0] * 6
    steps = tokens = 0
    for cap in caps:
        while True:
            length = schedule[steps % len(schedule)]
            cost = BATCH * (length + 4)
            if tokens + cost > cap:
                break
            x, y = data[length]
            idx = torch.randint(len(x), (BATCH,), generator=rng)
            seq = serial(task, x[idx], y[idx])
            logits, _ = model(seq[:, :-1])
            assert seq[:, 1:].numel() == cost
            loss = nn.functional.cross_entropy(logits.reshape(-1, task.vocab), seq[:, 1:].reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tokens += cost
            steps += 1
            lengths[length - 1] += BATCH
        assert steps and tokens <= cap < tokens + BATCH * (schedule[steps % len(schedule)] + 4)
        assert tokens == sum((j + 5) * n for j, n in enumerate(lengths))
        assert sum(lengths) == BATCH * steps
        yield {'cap': cap, 'tokens': tokens, 'steps': steps, 'lengths': lengths.copy(),
               'completion': steps * BATCH * 2}


def score(pred, valid, y, calls, positions):
    target = y[:, -1]
    correct = (pred == target) & valid
    counts = torch.bincount(target)
    successes = torch.bincount(target[correct], minlength=len(counts))
    present = counts > 0
    return {'n': len(y), 'strict': float(correct.float().mean()),
            'macro': float((successes[present].double() / counts[present]).mean()),
            'format': float(valid.float().mean()), 'queries': calls, 'positions': positions,
            'generated': calls * 2, 'target_counts': counts.tolist(), 'target_correct': successes.tolist()}


def direct(task, model, pair):
    x, y = pair
    pred, valid, _ = query(task, model, x)
    return score(pred, valid, y, len(x), len(x) * (x.shape[1] + 2))


def calibrate(task, model, data):
    rates, state_rates = {}, {}
    positions = calls = 0
    for length, (x, y) in data.items():
        pred, valid, _ = query(task, model, x)
        correct = (pred == y[:, -1]) & valid
        prior = (int(correct.sum()) + 1) / (len(x) + 2)
        counts = torch.bincount(x[:, 1], minlength=task.n)
        hits = torch.bincount(x[correct, 1], minlength=task.n)
        rates[length] = prior
        state_rates[length] = ((hits + 8 * prior) / (counts + 8)).numpy()
        calls += len(x)
        positions += len(x) * (length + 4)
    return rates, state_rates, positions, calls


def risk_tables(length, n, task, rates, by_state, conditional):
    p = np.full((length, length + 1, n, task.n), .001, dtype=np.float32)
    for a in range(length):
        for b in range(a + 1, length + 1):
            p[a, b] = by_state[b - a] if conditional else rates[b - a]
    return np.log(np.clip(p, .001, .999)), np.log(np.clip(p.mean(-1), .001, .999))


def diagnose(task, model, train_data, cal, test):
    primitive = direct(task, model, train_data[1])
    l6 = direct(task, model, cal[6])
    l8 = direct(task, model, cal[8])
    base = shortcut(train_data, {6: cal[6], 8: cal[8]})
    # Keep all trials, including failures. A primitive gate and independent long-query diagnostic.
    gate = primitive['strict'] >= .98
    long_gate = all(r['strict'] >= max(floor, min(.98, base[str(n)] + .10))
                    for n, r, floor in ((6, l6, .80), (8, l8, .65)))
    return {'primitive': primitive, 'cal_l6': l6, 'cal_l8': l8, 'cal_shortcut': base,
            'primitive_gate': gate, 'long_gate': long_gate,
            'direct_test': {str(n): direct(task, model, pair) for n, pair in test.items()}}


def assess(task, model, cal, test, seed):
    start = time.perf_counter()
    rates, states, positions, calls = calibrate(task, model, cal)
    calibration_s = time.perf_counter() - start
    rows = []
    for length in LENGTHS:
        x, y = test[length]
        rows.append({'length': length, 'k': 1, 'policy': 'direct', **direct(task, model, (x, y))})
        tables = {name: risk_tables(length, len(x), task, rates, states, name == 'state_dp')
                  for name in ('length_dp', 'state_dp')}
        for k in KS:
            for policy in POLICIES:
                risks, avg = tables.get(policy, (None, None))
                start = time.perf_counter()
                pred, valid, q, p, hist = execute(task, model, x, k, policy, risks=risks, avg=avg,
                                                   seed=seed + length * 100 + k)
                rows.append({'length': length, 'k': k, 'policy': policy, 'chunks': hist,
                             'seconds': time.perf_counter() - start, **score(pred, valid, y, q, p)})
        pred, valid, q, p, hist = execute(task, model, x, length, 'balanced')
        rows.append({'length': length, 'k': length, 'policy': 'iterative', 'chunks': hist,
                     **score(pred, valid, y, q, p)})
    assert len(rows) == len(LENGTHS) * (2 + len(KS) * len(POLICIES))
    for r in rows:
        n, length, k = r['n'], r['length'], r['k']
        assert r['queries'] == n * k and r['positions'] == n * (length + 4 * k)
        assert r['generated'] == 2 * r['queries']
        assert 0 <= r['strict'] <= r['format'] <= 1 and 0 <= r['macro'] <= 1
        assert sum(r['target_counts']) == n
        if 'chunks' in r:
            assert sum(r['chunks']) == n * k and sum(i * v for i, v in enumerate(r['chunks'])) == n * length
    return {'rows': rows, 'cal_positions': positions, 'cal_queries': calls, 'cal_seconds': calibration_s}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--family', choices=FAMILIES, required=True)
    p.add_argument('--seed', type=int, default=900)
    p.add_argument('--caps', nargs='+', type=int, default=[786432, 1572864])
    args = p.parse_args()
    assert args.caps == sorted(set(args.caps)) and min(args.caps) >= 1024
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = time.perf_counter()
    task = Machine(args.family)
    data, cal, test = task.datasets()
    reports = []
    for arm in SCHEDULES:
        torch.manual_seed(args.seed)
        model = LM(task)
        marks = []
        for cost in train(task, model, data, arm, args.seed, args.caps):
            marks.append({**cost, **diagnose(task, model, data, cal, test)})
        reports.append({'arm': arm, 'marks': marks, **assess(task, model, cal, test, args.seed)})
    rows = sum(len(a['rows']) for a in reports)
    print(json.dumps({'family': args.family, 'seed': args.seed, 'caps': args.caps,
                      'reports': reports, 'policy_rows': rows, 'training_marks': len(args.caps) * len(SCHEDULES),
                      'seconds': time.perf_counter() - start}, allow_nan=False))


if __name__ == '__main__':
    main()
