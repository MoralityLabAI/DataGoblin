"""SYNVAL-12: budgeted, free-running direct-query composition."""
import argparse
import json
import math
import time

import numpy as np
import torch
from decompose_risk import (
    FAMILIES,
    LENGTHS,
    calibration_rules,
    features,
    fit_risk,
    pools,
    predict,
    query,
    sigmoid,
    task_for,
)
from prefix import LM, evaluate, gate, shortcut, train_arm


def fixed_cuts(length, k):
    return np.cumsum([length // k + (i < length % k) for i in range(k)])


def risk_tables(task, words, w, rates):
    n, length = words.shape
    risks = np.full((length, length + 1, n, task.n), .001, dtype=np.float32)
    if w is None:
        for i in range(length):
            for j in range(i + 1, length + 1):
                risks[i, j] = rates[j - i]
    else:
        state = np.tile(np.arange(task.n), n)
        for i in range(length):
            for j in range(i + 1, length + 1):
                segment = np.repeat(words[:, i:j], task.n, axis=0)
                p = sigmoid(features(segment, state, task.n) @ w)
                risks[i, j] = p.reshape(n, task.n)
    return np.log(np.clip(risks, .001, .999)), np.log(np.clip(risks.mean(-1), .001, .999))


def dp_suffix(avg, k):
    length, _, n = avg.shape
    dp = np.full((k + 1, length + 1, n), -np.inf, dtype=np.float32)
    dp[0, length] = 0
    for rem in range(1, k + 1):
        for pos in range(length - rem, -1, -1):
            ends = np.arange(pos + 1, length - rem + 2)
            dp[rem, pos] = (avg[pos, ends] + dp[rem - 1, ends]).max(0)
    return dp


def execute(task, model, x, k, policy, *, risks=None, avg=None, seed=0):
    n, length = len(x), x.shape[1] - 2
    state = x[:, 1].clone()
    valid = torch.ones(n, dtype=torch.bool)
    pos = np.zeros(n, dtype=int)
    rows = np.arange(n)
    calls = positions = 0
    hist = np.zeros(length + 1, dtype=int)
    if policy == 'balanced':
        cuts = np.tile(fixed_cuts(length, k), (n, 1))
    elif policy == 'random':
        rng = np.random.default_rng(seed)
        cuts = np.column_stack((np.sort(rng.random((n, length - 1)).argsort(1)[:, :k - 1] + 1, axis=1),
                                np.full(n, length)))
    else:
        assert risks is not None and avg is not None
        dp = dp_suffix(avg, k)
    for t in range(k):
        rem = k - t
        if policy in ('balanced', 'random'):
            end = cuts[:, t]
        else:
            raw_state = state.numpy()
            safe_state = raw_state.clip(0, task.n - 1)
            scores = risks[pos, :, rows, safe_state].copy()
            invalid = raw_state >= task.n
            scores[invalid] = avg[pos[invalid], :, rows[invalid]]
            scores += dp[rem - 1].T
            impossible = (np.arange(length + 1)[None, :] <= pos[:, None]) | (
                np.arange(length + 1)[None, :] > length - rem + 1)
            scores[impossible] = -np.inf
            end = scores.argmax(1)
            assert np.isfinite(scores[rows, end]).all()
        size = end - pos
        assert (size > 0).all()
        for a, b in sorted(set(zip(pos.tolist(), end.tolist(), strict=True))):
            ids = torch.tensor(np.flatnonzero((pos == a) & (end == b)))
            prompt = torch.cat((x[ids, :1], state[ids, None], x[ids, 2 + a:2 + b]), dim=1)
            state[ids], ok, _ = query(task, model, prompt)
            valid[ids] &= ok
        calls += n
        positions += int((size + 4).sum())
        hist += np.bincount(size, minlength=length + 1)
        pos = end
    assert (pos == length).all() and calls == n * k and positions == n * (length + 4 * k)
    return state, valid, calls, positions, hist.tolist()


def metric(pred, valid, target, calls, positions, **extra):
    n = len(target)
    assert calls >= n and positions >= n
    return {'n': n, 'strict': float(((pred == target) & valid).float().mean()),
            'semantic': float((pred == target).float().mean()), 'format': float(valid.float().mean()),
            'queries': calls, 'positions': positions, 'generated': 2 * calls, **extra}


def selective(task, x, target, w, rule, direct, fallback, k, seed):
    length = x.shape[1] - 2
    n = len(x)
    pred, valid, conf = direct
    fp, fv = fallback[:2]
    pre = predict(task, w, x) >= rule['risk']
    post = valid.numpy() & (conf.numpy() >= rule['confidence'])
    rng = np.random.default_rng(seed)
    result = {}
    for kind, selected in (('risk_pre', pre), ('confidence_post', post)):
        eligible = np.arange(n) if kind == 'risk_pre' else np.flatnonzero(valid.numpy())
        rand = np.zeros(n, dtype=bool)
        rand[rng.choice(eligible, int(selected.sum()), replace=False)] = True
        for name, mask in ((kind, selected), (kind + '_random', rand)):
            accept = torch.from_numpy(mask)
            a = int(accept.sum())
            remain = n - a
            if kind == 'risk_pre':
                calls = a + remain * k
                positions = a * (length + 4) + remain * (length + 4 * k)
            else:
                calls = n + remain * k
                positions = n * (length + 4) + remain * (length + 4 * k)
            result[name] = metric(torch.where(accept, pred, fp), torch.where(accept, valid, fv), target,
                                  calls, positions, accepted=a,
                                  max_positions=(length + 4 * k) if kind == 'risk_pre' else 2 * length + 4 * (k + 1))
    return result


def run(args):
    start = time.perf_counter()
    torch.manual_seed(args.seed)
    task = task_for(args.family)
    train, dev, _, eligible = task.data()
    model = LM(task)
    pilot = train_arm(task, model, train, eligible, 'uniform', args.seed, args.pilot_cap)
    dev_scores = evaluate(task, model, dev)
    passed = gate(dev_scores, shortcut(train, dev))
    report = {'family': args.family, 'seed': args.seed, 'pilot': pilot, 'gate': passed,
              'dev_l6': dev_scores['6']['strict'], 'dev_l8': dev_scores['8']['strict'], 'rows': []}
    if not (passed or args.smoke):
        report['seconds'] = time.perf_counter() - start
        return report
    fit, cal, test = pools(task, train, dev)
    tic = time.perf_counter()
    w, rates, fit_pos, fit_queries = fit_risk(task, model, fit)
    rules, cal_pos, cal_queries = calibration_rules(task, model, w, cal)
    report.update({'calibration_positions': fit_pos + cal_pos, 'calibration_queries': fit_queries + cal_queries,
                   'calibration_seconds': time.perf_counter() - tic, 'rules': rules, 'length_rates': rates})
    for length, (x, y) in test.items():
        target = y[:, -1]
        words = x[:, 2:].numpy() - task.n
        tic = time.perf_counter()
        risks, avg = risk_tables(task, words, w, rates)
        feature_seconds = time.perf_counter() - tic
        lr, la = risk_tables(task, words, None, rates)
        direct = query(task, model, x)
        n = len(x)
        report['rows'].append({'length': length, 'k': 1, 'policy': 'direct',
                               **metric(*direct[:2], target, n, n * (length + 4))})
        fallback_k = math.ceil(length / 6)
        fallback = None
        for k in (2, 3, 4):
            for policy in ('balanced', 'random', 'length_dp', 'feature_dp'):
                rr, aa = (lr, la) if policy == 'length_dp' else (risks, avg)
                tic = time.perf_counter()
                output = execute(task, model, x, k, policy, risks=rr, avg=aa, seed=args.seed + length * 100 + k)
                report['rows'].append({'length': length, 'k': k, 'policy': policy,
                                       **metric(output[0], output[1], target, output[2], output[3]),
                                       'seconds': time.perf_counter() - tic, 'chunks': output[4],
                                       'feature_seconds': feature_seconds if policy == 'feature_dp' else 0})
                if policy == 'balanced' and k == fallback_k:
                    fallback = output
        assert fallback is not None
        for policy, result in selective(task, x, target, w, rules[length], direct, fallback,
                                        fallback_k, args.seed + length * 1000).items():
            report['rows'].append({'length': length, 'k': fallback_k, 'policy': policy, **result})
    report['seconds'] = time.perf_counter() - start
    report['audited_rows'] = audit(report)
    return report


def audit(report):
    rows = report['rows']
    assert len(rows) == 17 * len(LENGTHS)
    assert len({(r['length'], r['k'], r['policy']) for r in rows}) == len(rows)
    for r in rows:
        length, k, n, policy = r['length'], r['k'], r['n'], r['policy']
        assert 0 <= r['strict'] <= min(r['semantic'], r['format']) <= 1
        assert r['generated'] == 2 * r['queries']
        if policy.startswith(('risk_', 'confidence_')):
            a = r['accepted']
            assert 0 <= a <= n
            expected = a + (n - a) * k if policy.startswith('risk_') else n + (n - a) * k
            pos = a * (length + 4) + (n - a) * (length + 4 * k) if policy.startswith('risk_') else (
                n * (length + 4) + (n - a) * (length + 4 * k))
            assert r['queries'] == expected and r['positions'] == pos
            assert pos <= n * r['max_positions']
        else:
            assert r['queries'] == n * k and r['positions'] == n * (length + 4 * k)
            if 'chunks' in r:
                assert sum(r['chunks']) == n * k and sum(i * v for i, v in enumerate(r['chunks'])) == n * length
    return len(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--family', choices=FAMILIES, default='s3')
    p.add_argument('--seed', type=int, default=800)
    p.add_argument('--pilot-cap', type=int, default=1572864)
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    assert a.pilot_cap >= 1024
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(run(a), allow_nan=False))


if __name__ == '__main__':
    main()
