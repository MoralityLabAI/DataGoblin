"""FILT-LDT-10: bounded research queues, admission pressure and deadlines."""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ARMS = ('fifo', 'greedy', 'evict', 'pressure', 'integral', 'debt')
REGIMES = ('steady', 'burst', 'scarce', 'shift')
CAP = 48
TARGET = 18


@dataclass(frozen=True)
class Job:
    identity: int
    arrival: int
    deadline: int
    group: int
    cost: int
    probability: float
    valid: bool


def world(root, regime, horizon):
    rng = np.random.default_rng(root)
    stream = []
    for t in range(horizon):
        high = regime == 'burst' and t % 40 < 12
        rate = 9 if high else 3
        capacity = 4 if regime == 'scarce' else 7
        if regime == 'shift' and t >= horizon//2:
            capacity = 3
        batch = []
        for i in range(int(rng.poisson(rate))):
            group = int(rng.choice(4, p=[.52, .28, .15, .05]))
            p = float(rng.beta(2+group*.3, 2))
            cost = int(rng.integers(1, 4))
            deadline = t+int(rng.integers(3, 12))
            batch.append(Job(t*1000+i, t, deadline, group, cost, p, rng.random() < p))
        stream.append((capacity, batch))
    return stream


def trial(root, regime, arm, horizon=160):
    queue = []
    admitted = np.zeros(4, dtype=int)
    completed = np.zeros(4, dtype=int)
    backlog = []
    credits = work = expired = rejected = wait = max_wait = attempted = arrivals = 0
    integral = 0.

    def load():
        return sum(j.cost for j in queue)

    def value(j, t):
        age = (t-j.arrival)/max(1, j.deadline-j.arrival)
        if arm == 'fifo':
            return -j.arrival
        bonus = .08*age
        if arm == 'debt':
            bonus += .15*max(0., completed.sum()/4-completed[j.group])/(1+completed.sum()/4)
        return j.probability/j.cost+bonus

    for t, (capacity, batch) in enumerate(world(root, regime, horizon)):
        credits += capacity
        arrivals += len(batch)
        expired += sum(j.deadline <= t for j in queue)
        queue = [j for j in queue if j.deadline > t]
        if arm in ('integral', 'debt'):
            # Bounded integrator; negative error can unwind the congestion price.
            integral = float(np.clip(integral+.003*(load()-TARGET), 0., .30))
        if arm != 'fifo':
            batch = sorted(batch, key=lambda j: value(j, t), reverse=True)
        for job in batch:
            price = max(0., (load()-TARGET)/CAP)*.40 if arm in ('pressure', 'integral', 'debt') else 0.
            if arm in ('integral', 'debt'):
                price += integral
            if value(job, t) < price and arm in ('pressure', 'integral', 'debt'):
                rejected += 1
                continue
            if load()+job.cost > CAP and arm == 'evict':
                # Evict only if a superior candidate can fit after replacing one job.
                eligible = [j for j in queue if load()-j.cost+job.cost <= CAP and value(j, t) < value(job, t)]
                if eligible:
                    queue.remove(min(eligible, key=lambda j: value(j, t)))
                    rejected += 1
            if load()+job.cost <= CAP:
                queue.append(job)
            else:
                rejected += 1
        remaining = capacity
        while eligible := [j for j in queue if j.cost <= remaining]:
            job = max(eligible, key=lambda j: value(j, t))
            queue.remove(job)
            remaining -= job.cost
            work += job.cost
            attempted += 1
            completed[job.group] += 1
            admitted[job.group] += job.valid
            wait += t-job.arrival
            max_wait = max(max_wait, t-job.arrival)
        backlog.append(load())
        assert load() <= CAP
    assert arrivals == attempted+expired+rejected+len(queue)
    return {'root': root, 'regime': regime, 'arm': arm, 'admitted': int(admitted.sum()),
            'by_group': admitted.tolist(), 'attempted': attempted, 'expired': expired, 'rejected': rejected,
            'unresolved': len(queue), 'arrivals': arrivals, 'credits': credits, 'work': work,
            'mean_backlog': float(np.mean(backlog)), 'max_backlog': max(backlog),
            'mean_wait': wait/max(1, attempted), 'max_wait': max_wait}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--roots', type=int, default=32, choices=range(1, 129))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [trial(i+28000, r, a) for r in REGIMES for i in range(args.roots) for a in ARMS]
    summary = {'trials': len(rows), 'arms': {}, 'strata': {}}
    for a in ARMS:
        sub = [x for x in rows if x['arm'] == a]
        summary['arms'][a] = {k: sum(x[k] for x in sub) for k in
                              ('admitted', 'attempted', 'expired', 'rejected', 'unresolved',
                               'arrivals', 'credits', 'work')}
        summary['arms'][a].update({k: sum(x[k] for x in sub)/len(sub) for k in ('mean_backlog', 'mean_wait')})
        summary['arms'][a]['by_group'] = np.sum([x['by_group'] for x in sub], axis=0).tolist()
    for r in REGIMES:
        summary['strata'][r] = {a: sum(x['admitted'] for x in rows if x['regime'] == r and x['arm'] == a) for a in ARMS}
    (args.out/'queue_trials.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows), encoding='utf8')
    (args.out/'queue_summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
