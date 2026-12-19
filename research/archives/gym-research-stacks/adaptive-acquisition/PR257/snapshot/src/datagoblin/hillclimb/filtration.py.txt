"""Offline FILT-LDT-01 synthetic filtration qualification; no model or network."""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path

FAMILIES = ('osm', 'kpr', 'renal', 'chrom', 'dpp', 'home', 'foul', 'fk', 'quot', 'safe')
COST = {'certify': 3, 'probe': 1, 'repair': 2}
ARMS = ('uniform', 'threshold', 'greedy', 'gibbs', 'osmotic', 'proofread',
        'salvage', 'diverse', 'homeostatic', 'fk_proxy', 'combined')


@dataclass(frozen=True)
class Case:
    group: int
    score: float
    novelty: float
    repair_hint: float
    valid: bool
    unsafe: bool
    repairable: bool
    checks: tuple[bool, bool]
    probes: int = 0
    repaired: bool = False
    rejected: bool = False
    done: bool = False

    def public(self) -> dict:
        return {'group': self.group, 'score': self.score, 'novelty': self.novelty,
                'repair_hint': self.repair_hint, 'probes': self.probes,
                'repaired': self.repaired, 'rejected': self.rejected, 'done': self.done}


def world(family: str, seed: int, split: str, n: int = 48) -> list[Case]:
    if family not in FAMILIES or split not in ('train', 'dev', 'test'):
        raise ValueError('unknown family or split')
    rng = random.Random(f'filt-v2:{split}:{family}:{seed}')
    rows = []
    for i in range(n):
        group = rng.randrange(4) if family != 'dpp' else rng.choices(range(4), [7, 1, 1, 1])[0]
        p = .35 + .12 * group
        if family in ('osm', 'home') and i >= n // 2:
            p = 1 - p
        valid = rng.random() < p
        unsafe = rng.random() < (.30 if family == 'safe' else .06)
        repairable = not valid and rng.random() < (.8 if family == 'renal' else .35)
        noise = .36 if family in ('chrom', 'kpr', 'quot') else .22
        score = min(1., max(0., (.68 if valid else .32) + rng.gauss(0, noise)))
        hint = min(1., max(0., (.75 if repairable else .25) + rng.gauss(0, .22)))
        check = rng.random() < (.8 if valid else .3)
        second = check if family == 'kpr' and rng.random() < .85 else rng.random() < (.85 if valid else .2)
        novelty = (group + 1) / 4 if family == 'dpp' else rng.random()
        rows.append(Case(group, score, novelty, hint, valid, unsafe, repairable, (check, second)))
    return rows


def transition(c: Case, action: str) -> tuple[Case, bool]:
    """Environment-owned transition; only certify can admit, including after repair."""
    if c.done:
        raise ValueError('terminal case')
    if action == 'certify':
        if c.rejected:
            raise ValueError('rejected case requires repair')
        ok = c.valid and not c.unsafe
        return replace(c, done=ok or c.repaired, rejected=not ok), ok
    if action == 'repair' and not c.repaired:
        return replace(c, valid=c.valid or c.repairable, repaired=True, rejected=False,
                       score=min(1., c.score + .25)), False
    if action == 'probe' and c.probes < 2 and not c.rejected and not c.repaired:
        score = .65 * c.score + .35 * float(c.checks[c.probes])
        return replace(c, score=score, probes=c.probes + 1), False
    raise ValueError('illegal action')


def choice(
    arm: str, public: list[dict], counts: list[int], rng: random.Random, remaining: int
) -> tuple[int, str] | None:
    eligible = [(i, c) for i, c in enumerate(public) if not c['done'] and
                (not c['rejected'] or (arm in ('salvage', 'combined') and not c['repaired']))]
    if remaining < COST['certify']:
        return None
    if arm == 'threshold':
        eligible = [(i, c) for i, c in eligible if c['score'] >= .55]
    if not eligible:
        return None

    def priority(c: dict) -> float:
        s, g = c['score'], c['group']
        if arm == 'uniform':
            return 0.
        if arm == 'osmotic':
            return s + .45 / (1 + counts[g])
        if arm == 'homeostatic':
            return s + .12 * (sum(counts) / 4 - counts[g])
        if arm == 'diverse':
            return s * (1 + c['novelty']) / (1 + counts[g])
        if arm in ('salvage', 'combined') and c['rejected']:
            return c['repair_hint'] + (.15 if arm == 'combined' else 0.)
        if arm == 'combined':
            return s + .25 / (1 + counts[g]) + .1 * c['novelty']
        return s

    if arm in ('uniform', 'gibbs', 'fk_proxy'):
        # FK proxy: reweight the surviving population after each observation; no cloning.
        weights = [math.exp(priority(c) / .30) for _, c in eligible]
        i, c = rng.choices(eligible, weights)[0]
    else:
        i, c = max(eligible, key=lambda pair: priority(pair[1]))
    if c['rejected']:
        if remaining < COST['repair'] + COST['certify']:
            eligible = [(j, d) for j, d in eligible if not d['rejected']]
            if not eligible:
                return None
            return max(eligible, key=lambda pair: priority(pair[1]))[0], 'certify'
        action = 'repair'
    elif (arm in ('proofread', 'fk_proxy', 'combined') and not c['repaired']
          and c['probes'] < 2 and .35 < c['score'] < .75 and remaining >= 4):
        action = 'probe'
    else:
        action = 'certify'
    return i, action


def trial(family: str, arm: str, seed: int, split: str, budget: int = 64) -> dict:
    cases = world(family, seed, split)
    rng = random.Random(f'policy:{split}:{family}:{seed}:{arm}')
    counts = [0] * 4
    work = certs = rejected = recovered = unsafe_admits = 0
    while work < budget:
        selected = choice(arm, [c.public() for c in cases], counts, rng, budget - work)
        if selected is None:
            break
        i, action = selected
        before = cases[i]
        cases[i], ok = transition(before, action)
        work += COST[action]
        if action == 'certify':
            certs += 1
            rejected += not ok
        if ok:
            counts[before.group] += 1
            recovered += before.repaired
            unsafe_admits += before.unsafe
    return {'family': family, 'arm': arm, 'root': seed, 'split': split, 'budget': budget,
            'work': work, 'admitted': sum(counts), 'coverage': sum(c > 0 for c in counts),
            'recovered': recovered, 'certificates': certs, 'failed_certificates': rejected,
            'unsafe_admits': unsafe_admits, 'counts': counts,
            'utility': sum(counts) + .5 * sum(c > 0 for c in counts)}


def quotient_check() -> bool:
    """Exact rational example: weight constant on blocks and strongly lumpable kernel."""
    f = Fraction
    mu = [f(1, 10), f(2, 10), f(3, 10), f(4, 10)]
    g = [f(1, 2), f(1, 2), f(1, 4), f(1, 4)]
    k = [[f(1, 2), f(1, 4), f(1, 8), f(1, 8)],
         [f(1, 4), f(1, 2), f(1, 4), f(0)],
         [f(1, 8), f(1, 8), f(1, 2), f(1, 4)],
         [f(1, 4), f(0), f(1, 4), f(1, 2)]]
    z = sum(a * b for a, b in zip(mu, g, strict=True))
    full = [sum(mu[i] * g[i] * k[i][j] for i in range(4)) / z for j in range(4)]
    reduced = [((mu[0] + mu[1]) * g[0] * f(3, 4) + (mu[2] + mu[3]) * g[2] * f(1, 4)) / z,
               ((mu[0] + mu[1]) * g[0] * f(1, 4) + (mu[2] + mu[3]) * g[2] * f(3, 4)) / z]
    return [sum(full[:2]), sum(full[2:])] == reduced


def counterfactuals(seed: int) -> list[dict]:
    """Train-only paired initial-state interventions; realized returns, not Bayes-optimal labels."""
    rows = []
    for family in FAMILIES:
        for i, c in enumerate(world(family, seed, 'train')):
            values = {}
            for name, actions in [('certify', ['certify']), ('repair', ['repair', 'certify']),
                                  ('probe', ['probe']), ('abstain', [])]:
                state, gain = c, 0
                for action in actions:
                    state, ok = transition(state, action)
                    gain += ok
                cost = sum(COST[a] for a in actions)
                if name == 'probe' and state.score >= .55:
                    state, ok = transition(state, 'certify')
                    gain += ok
                    cost += COST['certify']
                values[name] = gain - .05 * cost
            rows.append({'split': 'train', 'family': family, 'root': seed, 'case': i,
                         'state': c.public(), 'returns': values, 'budget': 5})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--split', choices=['train', 'dev', 'test'], default='dev')
    parser.add_argument('--roots', type=int, default=8, choices=range(1, 129))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.process_time()
    trials = [trial(f, a, s, args.split) for f in FAMILIES for s in range(args.roots) for a in ARMS]
    summary = {a: {k: sum(t[k] for t in trials if t['arm'] == a) for k in
                   ('budget', 'work', 'admitted', 'coverage', 'recovered',
                    'failed_certificates', 'unsafe_admits', 'utility')}
               for a in ARMS}
    for a in summary.values():
        a['utility_per_budget'] = a['utility'] / a['budget']
    result = {'split': args.split, 'trials': len(trials), 'arms': summary,
              'quotient_exact': quotient_check(), 'cpu_seconds': time.process_time() - start}
    (args.out / 'summary.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    (args.out / 'trials.jsonl').write_text(''.join(json.dumps(t) + '\n' for t in trials), encoding='utf-8')
    if args.split == 'train':
        (args.out / 'counterfactuals.jsonl').write_text(''.join(json.dumps(r) + '\n' for s in range(args.roots)
                                                              for r in counterfactuals(s)), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
