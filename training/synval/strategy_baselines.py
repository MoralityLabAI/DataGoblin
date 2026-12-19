"""SYNVAL-14: direct and receding-horizon environment policy controls."""
import json

import torch
from strategy import greedy, outcomes
from strategy_world import FAMILIES, datasets, solve, transition


def choose(family, offers, budget, depth):
    if depth == 0:
        return 0
    return solve(family, offers[:depth], budget)[2][0]


def assess(family, pool, depth):
    result = {}
    for length, (x, q, value) in pool.items():
        first, scores, transitions = [], [], 0
        for row in x.tolist():
            b = row[1]
            offers = tuple(zip(row[3::2], row[4::2], strict=True))
            score = 0
            for j in range(length):
                action = choose(family, offers[j:], b, depth)
                if j == 0:
                    first.append(action)
                outcome = transition(family, b, offers[j], action)
                assert outcome is not None
                b, reward = outcome
                score += reward
                transitions += 1
            scores.append(score)
        first, scores = torch.tensor(first), torch.tensor(scores)
        assert (scores <= value).all() and transitions == len(x) * length
        row = outcomes(family, x, first, torch.ones_like(first, dtype=torch.bool), q, value)
        row.update(rollout_fraction=float(scores.sum()) / max(1, int(value.sum())),
                   rollout_optimal=float((scores == value).float().mean()), rollout_legal=1.)
        result[str(length)] = row
    return result


def main():
    torch.set_num_threads(1)
    results = {}
    for family in FAMILIES:
        _, _, pool, checked, _ = datasets(family)
        rows = {str(depth): assess(family, pool, depth) for depth in (0, 1, 2, 3, 6)}
        assert rows['1'] == greedy(family, pool)
        assert all(r['rollout_fraction'] == r['rollout_optimal'] == r['optimal'] == 1. for r in rows['6'].values())
        results[family] = {'oracle_checks': checked, 'depths': rows}
    print(json.dumps(results, allow_nan=False))


if __name__ == '__main__':
    main()
