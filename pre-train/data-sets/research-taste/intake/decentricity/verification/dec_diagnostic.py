"""Finite experiment-selection fixtures with bounded measurement corruption."""
import hashlib
import itertools as it
import json
import random
from collections import Counter

SEED = 80261201
FAMILY = 'robust_diagnosis'
INSTRUCTION = (
    'Each row is a competing hypothesis and each column a binary diagnostic experiment. '
    'An experiment may be selected once; total cost may not exceed budget. Up to t selected '
    'observations can be flipped. Guarantee identification of the true hypothesis for every '
    'allowed corruption. Among feasible separating subsets minimize cost, then size, then '
    'lexicographic indices. Return selected, cost, minimum pairwise Hamming distance, and '
    'a closest hypothesis pair (lexicographically first). If no feasible separating subset '
    'exists, return selected:null and a maximum attainable minimum distance with a cheapest '
    'witness subset (same tie rules). Use exact integer arithmetic.'
)


def canon(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'))


def subsets(s):
    for k in range(len(s['costs']) + 1):
        for ids in it.combinations(range(len(s['costs'])), k):
            cost = sum(s['costs'][j] for j in ids)
            if cost <= s['budget']:
                yield cost, ids


def distance(s, ids):
    return min((sum(s['predictions'][a][j] != s['predictions'][b][j] for j in ids), (a, b))
               for a, b in it.combinations(range(len(s['predictions'])), 2))


def answer(best, fallback):
    if best is None:
        d, cost, ids, pair = fallback
        return {'selected': None, 'max_distance': -d, 'witness': list(ids),
                'witness_cost': cost, 'closest_pair': list(pair)}
    cost, _, ids, d, pair = best
    return {'selected': list(ids), 'cost': cost, 'min_distance': d, 'closest_pair': list(pair)}


def solve_distance(s):
    best = fallback = None
    for cost, ids in subsets(s):
        d, pair = distance(s, ids)
        row = (-d, cost, ids, pair)
        # Include size in the fallback tie break.
        if fallback is None or (-d, cost, len(ids), ids) < (fallback[0], fallback[1], len(fallback[2]), fallback[2]):
            fallback = row
        if d > 2 * s['t']:
            row = (cost, len(ids), ids, d, pair)
            if best is None or row < best:
                best = row
    return answer(best, fallback)


def solve_balls(s):
    """Enumerate ambiguous observation strings, and derive first overlapping radius."""
    best = fallback = None
    for cost, ids in subsets(s):
        words = [tuple(h[j] for j in ids) for h in s['predictions']]
        # min over all observation strings of the sum of distances to two hypotheses.
        # The triangle inequality is tight along a shortest path between the words.
        ds = {}
        for obs in it.product((0, 1), repeat=len(ids)):
            hdist = [sum(a != b for a, b in zip(word, obs)) for word in words]
            for a, b in it.combinations(range(len(words)), 2):
                ds[a, b] = min(ds.get((a, b), len(ids) * 2 + 1), hdist[a] + hdist[b])
        d, pair = min((v, k) for k, v in ds.items())
        # Independently check whether any observation belongs to two radius-t balls.
        ambiguous = False
        for obs in it.product((0, 1), repeat=len(ids)):
            if sum(sum(a != b for a, b in zip(word, obs)) <= s['t'] for word in words) > 1:
                ambiguous = True
                break
        assert ambiguous == (d <= 2 * s['t'])
        if fallback is None or (-d, cost, len(ids), ids) < (fallback[0], fallback[1], len(fallback[2]), fallback[2]):
            fallback = (-d, cost, ids, pair)
        if not ambiguous:
            row = (cost, len(ids), ids, d, pair)
            if best is None or row < best:
                best = row
    return answer(best, fallback)


def world(rng, dev):
    n, m = (5, 8) if dev else (4, 7)
    t = rng.choice([0, 1])
    predictions = [[rng.randrange(2) for _ in range(m)] for _ in range(n)]
    return {'predictions': predictions, 'costs': [rng.randint(1, 4) for _ in range(m)],
            't': t, 'budget': rng.randint(4, 12)}


def generate(train=256, dev=64):
    rows, stats, seen = [], {}, set()
    for split, count in [('train_candidate', train), ('public_dev', dev)]:
        st = Counter(roots=count)
        for i in range(count):
            seed = SEED + i + (500000 if split == 'public_dev' else 0)
            s = world(random.Random(seed), split == 'public_dev')
            h = hashlib.sha256(canon({'family': FAMILY, 'input': s}).encode()).hexdigest()
            if h in seen:
                raise ValueError('duplicate root')
            seen.add(h)
            a, b = solve_distance(s), solve_balls(s)
            assert a == b, (seed, a, b)
            st['agreement'] += 1
            st['feasible'] += int(a['selected'] is not None)
            # Noiseless baseline solves a different, weaker experiment-selection problem.
            baseline = solve_distance(dict(s, t=0))
            if baseline['selected'] is not None:
                safe = distance(s, baseline['selected'])[0] > 2 * s['t']
                st['noiseless_unsafe'] += int(not safe)
                st['noiseless_feasible'] += 1
            st['noiseless_exact'] += int(a == baseline)
            if split == 'train_candidate':
                rows.append({'id': f'DEC-VFY-{FAMILY}-{i:04d}', 'family': FAMILY,
                    'root_seed': seed, 'root_sha256': h, 'design_packet_ids': ['DEC-TASTE-EX-01-R1', 'DEC-TASTE-SW-01-R1'],
                    'prompt': INSTRUCTION + '\nInput: ' + canon(s), 'response': canon(a),
                    'status': 'candidate_not_admitted', 'lane_candidate': 'verified_synthetic',
                    'split': split, 'source_text_copied': False, 'checker': 'two_same_author_reference_implementations'})
        stats[split] = dict(st)
    return rows, {'seed': SEED, 'family': FAMILY, 'results': stats, 'unique_root_hashes': len(seen),
                  'candidate_records': len(rows), 'production_tokens': None, 'admitted_training_tokens': 0}
