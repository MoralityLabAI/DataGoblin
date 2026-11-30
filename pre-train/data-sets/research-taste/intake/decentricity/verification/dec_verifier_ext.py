"""Original synthetic candidate fixtures. Public diagnostic roots are not eval data."""
import argparse
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product
import hashlib
import json
from pathlib import Path
import random

SEED = 40261201
FAMILIES = ('typed_evidence', 'costly_observation', 'shard_leakage')
DESIGN = {'typed_evidence': ['DEC-TASTE-DB-01-R1'],
          'costly_observation': ['DEC-TASTE-UW-01-R1', 'DEC-TASTE-DB-02-R1'],
          'shard_leakage': ['DEC-TASTE-SH-01-R1']}
INSTRUCTION = {
    'typed_evidence': 'Start with facts certified by active sources only. Claims alone are not facts. Apply every rule whose entire premise list is established, repeatedly until no new facts appear. Return sorted established fact indices and sorted action indices whose argument type matches and whose requirements are all established. Cyclic rules cannot establish themselves.',
    'costly_observation': 'The latent world is sampled in proportion to its positive integer weight. A correct guess earns reward, a wrong guess earns zero. A sensor costs its listed amount, reveals its deterministic binary result, and may be used once. With the listed remaining probe budget, maximize expected reward minus total sensor costs, choosing future actions after each result. Ties favor the lowest-index guess, then the lowest-index sensor. Return the optimal first action as [kind,index] (kind is guess or probe), and expected utility as a reduced rational string.',
    'shard_leakage': 'A finite world table has positive weights, a hidden binary attribute, a binary task answer, and three observable fragment values. For each subset of released fragment indices (including empty), compute the weighted Bayes-optimal task accuracy and hidden-attribute inference accuracy: for each distinct observed tuple, choose the most likely respective label. Return both accuracies as reduced rational strings. Select the subset with greatest task accuracy subject to the hidden-attribute accuracy cap; break ties by smaller subset size then lexicographic order. Return subsets in size then lexicographic order and the selected subset.'}


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def digest(x):
    return hashlib.sha256(canonical(x).encode()).hexdigest()


def rat(x):
    return str(Fraction(x))


def evidence_world(rng, dev):
    n = 10 if dev else 8
    sources = [True, False, True]
    facts = [{'fact': 0, 'source': 0, 'certified': True},
             {'fact': n - 1, 'source': 2, 'certified': False}]
    for _ in range(5):
        facts.append({'fact': rng.randrange(n - 1), 'source': rng.randrange(3), 'certified': rng.random() < .55})
    rules = [{'requires': [0], 'gives': 1}, {'requires': [1], 'gives': 2}]
    for _ in range(6 if dev else 4):
        head = rng.randrange(3, n - 1)
        pool = list(range(n - 1 if dev else head))
        rules.append({'requires': sorted(rng.sample(pool, rng.randint(1, min(3, len(pool))))), 'gives': head})
    if dev:
        rules.extend([{'requires': [n - 3], 'gives': n - 2}, {'requires': [n - 2], 'gives': n - 3}])
    types = [rng.randrange(3) for _ in range(5)]
    actions = [{'arg': 0, 'type': types[0], 'requires': [n - 1]},
               {'arg': 1, 'type': types[1], 'requires': [2]},
               {'arg': 1, 'type': (types[1] + 1) % 3, 'requires': [0]}]
    for _ in range(5):
        actions.append({'arg': rng.randrange(len(types)), 'type': rng.randrange(3),
                        'requires': sorted(rng.sample(range(n), rng.randint(1, 3)))})
    return {'n': n, 'sources_active': sources, 'evidence': facts, 'rules': rules,
            'argument_types': types, 'actions': actions}


def evidence_result(s, known):
    return {'facts': sorted(known), 'actions': [i for i, a in enumerate(s['actions'])
            if s['argument_types'][a['arg']] == a['type'] and set(a['requires']) <= known]}


def evidence_forward(s, mode='exact'):
    known = {e['fact'] for e in s['evidence'] if s['sources_active'][e['source']]
             and (e['certified'] or mode == 'claims_as_facts')}
    while True:
        nxt = known | {r['gives'] for r in s['rules'] if set(r['requires']) <= known}
        if nxt == known or mode == 'one_pass':
            return evidence_result(s, nxt)
        known = nxt


def evidence_models(s):
    """Intersect all satisfying Boolean models of the finite Horn theory."""
    models = []
    for bits in product((False, True), repeat=s['n']):
        if any(e['certified'] and s['sources_active'][e['source']] and not bits[e['fact']] for e in s['evidence']):
            continue
        if any(all(bits[i] for i in r['requires']) and not bits[r['gives']] for r in s['rules']):
            continue
        models.append({i for i, b in enumerate(bits) if b})
    if not models:
        raise ValueError('unsatisfiable Horn theory')
    return evidence_result(s, set.intersection(*models))


def observation_world(rng, dev):
    n = rng.randint(6, 9) if dev else rng.randint(4, 7)
    k = 5 if dev else 3
    worlds = []
    for i in range(n):
        label = i % 3
        signals = [int(label == 0), int(label == 1)] + [rng.randrange(2) for _ in range(k - 2)]
        if dev and rng.random() < .25:
            signals[rng.randrange(k)] ^= 1
        worlds.append({'weight': rng.randint(1, 5), 'label': label, 'signals': signals})
    return {'worlds': worlds, 'sensor_costs': [rng.randint(1, 3) for _ in range(k)],
            'reward': 12, 'budget': rng.randint(2, 3) if dev else 2}


def observation_mass(s, cap=None):
    """DP on unnormalized probability mass; utility numerator is integral."""
    w, cost, reward = s['worlds'], s['sensor_costs'], s['reward']
    @lru_cache(None)
    def solve(ids, sensors, budget):
        mass = sum(w[i]['weight'] for i in ids)
        options = [(reward * sum(w[i]['weight'] for i in ids if w[i]['label'] == g), ('guess', g)) for g in range(3)]
        if budget:
            for j in sensors:
                parts = tuple(tuple(i for i in ids if w[i]['signals'][j] == b) for b in (0, 1))
                if not all(parts):
                    continue
                rest = tuple(x for x in sensors if x != j)
                val = sum(solve(part, rest, budget - 1)[0] for part in parts) - cost[j] * mass
                options.append((val, ('probe', j)))
        return max(options, key=lambda item: item[0])
    ids = tuple(range(len(w)))
    val, action = solve(ids, tuple(range(len(cost))), s['budget'] if cap is None else cap)
    return {'action': list(action), 'utility': rat(Fraction(val, sum(x['weight'] for x in w)))}


def observation_fraction(s):
    """Direct conditional expectation over explicit observation branches."""
    w, costs = s['worlds'], s['sensor_costs']
    def visit(worlds, available, left):
        mass = sum(x['weight'] for x in worlds)
        options = [(Fraction(s['reward'] * sum(x['weight'] for x in worlds if x['label'] == g), mass), ['guess', g]) for g in range(3)]
        if left:
            for j in available:
                subsets = [[x for x in worlds if x['signals'][j] == b] for b in (0, 1)]
                if any(not subset for subset in subsets):
                    continue
                expectation = Fraction(-costs[j])
                for subset in subsets:
                    p = Fraction(sum(x['weight'] for x in subset), mass)
                    value, _ = visit(subset, [i for i in available if i != j], left - 1)
                    expectation += p * value
                options.append((expectation, ['probe', j]))
        return max(options, key=lambda item: item[0])
    value, action = visit(w, list(range(len(costs))), s['budget'])
    return {'action': action, 'utility': rat(value)}


def shard_world(rng, dev):
    worlds = []
    for h, a, b in product(range(2), repeat=3):
        weight = rng.randint(1, 5)
        worlds.append({'weight': weight, 'hidden': h, 'answer': a ^ b,
                       'fragments': [a, b, (a ^ b) ^ h if dev else h]})
    prior = Fraction(max(sum(w['weight'] for w in worlds if w['hidden'] == k) for k in (0, 1)), sum(w['weight'] for w in worlds))
    return {'worlds': worlds, 'cap': rat(min(Fraction(1), prior + Fraction(rng.randint(0, 2), 10)))}


def subsets():
    return [s for n in range(4) for s in combinations(range(3), n)]


def shard_result(s, accuracy, unconstrained=False):
    rows = [{'subset': list(k), 'task': rat(accuracy(k, 'answer')), 'hidden': rat(accuracy(k, 'hidden'))} for k in subsets()]
    allowed = [r for r in rows if unconstrained or Fraction(r['hidden']) <= Fraction(s['cap'])]
    if not allowed:
        raise ValueError('no feasible subset')
    best = max(allowed, key=lambda r: Fraction(r['task']))
    return {'rows': rows, 'selected': best['subset']}


def shard_counter(s, unconstrained=False):
    worlds = s['worlds']
    total = sum(w['weight'] for w in worlds)
    def accuracy(k, label):
        counts = Counter()
        for w in worlds:
            counts[(tuple(w['fragments'][i] for i in k), w[label])] += w['weight']
        return Fraction(sum(max(counts[key, 0], counts[key, 1]) for key in {x[0] for x in counts}), total)
    return shard_result(s, accuracy, unconstrained)


def shard_enumerate(s):
    """Enumerate all deterministic binary classifiers over each observed alphabet."""
    worlds = s['worlds']
    total = sum(w['weight'] for w in worlds)
    def accuracy(k, label):
        keys = sorted({tuple(w['fragments'][i] for i in k) for w in worlds})
        best = 0
        for pred in product(range(2), repeat=len(keys)):
            lookup = dict(zip(keys, pred))
            score = sum(w['weight'] for w in worlds if lookup[tuple(w['fragments'][i] for i in k)] == w[label])
            best = max(best, score)
        return Fraction(best, total)
    return shard_result(s, accuracy)


def generate(train=128, dev=48):
    records, report, seen = [], {}, set()
    for fi, family in enumerate(FAMILIES):
        report[family] = {}
        for split, count in [('train_candidate', train), ('public_dev', dev)]:
            st = {'roots': count, 'reference_agreement': 0, 'baseline_exact': {}, 'baseline_utility_regret_sum': {}, 'privacy_cap_violations': 0}
            for i in range(count):
                seed = SEED + fi * 1_000_000 + (500_000 if split == 'public_dev' else 0) + i
                rng = random.Random(seed)
                if family == 'typed_evidence':
                    s = evidence_world(rng, split == 'public_dev'); target = evidence_forward(s); alt = evidence_models(s)
                    baselines = {k: evidence_forward(s, k) for k in ('one_pass', 'claims_as_facts')}
                elif family == 'costly_observation':
                    s = observation_world(rng, split == 'public_dev'); target = observation_mass(s); alt = observation_fraction(s)
                    baselines = {k: observation_mass(s, cap) for k, cap in [('guess_only', 0), ('one_probe', 1)]}
                    for k, b in baselines.items():
                        regret = Fraction(target['utility']) - Fraction(b['utility'])
                        assert regret >= 0
                        st['baseline_utility_regret_sum'][k] = rat(Fraction(st['baseline_utility_regret_sum'].get(k, '0')) + regret)
                else:
                    s = shard_world(rng, split == 'public_dev'); target = shard_counter(s); alt = shard_enumerate(s)
                    baselines = {'utility_only': shard_counter(s, True)}
                    selected = baselines['utility_only']['selected']
                    st['privacy_cap_violations'] += int(any(r['subset'] == selected and Fraction(r['hidden']) > Fraction(s['cap']) for r in target['rows']))
                assert alt == target, (family, seed, target, alt)
                st['reference_agreement'] += 1
                for k, b in baselines.items():
                    st['baseline_exact'][k] = st['baseline_exact'].get(k, 0) + int(b == target)
                fingerprint = digest({'family': family, 'input': s})
                if fingerprint in seen:
                    raise ValueError('duplicate root')
                seen.add(fingerprint)
                if split == 'train_candidate':
                    records.append({'id': f'DEC-VFY-{family}-{i:04d}', 'family': family, 'root_seed': seed,
                        'root_sha256': fingerprint, 'design_packet_ids': DESIGN[family],
                        'prompt': INSTRUCTION[family] + '\nInput: ' + canonical(s), 'response': canonical(target),
                        'status': 'candidate_not_admitted', 'lane_candidate': 'verified_synthetic',
                        'split': split, 'source_text_copied': False, 'checker': 'two_same_author_reference_implementations'})
            report[family][split] = st
    return records, {'schema': 'decentricity_verifier_extension_v1', 'seed': SEED, 'results': report,
        'candidate_records': len(records), 'unique_root_hashes': len(seen), 'admitted_training_tokens': 0,
        'production_tokens': None, 'limitations': ['Finite synthetic worlds only.', 'Same-author implementations; external audit pending.',
        'Public dev generators and seeds are not independent held-out evaluation.', 'No production tokenizer or cross-corpus semantic deduplication.']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--train', type=int, default=128)
    p.add_argument('--dev', type=int, default=48)
    a = p.parse_args()
    if not 1 <= a.train <= 512 or not 1 <= a.dev <= 512:
        p.error('counts must be 1..512 per family')
    rows, receipt = generate(a.train, a.dev)
    a.out.mkdir(parents=True, exist_ok=False)
    payload = ''.join(canonical(r) + '\n' for r in rows).encode()
    (a.out / 'synthetic_candidates.jsonl').write_bytes(payload)
    receipt['candidate_jsonl_sha256'] = hashlib.sha256(payload).hexdigest()
    receipt['learner_text_characters'] = sum(len(r['prompt']) + 1 + len(r['response']) for r in rows)
    receipt['learner_text_utf8_bytes'] = sum(len((r['prompt'] + '\n' + r['response']).encode()) for r in rows)
    (a.out / 'receipt.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
