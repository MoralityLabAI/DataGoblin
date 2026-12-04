"""Original synthetic oracle fixtures inspired by Decentricity design packets.

No upstream code, model calls, personal data, or source text. Public dev roots
are diagnostic only. All emitted records remain candidate_not_admitted.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

SEED = 20261201
FAMILIES = ('memory_revision', 'certificate_dag', 'rule_revision')
DESIGN = {
    'memory_revision': ['DEC-TASTE-PU-02-R1', 'DEC-TASTE-LN-01-R1'],
    'certificate_dag': ['DEC-TASTE-DIG-01-R1'],
    'rule_revision': ['DEC-TASTE-EX-02-R1'],
}
INSTRUCTION = {
    'memory_revision': 'For each (scope,key), retain the highest logical revision, independent of delivery order. Repeated identical deliveries are idempotent. A revoke removes the visible value. Return the latest revision, visibility and value for every key, sorted by scope then key.',
    'certificate_dag': 'A decision is valid if active, certified at its current version, and every required dependency is valid with an exact cited version. Confidence cannot override a failed mandatory gate. Return validity for every node in input order.',
    'rule_revision': 'Evaluate the ordered rules before and after the update. First matching rule wins; otherwise use the default. For every query, return old action, new action and whether the action changed, in query order.',
}

def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def digest(x):
    return hashlib.sha256(canonical(x).encode()).hexdigest()


def key(e):
    return e['scope'], e['key']


def memory_world(rng, dev):
    events = []
    for scope in range(3 if dev else 2):
        for k in range(3 if dev else 2):
            for rev in range(1, rng.randint(3, 6 if dev else 4) + 1):
                op = rng.choice(('put', 'put', 'revoke'))
                event = dict(scope=f's{scope}', key=f'k{k}', rev=rev,
                             op=op, value=rng.randrange(100) if op == 'put' else None)
                events.append(event)
                if rng.random() < .3:
                    events.append(dict(event))
    rng.shuffle(events)
    return {'deliveries': events}


def memory_row(e):
    return {'scope': e['scope'], 'key': e['key'], 'rev': e['rev'],
            'visible': e['op'] == 'put', 'value': e['value'] if e['op'] == 'put' else None}


def memory_reference(s):
    """Reference selects the greatest revision by exhaustive filtering."""
    events = s['deliveries']
    rows = []
    for k in sorted({key(e) for e in events}):
        subset = [e for e in events if key(e) == k]
        for rev in {e['rev'] for e in subset}:
            if len({canonical(e) for e in subset if e['rev'] == rev}) != 1:
                raise ValueError('conflicting same revision')
        highest = max(e['rev'] for e in subset)
        rows.append(memory_row(next(e for e in subset if e['rev'] == highest)))
    return rows


def memory_stream(s, naive=False):
    """Separate streaming implementation and arrival-order control."""
    latest, seen = {}, {}
    for e in s['deliveries']:
        k = key(e)
        marker = k + (e['rev'],)
        if marker in seen and seen[marker] != e:
            raise ValueError('conflicting same revision')
        seen[marker] = e
        if naive or k not in latest or e['rev'] > latest[k]['rev']:
            latest[k] = e
    return [memory_row(latest[k]) for k in sorted(latest)]


def dag_world(rng, dev):
    n = rng.randint(8, 12) if dev else rng.randint(5, 8)
    nodes = []
    for i in range(n):
        parents = rng.sample(range(i), rng.randrange(min(i, 4 if dev else 3) + 1))
        if i in (1, 2) and i - 1 not in parents:
            parents.append(i - 1)
        nodes.append({'id': i, 'active': rng.random() > .13,
                      'version': rng.randrange(1, 4), 'parents': sorted(parents),
                      'confidence': rng.randrange(50, 101)})
    for d in nodes:
        d['cert_version'] = d['version'] if rng.random() > .24 else d['version'] - 1
        d['refs'] = [{'id': p, 'version': nodes[p]['version'] if rng.random() > .18 else nodes[p]['version'] - 1} for p in d.pop('parents')]
    # Seed a transitive defect in half the roots, while the local child gates pass.
    if rng.random() < .5:
        for i in range(3):
            nodes[i]['active'] = True
            nodes[i]['cert_version'] = nodes[i]['version']
            nodes[i]['confidence'] = 95
        nodes[0]['cert_version'] -= 1
        nodes[1]['refs'] = [{'id': 0, 'version': nodes[0]['version']}]
        nodes[2]['refs'] = [{'id': 1, 'version': nodes[1]['version']}]
    return {'nodes': nodes}


def dag_local(d, nodes):
    return (d['active'] and d['cert_version'] == d['version'] and
            all(nodes[r['id']]['active'] and nodes[r['id']]['version'] == r['version'] for r in d['refs']))


def dag_reference(s):
    """Enumerate reachable ancestors and check every local gate."""
    nodes = {d['id']: d for d in s['nodes']}
    if len(nodes) != len(s['nodes']):
        raise ValueError('duplicate node')
    def ancestors(i, path):
        if i in path:
            raise ValueError('cycle')
        result = {i}
        for r in nodes[i]['refs']:
            result |= ancestors(r['id'], path | {i})
        return result
    return [all(dag_local(nodes[j], nodes) for j in ancestors(d['id'], set())) for d in s['nodes']]


def dag_dp(s, mode='recursive_gate'):
    """Separate forward evaluation, with direct-gate and score-only controls."""
    nodes = {d['id']: d for d in s['nodes']}
    if len(nodes) != len(s['nodes']):
        raise ValueError('duplicate node')
    status = {}
    for d in s['nodes']:
        if any(r['id'] not in status for r in d['refs']):
            raise ValueError('input must be topological')
        local = d['active'] and d['cert_version'] == d['version']
        direct = local and all(nodes[r['id']]['active'] and r['version'] == nodes[r['id']]['version'] for r in d['refs'])
        status[d['id']] = (d['confidence'] >= 70 if mode == 'score_only' else direct if mode == 'direct_gate' else direct and all(status[r['id']] for r in d['refs']))
    return list(status.values())


def action_reference(rules, default, bits):
    for r in rules:
        if all(bits[i] == v for i, v in r['when']):
            return r['action']
    return default


def rule_world(rng, dev):
    width = 5 if dev else 4
    actions = ('grant', 'hold', 'review')
    queries = [[(i >> j) & 1 for j in range(width)] for i in range(1 << width)]
    for _ in range(200):
        old = []
        for _ in range(rng.randrange(3, 7 if dev else 5)):
            cols = sorted(rng.sample(range(width), rng.randint(1, min(width, 3))))
            old.append({'when': [[i, rng.randrange(2)] for i in cols], 'action': rng.choice(actions)})
        new = json.loads(canonical(old))
        j = rng.randrange(len(new))
        if dev and rng.random() < .5:
            new[j]['when'][0][1] ^= 1
        else:
            new[j]['action'] = rng.choice([a for a in actions if a != old[j]['action']])
        default = rng.choice(actions)
        changed = [q for q in queries if action_reference(old, default, q) != action_reference(new, default, q)]
        stable = [q for q in queries if q not in changed]
        if changed and stable:
            selected = [rng.choice(changed), rng.choice(stable)]
            selected += rng.sample([q for q in queries if q not in selected], (12 if dev else 8) - 2)
            rng.shuffle(selected)
            return {'width': width, 'old': old, 'new': new, 'default': default, 'queries': selected}
    raise RuntimeError('could not construct nontrivial rule update')


def rule_reference(s):
    rows = []
    for q in s['queries']:
        old = action_reference(s['old'], s['default'], q)
        new = action_reference(s['new'], s['default'], q)
        rows.append({'old': old, 'new': new, 'changed': old != new})
    return rows


def rule_compiled(s, stale=False):
    """Independent bit-mask evaluation, with unchanged old-rule control."""
    def compile_rules(rules):
        return [(sum(1 << i for i, _ in r['when']), sum(v << i for i, v in r['when']), r['action']) for r in rules]
    old, new = compile_rules(s['old']), compile_rules(s['old'] if stale else s['new'])
    def apply(rules, mask):
        return next((act for relevant, target, act in rules if mask & relevant == target), s['default'])
    out = []
    for q in s['queries']:
        m = sum(v << i for i, v in enumerate(q))
        a, b = apply(old, m), apply(new, m)
        out.append({'old': a, 'new': b, 'changed': a != b})
    return out


def generate(train=64, dev=32):
    records, report = [], {}
    seen = set()
    for fi, family in enumerate(FAMILIES):
        report[family] = {}
        for split, count in [('train_candidate', train), ('public_dev', dev)]:
            stats = {'roots': count, 'reference_agreement': 0, 'items': 0, 'item_agreement': 0, 'baseline_exact': {}, 'baseline_item_correct': {}}
            for i in range(count):
                root = SEED + fi * 1_000_000 + (500_000 if split == 'public_dev' else 0) + i
                rng = random.Random(root)
                if family == 'memory_revision':
                    s = memory_world(rng, split == 'public_dev'); target = memory_reference(s); alt = memory_stream(s)
                    baselines = {'arrival_order': memory_stream(s, True)}
                elif family == 'certificate_dag':
                    s = dag_world(rng, split == 'public_dev'); target = dag_reference(s); alt = dag_dp(s)
                    baselines = {m: dag_dp(s, m) for m in ('direct_gate', 'score_only')}
                else:
                    s = rule_world(rng, split == 'public_dev'); target = rule_reference(s); alt = rule_compiled(s)
                    baselines = {'stale_old_rules': rule_compiled(s, True)}
                fingerprint = digest({'family': family, 'input': s})
                if fingerprint in seen:
                    raise ValueError('duplicate root')
                seen.add(fingerprint)
                if alt != target:
                    raise AssertionError((family, root, target, alt))
                stats['reference_agreement'] += 1
                stats['items'] += len(target); stats['item_agreement'] += sum(a == b for a, b in zip(alt, target))
                for name, pred in baselines.items():
                    stats['baseline_exact'][name] = stats['baseline_exact'].get(name, 0) + int(pred == target)
                    stats['baseline_item_correct'][name] = stats['baseline_item_correct'].get(name, 0) + sum(a == b for a, b in zip(pred, target))
                if split == 'train_candidate':
                    records.append({'id': f'DEC-VFY-{family}-{i:04d}', 'family': family, 'root_seed': root,
                        'root_sha256': fingerprint, 'design_packet_ids': DESIGN[family],
                        'prompt': INSTRUCTION[family] + '\nInput: ' + canonical(s), 'response': canonical(target),
                        'status': 'candidate_not_admitted', 'lane_candidate': 'verified_synthetic',
                        'split': split, 'source_text_copied': False, 'checker': 'two_same_author_reference_implementations'})
            report[family][split] = stats
    return records, {'schema': 'decentricity_verifier_pilot_v1', 'seed': SEED,
        'candidate_records': len(records), 'unique_root_hashes': len(seen), 'results': report,
        'admitted_training_tokens': 0, 'production_tokens': None,
        'limitations': ['Synthetic finite fixtures, not model training or upstream replication.',
                        'Two separate algorithms from the same author; independent reviewer pending.',
                        'Dev seeds are public and excluded from candidate output; not an independent held-out benchmark.',
                        'No production tokenizer or cross-corpus semantic dedup executed.']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--train', type=int, default=64)
    p.add_argument('--dev', type=int, default=32)
    a = p.parse_args()
    if not 1 <= a.train <= 4096 or not 1 <= a.dev <= 4096:
        p.error('counts must be 1..4096 per family')
    records, receipt = generate(a.train, a.dev)
    a.out.mkdir(parents=True, exist_ok=False)
    payload = ''.join(canonical(r) + '\n' for r in records).encode()
    (a.out / 'synthetic_candidates.jsonl').write_bytes(payload)
    receipt['candidate_jsonl_sha256'] = hashlib.sha256(payload).hexdigest()
    receipt['learner_text_characters'] = sum(len(r['prompt']) + 1 + len(r['response']) for r in records)
    receipt['learner_text_utf8_bytes'] = sum(len((r['prompt'] + '\n' + r['response']).encode()) for r in records)
    (a.out / 'receipt.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
