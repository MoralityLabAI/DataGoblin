"""Regrade BF02 resource actions in integer units and export public train-only candidates."""
import argparse
import json
from fractions import Fraction
from pathlib import Path

from training.p2rl_tail.checkpoint_gate import sha256


def winners(public):
    state = public['input']
    by_id = {r['id']: r for r in state['profiles']}
    values = []
    for action in public['actions']:
        if action == {'abstain': True}:
            values.append(0)
            continue
        r = by_id[action['profile']]
        used = r['output'] + r['prompt']
        viable = r['min_action'] <= r['output'] and used <= state['context'] and r['work'] <= state['compute']
        values.append(10*r['quality']-used-r['work'] if viable else -100000)
    return [i for i, value in enumerate(values) if value == max(values)]


def read(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def run(pack, runs, candidates):
    manifest = json.loads((pack/'manifest.json').read_text())
    sets = {}
    lookup = {}
    export = []
    for split in ('train', 'dev', 'ood'):
        for name, digest in manifest['splits'][split]['files'].items():
            if sha256(pack/name) != digest:
                raise ValueError('pack file digest mismatch')
        seen = set()
        for p, g in zip(read(pack/f'{split}.public.jsonl'), read(pack/f'{split}.gold.jsonl'), strict=True):
            if p['id'] != g['id'] or p['id'] in seen:
                raise ValueError('root join mismatch')
            seen.add(p['id'])
            q = list(map(Fraction, g['q']))
            optimal = [i for i, v in enumerate(q) if v == max(q)]
            if p['family'] == 'resource':
                if winners(p) != optimal:
                    raise ValueError('independent integer verifier disagrees with registered gold')
                if split == 'train':
                    export.append(dict(root=p['id'], split=split, family=p['family'], state=p['input'],
                                       action=p['actions'][optimal[0]], origin='BF02 finite generator',
                                       verifier='integer resource utility', source_sha256=sha256(Path(__file__))))
            if split == 'dev':
                lookup[p['id']] = (p['family'], q, optimal)
        if any(seen & prior for prior in sets.values()):
            raise ValueError('cross-split collision')
        sets[split] = seen
    scored = []
    for d in runs:
        protocol = json.loads((d/'protocol.json').read_text())
        if protocol['split'] != 'dev':
            raise ValueError('unexpected scoring split')
        for row in read(d/'rows.jsonl'):
            if row['kind'] != 'semantic' or row['status'] != 'scored':
                continue
            family, q, opt = lookup[row['id']]
            pick = row['chosen_index']
            if (not 0 <= pick < len(q) or family != row['family'] or (pick in opt) != row['correct']
                    or max(q)-q[pick] != Fraction(row['regret'])):
                raise ValueError('incorrect native grading')
            scored.append(dict(step=protocol['positions'], family=family, root=row['id'],
                               accuracy=int(row['correct']), chance=len(opt)/len(q)))
    with candidates.open('x', encoding='utf-8') as f:
        for r in export:
            f.write(json.dumps(r, sort_keys=True)+'\n')
    return dict(split_counts={k: len(v) for k, v in sets.items()}, train_candidates=len(export),
                candidate_sha256=sha256(candidates), scored=scored)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pack', type=Path, required=True)
    parser.add_argument('--runs', nargs='+', type=Path, required=True)
    parser.add_argument('--candidates', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.pack, args.runs, args.candidates)
    with args.out.open('x') as dst:
        json.dump(result, dst, indent=2, allow_nan=False)
