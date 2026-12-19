"""Export calibration-only research preferences and operator demonstrations."""
import argparse
import collections
import json
from pathlib import Path


def export(source, output):
    # Require the exact training filename. Ground truth is used only in target labels.
    if source.name != 'train.jsonl':
        raise ValueError('expected a calibration train.jsonl, never confirmation receipts')
    rows = [json.loads(line) for line in source.open()]
    by_world = collections.defaultdict(list)
    output.mkdir(parents=True, exist_ok=True)
    for row in rows:
        w, r = row['world'], row['receipt']
        if not (10000 <= w['seed'] < 100000 or 200000 <= w['seed'] < 300000):
            raise ValueError('non-calibration seed')
        if w['family'] == 'unseen':
            raise ValueError('reserved family')
        by_world[w['seed']].append(row)
    with (output/'policy_values.jsonl').open('w') as f:
        for seed, rs in sorted(by_world.items()):
            w = rs[0]['world']
            state = {k: w[k] for k in ('n','price','tag','confidence')}
            labels = [{k: row['receipt'][k] for k in ('arm','exact','cost','work','queries')} for row in rs]
            labels.sort(key=lambda a: (-a['exact'], a['cost'], a['work'], a['arm']))
            f.write(json.dumps({'schema':'ci_tail.policy_value.v1','world_id':seed,
                                'state':state,'targets':labels,'preferred':labels[0]['arm']})+'\n')
    count = 0
    with (output/'operator_demos.jsonl').open('w') as f:
        for row in rows:
            w, r = row['world'], row['receipt']
            obs, model, partition, source_hint = {}, [], [], None
            for event in r['events']:
                op = event[0]
                if op == 'query':
                    obs[event[1]] = event[2]
                elif op == 'source':
                    source_hint = event[1]
                elif op in ('partition','subcube','witness'):
                    # Observations precede the derived operator; no private target in state.
                    state = {'n':w['n'],'price':w['price'],'tag':w['tag'],
                             'observations':sorted(obs.items()),'model':model,
                             'partition':partition,'source_hint':source_hint}
                    f.write(json.dumps({'schema':'ci_tail.operator_demo.v1','world_id':w['seed'],
                                        'arm':r['arm'],'state':state,'target':event})+'\n')
                    count += 1
                    if op == 'partition':
                        partition, model = event[1], event[2]
                    elif op == 'subcube':
                        partition, model = [], event[3]
                elif op == 'degree':
                    partition, model = [], event[2]
    print(json.dumps({'policy_records':len(by_world),'action_value_labels':len(rows),
                      'operator_demonstrations':count}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    export(a.source, a.output)
