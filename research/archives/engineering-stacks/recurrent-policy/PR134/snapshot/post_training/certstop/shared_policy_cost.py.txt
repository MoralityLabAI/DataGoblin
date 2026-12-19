#!/usr/bin/env python3
"""Exact block-token accounting for independent answer branches sharing one prompt."""
import argparse
import json
from pathlib import Path


def reuse_cost(attempts):
    """Counterfactual cost, conditional on parity with the cold trajectories.

    Each attempt contains depth, prefill_tokens, fed_tokens and cold block visits.
    Fixed-depth policy is a one-attempt sequence. No history promotion assumed.
    """
    previous=0; prompt=None; cold=warm=saved=0
    for a in attempts:
        d,p,f,v=(a[k] for k in ('depth','prefill_tokens','fed_tokens','block_token_visits'))
        if not all(type(x) is int for x in (d,p,f,v)) or not (previous<d<=10 and 0<p<=f and v==f*(10*d+4)):
            raise ValueError('invalid depth/visit accounting')
        if prompt is None:prompt=p
        if p!=prompt:raise ValueError('prompt changed')
        gain=p*(1+10*previous) if previous else 0
        cold+=v;warm+=v-gain;saved+=gain;previous=d
    return {'cold':cold,'shared':warm,'saved':saved,'saving_fraction':saved/cold if cold else 0.0}


def check_fixture(path):
    r=json.loads(Path(path).read_text());assert r['schema']=='dg-certstop-03-fixture-v1'
    checks=0;c=w=0
    for case in r['cases']:
        p=case['prompt_tokens'];f=p+case['generated_tokens']-1
        a=[{'depth':x['depth'],'prefill_tokens':p,'fed_tokens':f,'block_token_visits':x['cold_visits']} for x in case['rows']]
        for j in range(1,len(a)+1):
            result=reuse_cost(a[:j]);assert result['shared']==sum(x['warm_visits'] for x in case['rows'][:j]);checks+=1
        for x in a:
            result=reuse_cost([x]);assert result['cold']==result['shared'];checks+=1
        result=reuse_cost(a);c+=result['cold'];w+=result['shared']
    assert reuse_cost([])['cold']==0
    bad=[{'depth':1,'prefill_tokens':3,'fed_tokens':4,'block_token_visits':56}]
    rejects=0
    for a in (bad+bad,[{**bad[0],'block_token_visits':55}],bad+[{**bad[0],'depth':2,'prefill_tokens':4,'block_token_visits':96}]):
        try:reuse_cost(a)
        except ValueError:rejects+=1
        else:raise AssertionError('invalid accounting accepted')
    return {'schema':'dg-certstop-shared-accounting-v1','receipt_prefix_and_fixed_checks':checks,'negative_controls':rejects,'cold':c,'shared':w,'saved':c-w,'saving_fraction':(c-w)/c}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('receipt',type=Path);a=p.parse_args();print(json.dumps(check_fixture(a.receipt),indent=2))
