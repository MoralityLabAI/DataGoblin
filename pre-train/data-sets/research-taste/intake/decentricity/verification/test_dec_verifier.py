import random
import pytest
from dec_verifier import (generate, memory_reference, memory_stream, memory_world,
                          dag_reference, dag_dp, rule_reference, rule_compiled, rule_world)


def test_deterministic_complete_and_train_only():
    rows, report = generate(64, 32)
    assert (rows, report) == generate(64, 32)
    assert len(rows) == 192 and report['unique_root_hashes'] == 288
    assert len({r['root_sha256'] for r in rows}) == 192
    assert all(r['split'] == 'train_candidate' and r['status'] == 'candidate_not_admitted' for r in rows)
    for family in report['results'].values():
        for s in family.values():
            assert s['reference_agreement'] == s['roots']
            assert s['item_agreement'] == s['items']


def test_memory_permutations_and_idempotence():
    s = memory_world(random.Random(3), True)
    expected = memory_reference(s)
    for seed in range(10):
        events = s['deliveries'] + s['deliveries'][:3]
        random.Random(seed).shuffle(events)
        assert memory_stream({'deliveries': events}) == expected


def test_memory_conflicting_same_revision_fails():
    e = dict(scope='s', key='k', rev=1, op='put', value=0)
    s = {'deliveries': [e, dict(e, value=1)]}
    for f in (memory_reference, memory_stream):
        with pytest.raises(ValueError): f(s)


def test_retraction_cannot_be_reopened_by_old_delivery():
    a = dict(scope='s', key='k', rev=1, op='put', value=7)
    b = dict(a, rev=2, op='revoke', value=None)
    s = {'deliveries': [b, a, a]}
    assert memory_stream(s) == memory_reference(s)
    assert memory_stream(s)[0]['visible'] is False
    assert memory_stream(s, True)[0]['visible'] is True


def test_transitive_gate_beats_confidence_and_direct_check():
    s = {'nodes': [dict(id=0, active=True, version=2, cert_version=1, refs=[], confidence=100),
                   dict(id=1, active=True, version=1, cert_version=1, refs=[{'id':0, 'version':2}], confidence=100),
                   dict(id=2, active=True, version=1, cert_version=1, refs=[{'id':1, 'version':1}], confidence=100)]}
    assert dag_reference(s) == dag_dp(s) == [False, False, False]
    assert dag_dp(s, 'direct_gate') == [False, True, True]
    assert dag_dp(s, 'score_only') == [True, True, True]


def test_cycle_rejected():
    s = {'nodes': [dict(id=0, active=True, version=1, cert_version=1, refs=[{'id':0, 'version':1}], confidence=100)]}
    for f in (dag_reference, dag_dp):
        with pytest.raises(ValueError): f(s)


def test_rule_order_and_revision():
    s = {'old': [{'when': [[0,1]], 'action':'grant'}, {'when': [[1,1]], 'action':'hold'}],
         'new': [{'when': [[0,1]], 'action':'review'}, {'when': [[1,1]], 'action':'hold'}],
         'default':'review', 'queries': [[1,1],[0,1],[0,0]]}
    assert rule_reference(s) == rule_compiled(s)
    assert [r['changed'] for r in rule_reference(s)] == [True, False, False]
    assert rule_compiled(s, True) != rule_reference(s)


def test_rule_worlds_contain_both_change_classes():
    for i in range(100):
        s = rule_world(random.Random(i), i % 2 == 0)
        r = rule_reference(s)
        assert r == rule_compiled(s)
        assert {x['changed'] for x in r} == {False, True}
