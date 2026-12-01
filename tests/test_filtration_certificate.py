import itertools
import json
import random

from datagoblin.hillclimb import filtration_certificate as c


def test_interval_exact():
    for n in range(1, 31):
        for k in range(n+1):
            for r in range(n-k+1):
                assert c.upper(n, k, r) == max(x*(n-x) for x in range(k, k+r+1))


def test_canonical_and_independent_verifier():
    for transitions in itertools.product(range(2), repeat=4):
        for outputs in itertools.product((0, 1), repeat=2):
            m = c.Machine(tuple(zip(transitions[::2], transitions[1::2], strict=True)), outputs)
            assert c.equivalent(m, c.canonical(m))
    p = c.pool(2)
    assert all(not c.equivalent(a, b) for a, b in itertools.combinations(p, 2))
    assert len(c.outside_pool(12).outputs) == 4


def test_query_screening_exact():
    p = c.pool()
    rng = random.Random(2)
    for n in (2, 3, 7, 16, 31, 128, 512):
        active = tuple(rng.sample(p, n))
        reference, exact = c.choose(active, c.words(4), 'exhaustive')
        for arm in c.ARMS[1:]:
            word, counts = c.choose(active, c.words(4), arm, chunk=3)
            assert word == reference
            assert counts['score_num']*exact['score_den'] == exact['score_num']*counts['score_den']
            assert counts['reply_calls'] <= exact['reply_calls']


def test_episode_and_split_custody():
    p = c.pool()
    train, test = (c.split_pool(p, split) for split in ('train', 'test'))
    assert not set(train) & set(test)
    assert len(train)+len(test) == len(p)
    for arm in c.ARMS:
        row = c.episode(p, test[5], arm, 1, 'closed')
        assert row['verified'] and not row['rejected_proof']
        assert row['queries'] <= 24 and row['symbols'] <= 96
        outside = c.episode(p, c.outside_pool(1), arm, 1, 'outside')
        assert not outside['verified']
    exported = c.export_train(p, 2)
    assert exported
    for row in exported:
        assert row['split'] == 'train' and row['training_ready'] is False
        assert row['root'] not in {c.fingerprint(m) for m in test}
        context = json.loads(row['messages'][1]['content'])
        action = json.loads(row['messages'][2]['content'])
        assert set(action) == {'word'}
        assert action['word'] not in [event['word'] for event in context['history']]


def test_complete_three_state_universe():
    representatives = c.pool()
    assert len(representatives) == 1054
    signatures = {tuple(m.reply(w) for w in c.words(4)) for m in representatives}
    assert len(signatures) == len(representatives)
    for transitions in itertools.product(range(3), repeat=6):
        rows = tuple(zip(transitions[::2], transitions[1::2], strict=True))
        for outputs in itertools.product((0, 1), repeat=3):
            m = c.Machine(rows, outputs)
            assert c.equivalent(m, c.canonical(m))
