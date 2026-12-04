from fractions import Fraction
import random
import pytest
from dec_verifier_ext import (generate, evidence_forward, evidence_models, observation_mass,
    observation_fraction, shard_counter, shard_enumerate, evidence_world, observation_world, shard_world)


def test_replay_and_root_separation():
    rows, receipt = generate(8, 4)
    assert (rows, receipt) == generate(8, 4)
    assert len(rows) == 24 and receipt['unique_root_hashes'] == 36
    assert len({r['root_sha256'] for r in rows}) == len(rows)
    assert all(r['split'] == 'train_candidate' and r['status'] == 'candidate_not_admitted' for r in rows)
    assert min(r['root_seed'] for r in rows) > 23261201
    for family in receipt['results'].values():
        for st in family.values():
            assert st['reference_agreement'] == st['roots']


def test_claim_revocation_and_unseeded_cycle():
    s = {'n': 4, 'sources_active': [True, False],
         'evidence': [{'fact': 0, 'source': 0, 'certified': False},
                      {'fact': 1, 'source': 1, 'certified': True}],
         'rules': [{'requires': [0], 'gives': 1}, {'requires': [1], 'gives': 0},
                   {'requires': [1], 'gives': 2}], 'argument_types': [1],
         'actions': [{'arg': 0, 'type': 1, 'requires': [2]}]}
    assert evidence_forward(s) == evidence_models(s) == {'facts': [], 'actions': []}
    assert evidence_forward(s, 'claims_as_facts') == {'facts': [0, 1, 2], 'actions': [0]}


def test_type_check_and_transitive_entailment():
    s = {'n': 3, 'sources_active': [True], 'evidence': [{'fact': 0, 'source': 0, 'certified': True}],
         'rules': [{'requires': [0], 'gives': 1}, {'requires': [1], 'gives': 2}],
         'argument_types': [1], 'actions': [{'arg': 0, 'type': 1, 'requires': [2]}, {'arg': 0, 'type': 2, 'requires': [2]}]}
    assert evidence_forward(s) == evidence_models(s) == {'facts': [0, 1, 2], 'actions': [0]}
    assert evidence_forward(s, 'one_pass') == {'facts': [0, 1], 'actions': []}


def test_observation_expected_value_and_tie():
    s = {'worlds': [{'weight': 1, 'label': 0, 'signals': [0]}, {'weight': 1, 'label': 1, 'signals': [1]}],
         'sensor_costs': [2], 'reward': 12, 'budget': 1}
    assert observation_mass(s) == observation_fraction(s) == {'action': ['probe', 0], 'utility': '10'}
    s['sensor_costs'] = [6]
    assert observation_mass(s) == observation_fraction(s) == {'action': ['guess', 0], 'utility': '6'}


def test_observation_two_step_value():
    s = {'worlds': [{'weight': 1, 'label': i, 'signals': [int(i == 0), int(i == 1)]} for i in range(3)],
         'sensor_costs': [1, 1], 'reward': 12, 'budget': 2}
    assert observation_mass(s) == observation_fraction(s) == {'action': ['probe', 0], 'utility': '31/3'}
    assert Fraction(observation_mass(s, 1)['utility']) == 7


def test_constant_sensor_never_improves_value():
    s = {'worlds': [{'weight': 2, 'label': 0, 'signals': [0]}, {'weight': 1, 'label': 1, 'signals': [0]}],
         'sensor_costs': [1], 'reward': 12, 'budget': 1}
    assert observation_mass(s) == observation_fraction(s) == {'action': ['guess', 0], 'utility': '8'}


def test_shard_parity_and_privacy_budget():
    s = {'worlds': [{'weight': 1, 'hidden': h, 'answer': a ^ b, 'fragments': [a, b, h]} for h in range(2) for a in range(2) for b in range(2)], 'cap': '1/2'}
    result = shard_counter(s)
    assert result == shard_enumerate(s)
    assert result['selected'] == [0, 1]
    assert next(r for r in result['rows'] if r['subset'] == [0, 1]) == {'subset': [0, 1], 'task': '1', 'hidden': '1/2'}
    assert next(r for r in result['rows'] if r['subset'] == [0, 1, 2])['hidden'] == '1'
    s['cap'] = '0'
    for fn in (shard_counter, shard_enumerate):
        with pytest.raises(ValueError): fn(s)


def test_shard_accuracy_monotone_and_selected_feasible():
    for seed in range(12):
        s = shard_world(random.Random(seed), bool(seed % 2))
        r = shard_counter(s)
        assert r == shard_enumerate(s)
        for a in r['rows']:
            for b in r['rows']:
                if set(a['subset']) <= set(b['subset']):
                    assert Fraction(a['task']) <= Fraction(b['task'])
                    assert Fraction(a['hidden']) <= Fraction(b['hidden'])
        chosen = next(a for a in r['rows'] if a['subset'] == r['selected'])
        assert Fraction(chosen['hidden']) <= Fraction(s['cap'])
        assert Fraction(chosen['task']) == max(Fraction(a['task']) for a in r['rows'] if Fraction(a['hidden']) <= Fraction(s['cap']))


def test_generated_instances():
    for seed in range(20):
        s = evidence_world(random.Random(seed), bool(seed % 2))
        assert evidence_forward(s) == evidence_models(s)
        s = observation_world(random.Random(seed), bool(seed % 2))
        assert observation_mass(s) == observation_fraction(s)
