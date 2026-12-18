from datagoblin.hillclimb.filtration import ARMS, FAMILIES, counterfactuals, quotient_check, trial, world


def test_quotient():
    assert quotient_check()


def test_custody_and_observability():
    assert world('osm', 0, 'train') != world('osm', 0, 'dev')
    assert not {'valid', 'unsafe', 'repairable', 'checks'} & world('osm', 0, 'train')[0].public().keys()
    assert all(r['split'] == 'train' for r in counterfactuals(0))


def test_matched_budget_and_safety():
    for family in FAMILIES:
        for arm in ARMS:
            row = trial(family, arm, 0, 'dev', 16)
            assert row['work'] <= row['budget'] == 16
            assert row['unsafe_admits'] == 0
            assert row['admitted'] <= row['certificates'] <= row['work']
            assert row == trial(family, arm, 0, 'dev', 16)
