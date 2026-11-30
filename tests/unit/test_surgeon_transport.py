import pytest

from datagoblin.environments import surgeon_transport as st


def test_transport_campaign():
    report = st.campaign()
    assert report['templates'] == 324
    assert report['feature_buckets'] == 378
    structural, renamed = report['results']
    assert structural['roots'] == 624
    assert renamed['roots'] == 312
    assert structural['modes']['hash']['expanded'] == 4221
    assert renamed['modes']['hash']['expanded'] == 140
    assert renamed['modes']['1']['rejects'] == 140


def test_correlated_support_uses_exact_fallback():
    masks = st.contract(((0, (1,)),))
    support = (1 << 0) | (1 << 1) | (1 << 3)
    with pytest.raises(ValueError, match='cube'):
        st.residual(masks, support)
    lib = st.Library(st.TRAIN)
    planner = st.Exact(masks, lib, 'hash')
    assert planner.solve(support, 1) == (2, -3, 0)
    assert planner.stats['lookups'] == 0
    assert planner.stats['expanded'] == 1


def test_wrong_candidate_is_rejected():
    lib = st.Library(st.TRAIN)
    masks = st.contract(st.TRAIN[0])
    key, _, coarse = st.residual(masks, st.FULL)
    wrong = next(k for k, h in lib.values if h == 6 and k != key)
    lib.rank[coarse, 6] = (wrong,)
    planner = st.Exact(masks, lib, '1')
    assert planner.solve(st.FULL, 6)[:2] == st.Exact(masks).solve(st.FULL, 6)[:2]
    assert planner.stats['rejects'] >= 1


def test_empty_support_rejected():
    with pytest.raises(ValueError):
        st.Exact(st.contract(st.TRAIN[0])).solve(0, 3)
