"""Qualification invariants for the native readout and synthetic repair comparison."""
import numpy as np
import pytest

from training.p2rl_tail import lineage, resource_verifier

torch = pytest.importorskip('torch')
readout = pytest.importorskip('training.p2rl_tail.native_readout')
repair = pytest.importorskip('training.p2rl_tail.repair_geometry')
components = pytest.importorskip('training.p2rl_tail.component_probe')


def test_paired_roots_and_independent_actions():
    rows = readout.examples()
    roots = {s: {r['root'] for r in rows if r['split'] == s} for s in readout.SPLITS}
    assert [len(r) for r in roots.values()] == [32, 16, 16]
    assert len(set.union(*roots.values())) == 64
    for i in range(0, len(rows), 2):
        a, b = rows[i:i+2]
        assert a['root'] == b['root'] and a['label'] != b['label']
        for row in (a, b):
            assert readout.verify(row['prompt'], 'AB'[row['label']])
            assert not readout.verify(row['prompt'], 'BA'[row['label']])
            assert not readout.verify(row['prompt'], 'A B')


def test_unmasked_denominator_changes_after_adapter():
    h = torch.tensor([[1.], [-1.]])
    scores = torch.tensor([[0., 1.], [0., 1.]])
    labels = torch.tensor([1, 0])
    r = readout.evaluate(h, scores, torch.ones(2)*1.5, torch.tensor([1.5, 1.5]), labels, torch.tensor([2.]))
    assert r['correct'] == [1, 1] and r['full_correct'] == [1, 0]
    expected = torch.tensor([[0., 3., 1.5], [0., -1., 1.5]]).softmax(1)
    np.testing.assert_allclose(r['full_p'], [expected[0, 1], expected[1, 0]], rtol=1e-6)


def test_lazy_guard_matches_eager_target_sequence():
    h = np.eye(4)
    w = np.array([[1., 0.], [0., 1.], [0., 1.], [1., 0.]])
    y = np.array([0, 1, 0, 1])
    eager, lazy = [repair.run_arm(h, h@w, w, y, arm, 8) for arm in ('priced', 'lazy')]
    assert eager['attempts'] == lazy['attempts']
    assert eager['accepted'] == lazy['accepted'] > 0
    assert eager['final'] == lazy['final']
    assert eager['retained'] == lazy['retained'] == eager['initial']


def test_exposure_fails_on_gap_or_label_overcount():
    group = dict(group=1, positions=5, stop=5, labels=3)
    assert lineage.exposure([group]) == {1: (5, 3)}
    for change in (dict(group=2), dict(stop=6), dict(labels=7)):
        with pytest.raises(ValueError):
            lineage.exposure([{**group, **change}])


def test_resource_verifier_observes_order_ties_and_caps():
    profile = dict(id=3, prompt=20, output=10, min_action=10, work=10, quality=4)
    public = dict(input=dict(context=30, compute=10, profiles=[profile]),
                  actions=[{'profile': 3}, {'abstain': True}])
    assert resource_verifier.winners(public) == [0, 1]
    profile['quality'] += 1
    assert resource_verifier.winners(public) == [0]
    profile['work'] += 1
    assert resource_verifier.winners(public) == [1]


def test_sham_matches_signed_response_and_dose():
    g = torch.tensor([1., 2., -3.], dtype=torch.double)
    selected = torch.tensor([0., 1., 0.], dtype=torch.double)
    random = torch.tensor([-1., 0., 2.], dtype=torch.double)
    control = components.paired_sham(g, selected, random)
    torch.testing.assert_close(control.norm(), selected.norm())
    torch.testing.assert_close(g @ control, g @ selected)
    assert not torch.allclose(control, selected)
