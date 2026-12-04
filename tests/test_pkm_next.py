import numpy as np
import pytest

torch = pytest.importorskip('torch')

from Agonist import pkm_next as p  # noqa: E402
from Agonist import pkm_simd as simd  # noqa: E402
from Agonist.pkm_native import gather, packed  # noqa: E402


def test_exact_alignment_with_all_anchors():
    a = p.alignment(211, 0., 0., 64, True, False)
    assert a['entity'] == 1 and a['relation']
    assert a['heldout_correct'] == a['heldout_edges'] == 64


def test_shared_domains_and_directory():
    row = p.domains(211, 8, 8)
    assert row['rows'] == 512 and row['overrides'] == 0
    assert row['shared_vector_bytes'] == 512*256 + 1024


def test_quotient_off_policy():
    row = p.compact(211)
    assert row['policy_violations'][:2] == [0, 0]
    assert row['policy_violations'][2] > 0
    assert row['full_violations'] == [0, 0, 0]


def test_allocation_budget():
    rows = p.allocation(211, 0., 32)
    assert all(0 <= r['saved'] <= r['total'] for r in rows)
    assert len(rows) == 4


def test_update_budget():
    rows = [p.updates(211, arm) for arm in ('random','ema','gradient')]
    assert all(r['selected_updates'] == 512 for r in rows)
    assert [r['scored_rows'] for r in rows] == [0, 2048, 8192]


def test_adaptive_cost():
    assert p.adaptive(211, 'wide', .65)['cost'] == 16
    r = p.adaptive(211, 'adaptive', .65)
    assert 0 <= r['accuracy'] <= 1 and 0 <= r['cost'] <= 16


def test_student_finite():
    torch = pytest.importorskip('torch')
    torch.set_num_threads(1)
    for arm in ('dense','pkm'):
        row = p.learner(211, arm, 16, 8, 2, True, 2)
        assert np.isfinite(row['heldout_kl']) and row['heldout_kl'] >= -1e-6


@pytest.mark.skipif(not simd.supported(), reason='AVX2 not verified')
@pytest.mark.parametrize('width', [1, 7, 8, 67])
def test_simd_tail(tmp_path, width):
    libs = simd.compile_pair(tmp_path)
    g = np.random.default_rng(211)
    f = g.standard_normal((32, width), dtype=np.float32)
    q, s = packed(f)
    ids = np.array([[0, 31, 1],[3, 2, 3]], dtype=np.int32)
    w = np.array([[.5,.25,.25],[.2,.3,.5]], dtype=np.float32)
    out = np.empty((2,width),dtype=np.float32)
    for lib in libs.values():
        gather(lib,f,ids,w,out)
        assert np.allclose(out,(f[ids]*w[...,None]).sum(1),atol=2e-6)
        gather(lib,q,ids,w,out,s)
        assert np.allclose(out,(q[ids].astype(np.float32)*s[ids,None]*w[...,None]).sum(1),atol=2e-6)
