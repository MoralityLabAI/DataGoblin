import itertools

import pytest
import torch

import sae_muon03b as p


def test_dictionary_and_readout():
    a = p.dictionary(p.DEV[0])
    torch.testing.assert_close(a.norm(dim=0), torch.ones(p.K))
    assert a.shape == (p.D, p.K) and p.K > p.D
    assert torch.linalg.matrix_rank(a) == p.D
    torch.testing.assert_close(a[:, 34] @ a[:, 0], torch.tensor(.75))
    x, z = p.sample(a, 1, 256)
    assert x.shape == (256, p.D) and (z.count_nonzero(dim=1) == p.TOP).all()
    for pair in p.PAIRS.values():
        t = a[:, list(pair)]
        torch.testing.assert_close(t.T @ p.readout(a, pair), torch.ones(2))
        gold = z[:, list(pair)] @ t.T
        torch.testing.assert_close(gold @ p.readout(a, pair), z[:, list(pair)].sum(1), atol=1e-6, rtol=1e-6)


def test_rms_and_spectra():
    torch.set_num_threads(1)
    g = torch.randn(24, 72, generator=torch.Generator().manual_seed(17))
    torch.testing.assert_close(p.match(g).square().mean().sqrt(), p.direction(g, 'native').square().mean().sqrt())
    assert not p.match(torch.zeros_like(g)).count_nonzero()
    rank1 = torch.ones(24, 72)
    stable, fraction = p.spectral(rank1)
    assert stable == pytest.approx(1.) and fraction == pytest.approx(1/24)


def test_selection_fails_closed():
    rows = [dict(world=w, arm=a, lr=lr, metrics={'nmse': (lr-.03)**2})
            for w, a, lr in itertools.product(p.DEV, p.ARMS, p.GRID)]
    result = p.select(rows)
    assert result['interior'] and result['picked'] == dict.fromkeys(p.ARMS, .03)
    for bad in (rows[:-1], rows[:-1]+rows[:1]):
        with pytest.raises(ValueError):
            p.select(bad)
    with pytest.raises(ValueError):
        p.summarize([], result)


def test_finite_fit():
    torch.set_num_threads(1)
    metrics, dec = p.fit(p.DEV[0], p.DEV_SEED, p.MATCH, .03)
    assert metrics['l0'] <= p.TOP and metrics['pairs']['rare']['count'] >= 20
    assert len(metrics['spectra']) == 6
    torch.testing.assert_close(dec.norm(dim=0), torch.ones(p.H))
