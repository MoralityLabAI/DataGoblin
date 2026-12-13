"""CPU numerical qualification, including full-size Aleph physical matrices."""
import pytest
import torch
from muon_variants import prime_default
from prime_buckets import prime_bucket


@pytest.fixture(scope="module", autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(4)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize("shape", [(64, 256), (256, 64), (64, 64)])
@pytest.mark.parametrize("batch", [1, 2, 4])
def test_mixed_norm_and_spectrum(shape, batch):
    gen = torch.Generator().manual_seed(20261213)
    r, c = shape
    dense = torch.randn(shape, generator=gen)
    rank8 = torch.randn(r, 8, generator=gen) @ torch.randn(8, c, generator=gen)
    inputs = torch.stack([dense * 1e-4, rank8 * 100, torch.zeros_like(dense), dense])[:batch]
    expected = torch.stack([prime_default(x) for x in inputs])
    actual = prime_bucket(inputs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(2048, 2048), (512, 2048), (8960, 2048),
                                    (2048, 8960), (8192, 2048), (2048, 8192)])
def test_full_size(shape):
    gen = torch.Generator().manual_seed(137)
    x = torch.randn((2, *shape), generator=gen).bfloat16()
    x[1].mul_(0.00390625)
    ref = torch.stack([prime_default(y) for y in x])
    out = prime_bucket(x)
    err = float((out.float() - ref.float()).norm() / ref.float().norm())
    print(f"{shape}: {err:.9g}")
    assert torch.isfinite(out).all()
    assert err <= 0.005
