"""CPU mathematics checks for the single-device tournament variants."""
from __future__ import annotations

import pytest
import torch
from muon_variants import (
    DEFAULT_COEFFICIENTS,
    VARIANTS,
    direction_kernel,
    direction_payload,
    nesterov_input,
    validate_variant,
)


def reference(g, fp32_norm):
    # Independent batched smaller-Gram formulation of the pinned upstream schedule.
    x = g[None].float() if fp32_norm else g[None].bfloat16()
    x = (x / (x.flatten(1).norm(dim=-1)[:, None, None] + 1e-8)).bfloat16()
    tall = x.shape[-2] > x.shape[-1]
    for a, b, c in DEFAULT_COEFFICIENTS:
        gram = x.mT @ x if tall else x @ x.mT
        poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.baddbmm(x, x, poly, beta=a) if tall else torch.baddbmm(x, poly, x, beta=a)
    return x[0]


@pytest.mark.parametrize("shape", [(16, 16), (16, 32), (32, 16)])
@pytest.mark.parametrize("variant", VARIANTS)
def test_direction(shape, variant):
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(19)
    for g in (torch.randn(shape, generator=rng), torch.zeros(shape)):
        got = direction_kernel(variant)(direction_payload(g, variant))
        assert got.dtype == torch.bfloat16 and got.shape == g.shape
        assert torch.isfinite(got).all()
        if not g.count_nonzero():
            assert not got.count_nonzero()
        if variant != "vanilla":
            want = reference(g, variant == "prime_fp32norm_bf16")
            torch.testing.assert_close(got.float(), want.float(), atol=2e-3, rtol=2e-2)


@pytest.mark.parametrize("variant", VARIANTS)
def test_momentum(variant):
    rng = torch.Generator().manual_seed(20)
    m = torch.zeros(8, 8)
    expected = m.clone()
    for _ in range(5):
        g = torch.randn(m.shape, generator=rng)
        actual = nesterov_input(m, g, variant)
        if variant == "vanilla":
            expected = 0.95 * expected + 0.05 * g
            want = 0.95 * expected + 0.05 * g
        else:
            expected = 0.95 * expected + g
            want = 0.95 * expected + g
        torch.testing.assert_close(m, expected, atol=2e-6, rtol=1e-6)
        torch.testing.assert_close(actual, want, atol=2e-6, rtol=1e-6)


def test_variant_guards():
    for variant in VARIANTS:
        validate_variant("muon", "zero", variant)
    for args in (("adamw", "zero", "prime_v012"), ("muon", "adamw_first_moment", "prime_v012"),
                 ("muon", "zero", "unknown")):
        with pytest.raises(ValueError):
            validate_variant(*args)
