"""Opt-in Prime v0.12 shape bucket direction kernel, independent of trainer state."""
from __future__ import annotations

import torch
from muon_variants import DEFAULT_COEFFICIENTS


def prime_bucket(x):
    """Raw BF16 payload [batch, rows, cols]; independent per-matrix norms."""
    x = x.to(torch.bfloat16)
    norms = x.flatten(1).norm(dim=1).reshape(-1, 1, 1)
    x = x / (norms + 1e-8)
    tall = x.shape[1] > x.shape[2]
    for a, b, c in DEFAULT_COEFFICIENTS:
        xt = x.transpose(-1, -2)
        gram = torch.bmm(xt, x) if tall else torch.bmm(x, xt)
        poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = (torch.baddbmm(x, x, poly, beta=a) if tall
             else torch.baddbmm(x, poly, x, beta=a))
    return x
