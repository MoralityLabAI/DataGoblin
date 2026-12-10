"""Single-device Muon tournament mathematics, pinned to Prime-RL v0.12.0.

The released default schedule and momentum convention are reproduced separately
from our FP32-normalization extension. Distributed bucketing/QuACK is out of scope.
Reference: PrimeIntellect-ai/prime-rl at 0c846e03b025a65b3c9a62a439f547a48ecc938a,
src/prime_rl/trainer/optim/muon.py (Apache-2.0; mathematical coefficients).
"""
from __future__ import annotations

import torch
from probe import ns

VARIANTS = ("vanilla", "prime_v012", "prime_fp32norm_bf16")
DEFAULT_COEFFICIENTS = (
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (2.8366, -3.0525, 1.2012),
)


def prime_iterations(x):
    """Iterate an already normalized BF16 matrix; smaller Gram on either axis."""
    tall = x.shape[0] > x.shape[1]
    for a, b, c in DEFAULT_COEFFICIENTS:
        gram = x.T @ x if tall else x @ x.T
        poly = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.addmm(x, x, poly, beta=a) if tall else torch.addmm(x, poly, x, beta=a)
    return x


def prime_default(x):
    x = x.to(torch.bfloat16)
    return prime_iterations(x / (x.reshape(-1).norm() + 1e-8))


def direction_kernel(variant):
    if variant == "vanilla":
        return ns
    if variant == "prime_v012":
        return prime_default
    if variant == "prime_fp32norm_bf16":
        return prime_iterations
    raise ValueError(f"unknown Muon variant: {variant}")


def direction_payload(x, variant):
    if variant not in VARIANTS:
        raise ValueError(f"unknown Muon variant: {variant}")
    if variant == "prime_fp32norm_bf16":
        # Normalize the raw FP32 Nesterov input on host, then cast once.
        x = x.float()
        x = x / (x.reshape(-1).norm() + 1e-8)
    return x.to(torch.bfloat16)


def nesterov_input(m, g, variant):
    """Update physical momentum once; retain each variant's own state convention."""
    if variant == "vanilla":
        m.lerp_(g, 0.05)
        return g.lerp(m, 0.95)
    if variant in ("prime_v012", "prime_fp32norm_bf16"):
        # Upstream uses the unnormalized accumulator M = mu*M + G.
        m.mul_(0.95).add_(g)
        return m * 0.95 + g
    raise ValueError(f"unknown Muon variant: {variant}")


def validate_variant(arm, policy, variant):
    if variant not in VARIANTS:
        raise ValueError("unknown Muon variant")
    if arm == "adamw" and variant != "vanilla":
        raise ValueError("AdamW does not use a Muon schedule")
    if variant != "vanilla" and policy != "zero":
        raise ValueError("Prime momentum migration requires zero initialization")
