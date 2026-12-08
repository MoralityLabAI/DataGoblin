"""DG-MUON-02A: isolated CPU schedule screening with synthetic data only."""
import json
import math
import statistics
import time

import torch

# Mathematical schedules from Prime-RL v0.12.0, muon.py blob
# 2765af2357a9413b338de5391b80ee4966d39720 (Apache-2.0).
FAST = (3.4445, -4.775, 2.0315)
POLAR = tuple(
    (a / 1.01, b / 1.01**3, c / 1.01**5)
    for a, b, c in (
        (8.28721201814563, -23.595886519098837, 17.300387312530933),
        (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
        (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
        (3.3184196573706015, -2.488488024314874, 0.51004894012372),
        (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
        (1.891301407787398, -1.2679958271945868, 0.37680408948524835),
    )
)
SCHEDULES = {
    "incumbent": ((FAST,) * 5, 1.0, torch.bfloat16),
    "default": (((4.0848, -6.8946, 2.9270), (3.9505, -6.3029, 2.6377),
                 (3.7418, -5.5913, 2.3037), (2.8769, -3.1427, 1.2046),
                 (2.8366, -3.0525, 1.2012)), 1.0, torch.bfloat16),
    "deepseek_v4": ((FAST,) * 8 + ((2.0, -1.5, 0.5),) * 2, 1.0, torch.bfloat16),
    "polar_express": (POLAR[:5], 1.01, torch.bfloat16),
    "step3p5": (POLAR, 1.01, torch.float16),
}


def direction(g, arm, fp32=False):
    """Smaller Gram, per-matrix normalization, independent local implementation."""
    coeffs, safety, dtype = SCHEDULES[arm]
    x = g.to(torch.float32 if fp32 else torch.bfloat16)
    norm = x.norm(dim=(-2, -1), keepdim=True)
    denom = norm.clamp_min(1e-7) if arm == "incumbent" else safety * norm + 1e-8
    x = (x / denom).to(torch.float32 if fp32 else dtype)
    tall = x.shape[-2] > x.shape[-1]
    for a, b, c in coeffs:
        gram = x.mT @ x if tall else x @ x.mT
        poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.baddbmm(x, x, poly, beta=a) if tall else torch.baddbmm(x, poly, x, beta=a)
    return x.float()


def cosine(x, y):
    return float((x * y).sum() / (x.norm() * y.norm()).clamp_min(1e-20))


def fixtures():
    rng = torch.Generator().manual_seed(137)
    for m, n in ((32, 32), (16, 64), (64, 16), (32, 144), (144, 32)):
        k = min(m, n)
        u = torch.linalg.qr(torch.randn(m, k, generator=rng)).Q
        v = torch.linalg.qr(torch.randn(n, k, generator=rng)).Q
        for kind in ("flat", "decay", "rank4"):
            s = torch.ones(k) if kind == "flat" else torch.logspace(0, -3, k)
            if kind == "rank4":
                s[4:] = 0
            rank = int((s > 0).sum())
            yield (u * s) @ v.T, u[:, :rank] @ v[:, :rank].T, kind


def screen():
    result = {}
    cases = list(fixtures())
    for arm, (coeffs, _, _) in SCHEDULES.items():
        rows = []
        for g, polar, kind in cases:
            z = direction(g[None], arm)[0]
            ref = direction(g[None], arm, fp32=True)[0]
            assert torch.isfinite(z).all() and z.shape == g.shape
            rows.append((kind, cosine(z, polar), float((z-ref).norm()/ref.norm())))
        result[arm] = {
            "steps": len(coeffs), "cases": len(rows),
            "mean_polar_cosine": {k: statistics.mean(r[1] for r in rows if r[0] == k)
                                  for k in ("flat", "decay", "rank4")},
            "max_relative_precision_error": max(r[2] for r in rows),
        }
    return result


def fit(arm, seed):
    """Matched RMS, common momentum/decay, tiny ill-conditioned regression."""
    rng = torch.Generator().manual_seed(seed)
    x = torch.randn(256, 32, generator=rng) * torch.logspace(0, -1, 32)
    target = x @ torch.randn(32, 16, generator=rng)
    w = torch.randn(32, 16, generator=rng) * 0.02
    mom = torch.zeros_like(w)
    for _ in range(64):
        g = x.T @ (x @ w - target) / len(x)
        mom.lerp_(g, 0.05)
        z = direction(g.lerp(mom, 0.95)[None], arm)[0]
        # Actual direction RMS is matched; production scale remains untouched.
        w.mul_(1 - 0.02 * 0.1).add_(z / z.square().mean().sqrt().clamp_min(1e-12), alpha=-0.004)
        assert torch.isfinite(w).all()
    return float((x @ w - target).square().mean())


def self_test():
    torch.manual_seed(3)
    for arm in SCHEDULES:
        g = torch.randn(3, 16, 64)
        assert not direction(torch.zeros_like(g), arm).count_nonzero()
        a = direction(g, arm)
        b = direction(g.mT, arm).mT
        assert float((a-b).norm()/a.norm()) < 0.15
        single = torch.cat([direction(t[None], arm) for t in g])
        torch.testing.assert_close(a, single, rtol=0, atol=0)
        assert math.isfinite(fit(arm, 17))
    assert len(list(fixtures())) == 15


def main():
    torch.set_num_threads(1)
    start = time.monotonic()
    self_test()
    report = {"torch": torch.__version__, "device": "cpu", "screen": screen(),
              "fit_mse": {arm: [fit(arm, s) for s in (17, 29, 43)] for arm in SCHEDULES},
              "self_test": "PASS", "elapsed_s": time.monotonic() - start}
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
