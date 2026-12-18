"""DG-MUON-02B: isolate gradient input, normalization, and iteration precision."""
import itertools
import json
import math
import statistics
import time

import torch

from schedule_probe import SCHEDULES, direction

SEEDS = (211, 307, 401, 503)
SHAPES = ((24, 24), (16, 64), (64, 16), (24, 108), (108, 24))
SPECTRA = ("flat", "decay3", "decay6", "rank1", "rank4", "rankhalf")
SCALES = (1e-4, 1.0, 1e4)
NORMS = ("fp32", "cast_bf16_then_fp32", "bf16")
ITERS = ("fp32", "round_then_fp32", "native")


def normalized(g, arm, mode):
    _, safety, _ = SCHEDULES[arm]
    x = g if mode == "fp32" else g.bfloat16()
    if mode == "cast_bf16_then_fp32":
        x = x.float()
    norm = x.flatten(1).norm(dim=-1).view(-1, 1, 1)
    denominator = norm.clamp_min(1e-7) if arm == "incumbent" else safety * norm + 1e-8
    return x / denominator


def iterate(x, arm, mode, dtype_override=None):
    coeffs, _, dtype = SCHEDULES[arm]
    dtype = dtype_override or dtype
    x = x.float() if mode == "fp32" else x.to(dtype)
    if mode == "round_then_fp32":
        x = x.float()
    tall = x.size(-2) > x.size(-1)
    for a, b, c in coeffs:
        gram = x.mT @ x if tall else x @ x.mT
        poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.baddbmm(x, x, poly, beta=a) if tall else torch.baddbmm(x, poly, x, beta=a)
    return x.double()


def fixtures():
    for seed in SEEDS:
        rng = torch.Generator().manual_seed(seed)
        for m, n in SHAPES:
            k = min(m, n)
            u = torch.linalg.qr(torch.randn(m, k, generator=rng, dtype=torch.float64)).Q
            v = torch.linalg.qr(torch.randn(n, k, generator=rng, dtype=torch.float64)).Q
            for name in SPECTRA:
                rank = {"rank1": 1, "rank4": 4, "rankhalf": k // 2}.get(name, k)
                s = torch.ones(rank, dtype=torch.float64) if name == "flat" else torch.logspace(
                    0, -6 if name == "decay6" else -3, rank, dtype=torch.float64
                )
                a, b = u[:, :rank], v[:, :rank]
                polar = a @ b.T
                for scale in SCALES:
                    g = (a * (s * scale)) @ b.T
                    yield name, scale, g.float()[None], a, b, s * scale, polar


def exact_direction(arm, a, b, s):
    coeffs, safety, _ = SCHEDULES[arm]
    norm = float(s.norm())
    denom = max(norm, 1e-7) if arm == "incumbent" else safety * norm + 1e-8
    t = s / denom
    for p, q, r in coeffs:
        t = t * (p + t.square() * (q + r * t.square()))
    return (a * t) @ b.T


def measures(z, oracle, polar, a, b):
    energy = float(z.square().sum())
    active = a.T @ z @ b
    leakage = max(0.0, 1.0 - float(active.square().sum()) / max(energy, 1e-30))
    return (
        float((z - oracle).norm() / oracle.norm()),
        float((z * polar).sum() / (z.norm() * polar.norm()).clamp_min(1e-30)),
        leakage,
    )


def self_test():
    rng = torch.Generator().manual_seed(801)
    for arm in SCHEDULES:
        for shape in ((2, 16, 64), (2, 64, 16), (2, 32, 32)):
            g = torch.randn(shape, generator=rng)
            for nmode, imode in itertools.product(NORMS, ITERS):
                z = iterate(normalized(g, arm, nmode), arm, imode)
                zero = iterate(normalized(torch.zeros_like(g), arm, nmode), arm, imode)
                assert not zero.count_nonzero()
                assert z.shape == g.shape and torch.isfinite(z).all()
            prev = direction(g, arm).double()
            now = iterate(normalized(g, arm, "bf16"), arm, "native")
            torch.testing.assert_close(prev, now, rtol=0, atol=0)
    # Independent scalar oracle on a diagonal matrix in known singular coordinates.
    a = torch.eye(8, dtype=torch.float64)[:, :4]
    s = torch.tensor([1.0, 0.4, 0.02, 0.001], dtype=torch.float64)
    g = ((a * s) @ a.T).float()[None]
    for arm in SCHEDULES:
        z = iterate(normalized(g, arm, "fp32"), arm, "fp32")[0]
        ref = exact_direction(arm, a, a, s)
        torch.testing.assert_close(z, ref, rtol=1e-4, atol=1e-5)


def run():
    groups = {}
    crossover = {}
    # Paired arms on each identical source gradient, no model weights or corpus.
    for spec, scale, g, a, b, s, polar in fixtures():
        for arm in SCHEDULES:
            oracle = exact_direction(arm, a, b, s)
            for nmode in NORMS:
                x = normalized(g, arm, nmode)
                for imode in ITERS:
                    z = iterate(x, arm, imode)[0]
                    if not torch.isfinite(z).all():
                        raise FloatingPointError((arm, nmode, imode, spec, scale))
                    row = measures(z, oracle, polar, a, b)
                    assert all(math.isfinite(t) for t in row)
                    groups.setdefault((arm, nmode, imode, spec), []).append(row)
                if nmode == "fp32":
                    dtype = torch.bfloat16 if SCHEDULES[arm][2] == torch.float16 else torch.float16
                    for mode in ("round_then_fp32", "native"):
                        z = iterate(x, arm, mode, dtype_override=dtype)[0]
                        row = measures(z, oracle, polar, a, b)
                        assert torch.isfinite(z).all() and all(math.isfinite(t) for t in row)
                        crossover.setdefault((arm, str(dtype), mode, spec), []).append(row)

    def aggregate(rows):
        return {"n": len(rows), "mean_relative_l2": statistics.mean(r[0] for r in rows),
                "max_relative_l2": max(r[0] for r in rows),
                "mean_polar_cosine": statistics.mean(r[1] for r in rows),
                "mean_outside_active_energy": statistics.mean(r[2] for r in rows)}
    table = {"/".join(k): aggregate(v) for k, v in groups.items()}
    low_rank = {}
    full_rank = {}
    for arm, nmode, imode in itertools.product(SCHEDULES, NORMS, ITERS):
        key = "/".join((arm, nmode, imode))
        low_rank[key] = aggregate([r for spec in SPECTRA if spec.startswith("rank")
                                   for r in groups[arm, nmode, imode, spec]])
        full_rank[key] = aggregate([r for spec in SPECTRA if not spec.startswith("rank")
                                    for r in groups[arm, nmode, imode, spec]])
    cross_low = {}
    for arm in SCHEDULES:
        dtype = str(torch.bfloat16 if SCHEDULES[arm][2] == torch.float16 else torch.float16)
        for mode in ("round_then_fp32", "native"):
            cross_low["/".join((arm, dtype, mode))] = aggregate(
                [r for spec in SPECTRA if spec.startswith("rank") for r in crossover[arm, dtype, mode, spec]]
            )
    return {"crossover_comparisons": sum(map(len, crossover.values())), "crossover_low_rank": cross_low,
            "fixtures": len(SEEDS)*len(SHAPES)*len(SPECTRA)*len(SCALES),
            "comparisons": sum(map(len, groups.values())), "low_rank": low_rank,
            "full_rank": full_rank, "by_spectrum": table}


def main():
    torch.set_num_threads(1)
    start = time.monotonic()
    self_test()
    print(json.dumps({"torch": torch.__version__, "self_test": "PASS", **run(),
                      "elapsed_s": time.monotonic() - start}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
