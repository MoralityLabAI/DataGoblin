"""DG-MUON-02C exploratory direction versus magnitude crossover."""
import json
import time

import torch

import shared_core_probe as probe


BASE_DIRECTION = probe.direction


def crossover(g, arm):
    """Keep this arm's direction; take the other arm's RMS on the same input."""
    other = {"native": "default_fp16", "default_fp16": "native"}[arm]
    z = BASE_DIRECTION(g, arm)
    target = BASE_DIRECTION(g, other).square().mean().sqrt()
    rms = z.square().mean().sqrt()
    if float(rms) == 0:
        assert float(target) == 0
        return z
    out = z * (target / rms)
    torch.testing.assert_close(out.square().mean().sqrt(), target, rtol=1e-6, atol=1e-9)
    return out


def main():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    start = time.monotonic()
    results = []
    probe.direction = crossover
    try:
        for seed in probe.FIT_SEEDS:
            torch.manual_seed(seed)
            base = probe.TinyAleph()
            train, dev = probe.data(seed+100000, True), probe.data(seed+100000, False)
            # Only final loss is interpreted. The original diagnostic oracle does
            # not include the crossover scale, so its error is not meaningful here.
            row = {"seed": seed,
                   "native_dir_default_rms": probe.fit(base, train, dev, "native")["final"],
                   "default_dir_native_rms": probe.fit(base, train, dev, "default_fp16")["final"]}
            results.append(row)
            print(json.dumps(row), flush=True)
    finally:
        probe.direction = BASE_DIRECTION
    print(json.dumps({"complete": True, "results": results,
                      "wall_seconds": time.monotonic()-start}), flush=True)


if __name__ == "__main__":
    main()
