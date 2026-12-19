"""Measure the frozen teacher's exact attainable distributional backup gain."""
import json

import torch
from torch.nn import functional as F

from pilot import N, Policy, dataset, fit


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x, y, splits = dataset()
    warm = splits["warm"]
    results = []
    for seed in (11, 23, 37, 53):
        torch.manual_seed(seed)
        model = Policy()
        rng = torch.Generator().manual_seed(seed + 1)
        prior = torch.randint(N + 1, (len(warm),), generator=rng)
        prior[torch.rand(len(warm), generator=rng) < 0.35] = N
        fit(model, x[warm], prior, F.one_hot(y[warm], N).float(), 1, 25, seed)
        row = {"seed": seed}
        for split in ("test", "ood"):
            ids = splits[split]
            with torch.no_grad():
                xx = x[ids].repeat_interleave(N + 1, 0)
                pp = torch.arange(N + 1).repeat(len(ids))
                p = model(xx, pp).softmax(-1).reshape(-1, N + 1, N)
                k = p[:, :N]
                a = p[:, N:N + 1]
                curve, tv = [], []
                for _ in range(5):
                    curve.append(float(a[:, 0].gather(1, y[ids, None]).mean()))
                    b = a @ k
                    tv.append(float((a - b).abs().sum(-1).mean() / 2))
                    a = b
                spread = (k[:, :, None] - k[:, None, :]).abs().sum(-1).amax((1, 2))
                row[split] = {"expected_accuracy": curve, "successive_tv": tv,
                              "max_prior_tv": float(spread.mean() / 2)}
        results.append(row)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
