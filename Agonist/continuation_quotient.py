"""BPD-INFER-06: CPU-only synthetic observable-quotient pilot.

The supervised continuation encoder is a proxy, not a trained BPD decomposition.
Fit encoders, readouts and autonomous transitions using training roots only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def world(seed: int, kind: str, width: int = 24, carry: int = 5):
    """Return a rotated, linear row-state recurrence with nuisance coordinates."""
    if not 1 <= carry <= width or kind not in {"shift", "cycle"}:
        raise ValueError("invalid world")
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(width, width)))
    a = np.zeros((width, width))
    for i in range(1, carry):
        a[i, i - 1] = 1.0
    if kind == "cycle":
        a[0, carry - 1] = 1.0
    for i in range(carry, width):
        a[i, i] = 0.8
    return q, q @ a @ q.T, q[:, :1]


def roots(rng, q, n: int, carry: int, nuisance_scale: float):
    x = rng.normal(size=(n, q.shape[0]))
    x[:, carry:] *= nuisance_scale
    return x @ q.T


def trajectory(x, a, c, horizon: int):
    states = [x]
    for _ in range(horizon):
        states.append(states[-1] @ a)
    return states, np.concatenate([s @ c for s in states], axis=1)


def bases(x, y, a, c, horizon: int, rng):
    """All deployable bases use x/y from train; analytic observability is diagnostic."""
    learned = np.linalg.lstsq(x, y, rcond=None)[0]
    shuffled = np.linalg.lstsq(x, y[rng.permutation(len(y))], rcond=None)[0]
    oracle = np.concatenate([np.linalg.matrix_power(a, j) @ c for j in range(horizon + 1)], axis=1)
    pca = np.linalg.svd(x - x.mean(axis=0), full_matrices=False)[2].T
    random, _ = np.linalg.qr(rng.normal(size=(x.shape[1], x.shape[1])))
    return {
        "continuation_supervised": np.linalg.svd(learned, full_matrices=True)[0],
        "shuffled_targets": np.linalg.svd(shuffled, full_matrices=True)[0],
        "ordinary_pca": pca,
        "random": random,
        "oracle_observability": np.linalg.svd(oracle, full_matrices=True)[0],
    }


def metrics(x, a, c, p, train_states, train_y, test_y, horizon: int, extension: int):
    """Direct finite-horizon prediction and autonomous rollout are separate."""
    z = train_states[0] @ p
    direct = np.linalg.lstsq(z, train_y, rcond=None)[0]
    # Fit dynamics using train trajectories only (including one-step pairs at H=0).
    source = np.concatenate([s @ p for s in train_states[:-1]])
    dest = np.concatenate([s @ p for s in train_states[1:]])
    transition = np.linalg.lstsq(source, dest, rcond=None)[0]
    readout = np.linalg.lstsq(source, np.concatenate([s @ c for s in train_states[:-1]]), rcond=None)[0]
    test_z = x @ p
    direct_error = test_z @ direct - test_y[:, : horizon + 1]
    pred = []
    for _ in range(extension + 1):
        pred.append(test_z @ readout)
        test_z = test_z @ transition
    err = np.concatenate(pred, axis=1) - test_y
    # Analytic closure diagnostic only: no true transition used to fit deployable encoders.
    closure = np.linalg.norm((np.eye(a.shape[0]) - p @ p.T) @ a @ p)
    return {
        "direct_rmse": float(np.sqrt(np.mean(direct_error**2))),
        "direct_max_abs": float(np.max(np.abs(direct_error))),
        "rollout_rmse": float(np.sqrt(np.mean(err[:, : horizon + 1] ** 2))),
        "extension_rmse": float(np.sqrt(np.mean(err**2))),
        "extension_max_abs": float(np.max(np.abs(err))),
        "closure_frobenius": float(closure),
    }


def run_panel(seeds=(17, 29, 43), horizons=(0, 2, 4, 8), ranks=(1, 2, 4, 5, 8, 24)):
    rows = []
    width, carry, extension = 24, 5, 8
    if any(h < 0 or h > extension for h in horizons):
        raise ValueError("invalid horizon")
    if any(r < 1 or r > width for r in ranks):
        raise ValueError("invalid rank")
    for seed in seeds:
        for kind in ("shift", "cycle"):
            q, a, c = world(seed, kind, width, carry)
            # Independent deterministic streams prevent test-size changes from changing training roots.
            train_rng, iid_rng, ood_rng, control_rng = [
                np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)
            ]
            train = roots(train_rng, q, 256, carry, 5.0)
            tests = {
                "iid": roots(iid_rng, q, 128, carry, 5.0),
                "nuisance_shift": roots(ood_rng, q, 128, carry, 15.0),
            }
            test_targets = {name: trajectory(x, a, c, extension)[1] for name, x in tests.items()}
            for h in horizons:
                states, _ = trajectory(train, a, c, max(h, 1))
                y = trajectory(train, a, c, h)[1]
                for name, basis in bases(train, y, a, c, h, control_rng).items():
                    for rank in ranks:
                        p = basis[:, :rank]
                        for split, x in tests.items():
                            rows.append({
                                "seed": seed,
                                "world": kind,
                                "horizon": h,
                                "rank": rank,
                                "arm": name,
                                "split": split,
                                **metrics(x, a, c, p, states, y, test_targets[split], h, extension),
                            })
    return {
        "schema": "bpd.infer.06.synthetic.v1",
        "provenance": "synthetic_linear_cpu; no native or BPD decomposition claim",
        "width": width,
        "carry": carry,
        "extension": extension,
        "train_roots_per_world": 256,
        "eval_roots_per_split": 128,
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run_panel()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
