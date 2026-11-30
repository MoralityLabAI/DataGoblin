"""CPU ridge gate: train on prospective paired utility, tune on dev only."""
from __future__ import annotations

import math
import random
import statistics as stats
from dataclasses import dataclass

import numpy as np

FEATURES = (
    "description_bits", "fit_advantage", "candidate_mismatch_rate", "history_size",
    "budget_remaining", "base_target_risk", "candidate_target_disagreement",
    "candidate_query_disagreement", "log_peak_e", "log_compound_bayes_factor",
    "base_query_gain_max", "noise_rate",
)


@dataclass(frozen=True)
class Gate:
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    coef: tuple[float, ...]
    intercept: float
    threshold: float = 0.0

    def score(self, row):
        x = np.asarray(row, dtype=float)
        if x.shape != (len(self.mean),) or not np.isfinite(x).all():
            raise ValueError("invalid feature vector")
        return float(((x - self.mean) / self.scale) @ self.coef + self.intercept)

    def decide(self, row):
        return self.score(row) > self.threshold


def arrays(rows, split, width=None):
    if not rows or any(r["split"] != split for r in rows):
        raise ValueError(f"expected nonempty {split} rows")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate episode ID")
    x = np.asarray([r["features"] for r in rows], dtype=float)
    y = np.asarray([r["delta"] for r in rows], dtype=float)
    if (x.ndim != 2 or x.shape[0] != len(rows) or x.shape[1] == 0
            or (width is not None and x.shape[1] != width) or y.shape != (len(rows),)):
        raise ValueError("invalid feature or label shape")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("nonfinite data")
    return x, y


def fit(train, dev, alpha=4.0, shuffle=False):
    """Ridge fit on train, threshold selected only from dev predictions."""
    x, y = arrays(train, "train")
    vx, vy = arrays(dev, "dev", x.shape[1])
    if {r["id"] for r in train} & {r["id"] for r in dev}:
        raise ValueError("train/dev overlap")
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be positive and finite")
    if shuffle:
        y = np.random.default_rng(909).permutation(y)
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-12] = 1.0
    z = (x - mean) / scale
    intercept = float(y.mean())
    coef = np.linalg.solve(z.T @ z + alpha * np.eye(x.shape[1]), z.T @ (y - intercept))
    scores = (vx - mean) / scale @ coef + intercept
    # Fixed candidate quantiles plus the cost-neutral threshold. A threshold at
    # max score implements never; nextafter(min,-inf) implements always on dev.
    thresholds = [0.0, float(np.nextafter(scores.min(), -np.inf)), *map(float, np.quantile(scores, [0.25, .5, .75, 1]))]
    threshold = max(thresholds, key=lambda t: (float(vy[scores > t].sum()), -int((scores > t).sum()), t))
    return Gate(tuple(map(float, mean)), tuple(map(float, scale)), tuple(map(float, coef)), intercept, threshold)


def evaluate(rows, gate, null_gate, split="test", seed=909):
    arrays(rows, split, len(gate.mean))
    if len(null_gate.mean) != len(gate.mean):
        raise ValueError("incompatible control width")
    delta = [float(r["delta"]) for r in rows]
    learned = [gate.decide(r["features"]) for r in rows]
    shuffled = list(range(len(rows)))
    random.Random(seed).shuffle(shuffled)
    chosen = set(shuffled[:sum(learned)])
    decisions = {
        "never": [False] * len(rows),
        "always": [True] * len(rows),
        "heuristic": [bool(r["heuristic"]) for r in rows],
        "zero_threshold": [gate.score(r["features"]) > 0 for r in rows],
        "learned": learned, "shuffled_labels": [null_gate.decide(r["features"]) for r in rows],
        "shuffled_features": [gate.decide(rows[i]["features"]) for i in shuffled],
        "rate_matched_random": [i in chosen for i in range(len(rows))],
        "hindsight_oracle": [d > 0 for d in delta],
    }
    result = {}
    for arm, take in decisions.items():
        gains = [d * a for d, a in zip(delta, take, strict=True)]
        reg = [max(0., d) - g for d, g in zip(delta, gains, strict=True)]
        result[arm] = {"register_rate": stats.mean(take), "net_gain": stats.mean(gains),
                       "regret": stats.mean(reg), "mean_loss": stats.mean(
                           float(r["continue_loss"]) - g for r, g in zip(rows, gains, strict=True))}
    contrasts = {}
    for arm in ("never", "always", "heuristic", "shuffled_labels", "shuffled_features", "rate_matched_random"):
        difference = [d * (int(a) - int(b)) for d, a, b in zip(delta, learned, decisions[arm], strict=True)]
        rng = random.Random(seed + 1)
        draws = sorted(stats.mean(rng.choices(difference, k=len(rows))) for _ in range(2000))
        contrasts[arm] = {"net_gain_difference": stats.mean(difference), "ci95_percentile": [draws[50], draws[1949]]}
    return {"n": len(rows), "arms": result, "learned_contrasts": contrasts}
