"""DG-MESH-01: offline CPU fixture, not a checkpoint benchmark."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


@dataclass(frozen=True)
class Root:
    seed: int
    family: int
    x: Array
    feasible: NDArray[np.bool_]
    utility: Array


def make_root(seed: int, family: int) -> Root:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(32, 5, 8, 4))
    feasible = rng.random((32, 5)) > 0.2
    feasible[:, :2] = True
    # Exact fixture utilities. They are never passed into the scoring encoders.
    long = x[:, :, 0, 0] * x[:, :, -1, 1]
    local = (x[:, :, :-1, 2] * x[:, :, 1:, 3]).mean(axis=2)
    unary = x[:, :, :, 0].mean(axis=2)
    utility = (long, 3 * local, long + 3 * local + unary)[family]
    return Root(seed, family, x, feasible, utility)


def roots(split: str, n: int) -> list[Root]:
    offset = {"train": 10000, "dev": 20000, "test": 30000}[split]
    return [make_root(offset + 1000 * f + i, f) for f in range(3) for i in range(n)]


class Proxy:
    """Fixed random encoder plus fitted ridge head; distinct mixing operators."""

    def __init__(self, kind: str, seed: int):
        self.kind = kind
        rng = np.random.default_rng(seed)
        self.w = rng.normal(size=(4, 16)) / 2
        self.r = rng.normal(size=(16, 16)) / 4
        self.conv = rng.normal(size=(12, 16)) / np.sqrt(12)
        self.head: Array | None = None

    def features(self, x: Array, family: int) -> Array:
        if self.kind == "recurrent":
            h = np.zeros((*x.shape[:2], 16))
            states = []
            for t in range(x.shape[2]):
                h = np.tanh(x[:, :, t] @ self.w + h @ self.r)
                states.append(h)
            summary = np.concatenate((h, np.mean(states, axis=0)), axis=-1)
        elif self.kind == "convolution":
            patches = np.concatenate((x[:, :, :-2], x[:, :, 1:-1], x[:, :, 2:]), axis=-1)
            h = np.tanh(patches @ self.conv)
            summary = np.concatenate((h.mean(axis=2), h.max(axis=2)), axis=-1)
        else:
            raise ValueError(self.kind)
        family_code = np.eye(3)[family]
        # Family-specific heads in a common feature layout. No action position input.
        base = np.concatenate((np.ones((*x.shape[:2], 1)), summary), axis=-1)
        return (base[..., None, :] * family_code[:, None]).reshape(*x.shape[:2], -1)

    def fit(self, train: list[Root]) -> None:
        f = np.concatenate([self.features(r.x, r.family)[r.feasible] for r in train])
        y = np.concatenate([r.utility[r.feasible] for r in train])
        self.head = np.linalg.solve(f.T @ f + 0.1 * np.eye(f.shape[1]), f.T @ y)

    def score(self, x: Array, family: int) -> Array:
        if self.head is None:
            raise RuntimeError("fit first")
        return self.features(x, family) @ self.head


def choose(scores: Array, feasible: NDArray[np.bool_]) -> NDArray[np.int64]:
    if not feasible.any(axis=1).all():
        raise ValueError("empty feasible menu")
    return np.argmax(np.where(feasible, scores, -np.inf), axis=1)


def regret(root: Root, decision: NDArray[np.int64]) -> Array:
    rows = np.arange(len(decision))
    if not root.feasible[rows, decision].all():
        raise ValueError("infeasible decision")
    high = np.where(root.feasible, root.utility, -np.inf).max(axis=1)
    low = np.where(root.feasible, root.utility, np.inf).min(axis=1)
    return (high - root.utility[rows, decision]) / np.maximum(high - low, 1e-12)


ARMS = {
    "dg": (0,),
    "liquid": (2,),
    "dg_dg": (0, 1),
    "liquid_liquid": (2, 3),
    "dyad": (0, 2),
}


def evaluate(models: list[Proxy], data: list[Root]) -> tuple[dict[str, Array], dict[str, float]]:
    result: dict[str, Array] = {}
    cpu: dict[str, float] = {}
    for name, indices in ARMS.items():
        start = time.process_time()
        values = []
        for root in data:
            scores = np.mean([models[i].score(root.x, root.family) for i in indices], axis=0)
            values.append(regret(root, choose(scores, root.feasible)))
        cpu[name] = time.process_time() - start
        result[name] = np.stack(values)
    return result, cpu


def campaign() -> dict[str, object]:
    train, dev, test = roots("train", 12), roots("dev", 8), roots("test", 16)
    models = [Proxy("recurrent", 11), Proxy("recurrent", 12),
              Proxy("convolution", 21), Proxy("convolution", 22)]
    for model in models:
        model.fit(train)
    dev_result, _ = evaluate(models, dev)
    # Select comparison solely on development roots, before reading test outcomes.
    control = min(("dg_dg", "liquid_liquid"), key=lambda a: float(dev_result[a].mean()))
    result, cpu = evaluate(models, test)
    a, b = result["dg"] > 1e-12, result["liquid"] > 1e-12
    delta = (result[control] - result["dyad"]).mean(axis=1)
    rng = np.random.default_rng(91)
    # Stratified root bootstrap: resample independently within each family.
    draws = np.concatenate([rng.integers(f * 16, (f + 1) * 16, (2000, 16)) for f in range(3)], axis=1)
    ci = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
    return {
        "evidence": "synthetic_random_feature_proxies_only",
        "test_roots": len(test),
        "test_menus": len(test) * 32,
        "selected_control": control,
        "regret": {k: float(v.mean()) for k, v in result.items()},
        "accuracy": {k: float((v <= 1e-12).mean()) for k, v in result.items()},
        "regret_by_family": {k: [float(v[f*16:(f+1)*16].mean()) for f in range(3)] for k, v in result.items()},
        "scorer_calls_per_menu": {k: len(v) for k, v in ARMS.items()},
        "cpu_seconds": cpu,
        "joint_error": float((a & b).mean()),
        "disagreement": float((a != b).mean()),
        "dg_error_liquid_correct": float((a & ~b).mean()),
        "liquid_error_dg_correct": float((b & ~a).mean()),
        "oracle_selector_regret_lower_bound": float(np.minimum(result["dg"], result["liquid"]).mean()),
        "paired_regret_gain": float(delta.mean()),
        "root_bootstrap_95": ci.tolist(),
        "promotion_authorized": False,
    }


if __name__ == "__main__":
    print(json.dumps(campaign(), indent=2, sort_keys=True))
