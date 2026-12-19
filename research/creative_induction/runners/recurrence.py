"""Offline, weight-tied attention router over matched CI-13 action receipts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic

import autograd.numpy as np
from autograd import grad

from datagoblin.creative_induction.benchmark import REGIMES
from datagoblin.creative_induction.distill import load_shard
from datagoblin.creative_induction.worlds import SPECS
from datagoblin.hashing import sha256_file, sha256_json

LOOP_ACTIONS = ("CONTINUE_INTERNAL_REASONING", "SEEK_EVIDENCE", "EXPAND_HYPOTHESIS_SPACE",
                "CHANGE_REPRESENTATION", "DESIGN_EXPERIMENT", "INVENT_OPERATOR", "VERIFY", "HALT")
ROUTES = ("flat", "semantic", "compression", "classical", "beam")
# Evidence acquisition and experiment design have no matched live branch in CI-13 smoke.
ACTION_MAP = ("CONTINUE_INTERNAL_REASONING", "CHANGE_REPRESENTATION", "INVENT_OPERATOR",
              "CONTINUE_INTERNAL_REASONING", "EXPAND_HYPOTHESIS_SPACE")


def encode(row):
    observation = row["public"]
    prices = REGIMES[row["regime"]]
    source = list(SPECS).index(row["domain"])
    features = np.zeros((7, 17))
    features[:, source] = 1
    features[:, 7:12] = [len(observation["primitives"]) / 4, len(row["observations"]) / 32,
                         *[p / 16 for p in prices["prices"]]]
    features[0, 12] = 1
    for index, (sample, value) in enumerate(row["observations"][:6], 1):
        features[index, 13:13 + len(sample)] = np.log1p(sample) / 5
        features[index, 16] = np.log1p(value) / 5
    mask = np.arange(7) <= min(6, len(row["observations"]))
    return features, mask


def data(run):
    train_states = {
        sha256_json([row["input"]["research_state"], row["input"]["observations"]])
        for row in load_shard(run / "train-only", "research_action_sft")
    }
    train, evaluation = [], []
    for path in sorted((run / "checkpoints").glob("*.json")):
        rows = json.loads(path.read_text(encoding="utf-8"))["payload"]
        if not isinstance(rows, list) or not rows:
            continue
        by_arm = {r["arm"]: r for r in rows}
        row = by_arm["flat"]
        state = sha256_json([row["public"], row["observations"]])
        if row["split"] == "train" and state not in train_states:
            continue
        arms = [by_arm[key] for key in ROUTES]
        sample = (encode(row), arms)
        (train if row["split"] == "train" else evaluation).append(sample)
    if not train or not evaluation:
        raise ValueError("need split-checked train and evaluation receipts")
    return train, evaluation


def _softmax(scores):
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    logits = np.exp(scores)
    return logits / np.sum(logits, axis=-1, keepdims=True)


def model(weights, x, mask):
    h = np.tanh(x @ weights["input"])
    states = []
    for _ in range(4):
        queries, keys = h @ weights["query"], h @ weights["key"]
        scores = queries @ np.swapaxes(keys, 1, 2) / np.sqrt(h.shape[-1])
        attention = _softmax(scores - 1e5 * (~mask[:, None, :]))
        h = np.tanh(h + (attention @ (h @ weights["value"])) @ weights["mix"])
        h = np.tanh(h + np.tanh(h @ weights["ff1"]) @ weights["ff2"])
        states.append(h[:, 0, :])
    return states


def train_model(seed, x, mask, labels, updates):
    rng = np.random.default_rng(seed)
    shape = {"input": (17, 12), "query": (12, 12), "key": (12, 12), "value": (12, 12),
             "mix": (12, 12), "ff1": (12, 12), "ff2": (12, 12), "out": (12, len(ROUTES))}
    weights = {name: rng.standard_normal(dim) / np.sqrt(dim[0]) for name, dim in shape.items()}
    target = np.eye(len(ROUTES))[labels]

    def loss(w):
        state = model(w, x, mask)[-1]
        return -np.mean(np.sum(target * np.log(_softmax(state @ w["out"]) + 1e-8), axis=1))

    derivative = grad(loss)
    for _ in range(updates):
        gradients = derivative(weights)
        weights = {name: value - 0.07 * gradients[name] for name, value in weights.items()}
    return weights, float(loss(weights))


def _arrays(data):
    return np.stack([x for (x, _), _ in data]), np.stack([mask for (_, mask), _ in data])


def _choice(arms):
    return max(range(len(arms)), key=lambda i: (arms[i]["exact"], -arms[i]["costs"]["unit_cost"], -i))


def _scores(indices, depths, samples):
    selected = [arms[i] for i, (_, arms) in zip(indices, samples, strict=True)]
    return {"exact": sum(r["exact"] for r in selected),
            "work": sum(r["costs"]["unit_cost"] for r in selected),
            "world_regime_pairs": len(selected), "total_attention_loops": int(np.sum(depths))}


def measure(train, evaluation, seed, updates):
    x, mask = _arrays(train)
    y, other_mask = _arrays(evaluation)
    labels = np.array([_choice(arms) for _, arms in train])
    weights, loss = train_model(seed, x, mask, labels, updates)
    states = model(weights, y, other_mask)
    probabilities = np.stack([_softmax(state @ weights["out"]) for state in states])
    final = np.argmax(probabilities[-1], axis=1)
    first = np.argmax(probabilities[0], axis=1)
    confident = np.max(probabilities, axis=2) >= 0.70
    depths = np.where(np.any(confident, axis=0), np.argmax(confident, axis=0) + 1, 4)
    adaptive = np.argmax(probabilities[depths - 1, np.arange(len(y))], axis=1)

    train_states = model(weights, x, mask)
    early_labels = np.argmax(train_states[0] @ weights["out"], axis=1)
    trained_gain = np.array([int(arms[gold]["exact"] > arms[early]["exact"])
                             for (_, arms), gold, early in zip(train, labels, early_labels, strict=True)])
    features = train_states[0]
    mean = np.mean(features, axis=0)
    centered = features - mean
    direction = np.linalg.solve(centered.T @ centered + np.eye(centered.shape[1]), centered.T @ trained_gain)
    predictions = np.clip((states[0] - mean) @ direction + np.mean(trained_gain), 0, 1)
    eval_gain = np.array([int(arms[_choice(arms)]["exact"] > arms[route]["exact"])
                          for (_, arms), route in zip(evaluation, first, strict=True)])
    unit = direction / max(np.linalg.norm(direction), 1e-10)
    final_state = states[-1]
    ablated = final_state - ((final_state @ unit)[:, None] * unit)
    routed = np.argmax(ablated @ weights["out"], axis=1)
    fixed = np.zeros(len(y), dtype=int)
    return {"seed": seed, "updates": updates, "loss": loss,
            "fixed_action_depth_4": _scores(fixed, np.full(len(y), 4), evaluation),
            "fixed_routed_depth_1": _scores(first, np.ones(len(y)), evaluation),
            "external_routing_depth_4": _scores(final, np.full(len(y), 4), evaluation),
            "adaptive_halting": _scores(adaptive, depths, evaluation),
            "gain_probe_mse": float(np.mean((predictions - eval_gain) ** 2)),
            "gain_prevalence_mse": float(np.mean((np.mean(trained_gain) - eval_gain) ** 2)),
            "readout_ablation_action_changes": int(np.sum(final != routed)),
            "ablated_routing": _scores(routed, np.full(len(y), 4), evaluation)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    started = monotonic()
    train, evaluation = data(args.run)
    measurements = [measure(train, evaluation, seed, 30) for seed in (13, 29, 47, 67, 89)]
    result = {"protocol": "ci13-offline-router-v1", "source_manifest_sha256": sha256_file(args.run / "manifest.json"),
              "train_states": len(train), "evaluation_states": len(evaluation), "measurements": measurements,
              "loop_action_contract": LOOP_ACTIONS, "measured_routes": dict(zip(ROUTES, ACTION_MAP, strict=True)),
              "wall_seconds": monotonic() - started}
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
