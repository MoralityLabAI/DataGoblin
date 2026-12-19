"""PT-00 exact finite research critic and all-action quotient audit (CPU only)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import deque
from fractions import Fraction
from pathlib import Path

from .research_campaign import case, reference
from .research_world import DENOMINATOR, TERMINAL, Game, State

SCHEMA = "dg.posttrain.critic.v1"
SOURCE = "cce1e070fad5b1e83e1e6bd01a6cc1a98e533087"
SPLITS = (("train", "train", 20261128011), ("calibration", "calibration", 20261128012),
          ("public_eval", "ood_test", 20261128013))
PRESENTATIONS = 4


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("ascii")).hexdigest()


def ratio(value):
    return f"{value.numerator}/{value.denominator}"


def quotient_key(game, state):
    """Per-root sufficient state for the declared predictive model, not a tape replay."""
    masses = game.masses(state)
    divisor = math.gcd(*masses)
    require(divisor > 0, "unreachable zero-mass state")
    return state.credits, state.turns, tuple(mass // divisor for mass in masses)


def closure(game):
    """Enumerate raw reachable public histories, including off-policy branches."""
    todo = deque([game.initial])
    seen = {game.initial}
    while todo:
        state = todo.popleft()
        yield state
        masses = game.masses(state)
        for action in game.legal(state):
            if action in TERMINAL:
                continue
            for bit in (0, 1):
                if not sum(game.observe(masses, action, bit)):
                    continue
                child = game.after(state, action, bit)
                if child not in seen:
                    seen.add(child)
                    todo.append(child)


def native_values(game, state):
    """Use the existing integer solver before its float serialization boundary."""
    masses = game.masses(state)
    scale = sum(masses) * DENOMINATOR ** (state.turns - 1)
    require(scale > 0, "zero mass")
    return {
        name: Fraction(value, scale)
        for name, value in game._solve(masses, state.credits, state.turns, state.turns, False)
    }


def signature(game, state, key):
    """Full legal-action kernel: reward, cost, false publication and successor law."""
    masses = game.masses(state)
    total = sum(masses)
    correct, wrong = game.rewards(state.turns)
    result = {}
    for action in game.legal(state):
        if action == "abstain":
            result[action] = ("terminal", ((Fraction(1), 0, False),))
        elif action in TERMINAL:
            mode = int(action.split(":")[1])
            p = Fraction(masses[mode], total)
            result[action] = ("terminal", tuple(
                (prob, reward, false)
                for prob, reward, false in ((p, correct, False), (1 - p, wrong, True))
                if prob
            ))
        else:
            children = {}
            for bit in (0, 1):
                weights = game.observe(masses, action, bit)
                prob = Fraction(sum(weights), total * DENOMINATOR)
                if prob:
                    child = game.after(state, action, bit)
                    k = key(game, child)
                    children[k] = children.get(k, Fraction(0)) + prob
            require(sum(children.values()) == 1, "transition mass mismatch")
            cost = game.experiments[action]["cost"]
            result[action] = ("experiment", -cost, cost, frozenset(children.items()))
    return result


def audit_game(game, key=quotient_key):
    """Check exact native/reference equality and local congruence on the full closure."""
    classes = {}
    rows = []
    action_checks = 0
    for state in closure(game):
        native = native_values(game, state)
        independent = reference(game, state, game.masses(state), state.turns)
        require(native == independent, "native / rational reference mismatch")
        require(set(native) == set(game.legal(state)), "legal mask mismatch")
        k = key(game, state)
        kernel = signature(game, state, key)
        if k in classes:
            require(classes[k] == (kernel, native), "quotient congruence failure")
        else:
            classes[k] = (kernel, native)
        rows.append((state, k, native))
        action_checks += len(native)
    return rows, {
        "raw_states": len(rows), "quotient_classes": len(classes),
        "merged_states": len(rows) - len(classes), "action_checks": action_checks,
    }


def packet(task, root_id, split, state, values):
    public = {
        "schema": SCHEMA, "root_id": root_id, "split": split,
        "task": task["public"], "history": [list(event) for event in state.history],
        "credits": state.credits, "turns": state.turns, "actions": list(values),
    }
    public["state_id"] = digest(public)
    return public


def label(public, key, values):
    optimum = max(values.values())
    return {
        "schema": SCHEMA, "root_id": public["root_id"], "state_id": public["state_id"],
        "public_sha256": digest(public),
        "quotient_id": digest([public["root_id"], key]),
        "v_star": ratio(optimum),
        "q_star": {action: ratio(value) for action, value in values.items()},
        "regret": {action: ratio(optimum - value) for action, value in values.items()},
        "optimal_actions": [action for action, value in values.items() if value == optimum],
        "custody": "evaluator_only", "training_admission": False,
    }


def collect(counts=(48, 16, 32)):
    require(len(counts) == len(SPLITS), "wrong split roster")
    require(all(type(n) is int and 1 <= n <= 256 for n in counts), "invalid split size")
    seen = set()
    outputs = {}
    summaries = []
    for (split, source_split, seed), count in zip(SPLITS, counts, strict=True):
        public_rows, referee_rows = [], []
        totals = {"raw_states": 0, "quotient_classes": 0, "merged_states": 0, "action_checks": 0}
        roots = []
        for ordinal in range(count):
            depth = (0, 1, 2, 4)[ordinal % 4]
            task, _ = case(source_split, depth, ordinal, seed, None)
            root_id = digest(task["public"])
            require(root_id not in seen, "duplicate public content across root roster")
            seen.add(root_id)
            roots.append(root_id)
            game = Game(task["public"])
            try:
                rows, audit = audit_game(game)
                for field, value in audit.items():
                    totals[field] += value
                chosen = set()
                for state, k, values in rows:
                    if k in chosen:
                        continue
                    chosen.add(k)
                    public = packet(task, root_id, split, state, values)
                    public_rows.append(public)
                    referee_rows.append(label(public, k, values))
                    if len(chosen) == PRESENTATIONS:
                        break
            finally:
                game._solve.cache_clear()
        outputs[split] = (public_rows, referee_rows)
        summaries.append({
            "split": split, "roots": len(roots), "root_ids": roots,
            "rows": len(public_rows), "source_split": source_split, "seed": seed,
            "public_sha256": digest(public_rows), "referee_sha256": digest(referee_rows),
            **totals,
        })
    manifest = {
        "schema": SCHEMA, "source_revision": SOURCE, "splits": summaries,
        "training_admission": False, "sealed_test": False, "max_presentations_per_root": PRESENTATIONS,
        "scope": "public synthetic development; exact-content split audit, no near-duplicate or family holdout claim",
        "quotient_scope": "within root, all legal actions under predictive IID-per-mode model; not a fixed tape",
    }
    manifest["manifest_sha256"] = digest(manifest)
    return outputs, manifest


def export(out, counts=(48, 16, 32)):
    out = Path(out)
    require(not out.exists(), "output already exists")
    outputs, manifest = collect(counts)
    for lane in ("public", "referee"):
        (out / lane).mkdir(parents=True, exist_ok=False)
    for split, pair in outputs.items():
        for lane, rows in zip(("public", "referee"), pair, strict=True):
            with (out / lane / f"{split}.jsonl").open("x", encoding="utf-8") as stream:
                for row in rows:
                    stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train", type=int, default=48)
    parser.add_argument("--calibration", type=int, default=16)
    parser.add_argument("--public-eval", type=int, default=32)
    args = parser.parse_args()
    print(json.dumps(export(args.out, (args.train, args.calibration, args.public_eval)), sort_keys=True))


if __name__ == "__main__":
    main()
