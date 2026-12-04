"""Independent trajectory verifier for the finite RTA-03 decision table."""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import asdict
from fractions import Fraction
from functools import cache
from itertools import product

from datagoblin.hashing import sha256_json

from .rta03 import ABSTAIN, CLAIM_0, CLAIM_1, DEN, PAY, Experiment, Model, Row, State, bellman


def public_packet(model: Model, state: State) -> dict:
    reduced = sorted(zip(model.rows, state.weights, strict=True),
                     key=lambda item: (item[0].claim, item[0].initial, item[0].later, item[1]))
    return {
        "schema_version": "rta03.public.v1", "denominator": DEN, "reward": PAY, "penalty": model.penalty,
        "experiments": [asdict(e) for e in model.experiments],
        "rows": [[r.claim, r.initial, r.later, w] for r, w in reduced],
        "budget": state.budget, "history": state.history,
    }


def unpack_public(packet: dict) -> tuple[Model, State]:
    if packet.get("schema_version") != "rta03.public.v1" or packet.get("denominator") != DEN:
        raise ValueError("unexpected RTA-03 packet schema")
    model = Model(tuple(Row(c, tuple(a), tuple(b)) for c, a, b, _ in packet["rows"]),
                  tuple(Experiment(**e) for e in packet["experiments"]), packet["penalty"])
    history = tuple((name, outcome) for name, outcome in packet["history"])
    return model, State(tuple(row[-1] for row in packet["rows"]), packet["budget"],
                        frozenset(name for name, _ in history), history)


def reference(model: Model, root: State, depth: int | None = None) -> dict[str, int]:
    """Enumerate outcomes and score complete contingent plans on the root mass scale."""
    horizon = root.budget if depth is None else min(depth, root.budget)
    experiments = model.experiments

    @cache
    def recurse(weights: tuple[int, ...], bought: frozenset[str], budget: int, left: int) -> dict[str, int]:
        total = sum(weights)
        negative = sum(weights[k] for k in range(len(weights)) if model.rows[k].claim == 0)
        positive = total - negative
        padding = DEN**left
        actions = {
            ABSTAIN: 0,
            CLAIM_0: padding * (PAY * negative - model.penalty * positive),
            CLAIM_1: padding * (PAY * positive - model.penalty * negative),
        }
        if left and total:
            for i, experiment in enumerate(experiments):
                if experiment.name in bought or experiment.cost > budget:
                    continue
                if experiment.requires and experiment.requires not in bought:
                    continue
                future = [[], []]
                for k, row in enumerate(model.rows):
                    chance = row.later[i] if bought else row.initial[i]
                    future[0].append(weights[k] * (DEN - chance))
                    future[1].append(weights[k] * chance)
                reward = -6 * experiment.cost * total * padding
                for branch in future:
                    reward += max(recurse(tuple(branch), bought | {experiment.name},
                                          budget - experiment.cost, left - 1).values())
                actions[experiment.name] = reward
        return actions

    return recurse(root.weights, root.used, root.budget, horizon)


def verified_actions(model: Model, state: State) -> tuple[dict[str, int], dict]:
    scores = reference(model, state)
    primary = bellman(model, state)
    terminal = max(scores[a] for a in (ABSTAIN, CLAIM_0, CLAIM_1))
    checked = {a: terminal if a in (ABSTAIN, CLAIM_0, CLAIM_1) else scores[a] for a in primary}
    if primary != checked:
        raise ValueError(f"independent verifier disagreement: {primary!r} vs {checked!r}")
    return scores, {"passed": True, "code": "integer_contingent_plan_replay",
                    "candidate_digest": sha256_json(scores), "state_digest": sha256_json(public_packet(model, state)),
                    "denominator": sum(state.weights) * DEN**state.budget * PAY}


def fractional_reference(model: Model, state: State, depth: int) -> Fraction:
    """Small independent check integrating each latent row along a full path."""
    def evaluate(path: tuple[tuple[str, int], ...], money: int) -> Fraction:
        mass = [Fraction(w, sum(state.weights)) for w in state.weights]
        used = {name for name, _ in path} | state.used
        for k, (name, outcome) in enumerate(path):
            i = next(i for i, experiment in enumerate(model.experiments) if experiment.name == name)
            for j, row in enumerate(model.rows):
                p = (row.later if state.used or k else row.initial)[i]
                mass[j] *= Fraction(p if outcome else DEN - p, DEN)
        positive = sum(p for p, row in zip(mass, model.rows, strict=True) if row.claim)
        negative = sum(mass) - positive
        result = max(0, PAY * positive - model.penalty * negative, PAY * negative - model.penalty * positive)
        if len(path) < depth and sum(mass):
            for e in model.experiments:
                if e.cost <= money and e.name not in used and (not e.requires or e.requires in used):
                    utility = sum(evaluate((*path, (e.name, y)), money - e.cost) for y in (0, 1))
                    result = max(result, utility - 6 * e.cost * sum(mass))
        return Fraction(result)

    return evaluate((), state.budget) / PAY


def sampled_targets(model: Model, state: State, scores: dict[str, int], rng) -> Iterator[tuple[str, float, float]]:
    """Common latent and common experiment coins, with independently scored continuation."""
    latent = rng.choices(range(len(state.weights)), weights=state.weights, k=1)[0]
    coins = {e.name: rng.randrange(DEN) for e in model.experiments}
    root_claim = model.rows[latent].claim
    for first in scores:
        s, a, paid = state, first, 0
        while a not in (ABSTAIN, CLAIM_0, CLAIM_1):
            i = next(i for i, e in enumerate(model.experiments) if e.name == a)
            exp = model.experiments[i]
            ps = tuple((r.later if s.used else r.initial)[i] for r in model.rows)
            outcome = int(coins[a] < ps[latent])
            next_weights = tuple(w * (p if outcome else DEN - p) for w, p in zip(s.weights, ps, strict=True))
            paid += 6 * exp.cost
            s = State(next_weights, s.budget - exp.cost, s.used | {a})
            continuation = reference(model, s)
            a = max(continuation, key=continuation.__getitem__)
        outcome_reward = 0 if a == ABSTAIN else (PAY if a == f"claim_{root_claim}" else -model.penalty)
        yield first, (outcome_reward - paid) / PAY, outcome_reward / PAY


def parity_counts(order: int, observed: tuple[int, ...], target: int) -> tuple[int, int]:
    """Compare joint prefix/target counts under parity and a matched fair null."""
    bits = tuple(product((0, 1), repeat=order))
    parity = 2 * sum(row[:len(observed)] == observed and sum(row) % 2 == target for row in bits)
    null = sum(row[:len(observed)] == observed and label == target for row in bits for label in (0, 1))
    return parity, null
