"""Matched CPU experiments for operator selection and compute allocation."""
from __future__ import annotations

import argparse
import json
import resource
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter

import numpy as np

from datagoblin.hashing import sha256_json

from .rta03 import (
    ABSTAIN,
    CONFIRM,
    DEN,
    OPERATORS,
    PAY,
    TRAIN,
    Model,
    State,
    bellman,
    certified_stop,
    compress,
    exact_scores,
    factor_valid,
    generate,
    likelihood,
    options,
    pair_scores,
    purchase,
    run_operator,
    select,
    terminal,
)
from .rta03_export import TERMINAL, export
from .rta03_miner import Atom, Episode, Predicate, promote_round
from .rta03_verify import fractional_reference, sampled_targets, verified_actions

CHOICES = ("greedy", "pair", "full", "certified_stop")
OBJECTIVES = ("expected", "realized", "outcome")
FEATURE_CHARGE = 2
STOP_OUTCOME = ("subsequently_verified", "verification", "stop_bound")


def features(model: Model, state: State) -> tuple[float, ...]:
    total = sum(state.weights)
    positive = sum(w for w, r in zip(state.weights, model.rows, strict=True) if r.claim) / total
    candidates = options(model, state)
    modeled = [
        abs(sum(w * p * (r.claim - positive) for w, r, p in
                zip(state.weights, model.rows, likelihood(model, state.used, i), strict=True)) / (DEN * total))
        for i in candidates
    ]
    return (1., state.budget / 5, abs(positive - .5) * 2, model.penalty / 200, len(candidates) / 6,
            float(bool(state.used)), max(modeled, default=0.), sum(modeled),
            min((model.experiments[i].cost for i in candidates), default=0) / 3)


def facts(model: Model, state: State) -> tuple[Atom, ...]:
    f = features(model, state)
    facts = (
        ("hypothesis", "balanced" if f[2] < .2 else "skewed"),
        ("cost", "short_budget" if state.budget <= 2 else "long_budget"),
        ("evidence", "weak_single_association" if f[6] < .04 else "strong_single_association"),
        ("observation", "after_first_purchase" if state.used else "at_root"),
        ("assumption", "factorizable" if factor_valid(model, state) else "latent_retention"),
    )
    return tuple(("available_at_decision", node, name) for node, name in facts)


def training_states(index: int, namespace: str) -> list[tuple[Model, State]]:
    model, root, _ = generate("train", index, namespace=namespace)
    states = [(model, root)]
    for i in options(model, root):
        for y in (0, 1):
            state = purchase(model, root, i, y)
            if sum(state.weights):
                states.append((model, state))
    return states


def mine(roots: int) -> tuple[Predicate, ...]:
    episodes, receipts = [], {}
    for i in range(roots):
        for model, state in training_states(i, "predicate-mining"):
            _, receipt = verified_actions(model, state)
            context = list(facts(model, state))
            if certified_stop(model, state):
                scores = bellman(model, state)
                if select(scores) not in TERMINAL:
                    raise ValueError("stopping certificate disagrees with the independent plan verifier")
                context += [STOP_OUTCOME, ("supports", "reduction", "signature_partition")]
            context += [
                ("used", "operator", "full_bounded_search"),
                ("tested", "failed_prediction", "single_step_is_sufficient"),
            ] if select(bellman(model, state, 1)) != select(bellman(model, state)) else []
            source = receipt["state_digest"]
            episodes.append(Episode(source, tuple(context), True))
            receipts[source] = certified_stop(model, state)
    return promote_round(episodes, "certified_stop", STOP_OUTCOME, lambda e: receipts[e.source])


def fit(seed: int, count: int) -> dict[str, np.ndarray]:
    rows, labels = [], {objective: [] for objective in OBJECTIVES}
    rng = Random(seed)
    for index in range(count):
        for model, state in training_states(index, f"controller-fit/{seed}"):
            values, receipt = verified_actions(model, state)
            samples = {a: (real, out) for a, real, out in sampled_targets(model, state, values, rng)}
            chosen = [run_operator(op, model, state) for op in CHOICES]
            shallow = exact_scores(model, state, 1)
            terminal_decision = terminal(model, state.weights)[1]
            base = values[terminal_decision] / receipt["denominator"]
            # Separate readouts for validity, deeper reasoning, evidence, claim risk and row compression.
            terminal_probability = sum(w for r, w in zip(model.rows, state.weights, strict=True) if r.claim)
            auxiliary = [float(chosen[-1][1]), max(values.values()) / receipt["denominator"] - max(shallow.values()),
                         max(values.values()) / receipt["denominator"] - base,
                         min(terminal_probability, sum(state.weights) - terminal_probability) / sum(state.weights),
                         float(len(compress(model, state)[0].rows) * 2 <= len(model.rows))]
            rows.append(features(model, state))
            for j, objective in enumerate(OBJECTIVES):
                rewards = [values[action] / receipt["denominator"] if j == 0 else samples[action][j - 1]
                           for action, _ in chosen]
                labels[objective].append([*rewards, *auxiliary])
    x = np.array(rows)
    gram = x.T @ x + .04 * np.eye(x.shape[1])
    return {objective: np.linalg.solve(gram, x.T @ np.array(target)) for objective, target in labels.items()}


Policy = Callable[[Model, State], tuple[str, bool, int]]


def fixed(name: str) -> Policy:
    def choose(model: Model, state: State) -> tuple[str, bool, int]:
        action, valid = run_operator(name, model, state)
        return action, valid, OPERATORS[name].charge
    return choose


def certified_full(model: Model, state: State) -> tuple[str, bool, int]:
    terminal_action, valid, check = fixed("certified_stop")(model, state)
    if valid:
        return terminal_action, True, check
    action, valid, search = fixed("full")(model, state)
    return action, valid, check + search


def heuristic(model: Model, state: State) -> tuple[str, bool, int]:
    if certified_stop(model, state):
        return terminal(model, state.weights)[1], True, OPERATORS["certified_stop"].charge
    charge = OPERATORS["certified_stop"].charge
    if len(options(model, state)) <= 2:
        action, valid, cost = fixed("greedy")(model, state)
        return action, valid, cost + charge
    shallow = bellman(model, state, 1)
    picks = set(sorted(shallow, key=shallow.__getitem__, reverse=True)[:3])
    stop = terminal(model, state.weights)[1]
    result = pair_scores(model, state, picks - {stop})
    return select(result), True, charge + OPERATORS["greedy"].charge + OPERATORS["pair"].charge


def learned(weights: np.ndarray) -> Policy:
    def choose(model: Model, state: State) -> tuple[str, bool, int]:
        output = np.array(features(model, state)) @ weights
        scores = output[:len(CHOICES)] - np.array([OPERATORS[op].charge for op in CHOICES]) / 1000
        eligible = range(len(CHOICES)) if output[len(CHOICES)] >= .5 else range(len(CHOICES) - 1)
        op = CHOICES[max(eligible, key=scores.__getitem__)]
        action, valid, cost = fixed(op)(model, state)
        if not valid:
            action, _, fallback = fixed("pair")(model, state)
            cost += fallback
        return action, valid, cost + FEATURE_CHARGE
    return choose


def promoted(predicates: tuple[Predicate, ...]) -> Policy:
    def choose(model: Model, state: State) -> tuple[str, bool, int]:
        context = list(facts(model, state))
        for predicate in predicates:
            if predicate.applies(context):
                context.append(("available_at_decision", "verified_predicate", predicate.name))
        if len(context) > 5 and certified_stop(model, state):
            return terminal(model, state.weights)[1], True, FEATURE_CHARGE + OPERATORS["certified_stop"].charge
        action, valid, cost = fixed("full")(model, state)
        return action, valid, cost + FEATURE_CHARGE
    return choose


def evaluate(model: Model, prior: State, reality: State, policy: Policy) -> dict:
    measured = Counter()

    def walk(public: State, actual: State, mass: float) -> None:
        if not options(model, public):
            action, valid, charge = terminal(model, public.weights)[1], True, 0
            elapsed = 0.
        else:
            start = perf_counter()
            action, valid, charge = policy(model, public)
            elapsed = perf_counter() - start
            measured["wall_seconds"] += elapsed
            measured["expected_policy_wall_seconds"] += mass * elapsed
            measured["invalid"] += mass * (not valid)
            measured["decisions"] += mass
        measured["compute_charge"] += mass * charge / 1000
        true_mass = sum(actual.weights)
        if action in TERMINAL:
            if action == ABSTAIN:
                measured["abstain"] += mass
                return
            claim = int(action[-1])
            truth = sum(w for w, r in zip(actual.weights, model.rows, strict=True) if r.claim == claim) / true_mass
            conf = sum(w for w, r in zip(public.weights, model.rows, strict=True)
                       if r.claim == claim) / sum(public.weights)
            measured["claim"] += mass
            measured["false_claim"] += mass * (1 - truth)
            measured["brier_sum"] += mass * (truth * (1 - conf)**2 + (1 - truth) * conf**2)
            measured["utility"] += mass * (truth - (1 - truth) * model.penalty / PAY)
            return
        index = next(i for i in options(model, public) if model.experiments[i].name == action)
        charge = model.experiments[index].cost
        measured["acquisition_units"] += mass * charge
        measured["utility"] -= mass * charge * .06
        for outcome in (0, 1):
            next_actual = purchase(model, actual, index, outcome)
            branch = sum(next_actual.weights) / (DEN * true_mass)
            if branch:
                walk(purchase(model, public, index, outcome), next_actual, mass * branch)

    walk(prior, reality, 1.)
    measured["net"] = measured["utility"] - measured["compute_charge"]
    return dict(measured)


def paired_interval(records: dict[int, list[float]]) -> dict:
    points = [mean(values) for values in records.values()]
    rng = Random("rta03-paired-root-bootstrap")
    draws = sorted(mean(rng.choices(points, k=len(points))) for _ in range(2500))
    return {"mean": mean(points), "interval_95": [draws[62], draws[2437]], "root_clusters": len(points)}


def verify_fixtures() -> dict:
    max_delta = 0
    pairs = 0
    stop_checks = 0
    for split in ("train", "dev"):
        for index in range(18):
            model, root, _ = generate(split, index, namespace="fixtures")
            children = [purchase(model, root, i, y) for i in options(model, root) for y in (0, 1)]
            for state in [root, *(c for c in children if sum(c.weights))]:
                rs = bellman(model, state, 2)
                pair = pair_scores(model, state)
                if state.budget < 2:
                    rs = {a: v * DEN ** (2 - state.budget) for a, v in rs.items()}
                max_delta = max(max_delta, *(abs(pair[a] - rs[a]) for a in rs))
                pairs += len(rs)
                full, _ = verified_actions(model, state)
                reduced, small = compress(model, state)
                assert bellman(model, state) == bellman(reduced, small)
                if certified_stop(model, state):
                    assert max(full, key=full.__getitem__) in TERMINAL
                    stop_checks += 1
            for depth in (1, 2):
                scale = PAY * sum(root.weights) * DEN**depth
                assert fractional_reference(model, root, depth) * scale == max(bellman(model, root, depth).values())
    if max_delta:
        raise ValueError("pair equivalence failed")
    return {"pair_action_comparisons": pairs, "max_integer_difference": max_delta,
            "verified_stop_states": stop_checks, "fractional_root_checks": 72}


def execute(split: str, roots: int, fit_roots: int, namespace: str) -> dict:
    start = perf_counter()
    verification = verify_fixtures()
    predicates = mine(30)
    fits = [fit(seed, fit_roots) for seed in (17, 41, 83)]
    fit_seconds = perf_counter() - start
    rows: dict[str, list[dict]] = {}
    differences: dict[str, dict[int, list[float]]] = {}
    oracle_seconds = 0.
    for index in range(roots):
        model, state, truth = generate(split, index, namespace=namespace)
        before = perf_counter()
        values, receipt = verified_actions(model, state)
        oracle = max(values.values()) / receipt["denominator"]
        oracle_seconds += perf_counter() - before
        records = {}
        for name in ("greedy", "recursive2", "pair", "full", "compress", "factor"):
            records[name] = [evaluate(model, state, state, fixed(name))]
        records["heuristic"] = [evaluate(model, state, state, heuristic)]
        records["promoted"] = [evaluate(model, state, state, promoted(predicates))]
        for objective in OBJECTIVES:
            records[objective] = [evaluate(model, state, state, learned(f[objective])) for f in fits]
        for name, seed_rows in records.items():
            for row in seed_rows:
                row["oracle_regret"] = oracle - row.get("utility", 0.)
            rows.setdefault(name, []).extend(seed_rows)
            if name == "heuristic":
                continue
            diff = differences.setdefault(name, {})
            diff[index] = [row["net"] - records["heuristic"][0]["net"] for row in seed_rows]
        if truth != state:
            rows.setdefault("public_full_under_prior_shift", []).append(evaluate(model, state, truth, fixed("full")))
    arm_summary = {}
    for name, sample in rows.items():
        keys = set().union(*(r.keys() for r in sample))
        metrics = {key: mean(r.get(key, 0.) for r in sample) for key in sorted(keys)}
        metrics["false_claim_given_claim"] = metrics.get("false_claim", 0.) / max(metrics.get("claim", 0.), 1e-12)
        metrics["claim_brier"] = metrics.get("brier_sum", 0.) / max(metrics.get("claim", 0.), 1e-12)
        metrics["invalid_rate"] = metrics.get("invalid", 0.) / max(metrics.get("decisions", 0.), 1e-12)
        metrics["inference_tokens"] = 0
        arm_summary[name] = metrics
    return {
        "split": split, "namespace_digest": sha256_json(namespace), "roots": roots, "fit_roots_per_seed": fit_roots,
        "training_seed_count": len(fits), "verification": verification, "predicates": [asdict(p) for p in predicates],
        "metrics": arm_summary, "net_differences_vs_heuristic": {n: paired_interval(d) for n, d in differences.items()},
        "oracle_wall_seconds": oracle_seconds, "training_and_fixture_wall_seconds": fit_seconds,
        "total_wall_seconds": perf_counter() - start,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "structures": list(CONFIRM) if split == "confirm" else split,
        "fit_families": list(TRAIN), "operator_charges": {name: spec.charge for name, spec in OPERATORS.items()},
    }


def stopping_control(roots: int, namespace: str) -> dict:
    """Prospective fixed comparison after the original confirmation was closed."""
    results: dict[str, list[dict]] = {name: [] for name in ("full", "certified_full", "promoted", "pair")}
    policies = {"full": fixed("full"), "certified_full": certified_full, "promoted": promoted(mine(30)),
                "pair": fixed("pair")}
    for i in range(roots):
        model, state, _ = generate("confirm", i, namespace=namespace)
        for name, policy in policies.items():
            results[name].append(evaluate(model, state, state, policy))
    hard_stops = [
        abs(a.get("utility", 0.) - b.get("utility", 0.))
        for a, b in zip(results["full"], results["certified_full"], strict=True)
    ]
    summary = {name: {key: mean(row.get(key, 0.) for row in rows)
                      for key in ("net", "utility", "compute_charge", "expected_policy_wall_seconds")}
               for name, rows in results.items()}
    return {"roots": roots, "namespace_digest": sha256_json(namespace), "metrics": summary,
            "max_guarded_value_difference": max(hard_stops),
            "net_deltas_vs_full": {name: paired_interval({i: [row["net"] - reference["net"]]
                                  for i, (row, reference) in enumerate(zip(rows, results["full"], strict=True))})
                                  for name, rows in results.items() if name != "full"},
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify")
    run = commands.add_parser("pilot")
    run.add_argument("--split", choices=("dev", "confirm"), default="dev")
    run.add_argument("--roots", type=int, default=40)
    run.add_argument("--fit-roots", type=int, default=32)
    run.add_argument("--namespace-file", type=Path)
    followup = commands.add_parser("certified-control")
    followup.add_argument("--roots", type=int, default=96)
    followup.add_argument("--namespace-file", type=Path, required=True)
    dataset = commands.add_parser("export")
    dataset.add_argument("--out", type=Path, required=True)
    dataset.add_argument("--states", type=int, default=100000)
    args = parser.parse_args()
    if args.command == "verify":
        result = verify_fixtures()
    elif args.command == "export":
        result = export(args.out, args.states)
    elif args.command == "certified-control":
        namespace = args.namespace_file.read_text().strip()
        if not namespace or args.roots < 1:
            parser.error("require a nonempty namespace and a positive root budget")
        result = stopping_control(args.roots, namespace)
    else:
        if args.split == "confirm" and args.namespace_file is None:
            parser.error("confirmation requires a separately held namespace file")
        namespace = args.namespace_file.read_text().strip() if args.namespace_file else "development"
        if not namespace or min(args.fit_roots, args.roots) < 1:
            parser.error("require a nonempty namespace and positive root budgets")
        result = execute(args.split, args.roots, args.fit_roots, namespace)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
