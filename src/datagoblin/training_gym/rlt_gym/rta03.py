"""Finite CPU research gym with integer likelihoods and an explicit adequacy model."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from hashlib import sha256
from itertools import product
from random import Random

DEN = 20
PAY = 100
ABSTAIN, CLAIM_0, CLAIM_1 = "abstain", "claim_0", "claim_1"
TRAIN = ("independent", "shared_error", "parity2", "null", "prior_shift")
DEV = ("latent_bias", "drift", "parity3")
CONFIRM = ("batch_drift", "replication_trap", "parity_gate", "matched_null")


@dataclass(frozen=True)
class Experiment:
    name: str
    kind: str
    cost: int
    requires: str = ""


@dataclass(frozen=True)
class Row:
    claim: int
    initial: tuple[int, ...]
    later: tuple[int, ...]


@dataclass(frozen=True)
class Model:
    rows: tuple[Row, ...]
    experiments: tuple[Experiment, ...]
    penalty: int


@dataclass(frozen=True)
class State:
    weights: tuple[int, ...]
    budget: int
    used: frozenset[str] = frozenset()
    history: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True)
class Operator:
    conditions: str
    charge: int  # thousandths of a payoff unit per invocation, including checks


OPERATORS = {
    "greedy": Operator("Correct public likelihood for the current round; horizon one.", 1),
    "recursive2": Operator("Finite positive-cost acquisitions and the public joint model; horizon two.", 5),
    "pair": Operator("Independent innovations given retained latent rows and known round and availability.", 3),
    "augmented": Operator("Latent state contains every shared source of dependence in the public model.", 8),
    "factor": Operator("Each remaining test likelihood is constant within each claim class in each round.", 2),
    "compress": Operator("Merge rows with equal claim and all remaining likelihoods in every future round.", 5),
    "mdl": Operator("Only verified predicates may authorize a reduction; score measures description length.", 4),
    "full": Operator("Finite model, bounded budget, positive acquisition costs.", 9),
    "certified_stop": Operator("Remaining tests can distinguish at most the future likelihood signatures.", 1),
}


def options(model: Model, state: State) -> tuple[int, ...]:
    return tuple(i for i, e in enumerate(model.experiments)
                 if e.cost <= state.budget and e.name not in state.used
                 and (not e.requires or e.requires in state.used))


def likelihood(model: Model, used: frozenset[str], i: int) -> tuple[int, ...]:
    return tuple(row.later[i] if used else row.initial[i] for row in model.rows)


def purchase(model: Model, state: State, i: int, outcome: int) -> State:
    if i not in options(model, state) or outcome not in (0, 1):
        raise ValueError("unavailable experiment or nonbinary outcome")
    experiment = model.experiments[i]
    column = likelihood(model, state.used, i)
    weights = tuple(w * (p if outcome else DEN - p) for w, p in zip(state.weights, column, strict=True))
    return State(weights, state.budget - experiment.cost, state.used | {experiment.name},
                 (*state.history, (experiment.name, outcome)))


def terminal_mass(total: int, positive: int, penalty: int) -> tuple[int, str]:
    negative = total - positive
    scores = {ABSTAIN: 0, CLAIM_0: negative * PAY - positive * penalty, CLAIM_1: positive * PAY - negative * penalty}
    decision = select(scores)
    return scores[decision], decision


def terminal(model: Model, weights: tuple[int, ...]) -> tuple[int, str]:
    return terminal_mass(sum(weights), sum(w for w, row in zip(weights, model.rows, strict=True) if row.claim),
                         model.penalty)


def bellman(model: Model, state: State, depth: int | None = None) -> dict[str, int]:
    """Scores in units 1 / (PAY * total root weight * DEN**depth)."""
    horizon = state.budget if depth is None else min(state.budget, depth)

    @cache
    def value(weights: tuple[int, ...], budget: int, used: frozenset[str], left: int) -> int:
        return max(scores(State(weights, budget, used), left).values())

    def scores(s: State, left: int) -> dict[str, int]:
        current, stop = terminal(model, s.weights)
        scale = DEN ** left
        result = {stop: current * scale}
        if left:
            for i in options(model, s):
                experiment = model.experiments[i]
                children = (purchase(model, s, i, y) for y in (0, 1))
                result[experiment.name] = sum(value(t.weights, t.budget, t.used, left - 1) for t in children)
                result[experiment.name] -= 6 * experiment.cost * sum(s.weights) * scale
        return result

    return scores(state, horizon)


def exact_scores(model: Model, state: State, depth: int | None = None) -> dict[str, float]:
    scale = sum(state.weights) * PAY * DEN ** (state.budget if depth is None else min(state.budget, depth))
    return {action: value / scale for action, value in bellman(model, state, depth).items()}


def pair_scores(model: Model, state: State, shortlist: set[str] | None = None) -> dict[str, int]:
    """Two-stage mass kernel scaled by DEN**2, including round-specific columns and unlocks."""
    total = sum(state.weights)
    mass, stop = terminal(model, state.weights)
    result = {stop: mass * DEN**2}
    for i in options(model, state):
        first = model.experiments[i]
        if shortlist is not None and first.name not in shortlist:
            continue
        column = likelihood(model, state.used, i)
        probability = [sum(w * p for w, p in zip(state.weights, column, strict=True))]
        positive = [sum(w * p for w, p, row in zip(state.weights, column, model.rows, strict=True) if row.claim)]
        claim = sum(w for w, row in zip(state.weights, model.rows, strict=True) if row.claim)
        probability.append(total * DEN - probability[0])
        positive.append(claim * DEN - positive[0])
        later_state = State(state.weights, state.budget - first.cost, state.used | {first.name})
        best = [terminal_mass(p, c, model.penalty)[0] * DEN for p, c in zip(probability, positive, strict=True)]
        for j in options(model, later_state):
            second = likelihood(model, later_state.used, j)
            marginal = sum(w * q for w, q in zip(state.weights, second, strict=True)) * DEN
            marginal_claim = sum(w * q for w, q, row in zip(state.weights, second, model.rows, strict=True)
                                 if row.claim) * DEN
            joint = sum(w * p * q for w, p, q in zip(state.weights, column, second, strict=True))
            joint_claim = sum(w * p * q for w, p, q, row in
                              zip(state.weights, column, second, model.rows, strict=True) if row.claim)
            for e, p1, c1 in ((0, joint, joint_claim), (1, marginal - joint, marginal_claim - joint_claim)):
                p, c = probability[e] * DEN, positive[e] * DEN
                utility = terminal_mass(p1, c1, model.penalty)[0]
                utility += terminal_mass(p - p1, c - c1, model.penalty)[0]
                utility -= 6 * model.experiments[j].cost * p
                best[e] = max(best[e], utility)
        result[first.name] = sum(best) - 6 * first.cost * total * DEN**2
    return result


def compress(model: Model, state: State) -> tuple[Model, State]:
    """Merge future-predictively equivalent rows, including for unlocked tests."""
    remaining = tuple(i for i, e in enumerate(model.experiments) if e.name not in state.used)
    groups: dict[tuple, tuple[Row, int]] = {}
    for row, weight in zip(model.rows, state.weights, strict=True):
        if weight:
            signature = (row.claim, *(row.initial[i] for i in remaining if not state.used),
                         *(row.later[i] for i in remaining))
            representative, mass = groups.get(signature, (row, 0))
            groups[signature] = representative, mass + weight
    reduced = Model(tuple(row for row, _ in groups.values()), model.experiments, model.penalty)
    return reduced, State(tuple(w for _, w in groups.values()), state.budget, state.used, state.history)


def factor_valid(model: Model, state: State) -> bool:
    reduced, _ = compress(model, state)
    return len(reduced.rows) == len({row.claim for row in reduced.rows})


def certified_stop(model: Model, state: State) -> bool:
    """Perfect signature information upper bounds any nonempty experiment policy."""
    available = options(model, state)
    if not available:
        return True
    groups: dict[tuple, list[int]] = {}
    remaining = tuple(i for i, e in enumerate(model.experiments)
                      if e.name not in state.used and e.cost <= state.budget)
    for row, w in zip(model.rows, state.weights, strict=True):
        signature = (*(row.initial[i] for i in remaining if not state.used), *(row.later[i] for i in remaining))
        groups.setdefault(signature, [0, 0])[row.claim] += w
    bound = sum(terminal_mass(a + b, b, model.penalty)[0] for a, b in groups.values())
    cheapest = min(model.experiments[i].cost for i in available)
    return bound - 6 * cheapest * sum(state.weights) <= terminal(model, state.weights)[0]


def select(scores: dict[str, int]) -> str:
    # Terminal is inserted first, so ties favor stopping.
    return max(scores, key=scores.__getitem__)


def run_operator(name: str, model: Model, state: State, *, predicate_applies: bool = False) -> tuple[str, bool]:
    """Return the proposed physical action and whether the requested certificate was valid."""
    if name == "certified_stop":
        return terminal(model, state.weights)[1], certified_stop(model, state)
    if name == "factor" and not factor_valid(model, state):
        return select(bellman(model, state, 1)), False
    if name in ("factor", "compress"):
        model, state = compress(model, state)
    if name == "pair":
        return select(pair_scores(model, state)), True
    if name == "mdl":
        if predicate_applies and certified_stop(model, state):
            return terminal(model, state.weights)[1], True
        return select(bellman(model, state)), True
    depth = {"greedy": 1, "recursive2": 2, "factor": 2, "augmented": None, "compress": 2, "full": None}[name]
    return select(bellman(model, state, depth)), True


def generate(split: str, index: int, family: str | None = None, *, namespace: str = "") -> tuple[Model, State, State]:
    """Return public model, public prior and private stress-test prior on the same support."""
    families = {"train": TRAIN, "dev": DEV, "confirm": CONFIRM}[split]
    family = family or families[index % len(families)]
    if family not in families or index < 0:
        raise ValueError("root belongs to a different structural split")
    rng = Random(int.from_bytes(sha256(f"rta03-v1/{split}/{namespace}/{family}/{index}".encode()).digest(), "big"))
    experiments = [
        Experiment("screen", "acquisition", 1), Experiment("replicate", "replication", 1),
        Experiment("calibrate", "diagnostic", rng.choice((2, 3))), Experiment("search", "search", 1),
        Experiment("followup", "acquisition", 1, "search"), Experiment("alternate", "acquisition", 1),
    ]
    rng.shuffle(experiments)
    error = rng.choice((1, 2, 3))
    rows, prior, stress = [], [], []
    original = ("screen", "replicate", "calibrate", "search", "followup", "alternate")

    def column(bits: list[int]) -> tuple[int, ...]:
        return tuple(DEN if e.kind == "search" else (DEN - error if bits[original.index(e.name)] else error)
                     for e in experiments)

    for x, y, z, error_bit in product((0, 1), repeat=4):
        claim = x
        codes = [x, x, error_bit, 1, x, x]
        shifted = codes
        if family in ("shared_error", "latent_bias", "replication_trap", "drift", "batch_drift"):
            codes = [x ^ error_bit, x ^ error_bit, error_bit, 1, x, x ^ y]
            if family in ("latent_bias", "replication_trap"):
                codes[1] = x ^ y
            shifted = [*codes]
            if family in ("drift", "batch_drift"):
                shifted[0] ^= 1
                shifted[1] ^= error_bit if family == "batch_drift" else 1
        if family == "batch_drift":
            # z indexes nominal versus shifted batch models, hidden until evidence is purchased.
            codes = [x ^ (error_bit * z), x ^ (error_bit * z), z, 1, x, x ^ y]
            shifted = [codes[0] ^ z, codes[1] ^ (error_bit * z), *codes[2:]]
        if family in ("parity2", "parity3", "parity_gate"):
            claim = x ^ y ^ (z if family != "parity2" else 0)
            codes = [x, x, error_bit, 1, z if family != "parity2" else y, y]
            if family == "parity_gate":
                codes[1] = x ^ error_bit
                codes[5] = y ^ error_bit
            shifted = codes
        if family in ("null", "matched_null"):
            claim = z
            codes = [x, x, error_bit, 1, y, x ^ y]
            shifted = codes
        if family == "matched_null":
            codes = [x ^ y, y, error_bit, 1, x, x ^ error_bit]
            shifted = [y ^ error_bit, y, error_bit, 1, x ^ y, x ^ error_bit]
        rows.append(Row(claim, column(codes), column(shifted)))
        weights = (rng.choice((4, 5, 6)) if error_bit == 0 else rng.choice((2, 3)))
        if family in ("parity2", "parity3", "parity_gate", "null", "matched_null"):
            weights = 3 if error_bit == 0 else 1
        if family == "prior_shift":
            weights *= 4 if claim == 1 else 1
        prior.append(weights)
        stress.append(weights * (12 if claim == 0 else 1) if family == "prior_shift" else
                      weights * (3 if z == 1 else 1) if family == "batch_drift" else weights)
    budget = rng.choice((3, 4, 5))
    model = Model(tuple(rows), tuple(experiments), rng.choice((120, 150, 180, 210)))
    return model, State(tuple(prior), budget), State(tuple(stress), budget)
