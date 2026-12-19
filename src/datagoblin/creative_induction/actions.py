"""A replayable research-action boundary with vector-valued outcomes."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum

from datagoblin.hashing import sha256_json


class Action(str, Enum):
    SEEK_SOURCE = "SEEK_SOURCE"
    TRACE_PROVENANCE = "TRACE_PROVENANCE"
    PROPOSE_HYPOTHESIS = "PROPOSE_HYPOTHESIS"
    CHALLENGE_HYPOTHESIS = "CHALLENGE_HYPOTHESIS"
    CREATE_EVAL = "CREATE_EVAL"
    MUTATE_EVAL = "MUTATE_EVAL"
    CREATE_GENERATOR = "CREATE_GENERATOR"
    INVENT_STRATEGY = "INVENT_STRATEGY"
    COMPOSE_OPERATORS = "COMPOSE_OPERATORS"
    INDUCE_ABSTRACTION = "INDUCE_ABSTRACTION"
    CHANGE_REPRESENTATION = "CHANGE_REPRESENTATION"
    RUN_EXPERIMENT = "RUN_EXPERIMENT"
    REQUEST_VERIFICATION = "REQUEST_VERIFICATION"
    REPAIR_ABSTRACTION = "REPAIR_ABSTRACTION"
    TRANSFER_DISCOVERY = "TRANSFER_DISCOVERY"
    ALLOCATE_TRAINING = "ALLOCATE_TRAINING"
    RETIRE_OPERATOR = "RETIRE_OPERATOR"
    STOP = "STOP"


@dataclass(frozen=True)
class ResearchValue:
    verified_capability_gain: int | None = None
    transferable_abstraction_value: float | None = None
    future_amortized_savings: int | None = None
    useful_uncertainty_reduction: int | None = None
    acquisition_cost: int = 0
    reasoning_cost: int = 0
    experimental_cost: int = 0
    verification_cost: int = 0
    training_cost: int = 0


@dataclass(frozen=True)
class Outcome:
    status: str
    result: dict = field(default_factory=dict)
    value: ResearchValue = field(default_factory=ResearchValue)


def validate_action(value):
    if not isinstance(value, dict) or value.keys() != {"type", "parameters"}:
        raise ValueError("action requires type and parameters")
    if not isinstance(value["parameters"], dict):
        raise ValueError("action parameters must be an object")
    return Action(value["type"])


def execute(observation, action, budget, handlers, *, parents=()):
    from dataclasses import asdict

    kind = validate_action(action)
    if kind == Action.STOP:
        outcome = Outcome("stopped")
    elif kind not in handlers:
        outcome = Outcome("backend_unavailable")
    else:
        outcome = handlers[kind](deepcopy(observation), deepcopy(action["parameters"]), deepcopy(budget))
    result = {"schema": "creative-induction-action-v1", "state_digest": sha256_json(observation),
              "action": deepcopy(action), "budget": deepcopy(budget), "parents": list(parents),
              "status": outcome.status, "result": outcome.result, "research_value": asdict(outcome.value)}
    return {**result, "receipt_id": sha256_json(result)}


def branch(observation, candidates, budget, handlers, *, parents=()):
    return [execute(observation, action, budget, handlers, parents=parents) for action in candidates]


def replay(receipt, observation, handlers):
    rebuilt = execute(observation, receipt["action"], receipt["budget"], handlers, parents=receipt["parents"])
    if rebuilt != receipt:
        raise ValueError("research-action receipt does not replay")
