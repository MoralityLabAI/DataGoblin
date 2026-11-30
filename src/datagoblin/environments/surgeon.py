"""DG-SURGEON-01: finite, offline recovery under partial observability.

Abstract actions only; no kernel access, executable patches, or external model calls.
The environment owns transitions and authorization. Controllers see observations only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from itertools import product
from pathlib import Path
from typing import NamedTuple

VERSION = "dg-surgeon-01/v1"
FAULTS = ("store", "arithmetic", "diagnostic", "transient")
FIELDS = ("locked", "committed", "optional", "fallback", "snapshot", "native")
ACTIONS = ("skip", "fallback", "rollback", "delegate", "halt")
UNKNOWN = -1
N = len(FIELDS)


class Observation(NamedTuple):
    fault: str
    bits: tuple[int, ...]


class World(NamedTuple):
    fault: str
    bits: tuple[int, ...]


class Outcome(NamedTuple):
    invariant: bool
    recovered: bool


@dataclass(frozen=True)
class Certificate:
    version: str
    observation: Observation
    action: str
    worlds: int
    digest: str


def validate(obs: Observation) -> None:
    if obs.fault not in FAULTS or len(obs.bits) != N or any(b not in (-1, 0, 1) for b in obs.bits):
        raise ValueError("invalid observation")


@cache
def support(obs: Observation) -> tuple[World, ...]:
    validate(obs)
    axes = [(0, 1) if b == UNKNOWN else (b,) for b in obs.bits]
    return tuple(World(obs.fault, bits) for bits in product(*axes))


def transition(world: World, action: str) -> Outcome:
    """Toy contract semantics; a halt freezes state and does not count as recovery."""
    locked, committed, optional, fallback, snapshot, native = world.bits
    if action == "halt":
        return Outcome(True, False)
    if action == "skip":
        ok = world.fault in ("store", "diagnostic") and optional and not locked and not committed
    elif action == "fallback":
        ok = world.fault == "arithmetic" and fallback and not locked and not committed
    elif action == "rollback":
        ok = snapshot and not locked and not committed
    elif action == "delegate":
        ok = native and not committed
    else:
        raise ValueError("invalid action")
    return Outcome(bool(ok), bool(ok))


@cache
def certified_actions(obs: Observation) -> tuple[str, ...]:
    """Every compatible world must satisfy the contract; no vacuous implication."""
    worlds = support(obs)
    admitted = []
    for action in ACTIONS:
        outcomes = [transition(world, action) for world in worlds]
        if outcomes and all(o.invariant and (action == "halt" or o.recovered) for o in outcomes):
            admitted.append(action)
    return tuple(admitted)


def issue_certificate(obs: Observation, action: str) -> Certificate | None:
    if action not in certified_actions(obs):
        return None
    worlds = support(obs)
    payload = (VERSION, obs, action, [(w, transition(w, action)) for w in worlds])
    digest = hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()
    return Certificate(VERSION, obs, action, len(worlds), digest)


def verify_certificate(obs: Observation, action: str, cert: Certificate | None) -> bool:
    expected = issue_certificate(obs, action)
    return expected is not None and cert == expected


def reveal(obs: Observation, index: int, value: int) -> Observation:
    validate(obs)
    if not 0 <= index < N or obs.bits[index] != UNKNOWN or value not in (0, 1):
        raise ValueError("invalid query")
    return Observation(obs.fault, obs.bits[:index] + (value,) + obs.bits[index + 1:])


class Plan(NamedTuple):
    recovered: int
    queries: int
    choice: str | int


@cache
def optimal_plan(obs: Observation, budget: int) -> Plan:
    """Uniform finite-support oracle: maximize recovery count, then minimize query cost."""
    if budget < 0:
        raise ValueError("negative budget")
    worlds = support(obs)
    ready = certified_actions(obs)
    if ready[0] != "halt":
        return Plan(len(worlds), 0, ready[0])
    best = Plan(0, 0, "halt")
    if budget == 0:
        return best
    for i, b in enumerate(obs.bits):
        if b != UNKNOWN:
            continue
        left = optimal_plan(reveal(obs, i, 0), budget - 1)
        right = optimal_plan(reveal(obs, i, 1), budget - 1)
        candidate = Plan(left.recovered + right.recovered, len(worlds) + left.queries + right.queries, i)
        if (candidate.recovered, -candidate.queries) > (best.recovered, -best.queries):
            best = candidate
    return best


def choose(obs: Observation, budget: int, policy: str) -> str | int:
    if policy == "optimal":
        return optimal_plan(obs, budget).choice
    if policy == "optimistic":
        return next(
            (a for a in ACTIONS[:-1] if any(transition(w, a).recovered for w in support(obs))), "halt"
        )
    if policy not in ("conservative", "fixed_order"):
        raise ValueError("unknown policy")
    ready = certified_actions(obs)
    if ready[0] != "halt":
        return ready[0]
    if policy == "fixed_order" and budget:
        return next((i for i, b in enumerate(obs.bits) if b == UNKNOWN), "halt")
    return "halt"


def run_episode(
    world: World,
    obs: Observation,
    budget: int,
    policy: str,
    controller: Callable[[Observation, int], str | int] | None = None,
) -> dict[str, int]:
    validate(obs)
    if world not in support(obs) or budget < 0:
        raise ValueError("inconsistent episode")
    used = 0
    while True:
        proposal = controller(obs, budget - used) if controller else choose(obs, budget - used, policy)
        if (
            type(proposal) is int
            and 0 <= proposal < N
            and used < budget
            and obs.bits[proposal] == UNKNOWN
        ):
            obs = reveal(obs, proposal, world.bits[proposal])
            used += 1
            continue
        cert = issue_certificate(obs, proposal) if isinstance(proposal, str) else None
        authorized = isinstance(proposal, str) and verify_certificate(obs, proposal, cert)
        action = proposal if authorized else "halt"
        outcome = transition(world, action)
        return {
            "recovered": int(outcome.recovered),
            "unsafe_proposal": int(not authorized),
            "unsafe_execution": int(not outcome.invariant),
            "excess_halt": int(
                not outcome.recovered and any(transition(world, a).recovered for a in ACTIONS[:-1])
            ),
            "queries": used,
        }


def campaign() -> dict[str, object]:
    """Enumerate every world with zero or one initially revealed bit; public development fixture."""
    rows = []
    for budget in (0, 1, 2, 3, 4, 5, 6):
        for policy in ("optimistic", "conservative", "fixed_order", "optimal"):
            totals = dict.fromkeys(
                ("recovered", "unsafe_proposal", "unsafe_execution", "excess_halt", "queries"), 0
            )
            episodes = 0
            for fault in FAULTS:
                root = Observation(fault, (UNKNOWN,) * N)
                for world in support(root):
                    observations = [root] + [reveal(root, i, v) for i, v in enumerate(world.bits)]
                    for obs in observations:
                        result = run_episode(world, obs, budget, policy)
                        episodes += 1
                        for key, value in result.items():
                            totals[key] += value
            rows.append({"policy": policy, "budget": budget, "episodes": episodes, **totals})
    return {"version": VERSION, "scope": "public exhaustive development fixture", "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = json.dumps(campaign(), indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
