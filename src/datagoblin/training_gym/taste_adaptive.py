"""DG-TASTE-03: finite adaptive research policies with exact work certificates."""
from __future__ import annotations

import hashlib
import itertools as it
import json
import random
from dataclasses import dataclass
from fractions import Fraction

from . import taste_deep as deep
from .taste_gym import SPLITS, TASKS

VERSION = "dg-taste-03-v1"
WORK = (
    "Compute raw_matrix (decimal strings or null) and utility_matrix from the candidate actions and worlds. "
    "Submit policy, certificate, stress_policy, stress_certificate, and notes. Policies are trees: "
    "{'stop': action_id} or {'test': diagnostic_id, 'negative': policy, 'positive': policy}. "
    "Certify every visited node with mass, budget, frontier, value, and the relevant child or stop evidence. "
    "All fractions are reduced numerator/denominator strings; all mass entries are decimal strings. "
    "Reoptimize with prior[0] doubled and budget decreased by one. Notes contain assumption, limitation, "
    "and next_test; cite the applicable world, action or diagnostic IDs."
)


def variant(base, rng, task):
    """A possible research regime, with stable IDs and controlled changes to task data."""
    p = json.loads(json.dumps(base))
    n = p["n"]
    if task == 1:
        p["impacts"] = deep.draw(rng, n)
        p["success"] = deep.draw(rng, n)
    elif task == 2:
        p["weights"] = deep.draw(rng, n)
        p["labs"] = deep.draw(rng, n, 0, 3)
    elif task == 3:
        target = deep.truth(rng.choice(list(deep.circuits(n))), n)
        p["observations"] = [[b, (target >> b) & 1] for b in range(1 << n)]
    elif task in (4, 8, 12):
        p["signals"] = deep.draw(rng, len(p["signals"]), 0, 1)
        if task == 8:
            p["gates"] = [deep.draw(rng, 3, 1, 9) for _ in range(n)]
        elif task == 12:
            p["payoff"] = [deep.draw(rng, n, -5, 12) for _ in range(n)] + [[0] * n]
    elif task == 5:
        p["costs"] = deep.draw(rng, n, 1, 5)
    elif task == 6:
        p["scenarios"] = [deep.draw(rng, n, -4, 12) for _ in p["scenarios"]]
    elif task == 7:
        p["weights"] = deep.draw(rng, n)
        p["regressions"] = [rng.sample(range(n), 1) for _ in range(n)]
    elif task == 9:
        mapping = rng.sample(range(n + 1), n)
        edges = {(mapping[i], mapping[j], label) for i, j, label in p["source"]}
        edges.remove(rng.choice(sorted(edges)))
        p["target"] = sorted(map(list, edges))
    elif task == 10:
        p["edges"] = [[i, j, rng.randint(1, 12), m] for i, j, _, m in p["edges"]]
    elif task == 11:
        rng.shuffle(p["examples"])
        for row in p["examples"][:3]:
            row[2] = rng.choice((-1, 0, 1))
    for key in ("id", "schema", "family", "difficulty", "work_contract", "stress_instruction", "evidence_fields"):
        p.pop(key, None)
    return p


def matrices(p):
    """Normalize feasible raw scores to [10,100], infeasible to 0, per menu and regime."""
    raw, normalized = [], []
    for world in p["worlds"]:
        row = []
        for a in p["actions"]:
            e = deep.evidence(world, tuple(a))
            row.append(None if e is None else e["score"])
        feasible = [x for x in row if x is not None]
        lo, hi = min(feasible), max(feasible)
        raw.append([None if x is None else str(x) for x in row])
        normalized.append([0 if x is None else 100 if lo == hi else 10 + 90*(x-lo)//(hi-lo) for x in row])
    return raw, normalized


def generate(root, split, task, index, difficulty=7):
    if not root or split not in SPLITS or task not in range(1, 13) or index < 0 or difficulty not in (7, 8, 9):
        raise ValueError("invalid generation parameters")
    seed = hashlib.sha256(json.dumps([VERSION, root, split, task, index, difficulty]).encode()).digest()
    rng = random.Random(int.from_bytes(seed, "big"))
    depth = difficulty - 6
    n = depth + 2
    base = deep.generate(root + ":adaptive-base", split, task, index, 4).public()
    worlds = [variant(base, rng, task) for _ in range(n)]
    menu = set()
    for w in worlds:
        a, _ = deep.best_public(w)
        menu.add(a)
        other = next((b for b in deep.domain(w) if b != a and deep.evidence(w, b) is not None), None)
        if other is not None:
            menu.add(other)
    prior = deep.draw(rng, n, 1, 6)
    likelihood = []
    for i in range(n + 1):
        row = deep.draw(rng, n, 1, 3)
        row[i % n] = rng.randint(7, 9)
        likelihood.append(row)
    p = {
        "schema": VERSION, "id": hashlib.sha256(seed).hexdigest()[:32], "task": task,
        "family": TASKS[task-1], "difficulty": difficulty, "worlds": worlds,
        "actions": sorted(map(list, menu)), "prior": prior, "diagnostic_rates_tenths": likelihood,
        "diagnostic_cost": deep.draw(rng, len(likelihood), 1, 3), "budget": 2*depth,
        "depth": depth, "cost_penalty": 2, "work_contract": WORK,
        "objective": "Maximize expected normalized terminal utility minus 2 per diagnostic cost unit. "
                     "No repeats. Respect budget and depth. Diagnostics conditionally independent given world. "
                     "Normalize each world's feasible raw menu scores to 10+floor(90*(x-min)/(max-min)); "
                     "all tied feasible actions get 100; infeasible actions get 0.",
    }
    latent = rng.choices(range(n), weights=prior)[0]
    outcomes = tuple(int(rng.randrange(10) < row[latent]) for row in likelihood)
    return AdaptiveEpisode(p, latent, outcomes)


def qstr(x):
    f = Fraction(x)
    return f"{f.numerator}/{f.denominator}"


class Planner:
    def __init__(self, p, utility):
        self.p, self.utility = p, utility
        self.rates = p["diagnostic_rates_tenths"]
        self.costs = p["diagnostic_cost"]
        self.memo = {}

    def initial(self, stress=False):
        mass = tuple(self.p["prior"])
        if stress:
            mass = (2*mass[0], *mass[1:])
        return mass, tuple(range(len(self.rates))), self.p["budget"] - int(stress), self.p["depth"]

    def stop_values(self, mass):
        return tuple(Fraction(sum(w*row[i] for w, row in zip(mass, self.utility, strict=True)), sum(mass))
                     for i in range(len(self.p["actions"])))

    def branches(self, state, i):
        mass, available, budget, depth = state
        rest = tuple(j for j in available if j != i)
        def child(y):
            return (tuple(w*(r if y else 10-r) for w, r in zip(mass, self.rates[i], strict=True)),
                    rest, budget-self.costs[i], depth-1)
        return child(0), child(1)

    def feasible_tests(self, state):
        _, available, budget, depth = state
        return tuple(i for i in available if depth and self.costs[i] <= budget)

    def combine(self, state, i, v0, v1):
        s0, s1 = self.branches(state, i)
        a, b = sum(s0[0]), sum(s1[0])
        return (a*v0 + b*v1)/(a+b) - self.p["cost_penalty"]*self.costs[i]

    def optimum(self, state):
        if state in self.memo:
            return self.memo[state]
        stop = self.stop_values(state[0])
        options = [(v, 0, i) for i, v in enumerate(stop)]
        for i in self.feasible_tests(state):
            s0, s1 = self.branches(state, i)
            v = self.combine(state, i, self.optimum(s0)[0], self.optimum(s1)[0])
            options.append((v, 1, i))
        self.memo[state] = max(options, key=lambda x: (x[0], -x[1], -x[2]))
        return self.memo[state]

    def policy(self, state):
        _, kind, i = self.optimum(state)
        if kind == 0:
            return {"stop": i}
        a, b = self.branches(state, i)
        return {"test": i, "negative": self.policy(a), "positive": self.policy(b)}

    def frontier(self, state):
        tests = {}
        for i in self.feasible_tests(state):
            a, b = self.branches(state, i)
            tests[str(i)] = qstr(self.combine(state, i, self.optimum(a)[0], self.optimum(b)[0]))
        return {"stop": list(map(qstr, self.stop_values(state[0]))), "test": tests}

    def receipt(self, state, policy):
        """Evaluate submitted policy, rather than substituting the oracle's selected action."""
        if not isinstance(policy, dict):
            raise ValueError("policy node must be object")
        mass, available, budget, depth = state
        out = {"mass": list(map(str, mass)), "normalizer": str(sum(mass)), "budget": budget,
               "depth": depth, "available": list(available), "frontier": self.frontier(state)}
        if set(policy) == {"stop"}:
            i = policy["stop"]
            if type(i) is not int or not 0 <= i < len(self.p["actions"]):
                raise ValueError("invalid terminal action")
            v = self.stop_values(mass)[i]
            out["stop"] = i
            out["regime_utilities"] = [row[i] for row in self.utility]
        elif set(policy) == {"test", "negative", "positive"}:
            i = policy["test"]
            if type(i) is not int or i not in self.feasible_tests(state):
                raise ValueError("invalid diagnostic")
            s0, s1 = self.branches(state, i)
            v0, a = self.receipt(s0, policy["negative"])
            v1, b = self.receipt(s1, policy["positive"])
            v = self.combine(state, i, v0, v1)
            out.update(test=i, positive_probability=qstr(Fraction(sum(s1[0]), sum(s0[0])+sum(s1[0]))),
                       cost=self.costs[i], negative=a, positive=b)
        else:
            raise ValueError("invalid policy shape")
        out["value"] = qstr(v)
        out["regret"] = qstr(self.optimum(state)[0] - v)
        return v, out

    def regime_values(self, policy):
        """Independent policy evaluation conditional on each world, no Bayesian DP."""
        def visit(node, h):
            if "stop" in node:
                return Fraction(self.utility[h][node["stop"]])
            i = node["test"]
            rate = Fraction(self.rates[i][h], 10)
            return ((1-rate)*visit(node["negative"], h) + rate*visit(node["positive"], h)
                    - self.p["cost_penalty"]*self.costs[i])
        return [visit(policy, h) for h in range(len(self.utility))]

    def certificate(self, policy, stress=False):
        state = self.initial(stress)
        v, tree = self.receipt(state, policy)
        regimes = self.regime_values(policy)
        mass = state[0]
        independent = sum(w*x for w, x in zip(mass, regimes, strict=True))/sum(mass)
        if independent != v:
            raise AssertionError("conditional and posterior evaluation disagree")
        direct = max(self.stop_values(mass))
        return {"tree": tree, "regime_values": list(map(qstr, regimes)), "no_test_value": qstr(direct),
                "net_value_of_information": qstr(v-direct), "worst_regime": qstr(min(regimes))}


def solve_public(p):
    raw, utility = matrices(p)
    planner = Planner(p, utility)
    policy = planner.policy(planner.initial())
    stress = planner.policy(planner.initial(True))
    return {"raw_matrix": raw, "utility_matrix": utility, "policy": policy,
            "certificate": planner.certificate(policy), "stress_policy": stress,
            "stress_certificate": planner.certificate(stress, True), "notes": {
                "assumption": "Diagnostic likelihoods are conditionally independent within each world.",
                "limitation": "Terminal actions are limited to the public shortlist and relative utility scale.",
                "next_test": "Compare the policy under world 0 prior doubling and budget reduction.",
            }}


@dataclass(frozen=True)
class AdaptiveEpisode:
    observation: dict
    latent: int
    outcomes: tuple

    def public(self):
        return json.loads(json.dumps(self.observation))

    def grade(self, record):
        if not isinstance(record, dict):
            return {"valid": False, "joint_pass": False}
        raw, utility = matrices(self.observation)
        planner = Planner(self.observation, utility)
        try:
            policy = record.get("policy")
            cert = planner.certificate(policy)
        except (ValueError, TypeError, KeyError, IndexError):
            return {"valid": False, "joint_pass": False}
        try:
            stress_cert = planner.certificate(record.get("stress_policy"), True)
        except (ValueError, TypeError, KeyError, IndexError):
            stress_cert = None

        def same(a, b):
            return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
        checked = stress_cert is not None and all(same(record.get(k), v) for k, v in (
            ("raw_matrix", raw), ("utility_matrix", utility), ("certificate", cert),
            ("stress_certificate", stress_cert),
        ))
        regret = cert["tree"]["regret"]
        stress_regret = stress_cert["tree"]["regret"] if stress_cert is not None else None
        notes = record.get("notes")
        present = isinstance(notes, dict) and all(isinstance(notes.get(k), str) and 0 < len(notes[k].strip()) <= 1000
                                                  for k in ("assumption", "limitation", "next_test"))
        node, cost, tests = policy, 0, 0
        while "test" in node:
            i = node["test"]
            cost += self.observation["diagnostic_cost"][i]
            tests += 1
            node = node["positive" if self.outcomes[i] else "negative"]
        realized = utility[self.latent][node["stop"]] - self.observation["cost_penalty"]*cost
        return {"valid": True, "stress_valid": stress_cert is not None, "work_verified": checked, "notes_present": present,
                "regret": regret, "stress_regret": stress_regret, "value": cert["tree"]["value"],
                "no_test_value": cert["no_test_value"], "net_voi": cert["net_value_of_information"],
                "realized_utility": realized, "realized_tests": tests,
                "joint_pass": checked and present and regret == stress_regret == "0/1"}
