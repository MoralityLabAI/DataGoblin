"""DG-TASTE-04: constructed actions, uncertain calibration and model criticism."""
from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

from . import taste_adaptive as adaptive
from . import taste_deep as deep
from .taste_gym import SPLITS, TASKS

VERSION = "dg-taste-04-v1"
WORK = (
    "Construct terminal actions as integer arrays in the world task's domain; there is no shortlist. "
    "Submit policy and stress_policy: {'stop': action} or {'test': id, 'negative': policy, 'positive': policy}. "
    "Return certificate and stress_certificate: audit evidence, posterior masses, best immediate action, "
    "diagnostic frontier, terminal raw and normalized payoffs, value and regret at every node. "
    "Include conditional world values, worst world, and core-only versus expanded immediate decision. "
    "Stress: triple challenger prior weights, halve historical counts (floor), reduce budget by one. "
    "Reoptimize. Submit notes with assumption, limitation and next_test. Fractions are reduced n/d strings; "
    "raw scores and integer masses are decimal strings."
)


def beta_likelihood(a, b, h, m):
    return Fraction(math.prod(range(a, a+h))*math.prod(range(b, b+m)), math.prod(range(a+b, a+b+h+m)))


def generate(root, split, task, index, difficulty=10):
    if not root or split not in SPLITS or task not in range(1, 13) or index < 0 or difficulty not in (10, 11, 12):
        raise ValueError("invalid generation parameters")
    seed = hashlib.sha256(json.dumps([VERSION, root, split, task, index, difficulty]).encode()).digest()
    rng = random.Random(int.from_bytes(seed, "big"))
    depth = difficulty-8
    n, k = depth+1, 3 if depth < 4 else 4
    base = deep.generate(root+":open-base", split, task, index, 4).public()
    worlds = [adaptive.variant(base, rng, task) for _ in range(n)]
    prior = deep.draw(rng, n, 1, 4)
    calibration = [[[rng.randint(7, 12), rng.randrange(4)] if i == h % k
                    else [rng.randrange(4), rng.randint(7, 12)] for i in range(k)] for h in range(n)]
    outside = rng.randrange(5) == 0
    latent = rng.choices(range(n), weights=prior)[0]
    actual = adaptive.variant(base, rng, task) if outside else worlds[latent]
    for _ in range(32):
        if not outside or actual not in worlds:
            break
        actual = adaptive.variant(base, rng, task)
    if outside and actual in worlds:
        raise ValueError("could not construct distinct outside regime")
    historical = [[rng.randrange(9), rng.randrange(9)] for _ in range(k)] if outside else calibration[latent]
    rates = [rng.betavariate(1+h, 1+m) for h, m in historical]
    audit = []
    for rate in rates:
        trials = 1+int(depth == 4)
        hits = sum(rng.random() < rate for _ in range(trials))
        audit.append([hits, trials-hits])
    outcomes = tuple(tuple(int(rng.random() < rate) for _ in range(depth)) for rate in rates)
    p = {"schema": VERSION, "id": hashlib.sha256(seed).hexdigest()[:32], "task": task,
         "family": TASKS[task-1], "difficulty": difficulty, "worlds": worlds, "prior": prior,
         "core_count": n-1, "calibration": calibration, "audit": audit,
         "diagnostic_cost": deep.draw(rng, k, 1, 2), "budget": depth+1, "depth": depth,
         "cost_penalty": 1, "work_contract": WORK,
         "objective": "Beta(1,1) plus historical successes/failures; audit and repeated tests share each latent rate. "
                      "Maximize posterior expected terminal utility minus diagnostic costs. Normalize each world's "
                      "feasible raw scores over the entire finite domain to 10+floor(90*(x-min)/(max-min)); "
                      "tied feasible actions get 100; infeasible get 0. Core and challenger are model classes. "
                      "Use the supplied world task's score_units and instruction to compute raw scores."}
    return OpenEpisode(p, actual, outside, outcomes)


def raw_values(world, actions):
    if world["task"] in (4, 11):
        totals, _ = deep.rank_statistics(world)
        return [deep.rank_value(a, totals) for a in actions]
    return [None if (e := deep.evidence(world, a)) is None else e["score"] for a in actions]


def normalized(raw):
    feasible = [x for x in raw if x is not None]
    lo, hi = min(feasible), max(feasible)
    return [0 if x is None else 100 if lo == hi else 10+90*(x-lo)//(hi-lo) for x in raw]


@lru_cache(maxsize=8)
def payoff_table(worlds_json):
    worlds = json.loads(worlds_json)
    actions = tuple(deep.domain(worlds[0]))
    raw = tuple(tuple(raw_values(w, actions)) for w in worlds)
    utility = tuple(tuple(normalized(row)) for row in raw)
    unique = {}
    for i, col in enumerate(zip(*utility, strict=True)):
        unique.setdefault(col, i)
    return actions, raw, utility, tuple((i, col) for col, i in unique.items())


class Planner:
    def __init__(self, p, stress=False):
        self.p = p
        self.actions, self.raw, self.utility, self.unique = payoff_table(json.dumps(p["worlds"], sort_keys=True))
        self.index = {a: i for i, a in enumerate(self.actions)}
        self.prior = tuple(w*(3 if stress and i >= p["core_count"] else 1) for i, w in enumerate(p["prior"]))
        self.cal = tuple(tuple((1+(h//2 if stress else h), 1+(m//2 if stress else m))
                               for h, m in row) for row in p["calibration"])
        self.costs = tuple(p["diagnostic_cost"])
        self.base = tuple(tuple(x) for x in p["audit"])
        self.start = self.base, p["budget"]-int(stress), p["depth"]
        self.memo, self.posts, self.stops = {}, {}, {}

    def likelihood(self, counts):
        return tuple(math.prod(beta_likelihood(a, b, h, m) for (a, b), (h, m)
                               in zip(row, counts, strict=True)) for row in self.cal)

    def audit_receipt(self):
        multiplicity = math.prod(math.comb(h+m, h) for h, m in self.base)
        e = [v*multiplicity for v in self.likelihood(self.base)]
        k = self.p["core_count"]
        weighted = [w*v for w, v in zip(self.prior, e, strict=True)]
        core = sum(weighted[:k])/sum(self.prior[:k])
        challenger = sum(weighted[k:])/sum(self.prior[k:])
        q = adaptive.qstr
        return {"world_likelihood": list(map(q, e)), "core_evidence": q(core),
                "challenger_evidence": q(challenger), "bayes_factor": q(challenger/core),
                "challenger_posterior": q(sum(weighted[k:])/sum(weighted)),
                "audit_likelihood": q(sum(weighted)/sum(self.prior))}

    def mass(self, counts):
        if counts not in self.posts:
            exact = [w*v for w, v in zip(self.prior, self.likelihood(counts), strict=True)]
            den = math.lcm(*(x.denominator for x in exact))
            integers = [int(x*den) for x in exact]
            gcd = math.gcd(*integers)
            self.posts[counts] = tuple(x//gcd for x in integers)
        return self.posts[counts]

    def stop(self, counts):
        if counts not in self.stops:
            mass = self.mass(counts)
            value, i = max((deep.dot(mass, col), -i) for i, col in self.unique)
            self.stops[counts] = Fraction(value, sum(mass)), -i
        return self.stops[counts]

    def feasible(self, state):
        _, budget, depth = state
        return [i for i, c in enumerate(self.costs) if depth > 0 and c <= budget]

    def branch(self, state, i, y):
        counts, budget, depth = state
        c = list(counts)
        h, m = c[i]
        c[i] = h+y, m+1-y
        return tuple(c), budget-self.costs[i], depth-1

    def predictive(self, counts, i):
        mass = self.mass(counts)
        h, m = counts[i]
        rates = [Fraction(row[i][0]+h, sum(row[i])+h+m) for row in self.cal]
        return sum(w*q for w, q in zip(mass, rates, strict=True))/sum(mass), rates

    def combine(self, state, i, v0, v1):
        q, _ = self.predictive(state[0], i)
        return (1-q)*v0+q*v1-self.p["cost_penalty"]*self.costs[i]

    def optimum(self, state):
        if state not in self.memo:
            v, a = self.stop(state[0])
            choices = [(v, 0, a)]
            for i in self.feasible(state):
                v = self.combine(state, i, self.optimum(self.branch(state, i, 0))[0],
                                 self.optimum(self.branch(state, i, 1))[0])
                choices.append((v, 1, i))
            self.memo[state] = max(choices, key=lambda x: (x[0], -x[1], -x[2]))
        return self.memo[state]

    def policy(self, state):
        _, kind, i = self.optimum(state)
        if kind == 0:
            return {"stop": list(self.actions[i])}
        return {"test": i, "negative": self.policy(self.branch(state, i, 0)),
                "positive": self.policy(self.branch(state, i, 1))}

    def terminal(self, counts, a):
        if not isinstance(a, list) or any(type(x) is not int for x in a) or tuple(a) not in self.index:
            raise ValueError("invalid constructed action")
        i = self.index[tuple(a)]
        raw = [row[i] for row in self.raw]
        utility = [row[i] for row in self.utility]
        mass = self.mass(counts)
        value = Fraction(deep.dot(mass, utility), sum(mass))
        return value, {"action": a, "raw": [None if x is None else str(x) for x in raw],
                       "utility": utility, "value": adaptive.qstr(value),
                       "world_evidence": [deep.evidence(w, tuple(a)) for w in self.p["worlds"]]}

    def receipt(self, state, node):
        if not isinstance(node, dict):
            raise ValueError("invalid node")
        counts, budget, depth = state
        mass = self.mass(counts)
        _, best = self.stop(counts)
        _, best_stop = self.terminal(counts, list(self.actions[best]))
        frontier = {}
        q = adaptive.qstr
        for i in self.feasible(state):
            prob, rates = self.predictive(counts, i)
            v = self.combine(state, i, self.optimum(self.branch(state, i, 0))[0],
                             self.optimum(self.branch(state, i, 1))[0])
            frontier[str(i)] = {"positive": q(prob), "world_rates": list(map(q, rates)), "value": q(v)}
        out = {"counts": list(map(list, counts)), "mass": list(map(str, mass)), "normalizer": str(sum(mass)),
               "budget": budget, "depth": depth, "best_stop": best_stop, "test_frontier": frontier}
        if set(node) == {"stop"}:
            v, term = self.terminal(counts, node["stop"])
            out["terminal"] = term
        elif set(node) == {"test", "negative", "positive"}:
            i = node["test"]
            if type(i) is not int or i not in self.feasible(state):
                raise ValueError("invalid diagnostic")
            v0, neg = self.receipt(self.branch(state, i, 0), node["negative"])
            v1, pos = self.receipt(self.branch(state, i, 1), node["positive"])
            v = self.combine(state, i, v0, v1)
            out.update(test=i, negative=neg, positive=pos)
        else:
            raise ValueError("invalid node shape")
        out.update(value=q(v), regret=q(self.optimum(state)[0]-v))
        return v, out

    def conditional_values(self, policy):
        def visit(node, counts, h):
            if "stop" in node:
                return Fraction(self.utility[h][self.index[tuple(node["stop"])]])
            i = node["test"]
            a, b = self.cal[h][i]
            hits, misses = counts[i]
            q = Fraction(a+hits, a+b+hits+misses)
            neg = self.branch((counts, 0, 0), i, 0)[0]
            pos = self.branch((counts, 0, 0), i, 1)[0]
            return ((1-q)*visit(node["negative"], neg, h) + q*visit(node["positive"], pos, h)
                    - self.p["cost_penalty"]*self.costs[i])
        return [visit(policy, self.base, h) for h in range(len(self.cal))]

    def certificate(self, policy):
        v, tree = self.receipt(self.start, policy)
        baseline, best = self.stop(self.base)
        mass = self.mass(self.base)
        conditional = self.conditional_values(policy)
        if sum(w*x for w, x in zip(mass, conditional, strict=True))/sum(mass) != v:
            raise AssertionError("conditional valuation disagrees")
        k = self.p["core_count"]
        _, core_idx = max((deep.dot(mass[:k], col[:k]), -i) for i, col in self.unique)
        core_value, core = self.terminal(self.base, list(self.actions[-core_idx]))
        _, expanded = self.terminal(self.base, list(self.actions[best]))
        q = adaptive.qstr
        return {"audit": self.audit_receipt(), "tree": tree, "net_voi": q(v-baseline),
                "domain_size": len(self.actions), "distinct_payoff_vectors": len(self.unique),
                "world_values": list(map(q, conditional)), "worst_world": q(min(conditional)),
                "core_only_action": core, "expanded_action": expanded, "expansion_gain": q(baseline-core_value)}


def solve_public(p):
    out = {}
    for stress, prefix in ((False, ""), (True, "stress_")):
        planner = Planner(p, stress)
        policy = planner.policy(planner.start)
        out[prefix+"policy"] = policy
        out[prefix+"certificate"] = planner.certificate(policy)
    out["notes"] = {"assumption": "Conditional beta-Bernoulli model and finite regime set.",
                    "limitation": "The actual mechanism can lie outside all listed regimes.",
                    "next_test": "Collect independent calibration and compare predictive fit."}
    return out


@dataclass(frozen=True)
class OpenEpisode:
    observation: dict
    actual: dict
    outside: bool
    outcomes: tuple

    def public(self):
        return json.loads(json.dumps(self.observation))

    def grade(self, record):
        if not isinstance(record, dict):
            return {"valid": False, "joint_pass": False}
        p = self.observation
        receipts = {}
        try:
            for stress, prefix in ((False, ""), (True, "stress_")):
                planner = Planner(p, stress)
                receipts[prefix+"certificate"] = planner.certificate(record.get(prefix+"policy"))
        except (ValueError, TypeError, KeyError, IndexError):
            return {"valid": False, "joint_pass": False}
        checked = all(json.dumps(record.get(k), sort_keys=True) == json.dumps(v, sort_keys=True)
                      for k, v in receipts.items())
        r, sr = (receipts[k]["tree"]["regret"] for k in ("certificate", "stress_certificate"))
        notes = record.get("notes")
        present = isinstance(notes, dict) and all(isinstance(notes.get(k), str) and 0 < len(notes[k].strip()) <= 1000
                                                  for k in ("assumption", "limitation", "next_test"))
        node, cost = record["policy"], 0
        used = [0]*len(self.outcomes)
        while "test" in node:
            i = node["test"]
            cost += p["diagnostic_cost"][i]
            node = node["positive"] if self.outcomes[i][used[i]] else node["negative"]
            used[i] += 1
        actual = normalized(raw_values(self.actual, planner.actions))
        realized = actual[planner.index[tuple(node["stop"])]]-p["cost_penalty"]*cost
        return {"valid": True, "work_verified": checked, "notes_present": present, "regret": r,
                "stress_regret": sr, "net_voi": receipts["certificate"]["net_voi"],
                "realized_utility": realized, "outside_model": self.outside, "realized_tests": sum(used),
                "joint_pass": checked and present and r == sr == "0/1"}
