"""DG-TASTE-06: target-aware acquisition and exact Brier receipts."""
from __future__ import annotations

import hashlib
import math
import random
from dataclasses import replace
from fractions import Fraction
from functools import lru_cache

from . import taste_prospective as prior

VERSION = "dg-taste-06-v1"
ARMS = ("target", "disagreement", "information", "random", "no_query")


def generate(root, split, task, index, difficulty=13):
    ep = prior.generate(root + ":" + VERSION, split, task, index, difficulty)
    p = {**ep.public, "schema": VERSION, "acquisition_contract": (
        "Before each query certify target Brier risk, expected risk after each candidate query, gain, "
        "gain per cost, disagreement and mutual information. At finish certify remaining frontier and spend. "
        "Use reduced fractions except mutual information in rounded microbits. Target labels remain private."
    )}
    p["id"] = hashlib.sha256((VERSION + ":" + ep.public["id"]).encode()).hexdigest()[:32]
    return replace(ep, public=p)


@lru_cache(maxsize=3)
def supports(n, arity):
    core, compound = prior.grammar(n, arity)
    masks = (*core, *compound)
    width = (len(masks) + 7) // 8
    rows = [bytearray(width) for _ in range(1 << n)]
    for i, mask in enumerate(masks):
        for r in range(len(rows)):
            if (mask >> r) & 1:
                rows[r][i // 8] |= 1 << (i % 8)
    return masks, tuple(int.from_bytes(row, "little") for row in rows)


class Moments:
    """Exact Boolean moments via bitsets grouped by posterior weight."""

    def __init__(self, post):
        masks, self.support = supports(post.p["n"], post.p["arity"])
        width = (len(masks) + 7) // 8
        groups = {}
        for i, mask in enumerate(masks):
            weight = post.weights[mask]
            if weight not in groups:
                groups[weight] = bytearray(width)
            groups[weight][i // 8] |= 1 << (i % 8)
        self.groups = [(w, int.from_bytes(b, "little")) for w, b in groups.items()]
        self.total = post.total
        self.noise = post.noise
        self.ones = {}

    def count(self, bits):
        return sum(w * (bits & g).bit_count() for w, g in self.groups)

    def one(self, row):
        if row not in self.ones:
            self.ones[row] = self.count(self.support[row])
        return self.ones[row]

    def probability(self, row):
        return Fraction(self.noise * self.total + (10 - 2 * self.noise) * self.one(row), 10 * self.total)

    def covariance(self, query, target):
        if query == target:
            raise ValueError("query and target must be disjoint")
        joint = self.count(self.support[query] & self.support[target])
        cov = self.total * joint - self.one(query) * self.one(target)
        return Fraction((10 - 2 * self.noise) ** 2 * cov, 100 * self.total ** 2)

    def risk(self, targets):
        return sum((p * (1 - p) for p in map(self.probability, targets)), Fraction(0)) / len(targets)

    def gain(self, query, targets):
        p = self.probability(query)
        return sum((self.covariance(query, t) ** 2 for t in targets), Fraction(0)) / (len(targets) * p * (1 - p))


def entropy(p):
    x = float(p)
    return -x * math.log2(x) - (1 - x) * math.log2(1 - x)


def exact_fill(costs, budget):
    """Affordable queries that preserve an exact remaining-budget fill."""
    allowed = []
    for r, cost in costs.items():
        if cost > budget:
            continue
        reachable = 1
        for other, c in costs.items():
            if other != r:
                reachable |= reachable << c
        if reachable >> (budget - cost) & 1:
            allowed.append(int(r))
    return allowed


def frontier(p, post=None):
    post = post or prior.Posterior(p, p["history"])
    m = Moments(post)
    targets = p["holdout_rows"]
    risk = m.risk(targets)
    costs = {r: c for r, c in p["query_cost"].items()
             if int(r) not in p["queried"] and c <= p["remaining_budget"]}
    fill = set(exact_fill(costs, p["remaining_budget"]))
    rows = []
    for r in sorted(map(int, costs)):
        cost = costs[str(r)]
        prob = m.probability(r)
        gain = m.gain(r, targets)
        assert 0 <= gain <= risk
        info = entropy(prob) - entropy(Fraction(post.noise, 10))
        rows.append({"row": r, "cost": cost, "exact_fill": r in fill, "probability": prior.qstr(prob),
                     "gain": prior.qstr(gain), "risk_after": prior.qstr(risk - gain),
                     "gain_per_cost": prior.qstr(gain / cost),
                     "disagreement_per_cost": prior.qstr(prob * (1 - prob) / cost),
                     "information_microbits": round(1_000_000 * max(0.0, info)),
                     "information_per_cost_microbits": round(1_000_000 * max(0.0, info) / cost)})
    return {"target_risk": prior.qstr(risk), "spent": p["budget"] - p["remaining_budget"], "queries": rows}


def select(receipt, arm, rng):
    if arm not in ARMS:
        raise ValueError("unknown acquisition arm")
    if arm == "no_query":
        return None
    rows = [x for x in receipt["queries"] if x["exact_fill"]] or receipt["queries"]
    if not rows:
        return None
    if arm == "random":
        return rng.choice(rows)["row"]
    if arm == "information":
        return max(rows, key=lambda x: (x["information_per_cost_microbits"], -x["row"]))["row"]
    key = "gain_per_cost" if arm == "target" else "disagreement_per_cost"
    return max(rows, key=lambda x: (Fraction(x[key]), -x["row"]))["row"]


class Session(prior.Session):
    def submit(self, request):
        if self.done or not isinstance(request, dict):
            raise ValueError("invalid session request")
        if not prior.same(request.get("acquisition"), frontier(self.observation())):
            raise ValueError("incorrect acquisition receipt")
        return super().submit(request)


def reference_request(p, arm, rng):
    post = prior.Posterior(p, p["history"])
    challenger = list(post.compound[post.best()])
    receipt = frontier(p, post)
    row = select(receipt, arm, rng)
    costs = {str(x["row"]): x["cost"] for x in receipt["queries"]}
    if row is not None:
        return {"kind": "query", "row": row, "challenger": challenger,
                "forecast": prior.qstr(post.prediction(row)), "acquisition": receipt,
                "receipt": post.receipt(challenger, sorted(map(int, costs)), costs)}
    targets = p["holdout_rows"]
    old = prior.Posterior(p, p["history"][:-1])
    return {"kind": "finish", "challenger": challenger, "acquisition": receipt,
            "forecasts": [prior.qstr(post.prediction(t)) for t in targets],
            "receipt": post.receipt(challenger, targets, {}),
            "leave_last_out": [prior.qstr(old.prediction(t)) for t in targets],
            "notes": {"assumption": "Independent label noise conditional on a truth table.",
                      "limitation": "One-step risk reduction under the declared grammar may miss joint gains.",
                      "next_test": "Compare cost-matched target-aware selection with a prospective random control."}}


def trial(ep, arm="target"):
    session = Session(ep)
    rng = random.Random(ep.public["id"] + ":random-control")
    first_risk = None
    while True:
        request = reference_request(session.observation(), arm, rng)
        risk = Fraction(request["acquisition"]["target_risk"])
        if first_risk is None:
            first_risk = risk
        result = session.submit(request)
        if session.done:
            result.update(initial_model_risk=float(first_risk), final_model_risk=float(risk),
                          model_risk_reduction=float(first_risk - risk))
            return {"observation": ep.public, "transcript": session.transcript}, result
