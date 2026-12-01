"""DG-TASTE-05: prospective model construction in a finite intervention language."""
from __future__ import annotations

import hashlib
import itertools as it
import json
import random
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

from .taste_gym import SPLITS, TASKS

VERSION = "dg-taste-05-v1"
FEATURES = (
    "prerequisite replication novelty feasibility impact transfer robustness",
    "coverage independence contradiction recency relevance reproducibility diversity",
    "ablation interaction recurrence symmetry bottleneck sparsity perturbation",
    "prior evidence replication heterogeneity intervention reliability confounding",
    "adjustment randomization collider mediation overlap measurement selection",
    "compute memory parallelism variance dependency redundancy opportunity",
    "patch dependency regression conflict coverage isolation validation",
    "calibration infrastructure reproducibility execution novelty robustness replication",
    "alignment invariance topology labels noise composition transport",
    "lemma reduction resource certificate dependency decomposition generality",
    "novelty rigor tractability impact elegance uncertainty robustness",
    "surprise cost reversibility information replication urgency option_value",
)


def qstr(value):
    f = Fraction(value)
    return f"{f.numerator}/{f.denominator}"


def gate(op, a, b):
    return (a & b, a | b, a ^ b)[op]


@lru_cache(maxsize=3)
def grammar(n, arity):
    """Canonical semantic classes, sorted-feature left-associated signed circuits."""
    mask = (1 << (1 << n)) - 1
    xs = [sum(((row >> i) & 1) << row for row in range(1 << n)) for i in range(n)]
    core, compound = {}, {}
    for k in range(1, arity + 1):
        for ids in it.combinations(range(n), k):
            for signs in it.product(range(2), repeat=k):
                for ops in it.product(range(3), repeat=k-1):
                    code = [ids[0], signs[0]]
                    value = xs[ids[0]] ^ (mask if signs[0] else 0)
                    for op, i, s in zip(ops, ids[1:], signs[1:], strict=True):
                        value = gate(op, value, xs[i] ^ (mask if s else 0))
                        code.extend((op, i, s))
                    if k == 1:
                        core.setdefault(value, tuple(code))
                    elif value not in core:
                        compound.setdefault(value, tuple(code))
    return core, compound


def evaluate(code, row):
    x, s = code[:2]
    value = ((row >> x) & 1) ^ s
    for j in range(2, len(code), 3):
        op, x, s = code[j:j+3]
        value = gate(op, value, ((row >> x) & 1) ^ s)
    return value


def validate_program(code, n, arity):
    if (not isinstance(code, list) or any(type(x) is not int for x in code)
            or len(code) not in {2+3*i for i in range(1, arity)}):
        raise ValueError("challenger must be a compound program")
    ids = [code[0], *code[3::3]]
    signs = [code[1], *code[4::3]]
    if (ids != sorted(set(ids)) or any(not 0 <= i < n for i in ids)
            or any(s not in (0, 1) for s in signs) or any(op not in (0, 1, 2) for op in code[2::3])):
        raise ValueError("invalid program")
    return sum(evaluate(code, row) << row for row in range(1 << n))


@dataclass(frozen=True)
class Episode:
    public: dict
    target: int
    labels: dict
    outside: bool
    true_class: str

    def session(self):
        return Session(self)


def generate(root, split, task, index, difficulty=13):
    if not root or split not in SPLITS or task not in range(1, 13) or index < 0 or difficulty not in (13, 14, 15):
        raise ValueError("invalid generation parameters")
    seed = hashlib.sha256(json.dumps([VERSION, root, split, task, index, difficulty]).encode()).digest()
    rng = random.Random(int.from_bytes(seed, "big"))
    n, arity = difficulty-8, difficulty-11
    core, compound = grammar(n, arity)
    outside = rng.randrange(5) == 0
    if outside:
        target = sum((row.bit_count() % 2) << row for row in range(1 << n))
        target ^= ((1 << (1 << n)) - 1) if rng.randrange(2) else 0
        true_class = "outside"
        assert target not in core and target not in compound
    else:
        true_class = rng.choice(("core", "compound"))
        target = rng.choice(sorted(core if true_class == "core" else compound))
    noise = 1 if difficulty < 15 else 2
    rows = list(range(1 << n))
    rng.shuffle(rows)
    initial_n, query_n, held_n = (4, 12, 12) if n == 5 else (6, 22, 20) if n == 6 else (8, 36, 32)
    labels = {r: ((target >> r) & 1) ^ int(rng.randrange(10) < noise) for r in rows}
    initial, query = rows[:initial_n], rows[initial_n:initial_n+query_n]
    held = rows[initial_n+query_n:initial_n+query_n+held_n]
    p = {"schema": VERSION, "id": hashlib.sha256(seed).hexdigest()[:32], "task": task,
         "family": TASKS[task-1], "difficulty": difficulty, "n": n, "arity": arity,
         "features": FEATURES[task-1].split()[:n], "noise_tenths": noise,
         "initial": [[r, labels[r]] for r in sorted(initial)],
         "query_cost": {str(r): rng.randint(1, 2) for r in sorted(query)}, "holdout_rows": sorted(held),
         "budget": 2*(difficulty-11), "language": "[feature,negation,op,feature,negation,...]; sorted features; "
         "0=AND,1=OR,2=XOR; at most arity features. Core is one literal; compound uses at least two. "
         "Prior is half per class, uniform over distinct truth tables in each class. Row bits set features. "
         "One fifth of worlds are outside the language; model predictions condition on the in-language classes.",
         "protocol": "Register a compound challenger, evidence receipt and forecast before each query; "
         "the evaluator returns its label. At finish register held-out forecasts and a final challenger. "
         "Receipt uses exact reduced rational strings. The query frontier reports predictive disagreement "
         "p*(1-p)/cost (a heuristic, not exact value of information)."}
    return Episode(p, target, labels, outside, true_class)


class Posterior:
    def __init__(self, p, history):
        self.p, self.history = p, history
        self.core, self.compound = grammar(p["n"], p["arity"])
        self.noise = p["noise_tenths"]
        self.likelihood = {}
        for mask in (*self.core, *self.compound):
            wrong = sum(((mask >> r) & 1) != y for r, y in history)
            self.likelihood[mask] = self.noise**wrong * (10-self.noise)**(len(history)-wrong)
        self.c = sum(self.likelihood[m] for m in self.core)
        self.h = sum(self.likelihood[m] for m in self.compound)
        self.weights = {m: w*(len(self.compound) if m in self.core else len(self.core))
                        for m, w in self.likelihood.items()}
        self.total = sum(self.weights.values())
        self.predictions = {}

    def best(self, compound=True):
        pool = self.compound if compound else self.core
        return max(pool, key=lambda m: (self.likelihood[m], -m))

    def prediction(self, row, core=False):
        key = (row, core)
        if key not in self.predictions:
            weights = self.likelihood if core else self.weights
            masks = self.core if core else self.weights
            mass = self.c if core else self.total
            ones = sum(weights[m] for m in masks if (m >> row) & 1)
            self.predictions[key] = Fraction(self.noise*mass+(10-2*self.noise)*ones, 10*mass)
        return self.predictions[key]

    def model_evidence(self):
        c = Fraction(self.c, len(self.core)*10**len(self.history))
        h = Fraction(self.h, len(self.compound)*10**len(self.history))
        return {"core_evidence": qstr(c), "compound_evidence": qstr(h), "bayes_factor": qstr(h/c),
                "expanded_evidence": qstr((c+h)/2), "compound_posterior": qstr(h/(c+h)),
                "core_size": len(self.core), "compound_size": len(self.compound)}

    def receipt(self, challenger, rows, costs):
        mask = validate_program(challenger, self.p["n"], self.p["arity"])
        if mask not in self.compound:
            raise ValueError("challenger must belong to compound class")
        core = self.best(False)
        front = []
        for row in rows:
            p, c = self.prediction(row), self.prediction(row, True)
            item = {"row": row, "expanded": qstr(p), "core": qstr(c),
                    "challenger": qstr(Fraction(self.noise+(10-2*self.noise)*((mask >> row) & 1), 10))}
            if str(row) in costs:
                item["cost"] = costs[str(row)]
                item["disagreement_per_cost"] = qstr(p*(1-p)/item["cost"])
            front.append(item)
        return {**self.model_evidence(), "challenger_mask": str(mask),
                "challenger_likelihood": qstr(Fraction(self.likelihood[mask], 10**len(self.history))),
                "better_compound_models": sum(self.likelihood[m] > self.likelihood[mask] for m in self.compound),
                "best_core": list(self.core[core]),
                "challenger_predictions": [(mask >> r) & 1 for r, _ in self.history],
                "history_mismatches": [r for r, y in self.history if ((mask >> r) & 1) != y], "frontier": front}


def prob(value):
    if not isinstance(value, str) or len(value) > 256:
        raise ValueError("probability must be a reduced rational string")
    try:
        p = Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError("invalid probability") from exc
    if not 0 <= p <= 1 or qstr(p) != value:
        raise ValueError("invalid probability")
    return p


def same(a, b):
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


class Session:
    def __init__(self, episode):
        self._episode = episode
        self.p = episode.public
        self.history = [list(x) for x in self.p["initial"]]
        self.budget = self.p["budget"]
        self.used = set()
        self.transcript = []
        self.done = False

    def observation(self):
        return json.loads(json.dumps({**self.p, "history": self.history, "remaining_budget": self.budget,
                                      "queried": sorted(self.used)}))

    def available(self):
        return {r: c for r, c in self.p["query_cost"].items() if int(r) not in self.used and c <= self.budget}

    def submit(self, request):
        """Check and freeze the request before disclosing the next observation."""
        if self.done or not isinstance(request, dict):
            raise ValueError("invalid session request")
        mode = request.get("kind")
        post = Posterior(self.p, self.history)
        challenger = request.get("challenger")
        costs = self.available()
        if mode == "query":
            row = request.get("row")
            if type(row) is not int or str(row) not in costs:
                raise ValueError("query repeated, unavailable or unaffordable")
            prob(request.get("forecast"))
            expected = post.receipt(challenger, sorted(map(int, costs)), costs)
            if not same(request.get("receipt"), expected):
                raise ValueError("incorrect preregistered receipt")
            frozen = json.loads(json.dumps(request))
            label = self._episode.labels[row]
            self.used.add(row)
            self.budget -= costs[str(row)]
            self.history.append([row, label])
            result = {"row": row, "label": label, "remaining_budget": self.budget}
            self.transcript.append({"request": frozen, "result": result})
            return json.loads(json.dumps(result))
        if mode != "finish":
            raise ValueError("unknown request")
        rows = self.p["holdout_rows"]
        expected = post.receipt(challenger, rows, {})
        old = Posterior(self.p, self.history[:-1])
        sensitivity = [qstr(old.prediction(r)) for r in rows]
        forecasts = request.get("forecasts")
        if not isinstance(forecasts, list) or len(forecasts) != len(rows):
            raise ValueError("missing holdout forecasts")
        values = [prob(x) for x in forecasts]
        if not same(request.get("receipt"), expected) or not same(request.get("leave_last_out"), sensitivity):
            raise ValueError("incorrect final receipt")
        notes = request.get("notes")
        if not isinstance(notes, dict) or not all(isinstance(notes.get(k), str) and 0 < len(notes[k].strip()) <= 1000
                                                 for k in ("assumption", "limitation", "next_test")):
            raise ValueError("missing bounded research notes")
        self.transcript.append({"request": json.loads(json.dumps(request))})
        self.done = True
        truth = self._episode
        brier = sum((v-truth.labels[r])**2 for r, v in zip(rows, values, strict=True))/len(rows)
        noise = self.p["noise_tenths"]
        regret = sum((v-Fraction(noise+(10-2*noise)*((truth.target >> r) & 1), 10))**2
                     for r, v in zip(rows, values, strict=True))/len(rows)
        queries = [x for x in self.transcript if x["request"]["kind"] == "query"]
        prequential = sum((prob(x["request"]["forecast"])-x["result"]["label"])**2 for x in queries)
        mask = validate_program(challenger, self.p["n"], self.p["arity"])
        return {"valid": True, "work_verified": True, "holdout_brier": float(brier),
                "expected_brier_regret": float(regret), "prequential_brier": float(prequential/len(queries))
                if queries else None, "queries": len(queries), "spent": self.p["budget"]-self.budget,
                "challenger_truth_agreement": 1-(mask ^ truth.target).bit_count()/(1 << self.p["n"]),
                "outside_model": truth.outside, "true_class": truth.true_class}


def reference_request(p, arm="expanded", rng=None):
    """Public-only greedy reference, with core-only and random acquisition controls."""
    post = Posterior(p, p["history"])
    challenger = list(post.compound[post.best()])
    costs = {r: c for r, c in p["query_cost"].items()
             if int(r) not in p["queried"] and c <= p["remaining_budget"]}
    core = arm == "core"
    if costs and arm != "no_query":
        rows = sorted(map(int, costs))
        if arm == "random":
            row = rng.choice(rows)
        else:
            row = max(rows, key=lambda r: (post.prediction(r, core)*(1-post.prediction(r, core))/costs[str(r)], -r))
        return {"kind": "query", "row": row, "challenger": challenger, "forecast": qstr(post.prediction(row, core)),
                "receipt": post.receipt(challenger, rows, costs)}
    rows = p["holdout_rows"]
    old = Posterior(p, p["history"][:-1])
    return {"kind": "finish", "challenger": challenger, "forecasts": [qstr(post.prediction(r, core)) for r in rows],
            "receipt": post.receipt(challenger, rows, {}), "leave_last_out": [qstr(old.prediction(r)) for r in rows],
            "notes": {"assumption": "Noise and the in-language class prior are specified.",
                      "limitation": "The intervention response may lie outside the circuit grammar.",
                      "next_test": "Compare predictions on independently generated intervention combinations."}}


def trial(ep, arm="expanded"):
    session = ep.session()
    rng = random.Random(ep.public["id"]+":random-control")
    while True:
        request = reference_request(session.observation(), arm, rng)
        result = session.submit(request)
        if session.done:
            return {"observation": ep.public, "transcript": session.transcript}, result
