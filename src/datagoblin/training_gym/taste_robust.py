"""DG-TASTE-07: robust acquisition under competing hypothesis classes."""
from __future__ import annotations

import hashlib
import itertools as it
import json
import math
import random
from dataclasses import replace
from fractions import Fraction
from functools import lru_cache

from . import taste_acquisition as acq
from . import taste_prospective as prior

VERSION = "dg-taste-07-v1"
ARMS = ("base", "expanded", "robust", "random", "adaptive", "adaptive_stop")
PRIORS = {"base": (1, 1, 0), "nominal": (1, 1, 1), "skeptical": (4, 4, 1), "broad": (1, 1, 4)}


def extension_mask(code, n, arity):
    if not isinstance(code, list) or len(code) < 4 or any(type(x) is not int for x in code):
        raise ValueError("invalid extension")
    kind, threshold, flip, *ids = code
    if ids != sorted(set(ids)) or not arity < len(ids) <= n or any(not 0 <= i < n for i in ids):
        raise ValueError("invalid extension features")
    if flip not in (0, 1) or not ((kind == 0 and threshold == 0) or (kind == 1 and 2 <= threshold < len(ids))):
        raise ValueError("invalid extension operator")
    out = 0
    for row in range(1 << n):
        count = sum((row >> i) & 1 for i in ids)
        value = count % 2 if kind == 0 else int(count >= threshold)
        out |= (value ^ flip) << row
    return out


@lru_cache(maxsize=3)
def classes(n, arity):
    c, h = prior.grammar(n, arity)
    ext = {}
    for size in range(arity + 1, n + 1):
        for ids in it.combinations(range(n), size):
            for kind, threshold in [(0, 0), *((1, k) for k in range(2, size))]:
                for flip in (0, 1):
                    code = [kind, threshold, flip, *ids]
                    mask = extension_mask(code, n, arity)
                    if mask not in c and mask not in h:
                        ext.setdefault(mask, tuple(code))
    return c, h, ext


def generate(root, split, task, index, difficulty=13):
    if not root:
        raise ValueError("root required")
    ep = prior.generate(root + ":" + VERSION, split, task, index, difficulty)
    p = dict(ep.public)
    seed = hashlib.sha256((VERSION + ":" + p["id"]).encode()).digest()
    rng = random.Random(int.from_bytes(seed, "big"))
    n, arity = p["n"], p["arity"]
    groups = classes(n, arity)
    names = ("core", "compound", "extension", "outside")
    # Balance each four-context block without exposing class through task or index.
    block = json.dumps([VERSION, root, split, difficulty, (task-1)//4, index//4])
    permutation = list(range(4))
    random.Random(int.from_bytes(hashlib.sha256(block.encode()).digest(), "big")).shuffle(permutation)
    category = permutation[(task-1+index) % 4]
    if category < 3:
        target = rng.choice(sorted(groups[category]))
    else:
        # Hold out multiplexers whose truth tables are absent from every supplied class.
        for _ in range(256):
            selector, *ids = rng.sample(range(n), n)
            flip = rng.randrange(2)
            target = 0
            for row in range(1 << n):
                a = (row >> ids[0]) & 1
                b = sum((row >> i) & 1 for i in ids[1:]) % 2
                target |= ((b if (row >> selector) & 1 else a) ^ flip) << row
            if all(target not in group for group in groups):
                break
        else:
            raise ValueError("no novel multiplexer")
    labels = {r: ((target >> r) & 1) ^ int(rng.randrange(10) < p["noise_tenths"]) for r in range(1 << n)}
    p.update(schema=VERSION, id=hashlib.sha256(seed).hexdigest()[:32],
             initial=[[r, labels[r]] for r, _ in p["initial"]], class_priors=PRIORS,
             extension_language="[kind,threshold,flip,sorted feature IDs]; use >arity features; "
                                "kind 0 parity (threshold 0), kind 1 threshold (2..size-1); flip 0 or 1.",
             language=p["language"].split("Prior is half")[0] +
             "Core, compound and extension have declared panel priors uniform over semantic functions. "
             "The earlier core/compound receipt retains its half-class prior. Some worlds are outside all classes.",
             protocol="Register an extension program and robust acquisition receipt alongside the earlier "
                      "compound challenger receipt. Certify class evidence, panel forecasts, exact query gains, "
                      "worst panel gain per cost and the final target forecast interval. Outcomes remain private.")
    return replace(ep, public=p, target=target, labels=labels, outside=category == 3, true_class=names[category])


@lru_cache(maxsize=3)
def support(n, arity):
    masks = tuple(m for group in classes(n, arity) for m in group)
    width = (len(masks) + 7) // 8
    rows = [bytearray(width) for _ in range(1 << n)]
    for i, mask in enumerate(masks):
        for row in range(len(rows)):
            if (mask >> row) & 1:
                rows[row][i // 8] |= 1 << (i % 8)
    return masks, tuple(int.from_bytes(x, "little") for x in rows)


class Moments(acq.Moments):
    def __init__(self, p, weights):
        all_masks, self.support = support(p["n"], p["arity"])
        width = (len(all_masks) + 7) // 8
        grouped = {}
        for i, mask in enumerate(all_masks):
            w = weights.get(mask, 0)
            if w:
                if w not in grouped:
                    grouped[w] = bytearray(width)
                grouped[w][i // 8] |= 1 << (i % 8)
        self.groups = [(w, int.from_bytes(bits, "little")) for w, bits in grouped.items()]
        self.total = sum(weights.values())
        self.noise = p["noise_tenths"]
        self.ones = {}


class Panel:
    def __init__(self, p):
        self.p = p
        self.classes = classes(p["n"], p["arity"])
        self.likelihood = {}
        noise = p["noise_tenths"]
        history = p["history"]
        for group in self.classes:
            for mask in group:
                wrong = sum(((mask >> r) & 1) != y for r, y in history)
                self.likelihood[mask] = noise**wrong * (10 - noise)**(len(history) - wrong)
        self.evidence = [Fraction(sum(self.likelihood[m] for m in group), len(group)*10**len(history))
                         for group in self.classes]
        self.panels = {}
        scale = math.lcm(*(len(g) for g in self.classes))
        for name, mass in PRIORS.items():
            weights = {m: self.likelihood[m]*w*(scale//len(group))
                       for group, w in zip(self.classes, mass, strict=True) if w for m in group}
            self.panels[name] = Moments(p, weights)

    def model_check(self, extension):
        mask = extension_mask(extension, self.p["n"], self.p["arity"])
        if mask not in self.classes[2]:
            raise ValueError("outside extension class")
        c, h, x = self.evidence
        base = (c+h)/2
        expanded = (c+h+x)/3
        fair = Fraction(1, 2**len(self.p["history"]))
        return {"class_evidence": list(map(prior.qstr, self.evidence)), "extension_bayes_factor": prior.qstr(x/base),
                "base_fair_coin_e": prior.qstr(fair/base), "expanded_fair_coin_e": prior.qstr(fair/expanded),
                "extension_posterior": prior.qstr(x/(c+h+x)), "alarm": fair/base >= 10,
                "extension_mask": str(mask), "extension_likelihood": prior.qstr(Fraction(
                    self.likelihood[mask], 10**len(self.p["history"]))),
                "class_sizes": [len(g) for g in self.classes]}

    def best_extension(self):
        group = self.classes[2]
        return list(group[max(group, key=lambda m: (self.likelihood[m], -m))])

    def receipt(self, extension):
        p = self.p
        targets = p["holdout_rows"]
        costs = {r: c for r, c in p["query_cost"].items()
                 if int(r) not in p["queried"] and c <= p["remaining_budget"]}
        fill = set(acq.exact_fill(costs, p["remaining_budget"]))
        risk = {k: v.risk(targets) for k, v in self.panels.items()}
        rows = []
        for r in sorted(map(int, costs)):
            cost = costs[str(r)]
            gain = {k: v.gain(r, targets)/cost for k, v in self.panels.items()}
            robust = min(gain[k] for k in ("nominal", "skeptical", "broad"))
            rows.append({"row": r, "cost": cost, "exact_fill": r in fill,
                         "gain_per_cost": {k: prior.qstr(v) for k, v in gain.items()},
                         "risk_after": {k: prior.qstr(risk[k]-v*cost) for k, v in gain.items()},
                         "robust_gain_per_cost": prior.qstr(robust)})
        intervals = []
        for t in targets:
            predictions = {k: v.probability(t) for k, v in self.panels.items()}
            intervals.append({"row": t, "predictions": {k: prior.qstr(v) for k, v in predictions.items()},
                              "range": [prior.qstr(min(predictions.values())), prior.qstr(max(predictions.values()))]})
        return {"model_check": self.model_check(extension), "risk": {k: prior.qstr(v) for k, v in risk.items()},
                "queries": rows, "target_intervals": intervals, "spent": p["budget"]-p["remaining_budget"]}


def activate(receipt):
    check = receipt["model_check"]
    return check["alarm"] or Fraction(check["extension_posterior"]) >= Fraction(1, 3)


def select(receipt, arm, rng):
    if arm not in ARMS:
        raise ValueError("unknown arm")
    rows = [r for r in receipt["queries"] if r["exact_fill"]] or receipt["queries"]
    if not rows:
        return None
    if arm == "random":
        return rng.choice(rows)["row"]
    use_base = arm == "base" or (arm in ("adaptive", "adaptive_stop") and not activate(receipt))

    def value(r):
        if use_base or arm == "expanded":
            return Fraction(r["gain_per_cost"]["base" if use_base else "nominal"])
        return Fraction(r["robust_gain_per_cost"])
    best = max(rows, key=lambda r: (value(r), -r["row"]))
    if arm == "adaptive_stop" and value(best) < Fraction(1, 1000):
        return None
    return best["row"]


class Session(prior.Session):
    def submit(self, request):
        if self.done or not isinstance(request, dict):
            raise ValueError("invalid session request")
        panel = Panel(self.observation())
        if not prior.same(request.get("robust_receipt"), panel.receipt(request.get("extension"))):
            raise ValueError("incorrect robust acquisition receipt")
        return super().submit(request)


def reference_request(p, arm, rng):
    post = prior.Posterior(p, p["history"])
    panel = Panel(p)
    extension = panel.best_extension()
    receipt = panel.receipt(extension)
    row = select(receipt, arm, rng)
    challenger = list(post.compound[post.best()])
    costs = {str(x["row"]): x["cost"] for x in receipt["queries"]}
    use_base = arm == "base" or (arm in ("adaptive", "adaptive_stop") and not activate(receipt))
    forecast = panel.panels["base" if use_base else "nominal"].probability
    common = {"challenger": challenger, "extension": extension, "robust_receipt": receipt}
    if row is not None:
        return {**common, "kind": "query", "row": row, "forecast": prior.qstr(forecast(row)),
                "receipt": post.receipt(challenger, sorted(map(int, costs)), costs)}
    targets = p["holdout_rows"]
    old = prior.Posterior(p, p["history"][:-1])
    return {**common, "kind": "finish", "forecasts": [prior.qstr(forecast(t)) for t in targets],
            "receipt": post.receipt(challenger, targets, {}),
            "leave_last_out": [prior.qstr(old.prediction(t)) for t in targets],
            "notes": {"assumption": "The panel varies class priors at fixed noise.",
                      "limitation": "Unmodeled mechanisms may defeat all panel predictions.",
                      "next_test": "Register and test an intervention that discriminates a new mechanism."}}


def trial(ep, arm="robust"):
    session = Session(ep)
    rng = random.Random(ep.public["id"] + ":random-control")
    while True:
        request = reference_request(session.observation(), arm, rng)
        result = session.submit(request)
        if session.done:
            receipt = request["robust_receipt"]
            result["base_alarm"] = receipt["model_check"]["alarm"]
            result["extension_posterior"] = float(Fraction(receipt["model_check"]["extension_posterior"]))
            result["mean_panel_width"] = sum(float(Fraction(x["range"][1])-Fraction(x["range"][0]))
                                             for x in receipt["target_intervals"])/len(receipt["target_intervals"])
            return {"observation": ep.public, "transcript": session.transcript}, result
