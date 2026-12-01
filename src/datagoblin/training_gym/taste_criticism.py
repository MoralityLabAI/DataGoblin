"""DG-TASTE-08: sequential criticism and constructed, preregistered theories."""
from __future__ import annotations

import hashlib
import itertools as it
import json
import random
from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

from . import taste_acquisition as acq
from . import taste_prospective as old
from .taste_gym import SPLITS, TASKS

VERSION = "dg-taste-08-v1"
ARMS = ("base", "base_selective", "random", "replacement", "criticism", "hard_replace", "gated", "selective")
Q = old.qstr


def compile_theory(code, n):
    """Bounded recursive DSL; fixed-width prefix code cost, exact truth mask."""
    full = (1 << (1 << n)) - 1
    inputs = [sum(((r >> i) & 1) << r for r in range(1 << n)) for i in range(n)]
    width = (2*n-1).bit_length()

    def visit(node, depth):
        if depth > 4 or not isinstance(node, list) or not node or type(node[0]) is not int:
            raise ValueError("invalid theory node or depth")
        tag = node[0]
        if tag == 0 and len(node) == 2:
            i = node[1]
            if type(i) is not int or not 0 <= i < 2*n:
                raise ValueError("invalid signed feature")
            return inputs[i//2] ^ (full if i%2 else 0), 3+width, 1
        if tag in (1, 2) and len(node) == 4:
            if tag == 1:
                op = node[1]
                if type(op) is not int or op not in (0, 1, 2):
                    raise ValueError("invalid binary operator")
                a, b = [visit(x, depth+1) for x in node[2:]]
                return old.gate(op, a[0], b[0]), 5+a[1]+b[1], 1+a[2]+b[2]
            a, b, c = [visit(x, depth+1) for x in node[1:]]
            return ((full ^ a[0]) & b[0]) | (a[0] & c[0]), 3+a[1]+b[1]+c[1], 1+a[2]+b[2]+c[2]
        if tag in (3, 4, 5) and len(node) == 3:
            k, ids = node[1:]
            if (type(k) is not int or not isinstance(ids, list) or not 2 <= len(ids) <= n
                    or any(type(i) is not int or not 0 <= i < 2*n for i in ids)
                    or ids != sorted(ids) or len({i//2 for i in ids}) != len(ids)
                    or not (k == 0 if tag == 4 else 1 <= k <= len(ids))):
                raise ValueError("invalid count operator")
            mask = 0
            for row in range(1 << n):
                count = sum(((row >> (i//2)) & 1) ^ (i%2) for i in ids)
                value = count % 2 if tag == 4 else int(count >= k if tag == 3 else count == k)
                mask |= value << row
            return mask, 3+2*n.bit_length()+width*len(ids), 1+len(ids)
        raise ValueError("unknown theory operator")

    mask, bits, nodes = visit(code, 0)
    if nodes > 15:
        raise ValueError("theory node limit exceeded")
    return mask, bits


@lru_cache(maxsize=3)
def library(n, arity):
    """Restricted reference search; the submitted DSL permits arbitrary nesting."""
    base = set().union(*map(set, old.grammar(n, arity)))
    out = {}

    def add(code):
        mask, bits = compile_theory(code, n)
        if mask not in base and (mask not in out or bits < out[mask][1]):
            out[mask] = (code, bits)

    for size in range(arity+1, n+1):
        for ids in it.combinations(range(n), size):
            for sign in (0, 1):
                literals = [2*i+sign for i in ids]
                add([4, 0, literals])
                for k in range(2, size):
                    add([3, k, literals])
    for i, j, k in it.permutations(range(n), 3):
        for sj, sk in it.product((0, 1), repeat=2):
            add([2, [0, 2*i], [0, 2*j+sj], [0, 2*k+sk]])
    return out


@dataclass(frozen=True)
class Episode:
    public: dict
    labels: dict
    target: int
    category: str


def generate(root, split, task, index, difficulty=16):
    if not root or split not in SPLITS or not 1 <= task <= 12 or index < 0 or difficulty not in (16, 17, 18):
        raise ValueError("invalid world parameters")
    seed = hashlib.sha256(json.dumps([VERSION, root, split, task, index, difficulty]).encode()).digest()
    rng = random.Random(int.from_bytes(seed, "big"))
    n, arity = difficulty-11, 2 if difficulty == 16 else 3
    core, compound = old.grammar(n, arity)
    candidates = library(n, arity)
    block = json.dumps([VERSION, root, split, difficulty, (task-1)//4, index//4])
    order = list(range(4))
    random.Random(int.from_bytes(hashlib.sha256(block.encode()).digest(), "big")).shuffle(order)
    cat = order[(task-1+index)%4]
    if cat < 3:
        target = rng.choice(sorted((core, compound, candidates)[cat]))
    else:
        for _ in range(128):
            ids = sorted(2*i+rng.randrange(2) for i in rng.sample(range(n), arity+1))
            target, _ = compile_theory([5, 2, ids], n)
            if target not in core and target not in compound and target not in candidates:
                break
        else:
            raise ValueError("no held-out search-family mechanism")
    noise = 1 if difficulty < 18 else 2
    labels = {r: ((target >> r) & 1) ^ int(rng.randrange(10) < noise) for r in range(1 << n)}
    rows = list(labels)
    rng.shuffle(rows)
    initial, query, held = (4, 12, 10) if n == 5 else (6, 18, 14) if n == 6 else (8, 24, 20)
    p = {"schema": VERSION, "id": hashlib.sha256(seed).hexdigest()[:32], "task": task,
         "family": TASKS[task-1], "difficulty": difficulty, "n": n, "arity": arity, "noise_tenths": noise,
         "features": old.FEATURES[task-1].split()[:n], "initial": [[r, labels[r]] for r in rows[:initial]],
         "query_rows": sorted(rows[initial:initial+query]),
         "holdout_rows": sorted(rows[initial+query:initial+query+held]),
         "budget": difficulty-12, "max_theories": 2, "abstention_loss": "1/5", "complexity_loss_per_bit": "1/2000",
         "theory_language": "[0,signed_feature]; [1,op,a,b] AND/OR/XOR; [2,selector,negative,positive] mux; "
         "[3,k,sorted_signed_features] at least k; [4,0,ids] parity; [5,k,ids] exactly k. "
         "Signed feature 2*i+s means x_i XOR s. Max depth 4, max 15 nodes. "
         "Prior odds at registration = 2^-ceil(description_bits/8). No retrospective likelihood credit.",
         "protocol": "register {code,registration}; query {row,forecast,receipt}; finish {forecasts,abstain,"
         "adopt,receipt,notes}. Include kind in every request. Freeze theory and prediction before evidence. "
         "adopt=-2 mixture,-1 base, or registered theory index; final forecasts must match. "
         "Receipts use reduced rational strings. Query cost one; score full Brier, selective loss and complexity."}
    return Episode(p, labels, target, ("core", "compound", "constructed", "heldout_search")[cat])


def singleton(p, mask, row):
    e = p["noise_tenths"]
    return Fraction(e+(10-2*e)*((mask >> row) & 1), 10)


class Model:
    def __init__(self, p):
        self.p = p
        self.post = old.Posterior(p, p["history"])
        self.base = acq.Moments(self.post)
        self.theories = p["theories"]
        self.odds = [Fraction(t["prior_odds"])*Fraction(t["prospective_lr"]) for t in self.theories]
        self.norm = 1+sum(self.odds)
        self.cache = {}
        self.search_cache = {}
        self.search_weights = {}
        candidates = library(p["n"], p["arity"])
        scale = max((bits+7)//8 for _, bits in candidates.values())
        for mask, (_, bits) in candidates.items():
            wrong = sum(((mask >> r) & 1) != y for r, y in p["history"])
            self.search_weights[mask] = (self.post.noise**wrong*(10-self.post.noise)**(len(p["history"])-wrong)
                                         * 2**(scale-(bits+7)//8))
        self.search_total = sum(self.search_weights.values())

    def search_probability(self, row):
        if row not in self.search_cache:
            ones = sum(w for m, w in self.search_weights.items() if (m >> row) & 1)
            self.search_cache[row] = (Fraction(self.post.noise, 10)
                                      + Fraction(10-2*self.post.noise, 10)*ones/self.search_total)
        return self.search_cache[row]

    def prediction(self, row):
        if row not in self.cache:
            parts = [self.base.probability(row), *[singleton(self.p, int(t["mask"]), row) for t in self.theories]]
            self.cache[row] = parts, sum(w*q for w, q in zip([1, *self.odds], parts, strict=True))/self.norm
        return self.cache[row]

    def gain(self, row, targets):
        qparts, q = self.prediction(row)
        accum = Fraction(0)
        for t in targets:
            tparts, pred = self.prediction(t)
            joint = self.base.covariance(row, t)+qparts[0]*tparts[0]
            joint += sum(w*a*b for w, a, b in zip(self.odds, qparts[1:], tparts[1:], strict=True))
            cov = joint/self.norm-q*pred
            accum += cov**2
        return accum/(len(targets)*q*(1-q))

    def registration(self, code):
        mask, bits = compile_theory(code, self.p["n"])
        if mask in self.post.core or mask in self.post.compound or any(int(t["mask"]) == mask for t in self.theories):
            raise ValueError("theory must be semantically new")
        wrong = [r for r, y in self.p["history"] if ((mask >> r) & 1) != y]
        return {"mask": str(mask), "description_bits": bits, "fit_mismatches": wrong,
                "prior_odds": Q(Fraction(1, 2**((bits+7)//8))), "prospective_lr": "1/1",
                "registered_after": len(self.p["history"])}

    def receipt(self):
        p = self.p
        targets = p["holdout_rows"]
        weights = [Fraction(1, self.norm), *[w/self.norm for w in self.odds]]
        rows = []
        if p["remaining_budget"]:
            for row in p["query_rows"]:
                if row in p["queried"]:
                    continue
                parts, q = self.prediction(row)
                between = sum(w*(x-q)**2 for w, x in zip(weights, parts, strict=True))
                rows.append({"row": row, "base": Q(parts[0]), "mixture": Q(q), "model_predictions": list(map(Q, parts)),
                             "between_model_variance": Q(between), "target_gain": Q(self.gain(row, targets)),
                             "search_probability": Q(self.search_probability(row)),
                             "search_disagreement": Q((self.search_probability(row)-parts[0])**2),
                             "base_gain": Q(self.base.gain(row, targets)),
                             "positive_lr": [Q(x/parts[0]) for x in parts[1:]],
                             "negative_lr": [Q((1-x)/(1-parts[0])) for x in parts[1:]]})
        e = [Fraction(v) for v in p["criticism_e"]]
        return {"base_evidence": self.post.model_evidence(), "theories": deepcopy(self.theories),
                "weights": list(map(Q, weights)), "critic_e": list(map(Q, e)), "mixture_e": Q(sum(e)/len(e)),
                "alarm": Fraction(p["peak_e"]) >= 4, "peak_e": p["peak_e"],
                "best_model": max(range(len(weights)), key=lambda i: (weights[i], -i))-1,
                "frontier": rows, "targets": [{"row": r, "base": Q(self.prediction(r)[0][0]),
                "mixture": Q(self.prediction(r)[1]), "model_predictions": list(map(Q, self.prediction(r)[0]))}
                for r in targets]}


class Session:
    def __init__(self, ep):
        self._episode = ep
        self.p = deepcopy(ep.public)
        self.p.update(history=deepcopy(self.p["initial"]), theories=[], queried=[], remaining_budget=self.p["budget"],
                      criticism_e=["1/1"]*4, peak_e="1/1")
        self.transcript = []
        self.done = False

    def observation(self):
        return deepcopy(self.p)

    def submit(self, req):
        if self.done or not isinstance(req, dict):
            raise ValueError("invalid request")
        p, model = self.p, Model(self.p)
        kind = req.get("kind")
        if kind == "register":
            if len(p["theories"]) >= p["max_theories"] or not p["remaining_budget"]:
                raise ValueError("registration unavailable")
            reg = model.registration(req.get("code"))
            if not old.same(req.get("registration"), reg):
                raise ValueError("incorrect registration receipt")
            p["theories"].append({**reg, "code": deepcopy(req["code"])})
            result = {"registered": len(p["theories"])-1}
        else:
            receipt = model.receipt()
            if not old.same(req.get("receipt"), receipt):
                raise ValueError("incorrect criticism receipt")
            if kind == "query":
                row = req.get("row")
                if (type(row) is not int or row not in p["query_rows"] or row in p["queried"]
                        or not p["remaining_budget"]):
                    raise ValueError("invalid query")
                old.prob(req.get("forecast"))
                label = self._episode.labels[row]
                parts, _ = model.prediction(row)
                base = parts[0]
                den = base if label else 1-base
                alternatives = (Fraction(1, 2), (base+Fraction(1, 2))/2, 1-base, model.search_probability(row))
                p["criticism_e"] = [Q(Fraction(v)*(q if label else 1-q)/den)
                                    for v, q in zip(p["criticism_e"], alternatives, strict=True)]
                p["peak_e"] = Q(max(Fraction(p["peak_e"]), sum(map(Fraction, p["criticism_e"]))/4))
                for t, q in zip(p["theories"], parts[1:], strict=True):
                    t["prospective_lr"] = Q(Fraction(t["prospective_lr"])*(q if label else 1-q)/den)
                p["queried"].append(row)
                p["history"].append([row, label])
                p["remaining_budget"] -= 1
                result = {"row": row, "label": label, "remaining_budget": p["remaining_budget"]}
            elif kind == "finish":
                forecasts, abstain = req.get("forecasts"), req.get("abstain")
                targets = p["holdout_rows"]
                if (not isinstance(forecasts, list) or not isinstance(abstain, list)
                        or len(forecasts) != len(targets) or len(abstain) != len(targets)
                        or any(type(x) is not bool for x in abstain) or type(req.get("adopt")) is not int
                        or not -2 <= req["adopt"] < len(p["theories"])):
                    raise ValueError("invalid finish")
                probs = [old.prob(v) for v in forecasts]
                adopt = req["adopt"]
                expected = [model.prediction(r)[1] if adopt == -2 else model.prediction(r)[0][adopt+1]
                            for r in targets]
                if probs != expected:
                    raise ValueError("forecasts must match adopted theory or mixture")
                notes = req.get("notes")
                if not isinstance(notes, dict) or not all(
                    isinstance(notes.get(k), str) and 0 < len(notes[k].strip()) <= 1000
                    for k in ("assumption", "limitation", "next_test")
                ):
                    raise ValueError("missing notes")
                ep = self._episode
                losses = [(q-ep.labels[r])**2 for r, q in zip(targets, probs, strict=True)]
                selected = [v for v, a in zip(losses, abstain, strict=True) if not a]
                bits = sum(t["description_bits"] for t in p["theories"])
                n = len(targets)
                selective = (sum(selected)+Fraction(p["abstention_loss"])*sum(abstain))/n
                result = {"valid": True, "work_verified": True, "brier": float(sum(losses)/n),
                          "selective_loss": float(selective), "coverage": len(selected)/n,
                          "accepted_brier": float(sum(selected)/len(selected)) if selected else None,
                          "penalized_loss": float(selective+bits*Fraction(p["complexity_loss_per_bit"])),
                          "registered": len(p["theories"]), "description_bits": bits, "adopt": adopt,
                          "best_model": receipt["best_model"],
                          "alarm": receipt["alarm"], "spent": len(p["queried"]), "category": ep.category}
                self.done = True
            else:
                raise ValueError("unknown request kind")
        entry = {"request": deepcopy(req)}
        if not self.done:
            entry["result"] = deepcopy(result)
        self.transcript.append(entry)
        return deepcopy(result)


def propose(p):
    known = {int(t["mask"]) for t in p["theories"]}
    options = []
    for mask, (code, bits) in library(p["n"], p["arity"]).items():
        if mask not in known:
            mismatches = sum(((mask >> r) & 1) != y for r, y in p["history"])
            options.append((3*mismatches+(bits+7)//8, bits, mask, code))
    return min(options)[-1]


def reference(p, arm, rng):
    model = Model(p)
    base_arm = arm in ("base", "base_selective")
    count, queries = len(p["theories"]), len(p["queried"])
    can_register = p["remaining_budget"] and count < p["max_theories"]
    due = count == 0 or (queries == 2 and p["theories"][-1]["registered_after"] < len(p["history"]))
    if not base_arm and can_register and due:
        code = propose(p)
        reg = model.registration(code)
        best_base = min(sum(((m >> r) & 1) != y for r, y in p["history"]) for m in model.post.weights)
        gate = len(reg["fit_mismatches"]) < best_base or Fraction(p["peak_e"]) >= 2
        if arm != "gated" or gate:
            return {"kind": "register", "code": code, "registration": reg}
    receipt = model.receipt()
    rows = receipt["frontier"]
    if rows:
        if arm == "random":
            choice = rng.choice(rows)
        elif base_arm:
            choice = max(rows, key=lambda r: (Fraction(r["base_gain"]), -r["row"]))
        else:
            def value(r):
                gain = Fraction(r["target_gain"])
                if arm in ("criticism", "selective", "gated"):
                    gain += Fraction(r["between_model_variance"])/4+Fraction(r["search_disagreement"])/8
                return gain
            choice = max(rows, key=lambda r: (value(r), -r["row"]))
        return {"kind": "query", "row": choice["row"],
                "forecast": choice["base" if base_arm else "mixture"],
                "receipt": receipt}
    adopt = -1 if base_arm else receipt["best_model"] if arm == "hard_replace" else -2
    forecasts = [r["mixture"] if adopt == -2 else r["model_predictions"][adopt+1] for r in receipt["targets"]]
    abstain = [arm in ("selective", "base_selective") and Fraction(q)*(1-Fraction(q)) > Fraction(p["abstention_loss"])
               for q in forecasts]
    return {"kind": "finish", "forecasts": forecasts, "abstain": abstain, "adopt": adopt,
            "receipt": receipt,
            "notes": {"assumption": "Independent observation noise and fixed registered theory.",
                      "limitation": "Candidate search is restricted and prospective odds depend on registration time.",
                      "next_test": "Compare a novel mechanism on new interventions before adoption."}}


def trial(ep, arm="criticism"):
    if arm not in ARMS:
        raise ValueError("unknown arm")
    session = Session(ep)
    rng = random.Random(ep.public["id"]+":random")
    while not session.done:
        grade = session.submit(reference(session.observation(), arm, rng))
    return {"observation": deepcopy(ep.public), "transcript": session.transcript}, grade
