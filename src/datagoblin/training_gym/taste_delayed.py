"""DG-TASTE-11: delayed research value and transferable certificates."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import statistics as stats
from functools import cache
from pathlib import Path

import numpy as np

VERSION = "dg-taste-11-v1"
NAMES = ("inspect_x", "inspect_y", "compile", "certify", "direct_parity", "submit")
COST = (1, 1, 1, 1, 3, 0)
PRICE = (.004, .004, .003, .004, .018, 0.)
SUBMIT = 5
ARMS = ("stop", "greedy", "lookahead2", "local_full", "random", "learned", "shuffled", "oracle")


def generate(root, split, task, index, level):
    if not root or split not in ("train", "dev", "test") or not 1 <= task <= 12:
        raise ValueError("invalid root, split or task")
    if level not in (22, 23, 24) or index < 0:
        raise ValueError("invalid level or index")
    seed = hashlib.sha256(json.dumps([VERSION, root, split, task, index, level]).encode()).hexdigest()
    rng = random.Random(int(seed, 16))
    rates = [rng.choice((4, 5, 6))] + [rng.choice((3, 5, 5, 5, 7)) for _ in range(4)]
    p = {"schema": VERSION, "id": seed[:32], "task": task, "level": level, "split": split,
         "prior_tenths": rates, "target_weights": [[rng.randint(1, 4) for _ in range(3)] for _ in range(2)],
         "budget": 5 + 2*(level-22), "compile_steps": level-21, "cost": list(COST), "price": list(PRICE),
         "abstain_price": rng.choice((.22, .25)), "actions": list(NAMES),
         "protocol": "Two phases share g; local x,y are independent. Predict x XOR y, g XOR x XOR y, and g. "
                     "Compile returns no observation; certify reveals g after compile_steps and persists. "
                     "Direct reveals local parity. Submit ends phase. Minimize weighted Brier or abstention "
                     "loss averaged over phases, plus action prices."}
    return p, sum(int(rng.randrange(10) < q) << i for i, q in enumerate(rates))


class World:
    def __init__(self, p):
        self.p = p
        self.initial = (0, p["budget"], 0, 0, (1 << 32)-1)
        self.mass = [math.prod(q if h >> i & 1 else 10-q for i, q in enumerate(p["prior_tenths"]))
                     for h in range(32)]
        self.masks = [tuple(sum(1 << h for h in range(32) if self.bit(phase, a, h)) for a in (0, 1, 3, 4))
                      for phase in range(2)]
        self.opt = cache(self._opt)
        self.risk = cache(self._risk)
        self.weight = cache(self._weight)
        self.local = cache(self._local)

    @staticmethod
    def bit(phase, a, h):
        x, y, g = (h >> (1+2*phase)) & 1, (h >> (2+2*phase)) & 1, h & 1
        return {0: x, 1: y, 3: g, 4: x ^ y}[a]

    def _weight(self, mask):
        return sum(w for h, w in enumerate(self.mass) if mask >> h & 1)

    def available(self, s):
        phase, rem, progress, used, _ = s
        if phase == 2:
            return []
        return [a for a in range(6) if self.p["cost"][a] <= rem and (
            a == SUBMIT or (a in (0, 1, 4) and not used >> a & 1)
            or (a == 2 and progress < self.p["compile_steps"])
            or (a == 3 and progress == self.p["compile_steps"]))]

    def _risk(self, s):
        phase, _, _, _, belief = s
        if phase == 2:
            return 0., [], [], []
        _, _, g, parity = self.masks[phase]
        probs = [self.weight(belief & m)/self.weight(belief) for m in (parity, g ^ parity, g)]
        risks = [q*(1-q) for q in probs]
        abstain = [v > self.p["abstain_price"] for v in risks]
        weights = self.p["target_weights"][phase]
        loss = sum(w*min(v, self.p["abstain_price"]) for w, v in zip(weights, risks, strict=True))/sum(weights)/2
        return loss, probs, risks, abstain

    def branches(self, s, a):
        phase, rem, progress, used, belief = s
        if a == SUBMIT:
            return [(1., (phase+1, rem, progress, 0, belief), None)]
        rem -= self.p["cost"][a]
        if a == 2:
            return [(1., (phase, rem, progress+1, used, belief), None)]
        if a == 3:
            progress += 1
        mask = self.masks[phase][(0, 1, 3, 4).index(a)]
        used |= 1 << a
        return [(self.weight(b)/self.weight(belief), (phase, rem, progress, used, b), y)
                for y, b in enumerate((belief & ~mask, belief & mask)) if b]

    def q(self, s, a, continuation):
        price = self.p["price"][a] + (self.risk(s)[0] if a == SUBMIT else 0.)
        return price + sum(prob*continuation(child) for prob, child, _ in self.branches(s, a))

    def _opt(self, s):
        if s[0] == 2:
            return 0., SUBMIT
        value, negative_action = min((self.q(s, a, lambda c: self.opt(c)[0]), -a) for a in self.available(s))
        return value, -negative_action

    def _local(self, s, depth):
        base = self.risk(s)[0]
        if not depth or s[0] == 2:
            return base
        return min([base, *[self.q(s, a, lambda c: self.local(c, depth-1))
                            for a in self.available(s) if a != SUBMIT]])

    def features(self, s, a):
        phase, rem, progress, used, belief = s
        risk, probs, _, _ = self.risk(s)
        one = risk-self.q(s, a, lambda c: self.risk(c)[0])
        two = risk-self.q(s, a, lambda c: self.local(c, 1))
        weights = self.p["target_weights"][phase]
        future = self.p["target_weights"][1]
        return [float(a == i) for i in range(5)] + [phase, rem, progress, self.p["compile_steps"]-progress,
            float(bool(used & 1)), float(bool(used & 2)), float(bool(used & 16)), belief.bit_count(), risk,
            *[q*(1-q) for q in probs], one, two, self.p["cost"][a], self.p["price"][a],
            *[w/sum(weights) for w in weights], future[2]/sum(future), self.p["abstain_price"]]

    def labels(self):
        todo, seen = [self.initial], set()
        while todo:
            s = todo.pop()
            if s in seen or s[0] == 2:
                continue
            seen.add(s)
            stop = self.q(s, SUBMIT, lambda c: self.opt(c)[0])
            for a in self.available(s):
                if a != SUBMIT:
                    yield {"state": list(s), "action": a, "features": self.features(s, a),
                           "advantage": stop-self.q(s, a, lambda c: self.opt(c)[0])}
                todo.extend(child for _, child, _ in self.branches(s, a))

    def certificate(self, s, a):
        risk, probs, risks, abstain = self.risk(s)
        frontier = []
        for i in self.available(s):
            frontier.append({"action": i, "cost": self.p["cost"][i], "price": self.p["price"][i],
                             "branches": [{"p": q, "state": list(child), "result": y,
                                           "continuation": self.opt(child)[0]}
                                          for q, child, y in self.branches(s, i)],
                             "optimal_loss": self.q(s, i, lambda c: self.opt(c)[0]),
                             "local_gain": None if i == SUBMIT else risk-self.q(s, i, lambda c: self.risk(c)[0])})
        return {"state": list(s), "posterior_mass": self.weight(s[-1]), "forecast": probs, "risk": risks,
                "abstain": abstain, "current_loss": risk, "frontier": frontier, "action": a,
                "oracle_loss": self.opt(s)[0], "regret": self.q(s, a, lambda c: self.opt(c)[0])-self.opt(s)[0]}


def fit(worlds, shuffle=False):
    rows = [r for w in worlds for r in w.labels()]
    x, y = np.array([r["features"] for r in rows]), np.array([r["advantage"] for r in rows])
    if shuffle:
        y = np.random.default_rng(1111).permutation(y)
    mean, scale = x.mean(0), x.std(0)
    scale[scale < 1e-12] = 1.
    z = (x-mean)/scale
    coef = np.linalg.solve(z.T@z+10*np.eye(z.shape[1]), z.T@(y-y.mean()))
    return (mean, scale, coef, float(y.mean())), len(rows)


def select(w, s, arm, model=None, threshold=0.):
    available = w.available(s)
    if arm == "stop" or available == [SUBMIT]:
        return SUBMIT
    if arm == "oracle":
        return w.opt(s)[1]
    if arm == "random":
        return random.Random(w.p["id"]+str(s)).choice(available)
    actions = [a for a in available if a != SUBMIT]
    if arm in ("greedy", "lookahead2", "local_full"):
        depth = s[1]-1 if arm == "local_full" else int(arm == "lookahead2")
        score, a = max((w.risk(s)[0]-w.q(s, a, lambda c: w.local(c, depth)), a) for a in actions)
        return a if score > 1e-12 else SUBMIT
    mean, scale, coef, intercept = model
    score, a = max((float((np.array(w.features(s, a))-mean)/scale@coef+intercept), a) for a in actions)
    return a if score > threshold else SUBMIT


def expected(w, arm, model=None, threshold=0.):
    @cache
    def visit(s):
        if s[0] == 2:
            return 0.
        return w.q(s, select(w, s, arm, model, threshold), visit)
    return visit(w.initial)


def trace(w, hidden, arm="oracle", model=None, threshold=0.):
    s, records = w.initial, []
    while s[0] < 2:
        a = select(w, s, arm, model, threshold)
        row = w.certificate(s, a)
        y = None if a in (2, SUBMIT) else w.bit(s[0], a, hidden)
        s = next(child for _, child, outcome in w.branches(s, a) if outcome == y)
        records.append({**row, "result": y})
    return records


def verify(p, hidden, records):
    w = World(p)
    s = w.initial
    if not isinstance(records, list) or len(records) > p["budget"]+2:
        return False
    for row in records:
        if (not isinstance(row, dict) or s[0] == 2 or type(row.get("action")) is not int
                or row["action"] not in w.available(s)):
            return False
        a = row["action"]
        y = None if a in (2, SUBMIT) else w.bit(s[0], a, hidden)
        if json.dumps(row, sort_keys=True) != json.dumps({**w.certificate(s, a), "result": y}, sort_keys=True):
            return False
        s = next(child for _, child, outcome in w.branches(s, a) if outcome == y)
    return s[0] == 2


def policy_resources(w, arm, model=None, threshold=0.):
    """Exact expectation over the same latent world distribution as expected loss."""
    @cache
    def visit(s):
        if s[0] == 2:
            return np.zeros(9)
        a = select(w, s, arm, model, threshold)
        out = np.zeros(9)
        out[a] = 1
        out[6] = w.p["cost"][a]
        # Submission in phase 2 with a valid shared certificate.
        out[7] = float(a == SUBMIT and s[0] == 1 and s[2] > w.p["compile_steps"])
        out[8] = float(a == SUBMIT and s[0] == 0 and s[2] > w.p["compile_steps"])
        return out+sum((prob*visit(child) for prob, child, _ in w.branches(s, a)), np.zeros(9))
    return visit(w.initial)


def campaign(roots, count, levels):
    if set(roots) != {"train", "dev", "test"} or not all(roots.values()) or len(set(roots.values())) != 3:
        raise ValueError("distinct roots required")
    data = {s: [World(generate(root, s, t, i, d)[0]) for d in levels for t in range(1, 13) for i in range(count)]
            for s, root in roots.items()}
    models = {}
    for arm in ("learned", "shuffled"):
        model, n = fit(data["train"], arm == "shuffled")
        threshold = min((-.005, 0., .002, .005, .01, .02, .05, math.inf), key=lambda k: (
            stats.mean(expected(w, arm, model, k) for w in data["dev"]), -k))
        models[arm] = model, threshold
    values = {arm: [expected(w, arm, *models.get(arm, (None, 0.))) for w in data["test"]] for arm in ARMS}
    resources = {arm: np.mean([policy_resources(w, arm, *models.get(arm, (None, 0.)))
                               for w in data["test"]], axis=0).tolist() for arm in ARMS}
    contrasts = {}
    for arm in ("greedy", "lookahead2", "local_full", "shuffled", "stop"):
        delta = [a-b for a, b in zip(values["learned"], values[arm], strict=True)]
        rng = random.Random(1111)
        boot = sorted(stats.mean(rng.choices(delta, k=len(delta))) for _ in range(2000))
        contrasts[arm] = {"mean": stats.mean(delta), "ci95": [boot[50], boot[1949]]}
    return {"schema": VERSION, "worlds": {s: len(v) for s, v in data.items()}, "train_action_labels": n,
            "mean_loss": {a: stats.mean(v) for a, v in values.items()}, "contrasts": contrasts,
            "resources": {a: dict(zip((*NAMES, "spend", "second_submit_certified", "first_submit_certified"),
                                      v, strict=True)) for a, v in resources.items()},
            "thresholds": {a: t if math.isfinite(t) else "never" for a, (_, t) in models.items()}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("bench", "labels", "states"))
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--levels", type=int, nargs="+", choices=(22, 23, 24), default=[22, 23, 24])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.count < 1 or len(set(args.levels)) != len(args.levels):
        parser.error("positive count and distinct levels required")
    splits = ("train", "dev", "test") if args.mode == "bench" else ("train",)
    roots = {s: os.environ.get("DG_TASTE11_"+s.upper()+"_ROOT") for s in splits}
    if not all(roots.values()) or len(set(roots.values())) != len(roots):
        parser.error("distinct evaluator-only roots required")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        try:
            if args.mode == "bench":
                json.dump(campaign(roots, args.count, args.levels), out, indent=2, allow_nan=False)
            else:
                for level in args.levels:
                    for task in range(1, 13):
                        for i in range(args.count):
                            p, hidden = generate(roots["train"], "train", task, i, level)
                            w = World(p)
                            if args.mode == "states":
                                for row in w.labels():
                                    out.write(json.dumps({"id": p["id"], "observation": p, **row})+"\n")
                            else:
                                records = trace(w, hidden)
                                if not verify(p, hidden, records):
                                    raise AssertionError("trace mismatch")
                                out.write(json.dumps({"observation": p, "work": records})+"\n")
        except Exception:
            out.close()
            args.output.unlink()
            raise


if __name__ == "__main__":
    main()
