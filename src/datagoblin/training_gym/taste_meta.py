"""DG-TASTE-10: finite cost-aware research metacontrol proxy."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import statistics as stats
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

VERSION = "dg-taste-10-v1"
ACTIONS = ("reason", "search", "experiment", "replicate")
COST = (1, 2, 2, 1)
PRICE = (0.0015, 0.005, 0.004, 0.002)
ARMS = ("stop", "fixed", "myopic", "random", "learned", "shuffled", "oracle")


def generate(root, split, task, index, level):
    if not root or split not in ("train", "dev", "test") or not 1 <= task <= 12:
        raise ValueError("invalid root, split or context")
    if level not in (19, 20, 21) or index < 0:
        raise ValueError("invalid level or index")
    key = json.dumps([VERSION, root, split, task, index, level])
    seed = hashlib.sha256(key.encode()).hexdigest()
    rng = random.Random(int(seed, 16))
    n = level - 16
    targets = 3 + (level - 19)
    prior = [rng.randint(1, 5) for _ in range(n)]
    rates = [[rng.choice([1, 2, 3, 7, 8, 9]) for _ in range(n)] for _ in range(3)]
    # The fourth action repeats the physical experiment with fresh noise.
    rates.append(rates[2][:])
    truth = [[rng.choice([1, 1, 2, 8, 9, 9]) for _ in range(targets)] for _ in range(n)]
    # Context-dependent resource prices and signal profiles; a shared simulator.
    price = [round(x * (1 + (task % 4) / 4), 6) for x in PRICE]
    p = {"schema": VERSION, "id": seed[:32], "split": split, "task": task, "level": level,
         "prior": prior, "rates": rates, "targets": truth, "cost": list(COST), "price": price,
         "budget": 4 + 2 * (level - 19), "caps": [2 + (level == 21), 1, 1, 2],
         "abstain_price": rng.choice([0.19, 0.22, 0.25]), "core_count": 2}
    latent = rng.choices(range(n), weights=prior)[0]
    tape = [[int(rng.randrange(10) < rates[a][latent]) for _ in range(p["caps"][a])] for a in range(4)]
    outcomes = [int(rng.randrange(10) < t) for t in truth[latent]]
    return p, tape, outcomes


class World:
    def __init__(self, public):
        self.p = public
        self.initial = (0,) * 8
        self.opt = lru_cache(maxsize=None)(self._opt)
        self.stats = lru_cache(maxsize=None)(self._stats)

    def used(self, s, a):
        return s[2*a] + s[2*a+1]

    def remaining(self, s):
        return self.p["budget"] - sum(self.used(s, a)*c for a, c in enumerate(self.p["cost"]))

    def available(self, s):
        return [a for a in range(4) if self.used(s, a) < self.p["caps"][a]
                and self.p["cost"][a] <= self.remaining(s) and (a != 3 or self.used(s, 2))]

    def child(self, s, a, y):
        v = list(s)
        v[2*a+y] += 1
        return tuple(v)

    def _stats(self, s):
        p = self.p
        mass = [w * math.prod(r[a]**s[2*a+1] * (10-r[a])**s[2*a] for a in range(4))
                for w, r in zip(p["prior"], zip(*p["rates"], strict=True), strict=True)]
        norm = sum(mass)
        weights = [w/norm for w in mass]
        k = p["core_count"]
        cols = list(zip(*p["targets"], strict=True))
        full = [sum(w*x for w, x in zip(weights, t, strict=True))/10 for t in cols]
        core = [sum(w*x for w, x in zip(mass[:k], t[:k], strict=True))/(10*sum(mass[:k])) for t in cols]
        forecast = full if self.used(s, 1) else core
        risk = [q*(1-q)+(q-f)**2 for q, f in zip(full, forecast, strict=True)]
        abstain = [r > p["abstain_price"] for r in risk]
        stop = stats.mean(min(r, p["abstain_price"]) for r in risk)
        probs = [sum(w*x for w, x in zip(weights, row, strict=True))/10 for row in p["rates"]]
        return {"mass": mass, "weights": weights, "full": full, "forecast": forecast, "risk": risk,
                "abstain": abstain, "stop": stop, "probs": probs}

    def q(self, s, a, future):
        prob = self.stats(s)["probs"][a]
        return (self.p["price"][a] + (1-prob)*future(self.child(s, a, 0))
                + prob*future(self.child(s, a, 1)))

    def _opt(self, s):
        choices = [(self.stats(s)["stop"], -1)]
        choices.extend((self.q(s, a, lambda x: self.opt(x)[0]), a) for a in self.available(s))
        return min(choices)

    def features(self, s, a):
        st = self.stats(s)
        prob = st["probs"][a]
        myopic = st["stop"] - self.q(s, a, lambda x: self.stats(x)["stop"])
        return [float(a == i) for i in range(4)] + [
            self.remaining(s)/self.p["budget"], self.used(s, 1), self.used(s, a),
            st["stop"], sum(st["weights"][2:]), stats.mean((x-y)**2 for x, y in zip(
                st["full"], st["forecast"], strict=True)), prob*(1-prob),
            -sum(w*math.log(w) for w in st["weights"]), self.p["price"][a], myopic,
            myopic/self.p["cost"][a], self.p["abstain_price"], self.p["level"]-19,
        ]

    def certificate(self, s, a):
        st = self.stats(s)
        frontier = [{"action": i, "name": ACTIONS[i], "probability_positive": st["probs"][i],
                     "resource_cost": self.p["cost"][i], "utility_cost": self.p["price"][i],
                     "stop_after_negative": self.stats(self.child(s, i, 0))["stop"],
                     "stop_after_positive": self.stats(self.child(s, i, 1))["stop"],
                     "myopic_loss": self.q(s, i, lambda x: self.stats(x)["stop"]),
                     "optimal_continuation_loss": self.q(s, i, lambda x: self.opt(x)[0])}
                    for i in self.available(s)]
        loss = st["stop"] if a == -1 else next(x["optimal_continuation_loss"] for x in frontier if x["action"] == a)
        return {"state": list(s), "remaining": self.remaining(s), "mass": list(map(str, st["mass"])),
                "stop_forecasts": st["forecast"], "abstain": st["abstain"], "stop_loss": st["stop"],
                "frontier": frontier, "action": a, "oracle_loss": self.opt(s)[0],
                "decision_regret": max(0., loss-self.opt(s)[0])}

    def label_rows(self):
        # Full reachable state graph; every label derives from public model DP.
        todo, seen = [self.initial], set()
        while todo:
            s = todo.pop()
            if s in seen:
                continue
            seen.add(s)
            for a in self.available(s):
                yield {"state": list(s), "action": a, "features": self.features(s, a),
                       "advantage": self.stats(s)["stop"]-self.q(s, a, lambda x: self.opt(x)[0])}
                todo.extend(self.child(s, a, y) for y in (0, 1))


def fit(worlds, shuffle=False):
    rows = [r for w in worlds for r in w.label_rows()]
    x = np.array([r["features"] for r in rows])
    y = np.array([r["advantage"] for r in rows])
    if shuffle:
        y = np.random.default_rng(1010).permutation(y)
    mean, scale = x.mean(0), x.std(0)
    scale[scale < 1e-12] = 1
    z = (x-mean)/scale
    weights = np.linalg.solve(z.T@z+10*np.eye(z.shape[1]), z.T@(y-y.mean()))
    return (mean, scale, weights, float(y.mean())), len(rows)


def choice(w, s, arm, gate=None, threshold=0.):
    available = w.available(s)
    if not available or arm == "stop":
        return -1
    if arm == "oracle":
        return w.opt(s)[1]
    if arm == "fixed":
        return next(a for a in (0, 1, 2, 3) if a in available)
    if arm == "random":
        rng = random.Random(w.p["id"]+":"+str(s))
        return rng.choice([-1, *available])
    if arm == "myopic":
        return min([(w.stats(s)["stop"], -1), *[(w.q(s, a, lambda x: w.stats(x)["stop"]), a)
                                                 for a in available]])[1]
    mean, scale, weights, intercept = gate
    scores = [(float((np.array(w.features(s, a))-mean)/scale@weights+intercept), a) for a in available]
    score, a = max(scores)
    return a if score > threshold else -1


def expected(w, arm, gate=None, threshold=0.):
    @lru_cache(maxsize=None)
    def visit(s):
        a = choice(w, s, arm, gate, threshold)
        return w.stats(s)["stop"] if a == -1 else w.q(s, a, visit)
    return visit(w.initial)


def rollout(w, tape, outcomes, arm, gate=None, threshold=0., work=False):
    s, loss, counts, receipts, elapsed = w.initial, 0., [0]*4, [], 0.
    while True:
        start = time.process_time()
        a = choice(w, s, arm, gate, threshold)
        elapsed += time.process_time()-start
        if work:
            receipts.append(w.certificate(s, a))
        if a == -1:
            break
        y = tape[a][counts[a]]
        counts[a] += 1
        loss += w.p["price"][a]
        if work:
            receipts[-1]["result"] = y
        s = w.child(s, a, y)
    st = w.stats(s)
    full = stats.mean((q-y)**2 for q, y in zip(st["forecast"], outcomes, strict=True))
    selective = stats.mean(w.p["abstain_price"] if a else (q-y)**2 for q, y, a in zip(
        st["forecast"], outcomes, st["abstain"], strict=True))
    row = {"loss": selective+loss, "brier": full, "coverage": 1-stats.mean(st["abstain"]),
           "spend": w.p["budget"]-w.remaining(s), "price": loss, "actions": counts, "selector_cpu_s": elapsed}
    if work:
        row["work"] = receipts
    return row


def verify_trace(public, receipts, tape=None):
    """Replay a submitted work certificate, optionally against evaluator-owned observations."""
    w = World(public)
    s = w.initial
    if not isinstance(receipts, list) or not receipts or len(receipts) > sum(public["caps"])+1:
        return False
    for i, row in enumerate(receipts):
        if not isinstance(row, dict) or type(row.get("action")) is not int:
            return False
        a = row["action"]
        if a != -1 and a not in w.available(s):
            return False
        expected = w.certificate(s, a)
        payload = {k: v for k, v in row.items() if k != "result"}
        if json.dumps(payload, sort_keys=True) != json.dumps(expected, sort_keys=True):
            return False
        if a == -1:
            return i == len(receipts)-1 and "result" not in row
        y = row.get("result")
        if type(y) is not int or y not in (0, 1):
            return False
        if tape is not None and y != tape[a][w.used(s, a)]:
            return False
        s = w.child(s, a, y)
    return False


def campaign(roots, count, levels):
    if len(set(roots.values())) != 3 or not all(roots.values()):
        raise ValueError("distinct nonempty roots required")
    data = {split: [(World(p), tape, outcomes) for d in levels for task in range(1, 13) for i in range(count)
                    for p, tape, outcomes in [generate(root, split, task, i, d)]] for split, root in roots.items()}
    train = [w for w, _, _ in data["train"]]
    gates = {}
    for arm in ("learned", "shuffled"):
        gate, n = fit(train, arm == "shuffled")
        grid = (-.01, -.005, 0., .002, .005, .01, .02, .05, math.inf)
        t = min(grid, key=lambda x: (stats.mean(expected(w, arm, gate, x) for w, _, _ in data["dev"]), -x))
        gates[arm] = gate, t
    summary = {}
    rows = {}
    for arm in ARMS:
        gate, t = gates.get(arm, (None, 0.))
        results = []
        for public, tape, outcomes in data["test"]:
            # Fresh caches for timed action selection; no prior oracle or feature computation.
            w = World(public.p)
            r = rollout(w, tape, outcomes, arm, gate, t)
            r["expected_loss"] = expected(w, arm, gate, t)
            r["expected_regret"] = max(0., r["expected_loss"]-w.opt(w.initial)[0])
            results.append(r)
        rows[arm] = results
        summary[arm] = {k: stats.mean(r[k] for r in results) for k in (
            "loss", "brier", "coverage", "spend", "price", "selector_cpu_s", "expected_loss", "expected_regret")}
        summary[arm]["actions"] = [stats.mean(r["actions"][a] for r in results) for a in range(4)]
        summary[arm]["cpu_price_sensitivity"] = {str(k): stats.mean(r["loss"]+k*r["selector_cpu_s"] for r in results)
                                                  for k in (.01, .1)}
    contrasts = {}
    for control in ("stop", "myopic", "shuffled", "random"):
        d = [a["expected_loss"]-b["expected_loss"] for a, b in zip(rows["learned"], rows[control], strict=True)]
        rng = random.Random(1010)
        boot = sorted(stats.mean(rng.choices(d, k=len(d))) for _ in range(2000))
        contrasts[control] = {"mean": stats.mean(d), "ci95": [boot[50], boot[1949]]}
    return {"schema": VERSION, "worlds": {s: len(v) for s, v in data.items()}, "train_action_labels": n,
            "thresholds": {k: t if math.isfinite(t) else "never" for k, (_, t) in gates.items()},
            "summary": summary, "learned_expected_loss_contrasts": contrasts}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("bench", "labels", "states"))
    parser.add_argument("--levels", type=int, nargs="+", choices=(19, 20, 21), default=[19, 20, 21])
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.count < 1 or len(set(args.levels)) != len(args.levels):
        parser.error("positive count and distinct levels required")
    splits = ("train", "dev", "test") if args.mode == "bench" else ("train",)
    roots = {s: os.environ.get("DG_TASTE10_"+s.upper()+"_ROOT") for s in splits}
    if not all(roots.values()) or len(set(roots.values())) != len(roots):
        parser.error("provide distinct evaluator-only roots")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        if args.mode == "bench":
            json.dump(campaign(roots, args.count, args.levels), out, indent=2, allow_nan=False)
        else:
            for level in args.levels:
                for task in range(1, 13):
                    for i in range(args.count):
                        p, tape, outcomes = generate(roots["train"], "train", task, i, level)
                        w = World(p)
                        if args.mode == "states":
                            for label in w.label_rows():
                                out.write(json.dumps({"id": p["id"], "observation": p, **label})+"\n")
                            continue
                        row = rollout(w, tape, outcomes, "oracle", work=True)
                        if not verify_trace(p, row["work"], tape):
                            raise AssertionError("reference trace failed replay")
                        out.write(json.dumps({"observation": p, "work": row["work"]})+"\n")


if __name__ == "__main__":
    main()
