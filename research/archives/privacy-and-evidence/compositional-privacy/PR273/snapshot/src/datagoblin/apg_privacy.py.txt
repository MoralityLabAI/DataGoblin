"""APG-04..07: synthetic privacy accounting, factor oracle, boundary, distillation."""
import argparse
import hashlib
import itertools
import json
import math
import random
import secrets
import threading
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path

BUDGET, CAP = F(1, 4), F(3, 4)
PRIORS = (0, 1, 2, 3)
ALL = (*PRIORS, 4)


def canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(obj):
    return hashlib.sha256(canon(obj).encode()).hexdigest()


def signal(kind, x, a, b, c):
    return (a, b, a ^ x, a ^ b, x & c, b ^ (x & c), c, a ^ (b & x))[kind]


def weight(m, x, a):
    return 1 + (m == 2 and a == x) + (m == 3 and a != x) + 4 * (m == 4 and a == x)


class Fixture:
    def __init__(self, seed, zones=2, novel=False):
        rng = random.Random(seed)
        pool = (0, 1, 2, 3, 6) if not novel else (0, 1, 2, 4, 5, 6, 7)
        self.kinds = tuple(tuple(rng.sample(pool, 3)) for _ in range(zones))
        self.utility = tuple(rng.randint(1, 9) for _ in range(3 * zones))
        self.root = digest(self.kinds)
        self.seed = seed
        self.inspections = 0
        self.n = 3 * zones
        self.local = tuple(tuple(tuple((tuple(signal(k, x, a, b, c) for k in kinds), a)
                                        for a, b, c in itertools.product((0, 1), repeat=3))
                                 for x in (0, 1)) for kinds in self.kinds)
        self.factor = lru_cache(maxsize=4096)(self._factor)
        self.mass = lru_cache(maxsize=4096)(self._mass)

    def _factor(self, z, m, x, pattern):
        return sum(weight(m, x, a) for answers, a in self.local[z][x]
                   if all(t == -1 or t == v for t, v in zip(pattern, answers)))

    def _mass(self, transcript):
        result = []
        for m in ALL:
            pair = []
            for x in (0, 1):
                total = 1 + (m == 1 and x == 1)
                for z in range(len(self.local)):
                    total *= self.factor(z, m, x, transcript[3*z:3*z+3])
                pair.append(total)
            result.append(tuple(pair))
        return tuple(result)

    def brute(self, transcript):
        result = [[0, 0] for _ in ALL]
        for x in (0, 1):
            for rows in itertools.product(*(local[x] for local in self.local)):
                answers = tuple(v for row, _ in rows for v in row)
                if any(t != -1 and t != v for t, v in zip(transcript, answers)):
                    continue
                for m in ALL:
                    result[m][x] += (1 + (m == 1 and x == 1)) * math.prod(weight(m, x, a) for _, a in rows)
        return tuple(map(tuple, result))


def setbit(t, j, y):
    return t[:j] + (y,) + t[j+1:]


def confidence(pair):
    return F(max(pair), sum(pair))


def entropy(pair):
    return -sum(p * math.log2(p) for x in pair if (p := x / sum(pair)))


def inspect(f, t, j):
    f.inspections += 1
    before = f.mass(t)
    children = tuple((setbit(t, j, y), f.mass(setbit(t, j, y))) for y in (0, 1))
    costs, caps = [], []
    for m in ALL:
        a, b = before[m]
        p = F(b, a+b)
        cost, cap = F(0), F(0)
        for _, masses in children:
            c, d = masses[m]
            if not c+d:
                continue
            q = F(d, c+d)
            cap = max(cap, q, 1-q)
            if 0 < p < 1:
                cost += F(3, 2) * F(c+d, a+b) * (q-p)**2 / (p*(1-p))
        # Floating point is used here only as an independent diagnostic.
        mi = entropy((a, b))-sum(sum(masses[m])/(a+b)*entropy(masses[m])
                                  for _, masses in children if sum(masses[m]))
        assert mi <= float(cost)+1e-12
        costs.append(cost)
        caps.append(cap)
    return tuple(costs), tuple(caps), children


def options(f, t, spent, models=PRIORS):
    result = {}
    for j, v in enumerate(t):
        if v != -1:
            continue
        cost, cap, children = inspect(f, t, j)
        new = tuple(a+b for a, b in zip(spent, cost))
        if all(new[m] <= BUDGET and cap[m] <= CAP for m in models):
            result[j] = (new, children, cost, cap)
    return result


def expected_next(f, opt):
    new, children, _, _ = opt
    total = sum(sum(masses[0]) for _, masses in children)
    return sum(F(sum(masses[0]), total) * max((f.utility[k] for k in options(f, t, new)), default=0)
               for t, masses in children if sum(masses[0]))


def teacher(f, opts, horizon):
    return {j: F(f.utility[j]) + (expected_next(f, opt) if horizon > 1 else 0) for j, opt in opts.items()}


def features(f, j, opt, horizon):
    _, _, cost, cap = opt
    return (1.0, f.utility[j]/9, float(max(cost[m] for m in PRIORS)),
            float(max(cap[m] for m in PRIORS)), float(horizon > 1))


def choose(f, opts, horizon, policy, coef):
    if policy == "oracle":
        scores = teacher(f, opts, horizon)
    elif policy == "student":
        scores = {j: sum(a*b for a, b in zip(coef, features(f, j, opt, horizon))) for j, opt in opts.items()}
    elif policy == "fixed":
        scores = {j: -j for j in opts}
    else:
        scores = {j: f.utility[j] for j in opts}
    return max(scores, key=lambda j: (scores[j], -j))


def walk(f, policy, models=PRIORS, coef=(), collect=False):
    initial_inspections = f.inspections
    root = (-1,) * f.n
    initial = f.mass(root)
    leaves, samples = [], []
    worst = [confidence(p) for p in initial]
    max_spend = [F(0)] * len(ALL)

    def visit(t, spent, reward, horizon):
        for m, p in enumerate(f.mass(t)):
            if sum(p):
                worst[m] = max(worst[m], confidence(p))
                max_spend[m] = max(max_spend[m], spent[m])
        opts = options(f, t, spent, models) if horizon else {}
        if not opts:
            leaves.append((t, reward))
            return
        j = choose(f, opts, horizon, policy, coef)
        if collect:
            scores = teacher(f, opts, horizon)
            samples.append({"transcript": t, "horizon": horizon, "action": j,
                            "candidates": [{"query": k, "features": features(f, k, opt, horizon),
                                            "value": str(scores[k])} for k, opt in opts.items()]})
        new, children, _, _ = opts[j]
        for child, masses in children:
            if sum(masses[0]):
                visit(child, new, reward+f.utility[j], horizon-1)

    visit(root, (F(0),)*len(ALL), 0, 3)
    mi, utility = [], []
    for m, p in enumerate(initial):
        total = sum(p)
        assert sum(sum(f.mass(t)[m]) for t, _ in leaves) == total
        mi.append(entropy(p)-sum(sum(f.mass(t)[m])/total*entropy(f.mass(t)[m]) for t, _ in leaves))
        utility.append(sum(sum(f.mass(t)[m])/total*r for t, r in leaves))
    for m in models:
        assert worst[m] <= CAP and max_spend[m] <= BUDGET and mi[m] <= float(BUDGET)+1e-12
    return {"mi": mi, "utility": utility, "confidence": list(map(float, worst)),
            "spend": list(map(float, max_spend)), "inspections": f.inspections-initial_inspections}, samples


def fit(rows):
    data = [(c["features"], float(F(c["value"]))/18) for row in rows for c in row["candidates"]]
    coef = [0.0]*5
    for _ in range(250):
        grad = [0.0]*5
        for x, y in data:
            err = sum(a*b for a, b in zip(coef, x))-y
            for j, v in enumerate(x):
                grad[j] += err*v
        for j in range(5):
            coef[j] -= 0.35*(grad[j]/len(data)+0.001*coef[j])
    return coef


class Boundary:
    """Trusted in-process effect boundary; actor comes from authenticated transport.

    read_claim is an authoritative Store.read-shaped callback. The fixture does
    not use the untrusted Cairn projection as authority. External Store mutations
    must share a transaction with this boundary before production use.
    """
    def __init__(self, f, world, read_claim=None):
        self.f, self.world = f, world
        self.t, self.spent = (-1,)*f.n, (F(0),)*len(ALL)
        self.lock, self.version = threading.Lock(), 0
        self.allowed = {"a": set(range(f.n)), "b": set(range(f.n))}
        self.issued = {}
        self.read_claim = read_claim

    def _valid_claim(self, claim, j):
        if self.read_claim is None:
            return claim is None
        if not isinstance(claim, str) or len(claim) != 64:
            return False
        body = self.read_claim(claim)
        return isinstance(body, dict) and body.get("visibility") == "public" and body.get("task") == f"apg-query:{j}"

    def quote(self, actor, j, claim=None):
        with self.lock:
            if (type(j) is int and j in self.allowed.get(actor, ()) and
                    self._valid_claim(claim, j) and j in options(self.f, self.t, self.spent)):
                if len(self.issued) >= 64:
                    return None
                token = secrets.token_hex(16)
                self.issued[token] = (actor, j, self.version, claim)
                return token
            return None

    def commit(self, actor, token):
        with self.lock:
            if not isinstance(token, str) or token not in self.issued:
                return None
            owner, j, version, claim = self.issued[token]
            if owner != actor or version != self.version or j not in self.allowed.get(actor, ()):
                return None
            if not self._valid_claim(claim, j):
                return None
            opt = options(self.f, self.t, self.spent).get(j)
            if opt is None:
                return None
            self.spent = opt[0]
            self.t = setbit(self.t, j, self.world[j])
            self.version += 1
            self.issued.clear()
            return {"version": self.version, "query": j, "answer": self.world[j]}

    def revoke(self, actor):
        with self.lock:
            self.allowed.pop(actor, None)
            self.version += 1
            self.issued.clear()

    def dispatch(self, authenticated_actor, name, args):
        """MCP-shaped local adapter; transport authentication is external."""
        if not isinstance(args, dict):
            return None
        if name == "privacy_quote" and set(args) in ({"query"}, {"query", "claim"}):
            return self.quote(authenticated_actor, args["query"], args.get("claim"))
        if name == "privacy_commit" and set(args) == {"token"}:
            return self.commit(authenticated_actor, args["token"])
        return None


def boundary_test(f):
    count = 0
    for _ in range(32):
        b = Boundary(f, (0,)*f.n)
        opts = options(f, b.t, b.spent)
        assert len(opts) >= 2
        j, k = sorted(opts)[:2]
        qa = b.dispatch("a", "privacy_quote", {"query": j})
        qb = b.dispatch("b", "privacy_quote", {"query": k})
        assert qa and qb and b.commit("b", qa) is None
        assert b.dispatch("b", "privacy_commit", {"token": qa, "actor": "a"}) is None
        assert Boundary(f, (0,)*f.n).commit("a", qa) is None
        barrier = threading.Barrier(2)
        results = []
        def worker(actor, token):
            barrier.wait()
            results.append(b.commit(actor, token))
        threads = [threading.Thread(target=worker, args=(actor, q)) for actor, q in (("a", qa), ("b", qb))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert sum(r is not None for r in results) == 1
        assert b.commit("a", qa) is None and b.commit("b", qb) is None
        assert all(s <= BUDGET for s in b.spent[:4])
        count += 1
    b = Boundary(f, (0,)*f.n)
    q = b.quote("a", j)
    b.revoke("a")
    assert b.commit("a", q) is None and b.quote("a", j) is None
    claim = "1"*64
    claims = {claim: {"visibility": "public", "task": f"apg-query:{j}"}}
    b = Boundary(f, (0,)*f.n, claims.get)
    assert b.quote("a", j, "2"*64) is None
    assert b.quote("a", k, claim) is None
    q = b.quote("a", j, claim)
    assert q is not None
    claims.clear()  # authoritative revocation after quote; projection may remain stale
    assert b.commit("a", q) is None and b.version == 0
    claims[claim] = {"visibility": "public", "task": f"apg-query:{j}"}
    q = b.quote("a", j, claim)
    assert b.commit("a", q)["answer"] == 0
    return count


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    splits = {"train": [], "dev": [], "confirm": []}
    seen = set()
    for split, start, size in (("train", 1000, 24), ("dev", 2000, 8), ("confirm", 3000, 16)):
        seed = start
        while len(splits[split]) < size:
            f = Fixture(seed, novel=split == "confirm")
            seed += 1
            if f.root in seen or (split == "confirm" and not any(k in (4, 5, 7) for row in f.kinds for k in row)):
                continue
            seen.add(f.root)
            splits[split].append(f)
    manifest = {s: [{"root": f.root, "structure": f.kinds, "seed": f.seed, "utility": f.utility} for f in fs] for s, fs in splits.items()}
    (out/"splits.json").write_text(canon(manifest)+"\n")
    train = []
    for f in splits["train"]:
        _, rows = walk(f, "oracle", collect=True)
        original = f.mass
        f.mass = lru_cache(maxsize=4096)(f.brute)
        try:
            _, replay = walk(f, "oracle", collect=True)
            assert rows == replay
        finally:
            f.mass = original
        for row in rows:
            record = {"root": f.root, "split": "train", "family": "apg", "training_ready": False,
                      **row, "verifier": "brute-mass-rational-guard-two-step-v1"}
            train.append({**record, "receipt": digest(record)})
    coef = fit(train)
    with (out/"candidate_train.jsonl").open("w") as stream:
        for row in train:
            stream.write(canon(row)+"\n")
    comparisons = 0
    rng = random.Random(907)
    for fs in splits.values():
        for f in fs:
            for _ in range(8):
                t = tuple(rng.choice((-1, -1, 0, 1)) for _ in range(f.n))
                assert f.mass(t) == f.brute(t)
                comparisons += 1
    results = {}
    for split in ("dev", "confirm"):
        results[split] = {}
        for name, policy, models in (("nominal", "greedy", (0,)), ("robust_fixed", "fixed", PRIORS),
                                     ("robust_greedy", "greedy", PRIORS), ("wide_greedy", "greedy", ALL), ("teacher", "oracle", PRIORS),
                                     ("student", "student", PRIORS)):
            vals = [walk(f, policy, models, coef)[0] for f in splits[split]]
            results[split][name] = {
                "utility": sum(v["utility"][0] for v in vals)/len(vals),
                "mean_inspections": sum(v["inspections"] for v in vals)/len(vals),
                "in_family_violations": sum(any(v["confidence"][m] > float(CAP) or v["mi"][m] > float(BUDGET)+1e-12 for m in PRIORS) for v in vals),
                "ood_violations": sum(v["confidence"][4] > float(CAP) or v["mi"][4] > float(BUDGET)+1e-12 for v in vals),
                "worst_in_family_confidence": max(max(v["confidence"][:4]) for v in vals),
                "max_in_family_mi": max(max(v["mi"][:4]) for v in vals)}
    scale = Fixture(17, zones=12)
    t = (-1,)*scale.n
    assert scale.mass(t)[0] == (8**12, 8**12)
    for _ in range(64):
        t = tuple(rng.choice((-1, -1, -1, 0, 1)) for _ in range(scale.n))
        scale.mass(t)
    cache = scale.factor.cache_info()
    first = splits["train"][0]
    count = boundary_test(first)
    report = {"root_counts": {s: len(fs) for s, fs in splits.items()}, "mass_oracle_comparisons": comparisons,
              "scale_zones": 12, "scale_worlds": 2*8**12, "scale_local_rows": 12*2*8, "scale_factor_cache_hits": cache.hits,
              "scale_factor_cache_misses": cache.misses,
              "thread_races": count, "train_rows": len(train), "brute_replayed_train_rows": len(train), "train_candidate_labels": sum(len(r["candidates"]) for r in train),
              "student_coefficients": coef, "results": results, "training_ready": False}
    (out/"summary.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
