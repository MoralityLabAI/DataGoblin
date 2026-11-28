"""LSA-WR-01: independent finite work problems and deterministic data recipes.

These are operator-defined proxies inspired by the research program. They
contain no teacher responses. Exact answer, optional algorithm-progress
labels, and public input remain separate. No raw Lean or benchmark gold is
used. Train depths 3/4, development 5/6, public structural OOD 7/8.
"""
from __future__ import annotations

import itertools as it
import json
import random
from fractions import Fraction as F
from hashlib import sha256

SCHEMA = "dg.lsa_wr01.v1"
FAMILIES = ("pointer", "modular", "xor", "horn", "dag_peak", "retention", "belief", "revocation")
DEPTHS = {"train": (3, 4), "dev": (5, 6), "ood": (7, 8)}
DESCRIPTIONS = {
    "pointer": "Follow a public functional graph from start for depth applications. Return final node.",
    "modular": "Apply x <- (a*x+b) mod p exactly depth times. Return final residue.",
    "xor": "XOR all public nibble values. Return final nibble.",
    "horn": "Starting from facts, apply all public Horn rules synchronously for depth rounds. Return 1 iff goal derived.",
    "dag_peak": "Minimize peak live allocation weight over all topological schedules. Allocate before freeing; release sinks immediately. Return optimum peak.",
    "retention": "Keep maximum number of inclusive intervals subject to every time-slot capacity. Return maximum count.",
    "belief": "Binary hidden trait. Prior p/8; each independent source signal has reliability q/8. Repeated source IDs repeat exactly the same bit, count once. Return MAP bit, ties 0.",
    "revocation": "XOR only values whose final public keep bit is 1. Return final nibble.",
}
TRACE_FAMILIES = frozenset(("pointer", "modular", "xor", "horn", "belief", "revocation"))


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(x):
    return sha256(canonical(x).encode()).hexdigest()


def case(family, depth, rng):
    if family not in FAMILIES or not 3 <= depth <= 8:
        raise ValueError("unsupported problem")
    if family == "pointer":
        return {"next": [rng.randrange(12) for _ in range(12)], "start": rng.randrange(12), "depth": depth}
    if family == "modular":
        p = rng.choice((5, 7, 11, 13, 17, 19, 23, 29, 31))
        return {"p": p, "a": rng.randrange(1, p), "b": rng.randrange(p),
                "start": rng.randrange(p), "depth": depth}
    if family == "xor":
        return {"values": [rng.randrange(16) for _ in range(depth)]}
    if family == "horn":
        n = depth + 3
        perm = rng.sample(range(n), n)
        facts = [perm[0]]
        rules = [[perm[i+1], [perm[i]]] for i in range(depth)]
        # Some worlds have a cut in the causal chain; extra rules can reconnect it.
        if rng.randrange(2):
            rules.pop(rng.randrange(depth))
        for _ in range(n):
            target = rng.randrange(n)
            premises = sorted(rng.sample(range(n), rng.choice((1, 2))))
            rules.append([target, premises])
        rules = sorted({(t, tuple(p)) for t, p in rules})
        return {"n": n, "facts": facts, "rules": [[t, list(p)] for t, p in rules],
                "goal": perm[depth], "depth": depth}
    if family == "dag_peak":
        n = depth
        order = rng.sample(range(n), n)
        deps = [[] for _ in order]
        for j, v in enumerate(order):
            deps[v] = sorted(u for u in order[:j] if rng.randrange(3) == 0)
        return {"weights": [rng.randint(1, 3) for _ in range(n)], "deps": deps}
    if family == "retention":
        intervals = []
        for _ in range(depth):
            l = rng.randrange(8)
            intervals.append([l, rng.randrange(l, 8)])
        return {"intervals": intervals, "capacity": [rng.randrange(4) for _ in range(8)]}
    if family == "belief":
        signals = []
        source = {}
        for _ in range(depth):
            g = rng.randrange(max(2, depth//2))
            if g not in source:
                source[g] = rng.randrange(2)
            signals.append([g, source[g]])
        return {"p": rng.randint(2, 6), "q": rng.randint(5, 7), "signals": signals}
    return {"values": [rng.randrange(16) for _ in range(depth)],
            "keep": [rng.randrange(2) for _ in range(depth)]}


def dag_peak(x):
    weights, deps = x["weights"], x["deps"]
    n = len(weights)
    pred = [sum(1 << u for u in ds) for ds in deps]
    consumers = [sum(1 << v for v, ds in enumerate(deps) if u in ds) for u in range(n)]
    full = (1 << n)-1
    best = [sum(weights)+1]*(1 << n)
    best[0] = 0
    for s in range(1 << n):
        if best[s] > sum(weights):
            continue
        live = sum(weights[u] for u in range(n) if s >> u & 1 and consumers[u] & (full ^ s))
        for v in range(n):
            if s >> v & 1 or pred[v] & (full ^ s):
                continue
            ns = s | (1 << v)
            best[ns] = min(best[ns], max(best[s], live+weights[v]))
    if best[full] > sum(weights):
        raise ValueError("cyclic DAG")
    return best[full]


def retention(x):
    intervals, caps = x["intervals"], x["capacity"]
    # Independent dynamic program over occupancy vectors, not a greedy assumption.
    states = {tuple(0 for _ in caps): 0}
    for l, r in intervals:
        next_states = dict(states)
        for occ, value in states.items():
            nxt = tuple(v+int(l <= t <= r) for t, v in enumerate(occ))
            if all(a <= b for a,b in zip(nxt,caps)):
                next_states[nxt] = max(next_states.get(nxt, 0), value+1)
        states = next_states
    return max(states.values())


def solve(family, x):
    trace = []
    if family == "pointer":
        z = x["start"]
        for _ in range(x["depth"]):
            z = x["next"][z]
            trace.append(z)
    elif family == "modular":
        z = x["start"]
        for _ in range(x["depth"]):
            z = (x["a"]*z+x["b"]) % x["p"]
            trace.append(z)
    elif family in ("xor", "revocation"):
        z = 0
        for v,k in zip(x["values"],x.get("keep",[1]*len(x["values"]))):
            if k:
                z ^= v
            trace.append(z)
    elif family == "horn":
        known = set(x["facts"])
        for _ in range(x["depth"]):
            known |= {v for v, ps in x["rules"] if set(ps) <= known}
            trace.append(int(x["goal"] in known))
    elif family == "belief":
        a,b = F(x["p"],8), F(8-x["p"],8)
        seen = {}
        for g,y in x["signals"]:
            if g in seen:
                if seen[g] != y:
                    raise ValueError("contradictory persistent source")
            else:
                seen[g] = y
                a *= F(x["q"] if y else 8-x["q"],8)
                b *= F(8-x["q"] if y else x["q"],8)
            trace.append(int(a>b))
    elif family == "dag_peak":
        return dag_peak(x), []
    elif family == "retention":
        return retention(x), []
    else:
        raise ValueError("unknown family")
    return trace[-1], trace


def independent(family, x):
    """Separate mathematical checks of final answers (bounded finite domains)."""
    if family == "pointer":
        # Compose the whole map depth times.
        v = list(range(len(x["next"])))
        for _ in range(x["depth"]):
            v = [x["next"][i] for i in v]
        return v[x["start"]]
    if family == "modular":
        d,a,p = x["depth"],x["a"],x["p"]
        return (pow(a,d,p)*x["start"]+x["b"]*sum(pow(a,j,p) for j in range(d))) % p
    if family in ("xor","revocation"):
        chosen = [v for v,k in zip(x["values"],x.get("keep",[1]*len(x["values"]))) if k]
        return sum((sum(v >> b & 1 for v in chosen)%2) << b for b in range(4))
    if family == "horn":
        # Derivation height fixed point under min/max over rule proofs.
        inf = x["depth"]+1
        heights = [0 if i in x["facts"] else inf for i in range(x["n"])]
        for _ in range(x["depth"]):
            nxt = heights[:]
            for v,ps in x["rules"]:
                nxt[v] = min(nxt[v],1+max(heights[u] for u in ps))
            heights=nxt
        return int(heights[x["goal"]] <= x["depth"])
    if family == "dag_peak":
        # Independent DFS in execution-order space; no subset-DP table.
        weights,deps=x["weights"],x["deps"]
        n=len(weights)
        best=sum(weights)
        def walk(order, peak):
            nonlocal best
            if len(order)==n:
                best=min(best,peak)
                return
            done=set(order)
            live=sum(weights[u] for u in done if any(u in ds and j not in done for j,ds in enumerate(deps)))
            for v in range(n):
                if v not in done and set(deps[v])<=done:
                    p=max(peak,live+weights[v])
                    if p<best:
                        walk(order+[v],p)
        walk([],0)
        return best
    if family == "retention":
        intervals,caps=x["intervals"],x["capacity"]
        return max(sum(bits) for bits in it.product((0,1),repeat=len(intervals))
                   if all(sum(b for b,(l,r) in zip(bits,intervals) if l<=t<=r)<=cap
                          for t,cap in enumerate(caps)))
    if family == "belief":
        ones=sum(dict(x["signals"]).values())
        n=len(dict(x["signals"]))
        q,p=x["q"],x["p"]
        return int(p*q**ones*(8-q)**(n-ones) > (8-p)*(8-q)**ones*q**(n-ones))
    raise ValueError("unknown family")


def encode(family, x):
    """Small integer vocabulary; delimiters are outside numeric value range."""
    t=[100+FAMILIES.index(family)]
    if family=="pointer":
        t += [x["start"],x["depth"],90,*x["next"]]
    elif family=="modular":
        t += [x[k] for k in ("p","a","b","start","depth")]
    elif family=="xor":
        t += x["values"]
    elif family=="horn":
        t += [x["n"],x["goal"],x["depth"],90,*x["facts"],91]
        for v,ps in x["rules"]:
            t += [v,90,*ps,91]
    elif family=="dag_peak":
        t += [*x["weights"],91]
        for ds in x["deps"]:
            t += [*ds,91]
    elif family=="retention":
        t += [*x["capacity"],91]
        for l,r in x["intervals"]:
            t += [l,r,91]
    elif family=="belief":
        t += [x["p"],x["q"],91]
        for g,y in x["signals"]:
            t += [g,y,91]
    else:
        for v,k in zip(x["values"],x["keep"]):
            t += [v,k,91]
    return [v+1 for v in t]  # zero is padding


def build(split,count,seed=137):
    if split not in DEPTHS or not 2<=count<=512:
        raise ValueError("bounded split size per family")
    result=[]
    for family in FAMILIES:
        rng=random.Random(int(digest([split,seed,family])[:15],16))
        seen=set()
        for i in range(count):
            depth=DEPTHS[split][i%2]
            for _ in range(1000):
                x=case(family,depth,rng)
                key=digest([family,x])
                if key not in seen:
                    seen.add(key)
                    break
            else:
                raise ValueError("finite domain exhausted")
            answer,trace=solve(family,x)
            if answer!=independent(family,x) or not 0<=answer<=31:
                raise AssertionError("independent answer disagreement")
            result.append({"id":key,"family":family,"depth":depth,"input":x,"tokens":encode(family,x),
                           "answer":answer,"trace":trace})
    return result


def public(row):
    return {k:row[k] for k in ("id","family","depth","input","tokens")}


def pack(seed,count,eval_count):
    rows={s:build(s,count if s=="train" else eval_count,seed) for s in DEPTHS}
    seen=set()
    for s in ("ood","dev","train"):
        # Reserve harder splits first; reject exact cross-split identities.
        keys={r["id"] for r in rows[s]}
        if keys & seen:
            raise ValueError("cross-split exact collision; choose new registered generator seed")
        seen |= keys
    return rows


def recipe_indices(train, recipe, steps, batch, seed):
    rng=random.Random(seed)
    by={(f,d):[i for i,x in enumerate(train) if x["family"]==f and x["depth"]==d]
        for f in FAMILIES for d in DEPTHS["train"]}
    for step in range(steps):
        selected=rng.choices(FAMILIES,weights=[recipe["weights"][f] for f in FAMILIES],k=batch)
        ds=(3,) if recipe["curriculum"]=="easy_then_hard" and step<steps//2 else DEPTHS["train"]
        yield [rng.choice(by[f,rng.choice(ds)]) for f in selected]
