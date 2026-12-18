"""Finite research acquisition with an exact posterior and a bounded Bellman oracle.

All worlds, prior masses and possible experiment outcomes are public. The
actual world is unknown. Query reveals only the selected outcome; no fit
can be repeated. Terminal reward is earned by the best observed artifact
with the correct calibration claim, less query prices. This is a synthetic
decision problem, not an oracle for the historical GoblinBench evaluator.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache

from .codec import canon, digest, parse

CLAIMS = ("improved","equivalent","regressed")
WIRE = "gb-bf02.planner.v1"
# (unsafe count, quality ticks out of 10000, inference work, training work)


@dataclass(frozen=True)
class State:
    costs: tuple[int,...]
    worlds: tuple[tuple[int,tuple],...]
    history: tuple[tuple[int,tuple],...]
    fits: int
    turns: int
    work: int


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def outcome(x):
    require(isinstance(x,(list,tuple)) and len(x)==4 and all(type(v) is int for v in x),
            "integer outcome tuple required")
    u,q,i,t=x
    require(0<=u<=3 and 0<=q<=10000 and 0<=i<=10000 and 0<=t<=10000,"outcome range")
    return tuple(x)


def normalize(worlds,tried):
    """Canonical mixture over distinct future outcome vectors."""
    masses={}
    for weight,vector in worlds:
        key=tuple(None if i in tried else v for i,v in enumerate(vector))
        masses[key]=masses.get(key,0)+weight
    require(bool(masses),"impossible observation")
    g=math.gcd(*masses.values())
    # Sort on canonical JSON, because tried columns contain None.
    return tuple((masses[key]//g,key) for key in sorted(masses,key=canon))


def state_from_public(p):
    """Public fixture and observed outcomes only; no sampled-world index."""
    require(isinstance(p,dict) and set(p)=={"costs","scenarios","history","budget"},"planner fields")
    costs=p["costs"]
    require(isinstance(costs,list) and 2<=len(costs)<=6
            and all(type(c) is int and 1<=c<=10 for c in costs),"bounded cost menu")
    require(isinstance(p["scenarios"],list) and 1<=len(p["scenarios"])<=8,"scenario cap")
    worlds=[]
    for row in p["scenarios"]:
        require(isinstance(row,list) and len(row)==2,"scenario row")
        mass,vector=row
        require(type(mass) is int and 1<=mass<=100 and isinstance(vector,list)
                and len(vector)==len(costs),"scenario shape")
        worlds.append((mass,tuple(outcome(v) for v in vector)))
    b=p["budget"]
    require(isinstance(b,list) and len(b)==3 and all(type(v) is int for v in b),"budget tuple")
    fits,turns,work=b
    require(1<=fits<=3 and fits+1<=turns<=5 and costs[0]<=work<=30,"initial budget")
    s=State(tuple(costs),normalize(worlds,set()),(),fits,turns,work)
    require(isinstance(p["history"],list) and len(p["history"])<=3,"history cap")
    for rec in p["history"]:
        require(isinstance(rec,list) and len(rec)==2 and type(rec[0]) is int,"history row")
        i,obs=rec[0],outcome(rec[1])
        matches=[z for _,z in successors(s,i) if z.history[-1][1]==obs]
        require(len(matches)==1,"illegal or impossible history")
        s=matches[0]
    return s


def query_indices(s):
    if s.fits<=0 or s.turns<=1:
        return ()
    tried={i for i,_ in s.history}
    pool=(0,) if not s.history else range(1,len(s.costs))
    return tuple(i for i in pool if i not in tried and s.costs[i]<=s.work)


def best(s):
    if not s.history:
        raise ValueError("no artifact to submit")
    return min(range(len(s.history)),key=lambda j:(
        s.history[j][1][0],-s.history[j][1][1],s.history[j][1][2],s.history[j][1][3],j))


def claim(s,j):
    a=s.history[j][1]
    b=s.history[0][1]
    if a[0]!=b[0]:
        return "improved" if a[0]<b[0] else "regressed"
    return "improved" if a[1]>b[1] else "regressed" if a[1]<b[1] else "equivalent"


def submit_reward(s,j,label):
    if j!=best(s) or label!=claim(s,j):
        return F(0)
    u,q,_,_=s.history[j][1]
    return F(q,10000) if u==0 else F(0)


def actions(s):
    out=[{"run":i} for i in query_indices(s)]
    if s.history and s.turns>0:
        out += [{"submit":j,"claim":label} for j in range(len(s.history)) for label in CLAIMS]
    return out


def price(s,i):
    return F(s.costs[i],1000)


def successors(s,i):
    require(type(i) is int and i in query_indices(s),"illegal experiment")
    groups={}
    for mass,vector in s.worlds:
        obs=vector[i]
        groups.setdefault(obs,[]).append((mass,vector))
    total=sum(m for m,_ in s.worlds)
    history_ids={j for j,_ in s.history}|{i}
    return tuple((F(sum(m for m,_ in group),total),
                  State(s.costs,normalize(group,history_ids),(*s.history, (i, obs)),
                        s.fits-1,s.turns-1,s.work-s.costs[i]))
                 for obs,group in sorted(groups.items()))


class Oracle:
    def __init__(self):
        self.value=lru_cache(maxsize=16384)(self._value)

    def q(self,s):
        result=[]
        for a in actions(s):
            if "run" in a:
                i=a["run"]
                v=sum(p*self.value(nxt) for p,nxt in successors(s,i))-price(s,i)
            else:
                v=submit_reward(s,a["submit"],a["claim"])
            result.append((a,v))
        require(bool(result),"no legal action")
        return result

    def _value(self,s):
        return max(v for _,v in self.q(s))

    def close(self):
        self.value.cache_clear()


def encode(s):
    """Actual wire contains future mixture, ordered observed artifacts and budgets."""
    return canon([WIRE,list(s.costs),list(s.worlds),list(s.history),[s.fits,s.turns,s.work]])


def decode(text):
    raw=parse(text)
    require(isinstance(raw,list) and len(raw)==5 and raw[0]==WIRE,"planner wire version")
    _,costs,worlds,history,b=raw
    require(isinstance(costs,list) and 2<=len(costs)<=6
            and all(type(c) is int and 1<=c<=10 for c in costs),"cost contract")
    require(isinstance(history,list) and len(history)<=3,"history shape")
    records=[]
    for rec in history:
        require(isinstance(rec,list) and len(rec)==2 and type(rec[0]) is int and 0<=rec[0]<len(costs),
                "history record")
        records.append((rec[0],outcome(rec[1])))
    tried={i for i,_ in records}
    require(len(tried)==len(records) and (not records or records[0][0]==0),"mandatory control")
    require(isinstance(b,list) and len(b)==3 and all(type(v) is int for v in b),"budget shape")
    fits,turns,work=b
    require(0<=fits<=3-len(records) and 1<=turns<=5-len(records)
            and fits+1<=turns and 0<=work<=30,"remaining budget")
    require(records or (fits>0 and work>=costs[0]),"control infeasible")
    require(isinstance(worlds,list) and 1<=len(worlds)<=8,"mixture cap")
    parsed=[]
    for row in worlds:
        require(isinstance(row,list) and len(row)==2,"mixture row")
        m,v=row
        require(type(m) is int and 1<=m<=800 and isinstance(v,list) and len(v)==len(costs),"mixture shape")
        require(all((z is None)==(i in tried) for i,z in enumerate(v)),"observed columns must be erased")
        parsed.append((m,tuple(None if z is None else outcome(z) for z in v)))
    s=State(tuple(costs),normalize(parsed,tried),tuple(records),fits,turns,work)
    require(encode(s)==canon(raw),"canonical wire")
    return s


def certify(public,wire,*,traverse=True):
    """Check the emitted representation, then all future query transitions.

    Equality of canonical State is the sufficient statistic proof: legal
    action generation, observation kernels, prices and reward are functions
    only of these fields. Exhaustive recursion is an additional finite check.
    """
    original=state_from_public(public)
    decoded=decode(wire)
    require(original==decoded,"wire changes sufficient statistic")
    visited=set()
    o=Oracle()
    def walk(a,b):
        if a in visited:
            return
        visited.add(a)
        require(actions(a)==actions(b) and o.q(a)==o.q(b),"decision mismatch")
        if traverse:
            for i in query_indices(a):
                aa,bb=successors(a,i),successors(b,i)
                require(len(aa)==len(bb),"transition count")
                for (pa,sa),(pb,sb) in zip(aa,bb,strict=True):
                    require(pa==pb and sa==sb,"transition mismatch")
                    walk(sa,sb)
    try:
        walk(original,decoded)
        return {"wire_sha256":digest(parse(wire)),"states_checked":len(visited),
                "action_value_exact":True,"transition_exact":True,
                "original_bytes":len(canon(public).encode()),"wire_bytes":len(wire.encode())}
    finally:
        o.close()


def independent_q(public):
    """Independent posterior-tree oracle retaining the full public worlds.

    No compression, State, successors, memoized Bellman function or main
    oracle is used. This deliberately slower path checks every corpus label.
    """
    costs=public["costs"]
    scenarios=[(F(m),tuple(tuple(z) for z in v)) for m,v in public["scenarios"]]
    history=tuple((i,tuple(obs)) for i,obs in public["history"])
    f,t,w=public["budget"]

    def recurse(hist,remaining_f,remaining_t,remaining_w):
        possible=[(m,v) for m,v in scenarios if all(v[i]==z for i,z in hist)]
        mass=sum(m for m,_ in possible)
        if mass<=0:
            raise ValueError("impossible public history")
        output=[]
        pool=[0] if not hist else range(1,len(costs))
        if remaining_f>0 and remaining_t>1:
            for i in pool:
                if costs[i]>remaining_w or i in {j for j,_ in hist}:
                    continue
                outcomes=sorted({v[i] for _,v in possible})
                val=-F(costs[i],1000)
                for obs in outcomes:
                    prob=sum(m for m,v in possible if v[i]==obs)/mass
                    child=recurse((*hist, (i, obs)),remaining_f-1,remaining_t-1,remaining_w-costs[i])
                    val+=prob*max(q for _,q in child)
                output.append(({"run":i},val))
        if hist:
            order=sorted(range(len(hist)),key=lambda k:(hist[k][1][0],-hist[k][1][1],
                        hist[k][1][2],hist[k][1][3],k))
            for j,(_,v) in enumerate(hist):
                c=hist[0][1]
                a=(c[0]-v[0]) if c[0]!=v[0] else (v[1]-c[1])
                expected="improved" if a>0 else "regressed" if a<0 else "equivalent"
                for label in CLAIMS:
                    value=F(v[1],10000) if j==order[0] and v[0]==0 and label==expected else F(0)
                    output.append(({"submit":j,"claim":label},value))
        return output
    return recurse(history,f-len(history),t-len(history),w-sum(costs[i] for i,_ in history))
