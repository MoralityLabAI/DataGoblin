"""Bounded LSA-style architecture and data-recipe contract for FM03.

This is a local executable subset inspired by LSA-02. It is not a replacement
for the upstream native calculus or a compiler for arbitrary model code.
"""
from __future__ import annotations

import math
from fractions import Fraction as F

from .work import FAMILIES

WIDTHS=(16,32,48)
RHO=("direct","damped","learned_gate")
VOCAB=1024
MAX_TOKENS=1024
MAX_ACTIONS=96
MAX_ACTION_TOKENS=32


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def keys(obj,expected):
    require(isinstance(obj,dict) and set(obj)==set(expected),"unexpected/missing fields")


def architecture(a):
    keys(a,("S","Phi","w","rho","g","sigma","pi","readout","width"))
    require(a["S"]==["x","h","z"],"fixed state registers")
    d=a["width"]
    require(type(d) is int and d in WIDTHS,"width")
    modules=a["Phi"]
    require(isinstance(modules,list) and 1<=len(modules)<=4 and modules==[f"m{i}" for i in range(len(modules))],
            "canonical physical modules")
    w=a["w"]
    require(isinstance(w,list) and 1<=len(w)<=12,"execution visits")
    used=set()
    connected={"x":True,"h":False,"z":False}
    for visit in w:
        keys(visit,("module","reads","writes"))
        m,reads,dst=visit["module"],visit["reads"],visit["writes"]
        require(m in modules and dst in ("h","z"),"module/write register")
        require(isinstance(reads,list) and all(isinstance(r,str) for r in reads)
                and len(reads)==len(set(reads)) and set(reads)<=set(a["S"]) and dst in reads,"explicit read set")
        connected[dst]=any(connected[r] for r in reads)
        used.add(m)
    require(used==set(modules),"unused module")
    require(a["readout"]==w[-1]["writes"] and connected[a["readout"]],"connected final readout")
    keys(a["rho"],modules)
    require(all(v in RHO for v in a["rho"].values()),"residual rule")
    keys(a["g"],("last_k",))
    k=a["g"]["last_k"]
    require(type(k) is int and 1<=k<=len(w),"gradient suffix")
    sig=a["sigma"]
    require(isinstance(sig,list) and all(type(i) is int for i in sig) and sig==sorted(set(sig))
            and bool(sig) and sig[-1]==len(w)-1 and sig[0]>=len(w)-k,"supervision sites")
    require(a["pi"]=="reset","cross-example carry unsupported")
    return {"parameters":(VOCAB+MAX_TOKENS+2)*d+d*d+d+len(modules)*(10*d*d+12*d),
            "visits":len(w),"physical_modules":len(modules),"gradient_visits":k}


def recipe(r):
    keys(r,("family_weights","order","aux_weight","target_tokens","repeat_cap"))
    keys(r["family_weights"],FAMILIES)
    require(all(type(v) is int and 0<=v<=1000 for v in r["family_weights"].values())
            and sum(r["family_weights"].values())==1000,"integer family permille")
    require(r["order"] in ("mixed","low_factor_first"),"order")
    require(r["aux_weight"] in ("0","1/4","1/2","1"),"auxiliary weight")
    require(type(r["target_tokens"]) is int and r["target_tokens"] in (1000000,10000000,20000000,100000000),
            "planned token target")
    require(type(r["repeat_cap"]) is int and 1<=r["repeat_cap"]<=4,"repeat cap")


def rational(s):
    require(isinstance(s,str) and len(s)<=80,"rational string required")
    return F(s)


def validate_response(p,packet):
    keys(p,("packet_sha256","base_choice","base_value","intervention","intervention_choice",
            "intervention_value","architecture","recipe","forecasts","hypothesis","falsifier"))
    require(p["packet_sha256"]==packet["packet_sha256"],"packet identity")
    base=packet["work_problem"]
    arms={a["id"]:a["work_problem"] for a in packet["interventions"]}
    require(p["intervention"] in arms,"unregistered or withheld intervention")
    for key,world in (("base_choice",base),("intervention_choice",arms[p["intervention"]])):
        require(type(p[key]) is int and 0<=p[key]<len(world["actions"]),"choice index")
    for key in ("base_value","intervention_value"):
        rational(p[key])
    costs=architecture(p["architecture"])
    recipe(p["recipe"])
    if p["recipe"]["aux_weight"]!="0":
        require(len(p["architecture"]["sigma"])>1,"auxiliary loss requires nonfinal site")
    keys(p["forecasts"],("parameters","visits","candidate_dev","baseline_dev","candidate_holdout","baseline_holdout"))
    for key in ("parameters","visits"):
        require(type(p["forecasts"][key]) is int and p["forecasts"][key]>0,"cost prediction")
    for key in ("candidate_dev","baseline_dev","candidate_holdout","baseline_holdout"):
        v=p["forecasts"][key]
        require(type(v) in (int,float) and math.isfinite(v) and 0<=v<=1,"accuracy prediction")
    for key in ("hypothesis","falsifier"):
        require(isinstance(p[key],str) and 20<=len(p[key])<=1500,"explicit scientific statement")
    return costs


def baseline(a):
    architecture(a)
    n=len(a["Phi"])
    visits=len(a["w"])
    dst=a["readout"]
    return {"S":a["S"][:],"Phi":a["Phi"][:],"width":a["width"],"readout":dst,
            "w":[{"module":f"m{i%n}","reads":["x","h","z"],"writes":dst} for i in range(visits)],
            "rho":dict.fromkeys(a["Phi"],"direct"),"g":{"last_k":visits},"sigma":a["sigma"][:],"pi":"reset"}


def uniform(r):
    recipe(r)
    return {**r,"family_weights":dict(zip(FAMILIES,(167,167,167,167,166,166),strict=True)),
            "order":"mixed","aux_weight":"0"}


EXAMPLE_ARCH={"S":["x","h","z"],"Phi":["m0","m1"],"width":16,"readout":"z",
              "w":[{"module":"m0","reads":["x","h"],"writes":"h"},
                   {"module":"m0","reads":["x","h"],"writes":"h"},
                   {"module":"m1","reads":["h","z"],"writes":"z"}],
              "rho":{"m0":"learned_gate","m1":"direct"},"g":{"last_k":3},"sigma":[0,2],"pi":"reset"}
EXAMPLE_RECIPE={"family_weights":dict(zip(FAMILIES,(167,167,167,167,166,166),strict=True)),
                "order":"mixed","aux_weight":"1/4","target_tokens":20000000,"repeat_cap":2}
