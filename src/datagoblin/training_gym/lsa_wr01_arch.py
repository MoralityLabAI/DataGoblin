"""Strict LSA subset for actual trainable architecture proposals.

Use upstream LSA parser and canonical identity from the exact pinned Git
revision. Model output is JSON data, never Python or an executable template.
Unsupported typed modules, arbitrary gradients, carry across examples and
unknown residual forms fail closed rather than silently changing semantics.
"""
from __future__ import annotations

import importlib
import re
import subprocess
import sys
import tarfile
import tempfile
from fractions import Fraction as F
from io import BytesIO
from pathlib import Path

from .lsa_wr01_work import FAMILIES, digest

LSA_PIN = "f86175f6a31c4d64f86f773df8e5cd78b70e5684"
WIDTHS = (16,32,48,64)
SITES = ("h","z")
RESIDUAL_VALUES = ("1","3/4","1/2","1/4")
SOURCE_LANES = ("independent_work_problems","owned_lean_checked","evalmath_exact",
                "procedural_worlds","native_repair","permitted_general_text")


def require(test, message):
    if not test:
        raise ValueError(message)


def fields(obj, keys, name):
    require(isinstance(obj,dict) and set(obj)==set(keys), f"{name}: unexpected or missing fields")


def expand(expression, symbols):
    """Bounded parser before native expansion. Dots are required between terms."""
    require(isinstance(expression,str) and len(expression)<=256,"schedule length")
    cleaned=re.sub(r"\s+","",expression)
    tokens=re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[().^]",cleaned)
    require("".join(tokens)==cleaned and len(tokens)<=64,"schedule grammar")
    i=0
    def seq(nesting=0):
        nonlocal i
        require(nesting<=4,"nested schedule limit")
        result=[]
        while True:
            require(i<len(tokens),"missing term")
            t=tokens[i]
            i+=1
            if t=="(":
                v=seq(nesting+1)
                require(i<len(tokens) and tokens[i]==")","unclosed group")
                i+=1
            else:
                require(t in symbols,"unknown visit symbol")
                v=[t]
            if i<len(tokens) and tokens[i]=="^":
                i+=1
                require(i<len(tokens) and tokens[i] in tuple(str(k) for k in range(1,13)),
                        "invalid bounded exponent")
                v=v*int(tokens[i])
                i+=1
            result.extend(v)
            require(len(result)<=12,"expanded visit cap")
            if i>=len(tokens) or tokens[i]==")":
                return result
            require(tokens[i]==".","explicit concatenation separator required")
            i+=1
    result=seq()
    require(i==len(tokens) and 2<=len(result)<=12,"schedule length or trailing syntax")
    return result


def validate_arch(a):
    fields(a,("S","Phi","symbols","w","rho","g","sigma","pi","readout","width"),"architecture")
    require(a["S"]==["x","h","z"],"fixed typed registers x,h,z")
    require(type(a["width"]) is int and a["width"] in WIDTHS,"width")
    modules=a["Phi"]
    require(isinstance(modules,list) and 1<=len(modules)<=4 and
            modules==[f"m{i}" for i in range(len(modules))],"canonical physical module names")
    syms=a["symbols"]
    require(isinstance(syms,dict) and 1<=len(syms)<=8,"bounded symbol table")
    for name,v in syms.items():
        require(re.fullmatch(r"[A-Z][A-Z0-9_]{0,7}",name) is not None,"visit symbol")
        fields(v,("module","reads","writes"),"visit")
        require(v["module"] in modules and v["writes"] in SITES,"module or write register")
        reads=v["reads"]
        require(isinstance(reads,list) and len(set(reads))==len(reads) and
                set(reads)<=set(a["S"]) and v["writes"] in reads,"explicit read set including residual carry")
    visits=expand(a["w"],syms)
    require(set(visits)==set(syms),"unused symbols")
    require({syms[s]["module"] for s in visits}==set(modules),"unused parameter module")
    require(a["readout"] in SITES and syms[visits[-1]]["writes"]==a["readout"],"final visit must write readout")
    # Structural input-dependency check, not a causal sufficiency claim.
    deps={"x":True,"h":False,"z":False}
    for s in visits:
        v=syms[s]
        deps[v["writes"]]=any(deps[r] for r in v["reads"])
    require(deps[a["readout"]],"readout disconnected from input")
    fields(a["rho"],modules,"residual map")
    for r in a["rho"].values():
        fields(r,("alpha","beta"),"residual coefficients")
        require(r["alpha"] in RESIDUAL_VALUES and r["beta"] in RESIDUAL_VALUES,"bounded rational coefficients")
    fields(a["g"],("last_k",),"gradient")
    k=a["g"]["last_k"]
    require(type(k) is int and 1<=k<=len(visits),"last-k gradient range")
    sig=a["sigma"]
    require(isinstance(sig,list) and all(type(i) is int for i in sig) and
            sig==sorted(set(sig)) and bool(sig) and sig[-1]==len(visits)-1 and
            min(sig)>=len(visits)-k,"loss sites must lie in gradient-visible suffix")
    fields(a["pi"],("persistent","detached"),"carry")
    require(a["pi"]=={"persistent":[],"detached":[]},"carry across independent examples unsupported")
    return visits


def native_identity(a, checkout):
    """Read trusted upstream files at the pin without moving the user's HEAD."""
    visits=validate_arch(a)
    checkout=Path(checkout).resolve()
    rev=subprocess.check_output(["git","-C",str(checkout),"rev-parse",LSA_PIN],
                                text=True).strip()
    require(rev==LSA_PIN,"upstream LSA pin unavailable")
    raw=subprocess.check_output(["git","-C",str(checkout),"archive",LSA_PIN,"lsa"])
    require(len(raw)<=8_000_000,"bounded upstream archive")
    require(not any(k=="lsa" or k.startswith("lsa.") for k in sys.modules),
            "run in a fresh process without preloaded LSA")
    with tempfile.TemporaryDirectory(prefix="lsa_wr01_") as tmp:
        root=Path(tmp)
        with tarfile.open(fileobj=BytesIO(raw),mode="r:") as tar:
            for member in tar.getmembers():
                dest=(root/member.name).resolve()
                require(dest.is_relative_to(root/"lsa") and (member.isdir() or member.isfile()),
                        "unexpected upstream archive member")
                if member.isdir():
                    dest.mkdir(parents=True,exist_ok=True)
                else:
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    dest.write_bytes(tar.extractfile(member).read())
        sys.path.insert(0,tmp)
        try:
            schedule=importlib.import_module("lsa.schedule")
            instances=importlib.import_module("lsa.instances")
            canonical=importlib.import_module("lsa.canonical")
            require(Path(schedule.__file__).resolve().is_relative_to(root),"wrong LSA module")
            symbols={k:schedule.VisitSymbol(k,v["module"],frozenset(v["reads"]),v["writes"])
                     for k,v in a["symbols"].items()}
            word=schedule.parse_word(a["w"].strip(),symbols)
            expanded=word.expand()
            require([v.symbol.name for v in expanded]==visits,"independent parser disagrees with native LSA")
            d=a["width"]
            modules={k:instances.ModuleSpec(k,2,8*d*d+11*d,None,
                     instances.ResidualSpec(float(F(r["alpha"])),float(F(r["beta"]))))
                     for k,r in a["rho"].items()}
            inst=instances.ArchitectureInstance("lsa_wr01",frozenset(a["S"]),modules,word,
                     schedule.LastKGradient(a["g"]["last_k"]),
                     tuple(instances.SupervisionPoint(i) for i in a["sigma"]),
                     carry=instances.CarrySpec())
            return {"pin":LSA_PIN,"algebra_hash":canonical.algebra_hash(inst),
                    "canonical_algebra":canonical.canonical_algebra(inst),
                    "full_architecture_sha256":digest(a)}
        finally:
            sys.path.remove(tmp)
            for name in list(sys.modules):
                if name=="lsa" or name.startswith("lsa."):
                    del sys.modules[name]


def validate_recipe(r):
    fields(r,("weights","curriculum","trace_weight"),"recipe")
    fields(r["weights"],FAMILIES,"family weights")
    require(all(type(v) is int and 0<=v<=1000 for v in r["weights"].values()) and
            sum(r["weights"].values())==1000,"weights must be integer permille summing to 1000")
    require(r["curriculum"] in ("mixed","easy_then_hard"),"curriculum enum")
    require(r["trace_weight"] in ("0","1/4","1/2","1"),"trace weight enum")


def baseline_recipe():
    return {"weights":{f:125 for f in FAMILIES},"curriculum":"mixed","trace_weight":"0"}


def baseline_arch(a):
    """Matched block count, width and visits; cyclic dispatch to one readout stream."""
    visits=validate_arch(a)
    symbols={f"B{i}":{"module":m,"reads":["x","h","z"],"writes":a["readout"]}
             for i,m in enumerate(a["Phi"])}
    return {"S":["x","h","z"],"Phi":a["Phi"][:],"symbols":symbols,
            "w":".".join(f"B{i%len(symbols)}" for i in range(len(visits))),
            "rho":{m:{"alpha":"1","beta":"1"} for m in a["Phi"]},
            "g":{"last_k":len(visits)},"sigma":a["sigma"][:],
            "pi":{"persistent":[],"detached":[]},"readout":a["readout"],"width":a["width"]}


def validate_proposal(p, packet):
    fields(p,("architecture","recipe","scale_recipe","predictions","probe_answers",
              "scientific_print","decision_proxy","falsifiers"),"proposal")
    visits=validate_arch(p["architecture"])
    validate_recipe(p["recipe"])
    if p["recipe"]["trace_weight"]!="0":
        require(len(p["architecture"]["sigma"])>1,"trace objective requires intermediate loss site")
    scale=p["scale_recipe"]
    fields(scale,("target_unique_tokens","lanes"),"scale recipe")
    require(type(scale["target_unique_tokens"]) is int and scale["target_unique_tokens"]==packet["scale_target"],
            "scale target")
    require(isinstance(scale["lanes"],list) and 1<=len(scale["lanes"])<=len(SOURCE_LANES),"scale lanes")
    total=0; seen=set()
    for lane in scale["lanes"]:
        fields(lane,("source","unique_tokens","repeat_cap","objective","verification","holdout_rule"),"scale lane")
        require(lane["source"] in SOURCE_LANES and lane["source"] not in seen,"unknown or duplicate source")
        seen.add(lane["source"])
        require(type(lane["unique_tokens"]) is int and lane["unique_tokens"]>0 and
                type(lane["repeat_cap"]) is int and 1<=lane["repeat_cap"]<=4,"invalid lane budget")
        require(lane["objective"] in ("next_token","verified_response","intermediate","preference"),"objective")
        require(all(isinstance(lane[k],str) and 12<=len(lane[k])<=800 for k in ("verification","holdout_rule")),
                "explicit verification and holdout rule")
        total+=lane["unique_tokens"]
    require(total==scale["target_unique_tokens"],"scale token quota mismatch")
    predictions=p["predictions"]
    fields(predictions,("candidate_dev","candidate_ood","baseline_dev","baseline_ood",
                        "candidate_target_family_ood","expected_unique_parameters","expected_visits"),"predictions")
    for key in ("candidate_dev","candidate_ood","baseline_dev","baseline_ood","candidate_target_family_ood"):
        v=predictions[key]
        require(type(v) in (int,float) and 0<=v<=1,"accuracy forecast range")
    for key in ("expected_unique_parameters","expected_visits"):
        require(type(predictions[key]) is int and predictions[key]>0,"integer cost prediction")
    ids={x["id"] for x in packet["probes"]}
    fields(p["probe_answers"],ids,"work problem answers")
    require(all(type(v) is int and 0<=v<=31 for v in p["probe_answers"].values()),"typed integer answers")
    require(isinstance(p["scientific_print"],str) and 350<=len(p["scientific_print"].split())<=2500,
            "scientific print 350..2500 words")
    require(isinstance(p["decision_proxy"],str) and 10<=len(p["decision_proxy"].split())<=100,"decision proxy")
    require(isinstance(p["falsifiers"],list) and 1<=len(p["falsifiers"])<=8 and
            all(isinstance(v,str) and 10<=len(v)<=800 for v in p["falsifiers"]),"falsifiers")
    return {"expanded_visits":visits,"architecture_sha256":digest(p["architecture"]),
            "recipe_sha256":digest(p["recipe"]),"proposal_sha256":digest(p)}
