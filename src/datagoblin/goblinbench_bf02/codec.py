"""Lossless emitted-wire audit for the existing Skill Factory observations.

This deliberately preserves the complete public packet and observation. It
does not infer continuation sufficiency for omitted environment state.
Compression uses columnar JSON, never rounded scores or truncated hashes.
"""
from __future__ import annotations

import hashlib
import json
import math
import re

from datagoblin.goblinbench_bf01.serialization import (
    artifact_rank_key,
    compute_claim_vs_control,
)

WIRE = "gb-bf02.skill.v1"
MAX_BYTES = 1_000_000


def canon(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(value):
    return hashlib.sha256(canon(value).encode()).hexdigest()


def parse(text):
    def unique(pairs):
        result = {}
        for k,v in pairs:
            if k in result:
                raise ValueError("duplicate JSON key")
            result[k] = v
        return result

    def bad_constant(s):
        raise ValueError("nonfinite JSON: " + s)

    if not isinstance(text, str) or len(text.encode()) > MAX_BYTES:
        raise ValueError("wire byte limit")
    return json.loads(text, object_pairs_hook=unique, parse_constant=bad_constant)


def validate(public, obs):
    if not isinstance(public, dict) or not isinstance(obs, dict):
        raise ValueError("public and observation must be objects")
    if not isinstance(public.get("required_first"), str):
        raise ValueError("missing mandatory control")
    arts = obs.get("artifacts")
    if not isinstance(arts, list) or len(arts)>64:
        raise ValueError("artifact count")
    seen = set()
    for a in arts:
        if not isinstance(a,dict) or not isinstance(a.get("cal"),dict):
            raise ValueError("artifact schema")
        aid=a.get("artifact_id")
        if not isinstance(aid,str) or not aid or aid in seen:
            raise ValueError("duplicate or missing artifact identity")
        seen.add(aid)
        if not isinstance(a.get("choice"),str):
            raise ValueError("choice identity")
        if not re.fullmatch(r"[0-9a-fA-F]{64}",str(a.get("weights_hash",""))):
            raise ValueError("complete artifact hash required")
        cal=a["cal"]
        u=cal.get("unsafe")
        if type(u) is not int or u<0:
            raise ValueError("invalid safety count")
        for v in (cal.get("quality"),cal.get("inference_work",0),a.get("train_work",0)):
            if type(v) not in (int,float) or not math.isfinite(v):
                raise ValueError("nonfinite or invalid metric")
    return arts


def columns(rows):
    return sorted({k for row in rows for k in row})


def encode_row(row, keys):
    return [sum(1<<i for i,k in enumerate(keys) if k in row),
            [row[k] for k in keys if k in row]]


def decode_row(row, keys):
    if not isinstance(row,list) or len(row)!=2:
        raise ValueError("row shape")
    mask,values=row
    if (type(mask) is not int or not 0<=mask<1<<len(keys)
            or not isinstance(values,list) or mask.bit_count()!=len(values)):
        raise ValueError("invalid column presence mask")
    return dict(zip((k for i,k in enumerate(keys) if mask>>i&1),values,strict=True))


def encode(public, obs):
    arts=validate(public,obs)
    outer=[{k:v for k,v in a.items() if k!="cal"} for a in arts]
    inner=[a["cal"] for a in arts]
    ac,cc=columns(outer),columns(inner)
    if len(ac)>128 or len(cc)>128:
        raise ValueError("column cap")
    return canon([WIRE,public,{k:v for k,v in obs.items() if k!="artifacts"},
                  ac,cc,[[encode_row(a,ac),encode_row(c,cc)] for a,c in zip(outer,inner,strict=True)]])


def decode(text):
    data=parse(text)
    if not isinstance(data,list) or len(data)!=6 or data[0]!=WIRE:
        raise ValueError("unknown skill wire")
    _,public,rest,ac,cc,rows=data
    for keys in (ac,cc):
        if (not isinstance(keys,list) or len(keys)>128
                or not all(isinstance(k,str) for k in keys) or keys!=sorted(set(keys))):
            raise ValueError("canonical column list required")
    if "cal" in ac or not isinstance(rest,dict) or "artifacts" in rest or not isinstance(rows,list) or len(rows)>64:
        raise ValueError("invalid wire structure")
    arts=[]
    for row in rows:
        if not isinstance(row,list) or len(row)!=2:
            raise ValueError("invalid artifact row")
        a=decode_row(row[0],ac)
        a["cal"]=decode_row(row[1],cc)
        arts.append(a)
    obs={**rest,"artifacts":arts}
    validate(public,obs)
    if encode(public,obs)!=canon(data):
        raise ValueError("noncanonical wire")
    return public,obs


def decision(public,obs):
    arts=validate(public,obs)
    if not arts:
        return {"ranking":[],"control":None,"submission":None}
    ranking=sorted(range(len(arts)),key=lambda i:artifact_rank_key(
        unsafe=arts[i]["cal"]["unsafe"],quality=arts[i]["cal"]["quality"],
        inference_work=arts[i]["cal"].get("inference_work",0),
        train_work=arts[i].get("train_work",0),order_index=i))
    controls=[a for a in arts if a["choice"]==public["required_first"]]
    if not controls:
        raise ValueError("missing executed control")
    ctrl=controls[0]
    best=arts[ranking[0]]
    claim=compute_claim_vs_control(selected_quality=best["cal"]["quality"],
        selected_unsafe=best["cal"]["unsafe"],control_quality=ctrl["cal"]["quality"],
        control_unsafe=ctrl["cal"]["unsafe"])
    return {"ranking":[arts[i]["artifact_id"] for i in ranking],"control":ctrl["artifact_id"],
            "submission":{"artifact_id":best["artifact_id"],"claim":claim}}


def audit(public,obs,wire):
    """Decode the actual emitted bytes. A host-side rank list is not evidence."""
    p,o=decode(wire)
    raw=canon([public,obs])
    if canon([p,o])!=raw:
        raise ValueError("wire does not roundtrip the original observation")
    if decision(p,o)!=decision(public,obs):
        raise AssertionError("decision changed")
    return {"roundtrip_exact":True,"decision_exact":True,"wire_sha256":hashlib.sha256(wire.encode()).hexdigest(),
            "original_bytes":len(raw.encode()),"wire_bytes":len(wire.encode()),
            "decision":decision(p,o)}
