"""Bounded proof search on archived Lean transitions and optional standalone replay.

Only a strictly bounded LCGrt Horn fragment can be rendered for Lean. No
arbitrary model-produced text or source files are executed. Archived search
uses an oracle-filtered action menu, so it is a proxy for live proof search.
"""
from __future__ import annotations

import hashlib
import os
import random
import re
import subprocess
import tempfile
from pathlib import Path

import torch

from .lean_foundry_corpus import SCHEMA, check_file, digest, read, rows, sha_file, write
from .lean_foundry_model import ProofTransformer, admit_row, batch

ATOM = r"P[0-9]{1,4}"
BINDERS = (
    r"\((?:" + ATOM + r" )*" + ATOM + r" : Prop\)"
    r"(?: \([hr][0-9]{1,4} : " + ATOM + r"(?: → " + ATOM + r")*\))*"
)
STATEMENT = re.compile(r"∀ (" + BINDERS + r"), (" + ATOM + r"(?: ∧ " + ATOM + r")*)")
TACTIC = re.compile(r"(?:apply [hr][0-9]{1,4}|constructor)")


def render_certificate(statement, script):
    m = STATEMENT.fullmatch(statement)
    if len(statement)>32000 or not m or not script or len(script)>256 or any(not TACTIC.fullmatch(t) for t in script):
        raise ValueError("proof outside constrained LCGrt grammar")
    return ("theorem foundry_certificate " + m.group(1) + " : " + m.group(2) + " := by\n"
            + "\n".join("  "+t for t in script)
            + "\n#print axioms foundry_certificate\n")


def kernel_check(statement, script, lean_exe, timeout=15):
    source=render_certificate(statement,script)
    # Lean runs the fixed grammar above. An operator should still supply an
    # installed pinned executable in a separately resource-capped worker.
    env={k:v for k,v in os.environ.items() if k in
         {"PATH","SystemRoot","SYSTEMROOT","WINDIR","TEMP","TMP","HOME","USERPROFILE","LANG","LC_ALL"}}
    with tempfile.TemporaryDirectory(prefix="lean-foundry-") as d:
        path=Path(d)/"Certificate.lean"
        # Write LF bytes explicitly so Lean 4.35 on Windows never raises isolated CR errors
        path.write_bytes(source.replace("\r\n","\n").replace("\r","\n").encode("utf-8"))
        try:
            p=subprocess.run([str(lean_exe),str(path)],cwd=d,env=env,capture_output=True,
                             text=True,encoding="utf-8",timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"status":"timeout","source_sha256":hashlib.sha256(source.encode("utf-8")).hexdigest()}
        text=p.stdout+p.stderr
    clean=bool(re.search(r"(?m)^'foundry_certificate' does not depend on any axioms\s*$",text))
    return {"status":"kernel_certified" if p.returncode==0 and clean else "rejected",
            "source_sha256":hashlib.sha256(source.encode("utf-8")).hexdigest(),"returncode":p.returncode,"output":text[-2000:]}


def replay(graph, order, budget):
    """DFS with per-action work accounting; table outcomes are evaluator data."""
    table=graph["table"]
    spent=0
    def visit(goals, script, ancestors):
        nonlocal spent
        if not goals:
            return script
        if spent>=budget or goals in ancestors or len(script)>=budget:
            return None
        goal=goals[0]
        candidates=sorted(table.get(goal,{}))
        if not candidates:
            return None
        ranked=order(goal,candidates)
        if sorted(ranked)!=candidates:
            raise ValueError("policy must return exact candidate permutation")
        for tactic in ranked:
            if spent>=budget:
                break
            spent+=1
            nxt=tuple(table[goal][tactic])+goals[1:]
            result=visit(nxt,script+[tactic],ancestors|{goals})
            if result is not None:
                return result
        return None
    result=visit((graph["root"],),[],set())
    return {"closed":result is not None,"actions_tried":spent,"proof":result,
            "shortest_reference_length":graph["size"].get(graph["root"])}


@torch.no_grad()
def model_order(model, graph, loops, max_tokens, max_actions):
    fallbacks=[0]
    def order(goal,candidates):
        raw={"statement":graph["statement"],"goal":goal,"candidates":candidates,
             "targets":[0]*len(candidates),"remaining_costs":[None]*len(candidates),
             "example_id":graph["graph_id"],"lineage":graph["lineage"],"source":graph["source"],
             "family":graph["family"],"objective":"replay_only","depth":None}
        row=admit_row(raw,max_tokens,max_actions)
        if row is None:
            fallbacks[0]+=1
            return candidates
        src,cand,mask,*_=batch([row])
        logits=model(src,cand,mask,loops)[0][0].tolist()
        return [candidates[i] for i in sorted(range(len(candidates)),key=lambda i:(-logits[i],i))]
    return order, fallbacks


def evaluate_search(pack, run, out, *, max_roots=32, seed=271, budget=48, loops=4, lean_exe=None):
    if not 1<=max_roots<=128 or not 1<=budget<=128 or not 1<=loops<=16:
        raise ValueError("bounded search envelope required")
    if lean_exe is not None:
        lean_exe=Path(lean_exe).resolve(strict=True)
    manifest=read(pack/"manifest.json")
    proto=read(run/"protocol.json")
    if proto["pack_manifest_sha256"]!=sha_file(pack/"manifest.json"):
        raise ValueError("checkpoint and proof pack differ")
    g=manifest["evaluator_graphs"]["development"]
    path=check_file(pack,g["path"],g["sha256"])
    roots=list(rows(path))
    roots=sorted(roots,key=lambda x:x["graph_id"])
    roots=random.Random(seed).sample(roots,min(max_roots,len(roots)))
    report=read(run/"report.json")
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    receipts=[]
    for graph in roots:
        size=graph["size"]
        def oracle(goal,candidates):
            def cost(t):
                child=graph["table"][goal][t]
                return 1+sum(size[g] for g in child) if all(size.get(g) is not None for g in child) else float("inf")
            return sorted(candidates,key=lambda t:(cost(t),t))
        for arm,order in (("lexical",lambda g,c:c),("shortest_oracle",oracle)):
            result=replay(graph,order,budget)
            result["kernel_replay"]=(kernel_check(graph["statement"],result["proof"],lean_exe)
                                      if result["closed"] and lean_exe else None)
            receipts.append({"graph_id":graph["graph_id"],"arm":arm,**result})
    for cell in report["results"]:
        if cell["status"]!="completed":
            continue
        arm=cell["arm"]; s=cell["seed"]
        ckpt=run/f"{arm}-{s}.pt"
        state=torch.load(ckpt,map_location="cpu",weights_only=True)
        if state["protocol_sha256"]!=digest(proto):
            raise ValueError("checkpoint protocol mismatch")
        model=ProofTransformer(state["recipe"],proto["width"],proto["slots"],proto["max_tokens"])
        model.load_state_dict(state["state_dict"])
        model.eval()
        for graph in roots:
            order,fallbacks=model_order(model,graph,loops,proto["max_tokens"],proto["max_actions"])
            result=replay(graph,order,budget)
            result["lexical_fallbacks"]=fallbacks[0]
            result["kernel_replay"]=(kernel_check(graph["statement"],result["proof"],lean_exe)
                                      if result["closed"] and lean_exe else None)
            receipts.append({"graph_id":graph["graph_id"],"arm":arm,"seed":s,
                             "checkpoint_sha256":sha_file(ckpt),**result})
        del model
    aggregate={}
    for row in receipts:
        key=row["arm"]+("-"+str(row["seed"]) if "seed" in row else "")
        a=aggregate.setdefault(key,{"roots":0,"closed":0,"actions_tried":0,"kernel_certified":0})
        a["roots"]+=1;a["closed"]+=int(row["closed"]);a["actions_tried"]+=row["actions_tried"]
        a["kernel_certified"]+=int((row.get("kernel_replay") or {}).get("status")=="kernel_certified")
    write(out/"receipts.json",receipts)
    final={"schema":SCHEMA,"scope":"archived accepted-menu proof search on public development; optional kernel replay",
           "roots":len(roots),"budget":budget,"loops":loops,
           "graph_sha256":g["sha256"],"aggregates":aggregate,
           "kernel_requested":lean_exe is not None,
           "lean_exe_sha256":sha_file(lean_exe) if lean_exe else None,
           "receipts_sha256":sha_file(out/"receipts.json"),
           "teacher_data_included":False}
    write(out/"search_report.json",final)
    return final
