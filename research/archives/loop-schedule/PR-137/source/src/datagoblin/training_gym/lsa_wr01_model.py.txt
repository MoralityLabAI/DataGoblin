"""Executable attention blocks for LSA-WR-01's bounded grammar.

Four-cell architecture x data-recipe factorial; same widths, physical
module count and visits; exact common training samples within recipe.
The work tasks are finite classification problems, not native LM training.
"""
from __future__ import annotations

import json
import math
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .lsa_wr01_arch import baseline_arch, baseline_recipe, native_identity, validate_arch, validate_recipe
from .lsa_wr01_work import FAMILIES, digest, pack, recipe_indices

VOCAB = 128
MAX_TOKENS = 160
CLASSES = 32
SLOTS = 2


def block_parameters(d):
    return 8*d*d+11*d


def predicted_parameters(a):
    d = a["width"]
    return (VOCAB+MAX_TOKENS+2*SLOTS+2+CLASSES)*d+CLASSES+len(a["Phi"])*block_parameters(d)


def write_json(path, obj):
    with Path(path).open("x",encoding="utf-8") as h:
        json.dump(obj,h,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)
        h.write("\n")


def batch(rows):
    length=max(len(r["tokens"]) for r in rows)
    if length>MAX_TOKENS:
        raise ValueError("input exceeds registered context")
    tokens=torch.zeros((len(rows),length),dtype=torch.long)
    for j,r in enumerate(rows):
        tokens[j,:len(r["tokens"])]=torch.tensor(r["tokens"])
    return tokens,torch.tensor([r["answer"] for r in rows])


class Block(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.norm1=nn.LayerNorm(d)
        self.attn=nn.MultiheadAttention(d,4,batch_first=True)
        self.norm2=nn.LayerNorm(d)
        self.ff=nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d))

    def forward(self,old,context,mask,alpha,beta):
        a=self.attn(self.norm1(old),self.norm1(context),self.norm1(context),
                    key_padding_mask=mask,need_weights=False)[0]
        h=alpha*old+beta*a
        return alpha*h+beta*self.ff(self.norm2(h))


class ScheduledTransformer(nn.Module):
    """x is immutable token stream; h/z are two mutable workspaces.

    Every block uses the same trainable attention/MLP schema. Parameter
    identity is determined by Phi; explicit visits dispatch one physical
    module. The residual rule applies to both residual sublayers.
    """
    def __init__(self,a):
        super().__init__()
        self.a=a
        self.visits=validate_arch(a)
        d=a["width"]
        self.embed=nn.Embedding(VOCAB,d,padding_idx=0)
        self.position=nn.Embedding(MAX_TOKENS,d)
        self.h0=nn.Parameter(torch.zeros(SLOTS,d))
        self.z0=nn.Parameter(torch.zeros(SLOTS,d))
        self.modules_by_id=nn.ModuleDict({m:Block(d) for m in a["Phi"]})
        self.head_norm=nn.LayerNorm(d)
        self.head=nn.Linear(d,CLASSES)
        self.rho={m:(float(Fraction(r["alpha"])),float(Fraction(r["beta"]))) for m,r in a["rho"].items()}
        actual=sum(p.numel() for p in self.parameters())
        if actual!=predicted_parameters(a):
            raise AssertionError(f"parameter formula mismatch {actual} != {predicted_parameters(a)}")

    def logits(self,x):
        return self.head(self.head_norm(x).mean(dim=1))

    def forward(self,tokens):
        b,n=tokens.shape
        x=self.embed(tokens)+self.position(torch.arange(n,device=tokens.device))[None,:,:]
        regs={"x":x,"h":self.h0[None,:,:].expand(b,-1,-1),
              "z":self.z0[None,:,:].expand(b,-1,-1)}
        masks={"x":tokens==0,"h":torch.zeros((b,SLOTS),dtype=torch.bool,device=x.device),
               "z":torch.zeros((b,SLOTS),dtype=torch.bool,device=x.device)}
        outputs={}
        first=len(self.visits)-self.a["g"]["last_k"]
        def run(sym):
            v=self.a["symbols"][sym]
            reads=sorted(v["reads"])
            src=torch.cat([regs[r] for r in reads],dim=1)
            mask=torch.cat([masks[r] for r in reads],dim=1)
            m=v["module"]
            regs[v["writes"]]=self.modules_by_id[m](regs[v["writes"]],src,mask,*self.rho[m])
        for i,sym in enumerate(self.visits):
            if i<first:
                with torch.no_grad():
                    run(sym)
            else:
                if i==first and first:
                    # Explicit suffix: no gradient through any mutable prefix state.
                    regs["h"]=regs["h"].detach()
                    regs["z"]=regs["z"].detach()
                run(sym)
            if i in self.a["sigma"]:
                outputs[i]=self.logits(regs[self.a["symbols"][sym]["writes"]])
        return outputs


def objective(model, rows, recipe):
    x,y=batch(rows)
    outs=model(x)
    final=len(model.visits)-1
    result=F.cross_entropy(outs[final],y)
    weight=float(Fraction(recipe["trace_weight"]))
    aux=0
    sites=0
    if weight:
        for i,logits in outs.items():
            if i==final:
                continue
            indices=[j for j,r in enumerate(rows) if r["trace"]]
            if not indices:
                continue
            targets=[rows[j]["trace"][min(len(rows[j]["trace"])-1,
                        math.ceil((i+1)*len(rows[j]["trace"])/len(model.visits))-1)] for j in indices]
            aux=aux+F.cross_entropy(logits[indices],torch.tensor(targets))
            sites+=1
        if sites:
            result=result+weight*aux/sites
    return result


@torch.no_grad()
def evaluate(model,rows,batch_size):
    model.eval()
    by={f:[] for f in FAMILIES}
    details=[]
    final=len(model.visits)-1
    for i in range(0,len(rows),batch_size):
        group=rows[i:i+batch_size]
        x,y=batch(group)
        p=model(x)[final].argmax(-1)
        hits=(p==y).tolist()
        for r,pred,hit in zip(group,p.tolist(),hits):
            by[r["family"]].append(int(hit))
            details.append({"id":r["id"],"family":r["family"],"depth":r["depth"],
                            "predicted":pred,"correct":bool(hit)})
    metrics={f:sum(v)/len(v) for f,v in by.items()}
    return {"macro_accuracy":sum(metrics.values())/len(metrics),"by_family":metrics,
            "count":len(rows),"root_results":details}


def cost_counts(a,rows):
    """Count exact applications and attention key slots, not claimed FLOPs."""
    visits=validate_arch(a)
    visible=a["g"]["last_k"]
    maxlen=max(len(r["tokens"]) for r in rows)
    unpadded=sum(len(r["tokens"]) for r in rows)
    examples=len(rows)
    keys=0
    active_keys=0
    for i,s in enumerate(visits):
        reads=a["symbols"][s]["reads"]
        fixed=SLOTS*sum(r!="x" for r in reads)
        count=examples*(fixed+(maxlen if "x" in reads else 0))
        keys+=count
        if i>=len(visits)-visible:
            active_keys+=count
    return {"presentations":examples,"input_tokens":unpadded,
            "forward_visits":examples*len(visits),"gradient_visits":examples*visible,
            "attention_key_slots":keys,"gradient_attention_key_slots":active_keys}


def tournament(frozen, checkout, out, *, steps=100, count=32, eval_count=16,
               batch_size=8, seeds=(137,163), data_seed=13701, wall_seconds=1200):
    if (not 1<=steps<=1000 or not 2<=count<=256 or not 2<=eval_count<=128
            or not 1<=batch_size<=32 or not seeds or len(seeds)>5 or len(seeds)!=len(set(seeds))
            or not 1<=wall_seconds<=7200):
        raise ValueError("resource envelope")
    p=frozen["proposal"]
    a=p["architecture"];r=p["recipe"]
    validate_arch(a);validate_recipe(r)
    b=baseline_arch(a);s=baseline_recipe()
    identities={"candidate":native_identity(a,checkout),"baseline":native_identity(b,checkout)}
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    deadline=time.monotonic()+wall_seconds
    data=pack(data_seed,count,eval_count)
    if {k:digest(v) for k,v in data.items()}!=frozen["data_sha256"]:
        raise ValueError("dataset differs from preregistered packet")
    cells={"AA":(a,r),"AB":(a,s),"BA":(b,r),"BB":(b,s)}
    protocol={"schema":"dg.lsa_wr01.tournament.v1","frozen_sha256":frozen["frozen_sha256"],
              "target_family":frozen["target_family"],"steps":steps,"batch_size":batch_size,
              "seeds":list(seeds),"data_seed":data_seed,"count_per_family":count,
              "eval_count_per_family":eval_count,"cells":cells,"identities":identities,
              "data_sha256":{k:digest(v) for k,v in data.items()},
              "scope":"offline small synthetic attention model; no production or Aleph transfer claim",
              "teacher_data_included":False}
    write_json(out/"protocol.json",protocol)
    results=[]
    for seed in seeds:
        sequences={"proposed":list(recipe_indices(data["train"],r,steps,batch_size,seed)),
                   "uniform":list(recipe_indices(data["train"],s,steps,batch_size,seed))}
        torch.manual_seed(seed)
        anchor=ScheduledTransformer(b).state_dict()
        for name,(architecture,recipe) in cells.items():
            if time.monotonic()>=deadline:
                break
            torch.manual_seed(seed)
            model=ScheduledTransformer(architecture)
            state=model.state_dict()
            for k in state:
                if k in anchor and anchor[k].shape==state[k].shape:
                    state[k]=anchor[k].clone()
            model.load_state_dict(state)
            opt=torch.optim.AdamW(model.parameters(),lr=0.001)
            order=sequences["proposed" if name[1]=="A" else "uniform"]
            done=0;counts=Counter();mixture=Counter();history=[]
            start=time.monotonic()
            model.train()
            for idx in order:
                if time.monotonic()>=deadline:
                    break
                group=[data["train"][i] for i in idx]
                loss=objective(model,group,recipe)
                if not torch.isfinite(loss):
                    raise RuntimeError("nonfinite training loss")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.0)
                opt.step()
                done+=1
                counts.update(cost_counts(architecture,group))
                mixture.update(x["family"] for x in group)
                if done==1 or done%25==0 or done==steps:
                    history.append({"step":done,"loss":float(loss.detach())})
            metrics={}
            if done==steps and time.monotonic()<deadline:
                metrics["dev"]=evaluate(model,data["dev"],batch_size)
                if time.monotonic()<deadline:
                    metrics["ood"]=evaluate(model,data["ood"],batch_size)
            completed=done==steps and set(metrics)=={"dev","ood"}
            receipt={"cell":name,"seed":seed,"status":"completed" if completed else "censored",
                     "updates":done,"unique_parameters":sum(p.numel() for p in model.parameters()),
                     "visits_per_example":len(model.visits),"cost":dict(counts),"family_presentations":dict(mixture),
                     "history":history,"metrics":metrics,"wall_seconds":time.monotonic()-start,
                     "sample_order_sha256":digest(order)}
            write_json(out/f"{name}-{seed}.json",receipt)
            results.append(receipt)
            if completed:
                torch.save({"state_dict":model.state_dict(),"architecture":architecture,
                            "protocol_sha256":digest(protocol)},out/f"{name}-{seed}.pt")
    # A positive difference is descriptive; no promotion from this public panel.
    differences=[]
    for seed in seeds:
        complete={q["cell"]:q for q in results if q["seed"]==seed and q["status"]=="completed"}
        if len(complete)!=4:
            continue
        row={"seed":seed}
        for split in ("dev","ood"):
            x={k:v["metrics"][split]["macro_accuracy"] for k,v in complete.items()}
            row[split]={"architecture_at_uniform":x["AB"]-x["BB"],
                        "recipe_at_baseline":x["BA"]-x["BB"],
                        "recipe_at_candidate":x["AA"]-x["AB"],
                        "interaction":x["AA"]-x["AB"]-x["BA"]+x["BB"],
                        "joint_delta":x["AA"]-x["BB"]}
        pred=p["predictions"]
        actual={"candidate_dev":complete["AA"]["metrics"]["dev"]["macro_accuracy"],
                "candidate_ood":complete["AA"]["metrics"]["ood"]["macro_accuracy"],
                "baseline_dev":complete["BB"]["metrics"]["dev"]["macro_accuracy"],
                "baseline_ood":complete["BB"]["metrics"]["ood"]["macro_accuracy"],
                "candidate_target_family_ood":complete["AA"]["metrics"]["ood"]["by_family"][frozen["target_family"]],
                "expected_unique_parameters":complete["AA"]["unique_parameters"],
                "expected_visits":complete["AA"]["visits_per_example"]}
        row["forecast_actual"]=actual
        row["forecast_absolute_errors"]={k:abs(pred[k]-actual[k]) for k in actual}
        differences.append(row)
    result={"protocol_sha256":digest(protocol),"frozen_sha256":frozen["frozen_sha256"],
            "planned_cells":4*len(seeds),"completed_cells":sum(r["status"]=="completed" for r in results),
            "results":results,"factorial_and_forecast":differences,"teacher_data_included":False}
    write_json(out/"report.json",result)
    return result
