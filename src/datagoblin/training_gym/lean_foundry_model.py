"""CPU-first recurrent proof-action transformer tournament.

Real PyTorch optimization on reviewed LCGrt/checked candidate rows. This is
offline action ranking, not kernel-certified proof completion. No Fable
outputs enter the learner. The next live proof-search gate is separate.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import time
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from .lean_foundry_corpus import SCHEMA, check_file, digest, read, rows, sha_file, write

RECIPES = {
    "flat": {"loops": 1, "untied": False, "reread": False, "mixed": False, "feedback": "direct", "aux": 0.0},
    "tied": {"loops": 4, "untied": False, "reread": False, "mixed": False, "feedback": "direct", "aux": 0.0},
    "untied": {"loops": 4, "untied": True, "reread": False, "mixed": False, "feedback": "direct", "aux": 0.0},
    "reread": {"loops": 4, "untied": False, "reread": True, "mixed": False, "feedback": "direct", "aux": 0.0},
    "coprime": {"loops": 4, "untied": False, "reread": True, "mixed": True, "feedback": "direct", "aux": 0.0},
    "value_aux": {"loops": 4, "untied": False, "reread": True, "mixed": True, "feedback": "direct", "aux": 0.25},
    "shuffled_aux": {"loops": 4, "untied": False, "reread": True, "mixed": True, "feedback": "direct", "aux": 0.25},
    "answer_rlt": {"loops": 4, "untied": False, "reread": True, "mixed": False, "feedback": "rlt", "aux": 0.0},
    "answer_damp": {"loops": 4, "untied": False, "reread": True, "mixed": False, "feedback": "damp", "aux": 0.0},
}
VOCAB = 8192
TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def encode(text):
    """Deterministic hashed lexical tokens, zero reserved for padding.

    Hash collisions are possible; this is an explicit compact pilot tokenizer,
    not Aleph's tokenizer or a claim of matching its token budgets.
    """
    return [1 + int.from_bytes(hashlib.blake2s(t.encode(), digest_size=4).digest(), "big") % (VOCAB-1)
            for t in TOKEN.findall(text)]


def admit_row(row, max_tokens, max_actions):
    if len(row["candidates"]) != len(row["targets"]) or not row["candidates"]:
        raise ValueError("candidate/label shape")
    if any(x not in (0, 1) for x in row["targets"]):
        raise ValueError("unknown labels must stay outside the target set")
    ids = encode("STATEMENT " + row["statement"] + " GOAL " + row["goal"])
    tactics = [encode(c) for c in row["candidates"]]
    if (not ids or len(ids) > max_tokens or len(tactics) > max_actions
            or any(not t or len(t) > 24 for t in tactics)):
        return None
    return {"ids": ids, "tactics": tactics, "labels": row["targets"],
            "cost": row["remaining_costs"], "id": row["example_id"],
            "lineage": row["lineage"], "source": row["source"], "family": row["family"],
            "objective": row["objective"], "depth": row["depth"]}


def load_pack(pack, split, max_examples, max_tokens, max_actions, seed):
    m = read(pack / "manifest.json")
    if m.get("teacher_data_included") is not False or not m.get("training_ready"):
        raise PermissionError("unadmitted corpus")
    f = m["files"][split]
    path = check_file(pack, f["path"], f["sha256"])
    result = []
    counts = {"total": 0, "oversize": 0, "no_positive": 0, "retained": 0}
    rng = random.Random(seed)
    # Bounded uniform reservoir over admitted rows. Never silently clip a goal.
    for row in rows(path):
        counts["total"] += 1
        if row["split"] != split:
            raise ValueError("split drift")
        x = admit_row(row, max_tokens, max_actions)
        if x is None:
            counts["oversize"] += 1
            continue
        if not any(x["labels"]):
            counts["no_positive"] += 1
        counts["retained"] += 1
        if len(result) < max_examples:
            result.append(x)
        else:
            j = rng.randrange(counts["retained"])
            if j < max_examples:
                result[j] = x
    counts["sampled"] = len(result)
    return result, counts


def batch(items, device="cpu"):
    b = len(items)
    n = max(len(x["ids"]) for x in items)
    a = max(len(x["tactics"]) for x in items)
    t = max(len(y) for x in items for y in x["tactics"])
    src = torch.zeros((b, n), dtype=torch.long)
    cand = torch.zeros((b, a, t), dtype=torch.long)
    mask = torch.zeros((b, a), dtype=torch.bool)
    y = torch.zeros((b, a))
    cost = torch.zeros((b, a))
    known = torch.zeros((b, a), dtype=torch.bool)
    for i, x in enumerate(items):
        src[i, :len(x["ids"])] = torch.tensor(x["ids"])
        for j, tac in enumerate(x["tactics"]):
            cand[i, j, :len(tac)] = torch.tensor(tac)
            mask[i, j] = True
            y[i, j] = x["labels"][j]
            if x["cost"][j] is not None:
                cost[i, j] = math.log1p(x["cost"][j])
                known[i, j] = True
    return tuple(z.to(device) for z in (src, cand, mask, y, cost, known))


class SlotBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.self_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.cross_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.n1 = nn.LayerNorm(width)
        self.n2 = nn.LayerNorm(width)
        self.n3 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, width*2), nn.GELU(), nn.Linear(width*2, width))

    def forward(self, z, context, padding, reread):
        u = self.n1(z)
        z = z + self.self_attention(u, u, u, need_weights=False)[0]
        if reread:
            z = z + self.cross_attention(self.n2(z), context, context,
                                         key_padding_mask=padding, need_weights=False)[0]
        return z + self.ff(self.n3(z))


class ProofTransformer(nn.Module):
    """Shared latent proof slots with optional repeated source cross-attention."""
    def __init__(self, recipe, width=64, slots=8, max_tokens=768):
        super().__init__()
        self.recipe = dict(recipe)
        self.width = width
        self.embedding = nn.Embedding(VOCAB, width, padding_idx=0)
        self.pos = nn.Embedding(max_tokens, width)
        self.slots = nn.Parameter(torch.randn(slots, width)*0.02)
        self.input_attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.blocks = nn.ModuleList([SlotBlock(width, 4) for _ in range(recipe["loops"] if recipe["untied"] else 1)])
        self.norm = nn.LayerNorm(width)
        self.action = nn.Linear(width, width)
        self.cost = nn.Sequential(nn.Linear(width*2, width), nn.GELU(), nn.Linear(width, 1))
        self.closure = nn.Linear(width, 1)

    def forward(self, src, candidates, mask, loops):
        b,n=src.shape
        ctx=self.embedding(src)+self.pos(torch.arange(n,device=src.device))[None,:,:]
        pad=src==0
        z=self.slots[None,:,:].expand(b,-1,-1)
        z=z+self.input_attention(z,ctx,ctx,key_padding_mask=pad,need_weights=False)[0]
        for k in range(loops):
            index=min(k,len(self.blocks)-1) if self.recipe["untied"] else 0
            proposal=self.blocks[index](z,ctx,pad,self.recipe["reread"])
            mode=self.recipe["feedback"]
            eta=1.0
            if mode=="rlt": eta=1.0/(loops-k)
            elif mode=="damp" and k<loops-1:
                eta=sum(1.0/(loops-j) for j in range(loops-1))/(loops-1)
            z=z+eta*(proposal-z)
        h=self.norm(z).mean(dim=1)
        emb=self.embedding(candidates)
        valid=(candidates!=0).unsqueeze(-1)
        c=(emb*valid).sum(dim=2)/valid.sum(dim=2).clamp_min(1)
        scores=(self.action(h)[:,None,:]*c).sum(dim=-1)/math.sqrt(self.width)
        scores=scores.masked_fill(~mask,-1e4)
        costs=self.cost(torch.cat((h[:,None,:].expand_as(c),c),dim=-1)).squeeze(-1)
        return scores,costs,self.closure(h).squeeze(-1)


def losses(model, data, loops, arm):
    src,cand,mask,y,cost,known=data
    logits,pred,closure=model(src,cand,mask,loops)
    has=(y*mask).sum(dim=1)>0
    logp=F.log_softmax(logits,dim=-1)
    positive=logp.masked_fill(~(y.bool()&mask),-1e4)
    rank=-torch.logsumexp(positive,dim=-1)
    rank=(rank*has).sum()/has.sum().clamp_min(1)
    # All-negative menus teach abstention/pool-miss separately, not false positives.
    avail=F.binary_cross_entropy_with_logits(closure,has.float())
    loss=rank+0.25*avail
    if arm in {"value_aux","shuffled_aux"}:
        target=cost
        kmask=known&mask
        if arm=="shuffled_aux":
            # Roll known targets only, within batch; no target leaks across splits.
            flat=cost[kmask]
            target=cost.clone()
            if len(flat)>1:target[kmask]=torch.roll(flat,1)
        aux=((pred-target)**2*kmask).sum()/kmask.sum().clamp_min(1)
        loss=loss+model.recipe["aux"]*aux
    return loss


@torch.no_grad()
def evaluate(model, items, loops, batch_size=16):
    model.eval()
    correct=positive_menus=misses=abstain_correct=0
    root_hits={}
    source_hits={}
    for i in range(0,len(items),batch_size):
        subset=items[i:i+batch_size]
        src,cand,mask,y,cost,known=batch(subset)
        logits,_,closure=model(src,cand,mask,loops)
        best=logits.argmax(-1)
        for j,x in enumerate(subset):
            has=bool(y[j].any())
            hit=bool(y[j,best[j]]) if has else False
            positive_menus+=has
            correct+=hit
            misses+=not has
            abstain_correct+=bool(closure[j]>=0)==has
            root_hits.setdefault(x["lineage"],[]).append(int(hit))
            source_hits.setdefault(x["source"],[]).append(int(hit))
    n=len(items)
    return {"rows":n,"positive_menus":positive_menus,"pool_misses":misses,
            "top1_all":correct/n if n else None,
            "top1_given_positive":correct/positive_menus if positive_menus else None,
            "pool_availability_accuracy":abstain_correct/n if n else None,
            "root_macro_top1":sum(sum(v)/len(v) for v in root_hits.values())/len(root_hits) if root_hits else None,
            "independent_lineages":len(root_hits),
            "by_source":{k:{"rows":len(v),"top1_all":sum(v)/len(v)} for k,v in source_hits.items()}}


def train_tournament(pack: Path, out: Path, *, arms, seeds, steps=160, batch_size=8,
                     width=64, slots=8, max_tokens=768, max_actions=96,
                     train_cap=4096, eval_cap=512, wall_seconds=900):
    if (not 1<=steps<=2000 or not 1<=batch_size<=32 or width not in {32,64,96,128}
            or not 1<=slots<=16 or not 32<=max_tokens<=2048 or not 2<=max_actions<=256
            or not 1<=train_cap<=20000 or not 1<=eval_cap<=4096 or not 1<=wall_seconds<=7200):
        raise ValueError("bounded pilot resource envelope exceeded")
    if not arms or len(set(arms))!=len(arms) or not set(arms)<=RECIPES.keys():
        raise ValueError("invalid arm list")
    if not seeds or len(seeds)>8 or len(set(seeds))!=len(seeds):
        raise ValueError("bounded distinct seeds required")
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    train,train_counts=load_pack(pack,"train",train_cap,max_tokens,max_actions,137)
    m=read(pack/"manifest.json")
    # Only public development used for actor-facing research. Never open test splits here.
    if "development" not in m["files"]:
        raise ValueError("independent development split required")
    dev,dev_counts=load_pack(pack,"development",eval_cap,max_tokens,max_actions,271)
    if not train or not dev or not any(any(r["labels"]) for r in train):
        raise ValueError("insufficient admitted examples")
    if {r["lineage"] for r in train}&{r["lineage"] for r in dev}:
        raise ValueError("lineage leakage")
    protocol={"schema":SCHEMA,"pack_manifest_sha256":sha_file(pack/"manifest.json"),
              "arms":arms,"seeds":seeds,"steps":steps,"batch_size":batch_size,
              "width":width,"slots":slots,"max_tokens":max_tokens,"max_actions":max_actions,
              "train_counts":train_counts,"development_counts":dev_counts,
              "train_sample_sha256":digest([x["id"] for x in train]),
              "dev_sample_sha256":digest([x["id"] for x in dev]),
              "scope":"offline candidate ranking; no live proof closure, no production promotion"}
    write(out/"protocol.json",protocol)
    deadline=time.monotonic()+wall_seconds
    results=[]
    for seed in seeds:
        schedule=random.Random(seed)
        indices=[[schedule.randrange(len(train)) for _ in range(batch_size)] for _ in range(steps)]
        # Exact common visit schedule within the mixed-depth arms, independent of arm order.
        # The cycle {3,4,5} averages 4; record actual visits and token counts.
        depths=[3+i%3 for i in range(steps)]
        for arm in arms:
            if time.monotonic()>=deadline:break
            torch.manual_seed(seed)
            recipe=RECIPES[arm]
            model=ProofTransformer(recipe,width,slots,max_tokens)
            # All common named weights originate from the same tied initialization.
            torch.manual_seed(seed)
            anchor=ProofTransformer(RECIPES["tied"],width,slots,max_tokens)
            base=anchor.state_dict()
            state=model.state_dict()
            for k in state:
                alias=re.sub(r"^blocks\.\d+\.","blocks.0.",k)
                if alias in base and base[alias].shape==state[k].shape:
                    state[k]=base[alias].detach().clone()
            model.load_state_dict(state)
            del anchor,base,state
            opt=torch.optim.AdamW(model.parameters(),lr=3e-4)
            model.train()
            start=time.monotonic()
            done=visits=positions=0
            history=[]
            for step,idx in enumerate(indices):
                if time.monotonic()>=deadline:break
                subset=[train[j] for j in idx]
                loops=depths[step] if recipe["mixed"] else recipe["loops"]
                d=batch(subset)
                loss=losses(model,d,loops,arm)
                if not torch.isfinite(loss):
                    raise RuntimeError("nonfinite loss")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.0)
                opt.step()
                done+=1;visits+=loops*len(subset)
                positions+=sum(len(x["ids"])+sum(len(t) for t in x["tactics"]) for x in subset)
                if done==1 or done%40==0 or done==steps:
                    history.append({"step":done,"loss":float(loss.detach())})
            curves={}
            if done==steps:
                for depth in (1,2,3,4,5,6,8):
                    if time.monotonic()>=deadline:break
                    curves[str(depth)]=evaluate(model,dev,depth,batch_size)
            result={"arm":arm,"seed":seed,"recipe":recipe,
                    "unique_parameters":sum(p.numel() for p in model.parameters()),
                    "updates_completed":done,"updates_requested":steps,"visit_examples":visits,
                    "lexical_input_positions":positions,"wall_seconds":time.monotonic()-start,
                    "loss_history":history,"depth_curve":curves,
                    "status":"completed" if done==steps and len(curves)==7 else "censored",
                    "scope":"public development; untied repeats its last block beyond 4, a declared extrapolation control"}
            write(out/f"{arm}-{seed}.json",result)
            results.append(result)
            if result["status"]=="completed":
                torch.save({"state_dict":model.state_dict(),"protocol_sha256":digest(protocol),
                            "recipe":recipe,"arm":arm,"seed":seed},out/f"{arm}-{seed}.pt")
            del model,opt
    report={"schema":SCHEMA,"protocol_sha256":digest(protocol),"results":results,
            "planned_cells":len(arms)*len(seeds),"completed_cells":sum(r["status"]=="completed" for r in results),
            "teacher_data_included":False,"scope":"matched examples/updates; report actual visits, parameters and costs separately; no kernel closure or empirical FLOP parity claimed"}
    write(out/"report.json",report)
    return report
