"""Paired closed-loop evaluation, restricted continuation audit and corpus export."""
from __future__ import annotations

import itertools
import json
import time
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path

import torch

from .hg_epd_01 import canonical, digest
from .hg_epd_07 import (
    OUTCOMES, Oracle, beliefs, cost, dataset,
    event, initial, legal, observe, report_value, roots, stop_value, world,
)
from .hg_epd_07_model import ARMS, feature, fit, evaluate, tensorize

SCHEMA = "dg.hg_epd07.campaign.v1"


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def continuation_audit(c, cues=(1,-1)):
    """Exact finite observation-and-terminal-payoff continuation equivalence.

    In contrast to a scalar Q-vector collision, this signature preserves
    every allowed future action's observation distribution AND all terminal
    report utilities, so the same report/action policy can be transported.
    The clock and remaining legal actions are explicit. No full PSR claim
    for longer horizons or interfaces with additional outputs.
    """
    if c.horizon>2:
        raise ValueError("enumeration capped at horizon two")
    guesses=tuple(itertools.product((-1,1),repeat=2))
    @lru_cache(maxsize=4096)
    def sig(t,b,w):
        payoff=tuple(str(report_value(w,g)) for g in guesses)
        branches=[]
        for a in legal(c,t,b)[1:]:
            outcomes=[]
            for o in OUTCOMES:
                p,nxt=observe(c,t,w,a,o)
                if p:
                    outcomes.append((o,str(p),sig(t+1,b-int(a>=3),nxt)))
            branches.append((a,str(cost(a)),tuple(outcomes)))
        return (payoff,tuple(branches))

    states={(c.audit_budget,initial(c,cues))}
    oracle=Oracle(c)
    rows=[]
    try:
        for t in range(c.horizon+1):
            signatures={sig(t,b,w) for b,w in states}
            q_vectors={tuple((a,str(q)) for a,q in oracle.q(t,b,w).items()) for b,w in states}
            stop_scalars={stop_value(w) for _,w in states}
            rows.append({"t":t,"states":len(states),
                         "observation_payoff_continuations":len(signatures),
                         "q_vector_classes_only":len(q_vectors),
                         "stop_value_classes_only":len(stop_scalars)})
            if len(q_vectors)>len(signatures):
                raise AssertionError("continuation equivalence must preserve Q")
            if t==c.horizon:
                break
            next_states=set()
            for b,w in states:
                for a in legal(c,t,b)[1:]:
                    for o in OUTCOMES:
                        p,nxt=observe(c,t,w,a,o)
                        if p:
                            next_states.add((b-int(a>=3),nxt))
            states=next_states
    finally:
        oracle.close()
        sig.cache_clear()
    return rows


@torch.no_grad()
def rollout(family, seed, kind, model=None, *, depth=None, threshold=0.0):
    root,c,cues,z=world(family,seed)
    oracle=Oracle(c)
    w=initial(c,cues);prior=w
    budget=c.audit_budget
    prev=None
    paid=F(0);regret=F(0);visits=0;calls=0
    initial_value=max(oracle.q(0,budget,w).values())
    memory=model.start(1) if model is not None else None
    trajectory=[]
    start=time.perf_counter()
    try:
        for t in range(c.horizon+1):
            q=oracle.q(t,budget,w)
            if model is None:
                current=prior if kind=="frozen" else w
                qq=oracle.q(t,budget,current,min(1,c.horizon-t) if kind=="myopic" else None)
                action=max(qq,key=lambda a:(qq[a],-a))
                pred=beliefs(current)
                guess=tuple(1 if x>=F(1,2) else -1 for x in pred[1:3])
                used=0
            else:
                x=torch.tensor([feature(c,cues,t,budget,prev)],dtype=torch.float32)
                fixed=None if depth is None else torch.tensor([depth],dtype=torch.long)
                memory,p,_,values,used_tensor,work=model.step(x,memory,"adaptive" if depth is None else "fixed",
                                                              threshold=threshold,depths=fixed)
                pred=p[0].tolist()
                action=max(q,key=lambda a:(float(values[0,a]),-a))
                guess=tuple(1 if v>=0.5 else -1 for v in pred[1:3])
                used=int(used_tensor[0])
                visits+=work["example_visits"];calls+=work["block_calls"]
            if action not in q:
                raise AssertionError("illegal action")
            gap=max(q.values())-q[action]
            regret+=gap
            row={"t":t,"action":action,"budget":budget,"conditional_q_gap":str(gap),
                 "loops":used,"prediction":[float(v) for v in pred],"legal":list(q)}
            if action==0:
                terminal_gap=q[0]-report_value(w,guess)
                regret+=terminal_gap
                row["terminal_report_gap"]=str(terminal_gap)
                trajectory.append(row)
                reward=F(sum(a==b for a,b in zip(guess,z[1:3])),2)-paid
                return {"id":root,"family":family,"kind":kind,"reward":str(reward),
                        "path_regret":str(regret),"oracle_value":str(initial_value),
                        "queries":t,"audits":c.audit_budget-budget,"cost":str(paid),
                        "actual_example_visits":visits,"actual_block_calls":calls,
                        "wall_seconds":time.perf_counter()-start,
                        "trajectory":trajectory}
            outcome,z=event(c,root,t,z,action,"closed_loop")
            p,w=observe(c,t,w,action,outcome)
            if not p:
                raise AssertionError("environment generated impossible event")
            row["observation"]=list(outcome)
            trajectory.append(row)
            budget-=int(action>=3);paid+=cost(action)
            prev=(action,*outcome)
    finally:
        oracle.close()
    raise AssertionError("STOP required at terminal horizon")


def aggregate(rows):
    if not rows:
        raise ValueError("empty policy report")
    fields=("reward","path_regret","oracle_value","queries","audits","cost",
            "actual_example_visits","actual_block_calls")
    ans={k:float(sum(F(r[k]) for r in rows)/len(rows)) for k in fields}
    ans["roots"]=len(rows)
    ans["mean_wall_seconds"]=sum(r["wall_seconds"] for r in rows)/len(rows)
    ans["mean_visits_per_decision"]=sum(r["actual_example_visits"] for r in rows)/sum(r["queries"]+1 for r in rows)
    ans["by_family"]={}
    for f in sorted({r["family"] for r in rows}):
        group=[r for r in rows if r["family"]==f]
        ans["by_family"][f]={"roots":len(group),**{
            k:float(sum(F(r[k]) for r in group)/len(group)) for k in fields}}
    return ans


def policy_suite(out, model, seeds, tag):
    """Same independently generated roots, actual state carry and action outcomes."""
    choices=(("adaptive",None,0.0),("fixed1",1,0.0),("fixed2",2,0.0),
             ("fixed3",3,0.0),("fixed4",4,0.0))
    results={}
    for label,depth,threshold in choices:
        rows=[rollout(f,s,tag+":"+label,model,depth=depth,threshold=threshold) for f,s in seeds]
        name=f"{tag}-{label}.jsonl"
        with (out/name).open("x",encoding="utf-8") as file:
            for row in rows:
                file.write(canonical(row)+"\n")
        results[label]={**aggregate(rows),"receipt":name}
    return results


def run(out, *, arms=tuple(ARMS), seeds=(137,163), steps=200, batch_size=16,
        count=32, eval_count=16, policy_count=12, width=32,
        data_seed=20261207, policy_seed=20261208, wall_seconds=1800):
    if (not arms or len(set(arms))!=len(arms) or not set(arms)<=set(ARMS)
            or not seeds or len(set(seeds))!=len(seeds) or len(seeds)>5
            or not 1<=steps<=2000 or not 1<=batch_size<=64
            or not 1<=count<=128 or not 1<=eval_count<=128 or not 1<=policy_count<=64
            or width not in (16,32,64) or data_seed==policy_seed
            or not 1<=wall_seconds<=14400):
        raise ValueError("bounded offline campaign required")
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    deadline=time.monotonic()+wall_seconds
    raw={s:dataset(s,count if s=="train" else eval_count,data_seed) for s in ("train","dev","ood")}
    data={k:tensorize(v) for k,v in raw.items()}
    splits=[set(v["ids"]) for v in data.values()]
    if any(splits[i]&splits[j] for i in range(3) for j in range(i)):
        raise AssertionError("root overlap")
    policy_roots=roots("policy",policy_count,policy_seed)
    policy_ids={world(f,s)[0] for f,s in policy_roots}
    if any(policy_ids&s for s in splits):
        raise AssertionError("policy root overlap")
    protocol={"schema":SCHEMA,"arms":list(arms),"seeds":list(seeds),"steps":steps,
              "batch_size":batch_size,"width":width,"data_seed":data_seed,"policy_seed":policy_seed,
              "count_per_family":count,"eval_count_per_family":eval_count,"policy_count_per_family":policy_count,
              "data_sha256":{k:digest(v) for k,v in raw.items()},
              "policy_root_sha256":digest(sorted(policy_ids)),
              "scope":"public synthetic development/OOD, composition holdout; no sealed ranking",
              "teacher_data_included":False}
    write(out/"protocol.json",protocol)
    baselines={}
    for kind in ("exact","myopic","frozen"):
        rows=[rollout(f,s,kind) for f,s in policy_roots]
        if kind=="exact" and any(F(r["path_regret"])!=0 for r in rows):
            raise AssertionError("exact policy failed zero regret")
        baselines[kind]=aggregate(rows)
        with (out/f"policy-{kind}.jsonl").open("x",encoding="utf-8") as h:
            for row in rows:
                h.write(canonical(row)+"\n")
    write(out/"baselines.json",baselines)
    results=[]
    for seed in seeds:
        for arm in arms:
            if time.monotonic()>=deadline:
                break
            model,receipt=fit(data["train"],arm,seed,steps,batch_size,width,deadline)
            tag=f"{arm}-{seed}"
            receipt["protocol_sha256"]=digest(protocol)
            if receipt["status"]=="completed" and time.monotonic()<deadline:
                receipt["offline"]={s:evaluate(model,data[s],seed) for s in ("dev","ood")}
                torch.save({"state_dict":model.state_dict(),"arm":arm,"width":width,
                            "protocol_sha256":digest(protocol)},out/f"{tag}.pt")
                if time.monotonic()<deadline:
                    receipt["policies"]=policy_suite(out,model,policy_roots,tag)
            receipt["status"]="completed" if "policies" in receipt else "censored"
            write(out/f"{tag}.json",receipt)
            results.append(receipt)
    # Per-seed paired contrasts, no unearned causal or promotion claim.
    paired=[]
    for seed in seeds:
        cells={r["arm"]:r for r in results if r["seed"]==seed and r["status"]=="completed"}
        for other in ("learned_myopic","constant_full","direct_full","hard_freeze_full",
                      "learned_terminal","learned_fixedcarry"):
            if "learned_full" not in cells or other not in cells:
                continue
            a,b=cells["learned_full"],cells[other]
            row={"seed":seed,"contrast":"learned_full_minus_"+other}
            for policy in ("adaptive","fixed4"):
                row[policy]={k:a["policies"][policy][k]-b["policies"][policy][k]
                             for k in ("reward","path_regret","actual_example_visits")}
            paired.append(row)
    summary={"protocol_sha256":digest(protocol),"planned_cells":len(arms)*len(seeds),
             "completed_cells":sum(r["status"]=="completed" for r in results),
             "results":results,"paired":paired,"baselines":baselines,
             "teacher_data_included":False,
             "scope":"real visited examples, fixed and adaptive execution, descriptive pilot"}
    write(out/"report.json",summary)
    return summary
