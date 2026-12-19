"""EPD-07: trainable typed slots, learned gates, and real conditional execution.

Same physical block and readouts across the registered gate/value controls.
Training evaluates all internal depths with independently generated targets.
Inference compacts the active batch; halted examples never execute another
block at that turn, and the selected state is carried to the next turn.
"""
from __future__ import annotations

import time
from fractions import Fraction as F
from random import Random

import torch
from torch import nn

from .hg_epd_01_model import Block
from .hg_epd_07 import ALL_ACTIONS, config_from_public

# Same target order as ATOMS: engine, traits A/B, source types A/B.
ARMS = {
    "learned_full": ("learned", "q_full", True, True),
    "learned_myopic": ("learned", "q_one", True, True),
    "constant_full": ("constant", "q_full", True, True),
    "direct_full": ("direct", "q_full", True, True),
    "hard_freeze_full": ("hard", "q_full", True, True),
    "learned_terminal": ("learned", "q_full", False, True),
    "learned_fixedcarry": ("learned", "q_full", True, False),
}
FEATURES = 37
MAX_LOOPS = 4
THINK_COST = 0.001


def feature(c, cues, t, budget, previous):
    """Public pre-action context. No hidden state or current outcome."""
    a, dx, y = previous if previous is not None else (0, 0, 0)
    row = [float(c.mode(t) == j) for j in range(4)]
    row += [c.engine_accuracy/8, c.cue_accuracy/8, c.reliability_prior/8,
            c.good_accuracy/8, c.bad_accuracy/8, c.flip(t)/8,
            float(c.direction(t,1)), t/3, (c.horizon-t)/3, budget/2, *cues]
    row += [float(j in c.allowed_actions) for j in range(1,5)]
    row += [float(a == j) for j in ALL_ACTIONS]
    row += [float(dx), float(y)]
    # Announced future channel/engine schedule is part of the public contract.
    # Without this, distinct full-horizon value targets can share identical inputs.
    for offset in (1, 2):
        future=t+offset
        row += [float(future<c.horizon and c.mode(future)==j) for j in range(4)]
        row += [float(c.direction(future,1)) if future<c.horizon else 0.0]
    if len(row) != FEATURES:
        raise AssertionError("feature dimension changed")
    return row


def tensorize(pack):
    xs, bs, truth, ts, qfull, qone, masks, realized, actions = ([] for _ in range(9))
    for p,g in pack:
        if p["id"] != g["id"] or len(p["steps"]) != len(g["targets"]):
            raise ValueError("public/gold join mismatch")
        c=config_from_public(p["config"])
        x=[];b=[];z=[];tr=[];qf=[];qo=[];m=[];dy=[];acts=[]
        prev=None
        for step,target in zip(p["steps"],g["targets"]):
            t=step["t"]
            x.append(feature(c,p["cues"],t,step["budget"],prev))
            b.append([float(F(v)) for v in target["belief"]])
            z.append(target["truth"])
            tr.append([float(F(v)) for v in target["transition"]])
            qf.append([float(F(target["q_full"].get(str(j),"0"))) for j in ALL_ACTIONS])
            qo.append([float(F(target["q_one"].get(str(j),"0"))) for j in ALL_ACTIONS])
            m.append([str(j) in target["q_full"] for j in ALL_ACTIONS])
            if "action" in step:
                prev=(step["action"],*step["outcome"])
                dy.append(float(step["outcome"][0]==1))
                acts.append(step["action"])
            else:
                dy.append(0.0);acts.append(0)
        xs.append(x);bs.append(b);truth.append(z);ts.append(tr)
        qfull.append(qf);qone.append(qo);masks.append(m);realized.append(dy);actions.append(acts)
    return {"x":torch.tensor(xs,dtype=torch.float32),
            "belief":torch.tensor(bs,dtype=torch.float32),
            "truth":torch.tensor(truth,dtype=torch.float32),
            "transition":torch.tensor(ts,dtype=torch.float32),
            "q_full":torch.tensor(qfull,dtype=torch.float32),
            "q_one":torch.tensor(qone,dtype=torch.float32),
            "mask":torch.tensor(masks,dtype=torch.bool),
            "realized":torch.tensor(realized,dtype=torch.float32),
            "actions":torch.tensor(actions,dtype=torch.long),
            "ids":[p["id"] for p,_ in pack],"families":[p["family"] for p,_ in pack]}


def take(data, idx):
    return {k:v[idx] for k,v in data.items() if isinstance(v,torch.Tensor)}


class GatedNet(nn.Module):
    """Three typed persistent slots (engine, agent A, agent B).

    Phi contains one shared attention/FFN proposal block, a shared learned
    gate and separate heads. The gate bounds interpolation between old
    state and proposal, not the Lipschitz constant of the composed map.
    """
    def __init__(self, arm, width=32, loops=MAX_LOOPS):
        super().__init__()
        if arm not in ARMS or width not in (16,32,64) or not 1<=loops<=8:
            raise ValueError("unsupported architecture")
        self.arm=arm;self.width=width;self.loops=loops
        self.gate_mode,self.q_target,self.intermediate,self.mixed_carry=ARMS[arm]
        self.enc=nn.Sequential(nn.Linear(FEATURES,width),nn.GELU(),nn.Linear(width,width))
        self.initial=nn.Parameter(torch.empty(3,width))
        nn.init.normal_(self.initial,std=0.02)
        self.block=Block(width)
        self.gate=nn.Sequential(nn.Linear(3*width,width),nn.GELU(),nn.Linear(width,1))
        self.norm=nn.LayerNorm(width)
        self.engine=nn.Linear(width,1)
        self.agent=nn.Linear(width,2)
        self.transition=nn.Linear(2*width,4)
        self.value=nn.Sequential(nn.Linear(4*width,width),nn.GELU(),nn.Linear(width,5))
        self.halt=nn.Sequential(nn.Linear(4*width+1,width),nn.GELU(),nn.Linear(width,1))

    def start(self,batch):
        return self.initial[None,:,:].expand(batch,-1,-1)

    def update(self,z,c,x,gate_override=None):
        proposal=self.block(z,c)
        if gate_override is not None:
            g=gate_override
        elif self.gate_mode=="learned":
            g=self.gate(torch.cat((z,proposal,c[:,None,:].expand(-1,3,-1)),dim=-1)).sigmoid()
        elif self.gate_mode=="constant":
            g=torch.full_like(z[:,:,:1],0.5)
        else:
            g=torch.ones_like(z[:,:,:1])
        if self.gate_mode=="hard" and gate_override is None:
            # Only freeze after a genuinely opaque consultation, with no trait hazard.
            # In this grammar, zero hazard and opaque mode together occur
            # only in the static_opaque family for the generated configs.
            freeze=(x[:,0]>.5)&(x[:,9]==0)&((x[:,21]+x[:,22])>.5)
            g=torch.cat((g[:,:1],g[:,1:]*~freeze[:,None,None]),dim=1)
        return z+g*(proposal-z),g

    def heads(self,z,c,k):
        h=self.norm(z)
        a,b=self.agent(h[:,1]),self.agent(h[:,2])
        belief=torch.cat((self.engine(h[:,0]),a[:,:1],b[:,:1],a[:,1:],b[:,1:]),dim=-1).sigmoid()
        tr=self.transition(torch.cat((h[:,0],c),dim=-1)).sigmoid()
        flat=torch.cat((h.flatten(1),c),dim=-1)
        # Net utility may be negative in general; here exact Q lies in [-1,1].
        q=self.value(flat).tanh()
        kfeature=flat.new_full((flat.shape[0],1),k/self.loops)
        vot=self.halt(torch.cat((flat,kfeature),dim=-1)).squeeze(-1)
        return belief,tr,q,vot

    def full(self,x,carry_depths=None,gate_overrides=None):
        """Teacher-forced internal trace; optional depth-1-anchored carry.

        Gate overrides are only used for the frozen, actual-gate permutation
        evaluation; each donor belongs to another episode at the same t,k.
        """
        batch,turns,_=x.shape
        z=self.start(batch)
        beliefs=[];transitions=[];values=[];vots=[];gates=[]
        for t in range(turns):
            xt=x[:,t];c=self.enc(xt)
            states=[];bt=[];tr=[];qt=[];vt=[];gt=[]
            for k in range(1,self.loops+1):
                override=None if gate_overrides is None else gate_overrides[:,t,k-1]
                z,g=self.update(z,c,xt,override)
                b,d,q,v=self.heads(z,c,k)
                states.append(z);bt.append(b);tr.append(d);qt.append(q);vt.append(v);gt.append(g)
            if carry_depths is not None:
                depth=carry_depths[:,t]-1
                z=torch.stack(states,dim=1)[torch.arange(batch,device=x.device),depth]
            beliefs.append(torch.stack(bt,1));transitions.append(torch.stack(tr,1))
            values.append(torch.stack(qt,1));vots.append(torch.stack(vt,1));gates.append(torch.stack(gt,1))
        return tuple(torch.stack(v,1) for v in (beliefs,transitions,values,vots,gates))

    @torch.no_grad()
    def step(self,x,z,mode="adaptive",threshold=0.0,depths=None):
        """Actual active-set execution, with no work on exited examples.

        Block calls and batch-example visits are separately metered. The
        returned latent state is exactly the state at the chosen exit.
        """
        n=x.shape[0]
        if mode not in ("adaptive","fixed"):
            raise ValueError("invalid execution mode")
        if mode=="fixed":
            if depths is None:
                depths=torch.full((n,),self.loops,dtype=torch.long,device=x.device)
            if depths.shape!=(n,) or (depths<1).any() or (depths>self.loops).any():
                raise ValueError("invalid fixed depths")
        c=self.enc(x)
        state=z.clone()
        belief=x.new_zeros((n,5));tr=x.new_zeros((n,4));q=x.new_zeros((n,5))
        used=torch.zeros(n,dtype=torch.long,device=x.device)
        active=torch.arange(n,device=x.device)
        calls=0;visits=0
        for k in range(1,self.loops+1):
            if active.numel()==0:
                break
            calls+=1;visits+=active.numel()
            nxt,_=self.update(state[active],c[active],x[active])
            b,d,v,gain=self.heads(nxt,c[active],k)
            state[active]=nxt;belief[active]=b;tr[active]=d;q[active]=v
            used[active]=k
            if mode=="adaptive":
                stop=gain<=threshold
            else:
                stop=depths[active]<=k
            active=active[~stop] if k<self.loops else active[:0]
        if visits!=int(used.sum()) or (used==0).any():
            raise AssertionError("physical visit accounting mismatch")
        return state,belief,tr,q,used,{"block_calls":calls,"example_visits":visits}

    @torch.no_grad()
    def execute(self,x,mode="adaptive",threshold=0.0,depths=None):
        z=self.start(x.shape[0])
        bs=[];ts=[];qs=[];ds=[];calls=0;visits=0
        for t in range(x.shape[1]):
            z,b,d,q,used,work=self.step(x[:,t],z,mode,threshold,
                                       None if depths is None else depths[:,t])
            bs.append(b);ts.append(d);qs.append(q);ds.append(used)
            calls+=work["block_calls"];visits+=work["example_visits"]
        return (torch.stack(bs,1),torch.stack(ts,1),torch.stack(qs,1),torch.stack(ds,1),
                {"block_calls":calls,"example_visits":visits})


def per_visit_loss(output,data,q_key):
    b,tr,q,_,_=output
    mask=data["mask"][:,:,None,:]
    nonterm=data["mask"][:,:,1:].any(-1)[:,:,None]
    belief=(b-data["belief"][:,:,None,:]).square().mean(-1)
    trans=(tr-data["transition"][:,:,None,:]).square().mean(-1)*nonterm
    value=((q-data[q_key][:,:,None,:]).square()*mask).sum(-1)/mask.sum(-1).clamp_min(1)
    return belief+trans+0.5*value


def future_gain(loss,thinking_cost=THINK_COST):
    """Retrospective net gain to best later depth on THIS latent prefix.

    This target does not assert exact long-horizon value of internal compute.
    """
    values=[]
    for k in range(loss.shape[-1]-1):
        offsets=torch.arange(1,loss.shape[-1]-k,device=loss.device,dtype=loss.dtype)
        gain=loss[:,:,k:k+1]-loss[:,:,k+1:]-thinking_cost*offsets
        values.append(gain.max(-1).values)
    return torch.stack(values,-1) if values else loss[:,:,:0]


def train_step(model,data,carry):
    out=model.full(data["x"],carry_depths=carry)
    errors=per_visit_loss(out,data,model.q_target)
    primary=errors.mean() if model.intermediate else errors[:,:,-1].mean()
    target=future_gain(errors.detach())
    halt=(out[3][:,:,:-1]-target).square().mean() if target.numel() else primary*0
    return primary+5*halt


@torch.no_grad()
def score(b,tr,q,data):
    truth=data["truth"];gold=data["belief"]
    mask=data["mask"]
    nonterm=mask[:,:,1:].any(-1)
    predicted=q.masked_fill(~mask,-1e6).argmax(-1)
    best=data["q_full"].masked_fill(~mask,-1e6).max(-1).values
    regret=best-data["q_full"].gather(-1,predicted.unsqueeze(-1)).squeeze(-1)
    observed=tr.gather(-1,(data["actions"]-1).clamp_min(0).unsqueeze(-1)).squeeze(-1)
    root_regret=(regret*nonterm).sum(1)/nonterm.sum(1).clamp_min(1)
    delta=(b[:,1:,1:]-b[:,:-1,1:])-(gold[:,1:,1:]-gold[:,:-1,1:])
    opaque=(data["x"][:,:-1,0]>.5)&(data["x"][:,:-1,9]==0)&((data["x"][:,1:,21]+data["x"][:,1:,22])>.5)
    drift=(b[:,1:,1:]-b[:,:-1,1:]).abs().mean(-1)
    by_family={}
    for family in sorted(set(data["families"])):
        idx=[i for i,f in enumerate(data["families"]) if f==family]
        by_family[family]={"roots":len(idx),
                           "trait_brier":float((b[idx,:,1:3]-truth[idx,:,1:3]).square().mean()),
                           "posterior_mse":float((b[idx]-gold[idx]).square().mean()),
                           "full_q_regret":float(root_regret[idx].mean())}
    return {"root_count":b.shape[0],
            "by_family":by_family,
            "posterior_update_mse":float(delta.square().mean()),
            "static_opaque_drift":float(drift[opaque].mean()) if opaque.any() else None,
            "static_opaque_consultations":int(opaque.sum()),
            "trait_brier":float((b[:,:,1:3]-truth[:,:,1:3]).square().mean()),
            "source_brier":float((b[:,:,3:]-truth[:,:,3:]).square().mean()),
            "posterior_mse":float((b-gold).square().mean()),
            "transition_brier":float(((observed-data["realized"]).square()*nonterm).sum()/nonterm.sum().clamp_min(1)),
            "full_q_regret":float(root_regret.mean()),
            "root_q_regret":root_regret.tolist(),
            "root_trait_brier":(b[:,:,1:3]-truth[:,:,1:3]).square().mean((1,2)).tolist()}


def evaluate(model,data,seed):
    model.eval()
    x=data["x"]
    result={}
    for depth in (1,2,3,4):
        if depth>model.loops:
            continue
        depths=torch.full(x.shape[:2],depth,dtype=torch.long)
        start=time.perf_counter()
        b,tr,q,used,work=model.execute(x,"fixed",depths=depths)
        elapsed=time.perf_counter()-start
        result[f"fixed_{depth}"]={**score(b,tr,q,data),**work,"mean_depth":float(used.float().mean()),
                                 "wall_seconds":elapsed}
    start=time.perf_counter()
    b,tr,q,used,work=model.execute(x,"adaptive")
    elapsed=time.perf_counter()-start
    result["adaptive"]={**score(b,tr,q,data),**work,"mean_depth":float(used.float().mean()),
                        "wall_seconds":elapsed,
                        "visit_savings_fraction":1-work["example_visits"]/(x.shape[0]*x.shape[1]*model.loops)}
    # Budget-near random depth control: same histogram of exit lengths,
    # deterministically permuted across roots separately at each time.
    # This is a retrospective cost-matched control, not a deployable policy.
    gen=torch.Generator().manual_seed(seed+819)
    random_depth=torch.stack([used[torch.randperm(used.shape[0],generator=gen),t]
                              for t in range(used.shape[1])],1)
    start=time.perf_counter()
    b,tr,q,d,work=model.execute(x,"fixed",depths=random_depth)
    elapsed=time.perf_counter()-start
    if int(d.sum())!=int(used.sum()):
        raise AssertionError("matched random depth budget")
    result["random_matched"]={**score(b,tr,q,data),**work,"mean_depth":float(d.float().mean()),
                              "wall_seconds":elapsed}
    if model.gate_mode=="learned":
        with torch.no_grad():
            full=model.full(x)
            # Permute genuine gates at same time/depth from another root.
            # Fixed permutation, no target or future-turn information.
            donor=full[4].roll(shifts=1,dims=0)
            shuffled=model.full(x,gate_overrides=donor)
            result["gate_shuffle"]={**score(shuffled[0][:,:,-1],shuffled[1][:,:,-1],shuffled[2][:,:,-1],data),
                                    "scope":"same learned weights, actual gates permuted across roots at matching t,k"}
    return result


def fit(data,arm,seed,steps,batch_size,width,deadline):
    torch.manual_seed(seed)
    model=GatedNet(arm,width)
    optimizer=torch.optim.AdamW(model.parameters(),lr=0.0015)
    rng=Random(seed)
    gen=torch.Generator().manual_seed(seed+128)
    done=0;history=[]
    model.train()
    for step in range(steps):
        if time.monotonic()>=deadline:
            break
        idx=[rng.randrange(len(data["ids"])) for _ in range(batch_size)]
        d=take(data,idx)
        # Matched uniformly sampled carry depths include depth one, to expose
        # future turns to states selected earlier than the full loop horizon.
        depths=torch.randint(1,model.loops+1,d["x"].shape[:2],generator=gen)
        loss=train_step(model,d,depths if model.mixed_carry else None)
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite objective")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1)
        optimizer.step()
        done+=1
        if done==1 or done%25==0 or done==steps:
            history.append({"step":done,"loss":float(loss.detach())})
    model.eval()
    return model,{"arm":arm,"seed":seed,"updates":done,
                  "status":"completed" if done==steps else "censored",
                  "parameters":sum(p.numel() for p in model.parameters()),
                  "training_example_visits":done*batch_size*data["x"].shape[1]*model.loops,
                  "history":history}
