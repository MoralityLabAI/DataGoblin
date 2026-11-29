"""Regression suite for actual conditional execution and the dynamic exact oracle."""
import json
from fractions import Fraction as F
from pathlib import Path

import pytest

from datagoblin.training_gym.hg_epd_07 import (
    CONSULT_ONLY, FAMILIES, OUTCOMES, Config, Oracle, beliefs, config_from_public,
    dataset, independent_filter, initial, legal, obs_kernel, observe, posterior, sample_episode,
)


@pytest.mark.parametrize("family", FAMILIES)
def test_independent_dynamic_posterior(family):
    p,g=sample_episode(family,123)
    c=config_from_public(p["config"])
    history=[]
    for t,s in enumerate(p["steps"]):
        w,b=posterior(c,p["cues"],history)
        assert tuple(F(x,sum(w)) for x in w)==independent_filter(c,p["cues"],history)
        assert b==s["budget"]
        assert [str(x) for x in beliefs(w)]==g["targets"][t]["belief"]
        for a in legal(c,t,b)[1:]:
            kernels=[obs_kernel(c,t,a,o) for o in OUTCOMES]
            assert all(sum(col)==64 for col in zip(*kernels))
            assert sum(observe(c,t,w,a,o)[0] for o in OUTCOMES)==1
        if "action" in s:
            history.append((s["action"],*s["outcome"]))


def test_reference_receipts():
    path=Path(__file__).resolve().parents[1]/"reports/hg_epd_07/independent_exact_reference.json"
    reference=json.loads(path.read_text(encoding="utf-8"))
    for fixture in reference["cases"]:
        c=config_from_public(fixture["config"])
        w=initial(c,reference["cues"])
        oracle=Oracle(c)
        try:
            for depth,name in ((1,"q_one"),(3,"q_full")):
                q=oracle.q(0,c.audit_budget,w,depth)
                assert {str(k):str(v) for k,v in q.items()}==fixture[name]
            p,nxt=observe(c,0,w,reference["action"],tuple(reference["observation"]))
            assert str(p)==fixture["first_observation_probability"]
            assert list(map(str,beliefs(nxt)))==fixture["posterior_after_consult_a_plus_plus"]
        finally:
            oracle.close()


def test_restricted_actions_and_nonmyopic():
    c=Config("static_direct",allowed_actions=CONSULT_ONLY,audit_budget=0)
    w=initial(c,(1,-1));oracle=Oracle(c)
    assert oracle.q(0,0,w,1)[0]==F(3,4)
    assert oracle.q(0,0,w,1)[1]==F(47,64)
    assert oracle.q(0,0,w)[1]==F(793,1024)
    assert set(oracle.q(0,2,w))==set(CONSULT_ONLY)
    oracle.close()


def test_dynamic_audit_and_opaque_prediction():
    c=Config("dynamic_direct",hazard=2)
    w=initial(c,(1,-1))
    p,nxt=observe(c,0,w,3,(1,1))
    assert p>0 and beliefs(nxt)[1]==F(3,4)  # exact audit, then latent flip
    static=Config("static_opaque")
    w=initial(static,(1,-1))
    _,nxt=observe(static,0,w,1,(1,-1))
    assert beliefs(nxt)[1:]==beliefs(w)[1:]
    assert beliefs(nxt)[0]>beliefs(w)[0]


def test_no_cross_split_root_overlap():
    a=dataset("train",1,123);b=dataset("dev",1,123);c=dataset("ood",1,123)
    ids=[p["id"] for p,_ in a+b+c]
    assert len(ids)==len(set(ids))
    assert len(a)==len(b)==6 and len(c)==2
    assert all("truth" not in str(p) and "q_full" not in str(p) for p,_ in a+b+c)


def test_true_early_exit_and_state_carry():
    torch=pytest.importorskip("torch")
    from datagoblin.training_gym.hg_epd_07_model import GatedNet, tensorize

    torch.set_num_threads(1)
    torch.manual_seed(137)
    data=tensorize([sample_episode("static_direct",17),sample_episode("dynamic_direct",18)])
    model=GatedNet("learned_full",16)
    model.eval()
    x=data["x"]
    # Instrument the actual underlying block; no retrospective savings.
    seen=[]
    handle=model.block.register_forward_pre_hook(lambda _,args:seen.append(args[0].shape[0]))
    try:
        p,tr,q,used,work=model.execute(x,"adaptive",threshold=1e6)
        assert work["example_visits"]==sum(seen)==x.shape[0]*x.shape[1]
        assert work["block_calls"]==len(seen)==x.shape[1]
        assert torch.all(used==1)
        seen.clear()
        ones=torch.ones(x.shape[:2],dtype=torch.long)
        b2,t2,q2,_,_=model.execute(x,"fixed",depths=ones)
        assert torch.equal(p,b2) and torch.equal(tr,t2) and torch.equal(q,q2)
        seen.clear()
        z=model.start(2)
        z2,b3,_,_,d,work=model.step(x[:,0],z,"fixed",depths=torch.tensor([1,4]))
        assert seen==[2,1,1,1] and work["example_visits"]==5
        assert d.tolist()==[1,4]
        z1,one,_,_,_,_=model.step(x[:1,0],model.start(1),"fixed",depths=torch.ones(1,dtype=torch.long))
        assert torch.allclose(z2[:1],z1,atol=1e-6) and torch.allclose(b3[:1],one,atol=1e-6)
        # Selected state carried into the next external observation.
        z_next,b_next,_,_,_,_=model.step(x[:1,1],z1,"fixed",depths=torch.ones(1,dtype=torch.long))
        assert torch.allclose(b_next,p[:1,1],atol=1e-6)
        assert z_next.shape==z1.shape
    finally:
        handle.remove()


def test_full_execution_matches_full_trace_and_actual_gate_shuffle():
    torch=pytest.importorskip("torch")
    from datagoblin.training_gym.hg_epd_07_model import GatedNet, tensorize, evaluate

    torch.set_num_threads(1)
    torch.manual_seed(163)
    d=tensorize([sample_episode("static_direct",71),sample_episode("dynamic_direct",72)])
    model=GatedNet("learned_full",16)
    model.eval()
    with torch.no_grad():
        a=model.full(d["x"])
        b,tr,q,used,work=model.execute(d["x"],"fixed")
        assert torch.allclose(b,a[0][:,:,-1],atol=1e-6)
        assert torch.allclose(tr,a[1][:,:,-1],atol=1e-6)
        assert torch.allclose(q,a[2][:,:,-1],atol=1e-6)
        assert work["example_visits"]==int(used.sum())
        swapped=a[4].roll(1,0)
        control=model.full(d["x"],gate_overrides=swapped)
        assert torch.equal(control[4],swapped)
        report=evaluate(model,d,137)
        assert report["adaptive"]["example_visits"]==report["random_matched"]["example_visits"]


def test_gradient_and_depth_anchor():
    torch=pytest.importorskip("torch")
    from datagoblin.training_gym.hg_epd_07_model import GatedNet, tensorize, train_step

    torch.set_num_threads(1)
    d=tensorize([sample_episode("static_direct",11),sample_episode("dynamic_direct",12)])
    for arm in ("learned_full","learned_myopic"):
        model=GatedNet(arm,16)
        carry=torch.tensor([[1,2,3,4],[4,3,2,1]])
        loss=train_step(model,d,carry)
        assert torch.isfinite(loss)
        loss.backward()
        assert model.block.attn.in_proj_weight.grad is not None
        assert model.gate[0].weight.grad is not None
        assert model.halt[0].weight.grad is not None


def test_restricted_continuations_and_exact_policy():
    pytest.importorskip("torch")
    from datagoblin.training_gym.hg_epd_07_campaign import continuation_audit, rollout

    c=Config("static_opaque",horizon=2,allowed_actions=CONSULT_ONLY)
    result=continuation_audit(c)
    assert all(r["q_vector_classes_only"]<=r["observation_payoff_continuations"] for r in result)
    assert all(r["q_vector_classes_only"]==1 for r in result)
    for family in ("static_direct","dynamic_confounded_shift"):
        row=rollout(family,42,"exact")
        assert F(row["path_regret"])==0


def test_actual_small_tournament(tmp_path):
    pytest.importorskip("torch")
    from datagoblin.training_gym.hg_epd_07_campaign import run

    r=run(tmp_path/"smoke",arms=("learned_full","learned_myopic"),seeds=(137,),
          steps=2,count=1,eval_count=1,policy_count=1,batch_size=2,width=16,wall_seconds=300)
    assert r["completed_cells"]==2
    assert len(r["paired"])==1
