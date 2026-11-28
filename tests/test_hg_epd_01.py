"""Exact model, data custody, and neural smoke regressions for HG-EPD-01."""
import itertools
import json
from fractions import Fraction as F

import pytest

from datagoblin.training_gym.hg_epd_01 import (
    ATOMS, FAMILIES, OOD, ORDINARY, OUTCOMES, Config, Oracle, action_cost,
    belief_targets, continuation_key, export_pack, independent_posterior,
    initial_weights, kernel, legal, make_split, observe, posterior,
    sample_episode, terminal_value, transition_targets,
)


def config(family="opaque", horizon=4):
    return Config(family, horizon, 6, 7, 5, 6, horizon//2 if FAMILIES[family][1] else -1)


@pytest.mark.parametrize("family", FAMILIES)
def test_normalized_kernels_and_filter(family):
    c = config(family)
    for t in range(c.horizon):
        for a in range(1,5):
            ks = [kernel(c,t,a,o) for o in OUTCOMES]
            assert all(sum(col)==64 for col in zip(*ks))
    pub, gold = sample_episode(family, 541, c.horizon)
    c = Config(**pub["config"])
    history = []
    for t, step in enumerate(pub["steps"]):
        w,b,x = posterior(c,pub["cues"],history)
        independent = independent_posterior(c,pub["cues"],history)
        assert tuple(F(z,sum(w)) for z in w)==independent
        assert b==step["budget"] and x==step["position"]
        assert [str(z) for z in belief_targets(c,w)]==gold["targets"][t]["belief"]
        assert [str(z) for z in transition_targets(c,t,w)]==gold["targets"][t]["transition"]
        assert continuation_key(c,t,b,w,x)==gold["targets"][t]["state_key"]
        if "observation" in step:
            history.append((step["executed_action"],*step["observation"]))


def test_opaque_and_costly_audit():
    c = config()
    w = initial_weights(c,(1,-1))
    before = belief_targets(c,w)
    for t in range(3):
        _,w = observe(c,t,w,1,(1,1))
    after = belief_targets(c,w)
    assert before[1:]==after[1:]
    assert after[0]>before[0]
    _,w = observe(c,3,w,3,(1,1))
    assert belief_targets(c,w)[1]==1
    assert belief_targets(c,w)[2]==before[2]


def test_nested_repetition_has_persistent_private_signal():
    c = Config("nested",8,6,7,4,6,-1)
    w = initial_weights(c,(1,1))
    for t in range(8):
        _,w = observe(c,t,w,1,(1,1))
    # All eight consultations observe the same private bit through noise.
    # Even perfect knowledge of A's private signal cannot identify B beyond q=3/4.
    p = belief_targets(c,w)
    assert F(1,2)<p[2]<F(3,4)
    assert p[1]==F(1,2)


def brute_one(c,t,b,w):
    """Independent one-step optimum by enumerating all terminal report pairs."""
    total = sum(w)
    reports = list(itertools.product((-1,1),repeat=2))

    def terminal(mass):
        return max(sum(F(m)*sum(int(z==g) for z,g in zip(atom[1:3],guess))/2
                       for m,atom in zip(mass,ATOMS)) for guess in reports)

    vals={0:terminal(w)/total}
    for a in legal(c,t,b)[1:]:
        masses=[tuple(m*k for m,k in zip(w,kernel(c,t,a,o))) for o in OUTCOMES]
        vals[a]=sum(terminal(m) for m in masses)/(64*total)-action_cost(a)
    return vals


@pytest.mark.parametrize("family",FAMILIES)
def test_bellman_one_and_two_steps(family):
    c=config(family)
    w=initial_weights(c,(1,-1))
    oracle=Oracle(c)
    assert oracle.q(0,2,w,1)==brute_one(c,0,2,w)
    independent={0:terminal_value(w)}
    for a in legal(c,0,2)[1:]:
        v=-action_cost(a)
        for o in OUTCOMES:
            p,nxt=observe(c,0,w,a,o)
            if p:
                v+=p*max(brute_one(c,1,2-int(a>=3),nxt).values())
        independent[a]=v
    assert oracle.q(0,2,w,2)==independent


def test_shift_changes_public_dynamics():
    c=config("direct_shift")
    # Concentrate all mass on a single latent atom with engine sign +1.
    w=tuple(int(z[0]==1) for z in ATOMS)
    assert transition_targets(c,0,w)[0]==F(3,4)
    assert transition_targets(c,c.shift_at,w)[0]==F(1,4)


def test_invalid_history():
    c=config()
    with pytest.raises(ValueError):
        posterior(c,(1,1),[(0,1,1)])
    with pytest.raises(ValueError):
        posterior(c,(1,1),[(3,1,1),(3,1,-1)])


def test_splits_and_export(tmp_path):
    train=make_split("train",2,123,4)
    dev=make_split("dev",2,123,4)
    ood=make_split("ood",2,123,4)
    assert {p["family"] for p,_ in train}==set(ORDINARY)
    assert {p["family"] for p,_ in ood}==set(OOD)
    assert len({p["root_id"] for p,_ in train+dev+ood})==len(train+dev+ood)
    assert train==make_split("train",2,123,4)
    pack=tmp_path/"pack"
    m=export_pack(pack,"train",2,123,4)
    assert m["root_count"]==10 and m["teacher_data_included"] is False
    public=[json.loads(x) for x in (pack/"public.jsonl").read_text().splitlines()]
    assert all("hidden_atom" not in row and "targets" not in row for row in public)
    assert all("truth" not in s and "q" not in s for row in public for s in row["steps"])


def test_model_no_peeking_and_selective_gate():
    torch=pytest.importorskip("torch")
    from datagoblin.training_gym.hg_epd_01_model import EpistemicNet, feature, objective, tensorize

    torch.set_num_threads(1)
    p,g=sample_episode("opaque",321,4)
    c=Config(**p["config"])
    data=tensorize([(p,g)])
    x=data["x"].clone()
    p["steps"][0]["observation"]=[-1,-1]
    p["steps"][0]["executed_action"]=4
    assert torch.equal(x[0,0],torch.tensor(feature(c,p["cues"],p["steps"],0)))
    # Freeze NPC slot on an opaque consultation regardless of the observation.
    x[0,1,16:21]=torch.tensor([0.,1.,0.,0.,0.])
    model=EpistemicNet("selective",16)
    belief,_,_=model(x,3)
    assert torch.equal(belief[0,0,1:],belief[0,1,1:])
    loss=objective(model,data,3)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.enc[0].weight.grad is not None


def test_closed_loop_exact_zero_regret():
    pytest.importorskip("torch")
    from datagoblin.training_gym.hg_epd_01_policy import rollout

    p,g=sample_episode("confounded_shift",35,3)
    result=rollout(p,g,"exact")
    assert F(result["path_conditional_regret"])==0
    assert result["queries"]<=3 and result["audits"]<=2


def test_small_actual_training(tmp_path):
    pytest.importorskip("torch")
    from datagoblin.training_gym.hg_epd_01_model import train

    result=train(tmp_path/"run",arms=("gru","tied","selective"),seeds=(137,),
                 count=2,eval_count=2,horizon=3,steps=2,batch_size=2,width=16,
                 loops=2,wall_seconds=120)
    assert result["completed_cells"]==3


def test_independent_opaque_reference_receipt():
    from pathlib import Path
    from datagoblin.training_gym.hg_epd_01 import opaque_reference

    receipt = json.loads((Path(__file__).resolve().parents[1] /
                          "reports/hg_epd_01/opaque_reference_receipt.json").read_text(encoding="utf-8"))
    actual = opaque_reference()
    for expected, row in zip(receipt["rows"], actual):
        assert all(expected[k] == v for k, v in row.items())
    assert len(actual) == len(receipt["rows"]) == 9
    assert F(actual[8]["hidden_naive_brier"]) > F(actual[0]["hidden_naive_brier"])
    assert F(actual[8]["public_next_brier"]) < F(actual[0]["public_next_brier"])
