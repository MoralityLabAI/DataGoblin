"""Regression checks for independent problem gold and LSA execution."""
import copy
import os
import random

import pytest

from datagoblin.training_gym.lsa_wr01_arch import (
    baseline_arch, baseline_recipe, expand, native_identity, validate_arch, validate_recipe,
)
from datagoblin.training_gym.lsa_wr01_work import (
    FAMILIES, case, independent, pack, public, recipe_indices, solve,
)


def architecture():
    return {"S":["x","h","z"],"Phi":["m0","m1"],
            "symbols":{"L":{"module":"m0","reads":["x","h","z"],"writes":"h"},
                       "H":{"module":"m1","reads":["h","z"],"writes":"z"}},
            "w":"(L^2.H)^2",
            "rho":{"m0":{"alpha":"1","beta":"1"},"m1":{"alpha":"1","beta":"1/2"}},
            "g":{"last_k":6},"sigma":[1,3,5],"pi":{"persistent":[],"detached":[]},
            "readout":"z","width":16}


@pytest.mark.parametrize("family",FAMILIES)
def test_independent_gold(family):
    rng=random.Random(772)
    for depth in range(3,9):
        for _ in range(5):
            x=case(family,depth,rng)
            answer,trace=solve(family,x)
            assert 0<=answer<=31
            assert answer==independent(family,x)
            if trace:
                assert trace[-1]==answer


def test_analytic_examples():
    assert solve("pointer",{"next":[1,2,0],"start":0,"depth":5})==(2,[1,2,0,1,2])
    assert solve("modular",{"p":7,"a":2,"b":1,"start":0,"depth":3})==(0,[1,3,0])
    assert solve("xor",{"values":[2,3,7]})==(6,[2,1,6])
    assert solve("revocation",{"values":[2,3,7],"keep":[1,0,1]})==(5,[2,2,5])
    assert solve("horn",{"n":3,"facts":[0],"rules":[[1,[0]],[2,[1]]],"goal":2,"depth":2})==(1,[0,1])
    assert solve("dag_peak",{"weights":[2,3,2],"deps":[[],[],[0,1]]})==(7,[])
    assert solve("retention",{"intervals":[[0,1],[1,2],[0,0]],"capacity":[1,1,1]})==(2,[])
    assert solve("belief",{"p":4,"q":6,"signals":[[0,1],[0,1],[1,0]]})==(0,[1,1,0])


def test_disjoint_data():
    data=pack(137,4,2)
    assert len(data["train"])==32
    assert len(data["dev"])==len(data["ood"])==16
    assert len({x["id"] for rows in data.values() for x in rows})==64
    assert not any("answer" in public(x) or "trace" in public(x) for x in data["train"])
    order=list(recipe_indices(data["train"],baseline_recipe(),5,4,17))
    assert order==list(recipe_indices(data["train"],baseline_recipe(),5,4,17))


def test_architecture_contract():
    a=architecture()
    assert validate_arch(a)==["L","L","H","L","L","H"]
    assert len(validate_arch(baseline_arch(a)))==6
    for word in ("(L^12)^12","L^0.H","L..H","L.H.","(((((L)))))","L^1000000.H","L+H"):
        with pytest.raises(ValueError):
            expand(word,a["symbols"])
    bad=copy.deepcopy(a)
    bad["symbols"]["L"]["writes"]="x"
    with pytest.raises(ValueError):
        validate_arch(bad)
    bad=copy.deepcopy(a)
    bad["g"]["last_k"]=1
    with pytest.raises(ValueError):
        validate_arch(bad)
    r=baseline_recipe()
    r["weights"]["xor"]=999
    with pytest.raises(ValueError):
        validate_recipe(r)


def test_native_lsa_identity():
    checkout=os.environ.get("LSA_ROOT")
    if not checkout:
        pytest.skip("operator checkout of pinned upstream LSA required")
    a=architecture()
    left=native_identity(a,checkout)
    right=native_identity(baseline_arch(a),checkout)
    assert left["algebra_hash"]!=right["algebra_hash"]
    assert len(left["canonical_algebra"]["visits"])==6


def test_real_training_step():
    torch=pytest.importorskip("torch")
    from datagoblin.training_gym.lsa_wr01_model import ScheduledTransformer, objective, predicted_parameters

    torch.set_num_threads(1)
    a=architecture()
    model=ScheduledTransformer(a)
    assert sum(p.numel() for p in model.parameters())==predicted_parameters(a)
    rows=pack(137,2,2)["train"]
    recipe=baseline_recipe()
    recipe["trace_weight"]="1/4"
    loss=objective(model,rows,recipe)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.modules_by_id["m0"].attn.in_proj_weight.grad is not None
    opt=torch.optim.AdamW(model.parameters(),lr=0.001)
    old=model.head.weight.detach().clone()
    opt.step()
    assert not torch.equal(old,model.head.weight)


def test_gradient_suffix_has_no_early_module_gradient():
    torch=pytest.importorskip("torch")
    from datagoblin.training_gym.lsa_wr01_model import ScheduledTransformer, objective

    a=architecture()
    a["w"]="L^2.H"
    a["g"]={"last_k":1}
    a["sigma"]=[2]
    model=ScheduledTransformer(a)
    objective(model,pack(137,2,2)["train"],baseline_recipe()).backward()
    assert model.modules_by_id["m0"].attn.in_proj_weight.grad is None
    assert model.modules_by_id["m1"].attn.in_proj_weight.grad is not None
