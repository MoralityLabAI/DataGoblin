"""Regression tests for actual wire decoding, finite planning and action scoring."""
from __future__ import annotations

import json
from fractions import Fraction as F
from types import SimpleNamespace

import pytest

from datagoblin.goblinbench_bf01.serialization import (
    PersistentResearchStateBF01,
    artifact_rank_key,
    serialize_compact_skill_factory,
)
from datagoblin.goblinbench_bf02 import codec, planner
from datagoblin.goblinbench_bf02.corpus import FAMILIES, corpus, create
from datagoblin.goblinbench_bf02.probe import (
    decode_budget,
    decode_metrics,
    grade_json,
    greedy,
    ids,
    json_contract,
    semantic_contract,
    semantic_metrics,
)


def near_tie():
    public={"required_first":"control","choices":["control","candidate"],"gym":"fixture"}
    obs={"fits_left":0,"turns_left":1,"invalid":0,"done":False,"artifacts":[
        {"artifact_id":"a1","choice":"control","weights_hash":"abcdef12"+"0"*56,
         "train_work":0,"cal":{"quality":0.50000003,"unsafe":0,"inference_work":1}},
        {"artifact_id":"a2","choice":"candidate","weights_hash":"abcdef12"+"1"*56,
         "train_work":0,"cal":{"quality":0.50000004,"unsafe":0,"inference_work":2,"extra":None}},
    ]}
    return public,obs


def test_actual_wire_near_tie():
    p,o=near_tie()
    # Audit the *emitted* old compact payload, rather than host-side ranks.
    s=PersistentResearchStateBF01(gym="fixture",root="f"*64,required_first="control",choices=p["choices"])
    s.sync_observation(o)
    old=serialize_compact_skill_factory(p,o,s,mode="compact_decision")
    rows=json.loads(old.split("\n",1)[1])["s"]["ranked"]
    oldbest=min(rows,key=lambda r:artifact_rank_key(unsafe=r["u"],quality=r["q"],
                    inference_work=r["iw"],train_work=r["tw"],order_index=int(r["id"][1:])-1))
    assert oldbest["id"]=="a1"
    wire=codec.encode(p,o)
    d=codec.audit(p,o,wire)
    assert d["decision"]["submission"]=={"artifact_id":"a2","claim":"improved"}
    assert codec.decode(wire)==(p,o)
    # Equal short hash prefixes are harmless: full identity is preserved.
    altered=codec.parse(codec.canon(o))
    altered["artifacts"][1]["cal"]["quality"]+=1e-11
    with pytest.raises(ValueError,match="roundtrip"):
        codec.audit(p,o,codec.encode(p,altered))


def test_wire_rejects_invalid():
    p,o=near_tie()
    data=codec.parse(codec.encode(p,o))
    data[-1][0][0][0]=1<<200
    with pytest.raises(ValueError):
        codec.decode(codec.canon(data))
    with pytest.raises(ValueError,match="duplicate"):
        codec.parse('{"q":1,"q":2}')


def information_fixture():
    rows=[]
    for i in range(3):
        vector=[[0,5000,1,0],[0,4000,i+1,0]]
        vector += [[0,9000 if i==j else 1000,1,0] for j in range(3)]
        rows.append([1,vector])
    return {"costs":[1,1,2,2,2],"budget":[3,4,10],"scenarios":rows,
            "history":[[0,[0,5000,1,0]]]}


def test_nonmyopic_value_and_continuations():
    p=information_fixture()
    s=planner.state_from_public(p)
    o=planner.Oracle()
    q=o.q(s)
    assert q==planner.independent_q(p)
    assert next(v for a,v in q if a=={"run":1})==F(897,1000)
    assert max(q,key=lambda av:av[1])[0]=={"run":1}
    stop=max(v for a,v in q if "submit" in a)
    myopic=sum(prob*planner.submit_reward(z,planner.best(z),planner.claim(z,planner.best(z)))
               for prob,z in planner.successors(s,1))-planner.price(s,1)
    assert myopic==F(499,1000)<stop==F(1,2)
    receipt=planner.certify(p,planner.encode(s))
    assert receipt["transition_exact"] and receipt["states_checked"]>1
    o.close()


def test_posterior_coalescence_and_adversarial_wire():
    p=information_fixture()
    p["scenarios"].append(p["scenarios"][0])
    s=planner.state_from_public(p)
    assert len(s.worlds)==3
    wire=planner.encode(s)
    assert planner.decode(wire)==s
    altered=codec.parse(wire)
    altered[-1][-1]-=1
    with pytest.raises(ValueError,match="sufficient"):
        planner.certify(p,codec.canon(altered))


@pytest.mark.parametrize("family",FAMILIES)
def test_public_targets(family):
    for i in range(12):
        p,g=create(family,"train",137,i)
        assert p["id"]==g["id"]
        assert len(p["actions"])==len(g["q"])
        assert all(F(g["q"][j])==max(map(F,g["q"])) for j in g["optimal_indices"])
        assert "optimal_indices" not in p and "q" not in p
        if family=="resource":
            assert len(p["input"]["profiles"])==18
        if family=="acquisition":
            assert len(p["input"]["scenarios"])==4
        if family=="artifact":
            assert codec.decode(g["compact_wire"])==(p["input"]["public"],p["input"]["observation"])


def test_corpus_export(tmp_path):
    out=tmp_path/"pack"
    m=corpus(out,count=8,eval_count=4,seed=137)
    assert m["splits"]["train"]["roots"]==24
    assert m["splits"]["dev"]["roots"]==12
    assert m["splits"]["ood"]["roots"]==12
    assert m["training_ready"] is False
    assert len((out/"train.supervision.jsonl").read_text().splitlines())==24
    assert len((out/"train.compression.jsonl").read_text().splitlines())==16
    assert not (out/"dev.supervision.jsonl").exists()
    assert m["splits"]["train"]["input_tokens"] is None


class ByteTokenizer:
    def encode(self,text,add_special_tokens=False):
        return SimpleNamespace(ids=[b+1 for b in text.encode("utf-8")])

    def decode(self,values,skip_special_tokens=False):
        return bytes(v-1 for v in values if v).decode("utf-8",errors="replace")


class FixedScorer:
    """A deterministic logit fixture, not a measured language model."""
    def __init__(self,path):
        self.path=path

    def make(self,k):
        values=[-10.0]*257
        values[self.path[min(k,len(self.path)-1)]]=5.0
        values[ord("?")+1]=10.0
        return k,values

    def prefill(self,prefix):
        return self.make(0)

    def advance(self,k,token):
        return self.make(k+1)


def test_semantic_margin_and_json_trie_without_gold_override():
    tok=ByteTokenizer()
    p={"id":"x","family":"resource","input":{"context":20,"compute":10,"profiles":[]},
       "actions":[{"abstain":True},{"profile":1}]}
    g={"id":"x","q":["1","0"]}
    _,tokens=semantic_contract(tok,p,"original",[1,0])
    logits=[0.0]*257
    logits[tokens[0]]=3.0
    logits[tokens[1]]=1.0
    scores=semantic_metrics(logits,tokens,[1,0],g["q"])
    assert scores["chosen_index"]==1 and not scores["correct"]
    assert scores["best_good_minus_best_bad_logit"]==-2
    assert scores["raw_optimal_token_mass"] == pytest.approx(
        scores["raw_legal_token_mass"] * scores["conditional_optimal_mass"]
    )
    jp,paths=json_contract(tok,p,"original",[0,1],0)
    wrong=next(seq for seq,j in paths.items() if j==1)
    scorer=FixedScorer(wrong)
    prefix=ids(tok,jp)
    free=grade_json(tok,greedy(scorer,prefix,64,0),p,g,0)
    constrained=grade_json(tok,greedy(scorer,prefix,64,0,paths=paths),p,g,0,paths=paths)
    assert not free["valid_action"]
    assert constrained["valid_action"] and not constrained["correct"]
    assert constrained["decoded_index"]==1
    assert greedy(scorer,prefix,1,0,paths=paths)["status"]=="menu_exceeds_output_budget"


@pytest.mark.parametrize("extra", [0, 1])
def test_decode_cap_keeps_operational_and_matched_feasible_scores_distinct(extra):
    tok = ByteTokenizer()
    public = {
        "family": "resource",
        "input": {"context": 20, "compute": 10, "profiles": []},
        "actions": [{"profile": 1}, {"profile": 123456}],
    }
    gold = {"q": ["1", "0"]}
    prompt, paths = json_contract(tok, public, "original", [0, 1], 0)
    prefix = ids(tok, prompt)
    correct = next(path for path, index in paths.items() if index == 0)

    class ShortCorrectScorer(FixedScorer):
        def make(self, k):
            return k, [10.0 if token == self.path[k] else 0.0 for token in range(257)]

    scorer = ShortCorrectScorer(correct)
    short_cap = len(correct) - 1 + extra
    full_cap = max(map(len, paths))
    assert short_cap < full_cap
    panels = {}
    for arm, restriction in (("free", None), ("trie", paths)):
        panels[arm] = []
        for cap in (short_cap, full_cap):
            row = grade_json(
                tok, greedy(scorer, prefix, cap, 0, paths=restriction),
                public, gold, 0, paths=restriction,
            )
            row.update(decode_budget(paths, len(prefix), cap, len(prefix) + cap))
            panels[arm].append(row)

    free, trie = panels["free"][0], panels["trie"][0]
    assert free["valid_action"] and free["correct"]
    assert free["eos_terminated"] is bool(extra)
    assert trie["status"] == "menu_exceeds_output_budget" and not trie["correct"]
    assert not free["matched_feasible"] and not trie["matched_feasible"]
    assert decode_metrics([trie])["matched_feasible_correct"] is None
    assert not decode_budget(paths, len(prefix), full_cap, len(prefix) + full_cap - 1)["matched_feasible"]
    for arm in panels.values():
        summary = decode_metrics(arm)
        assert summary["matched_feasible_count"] == 1
        assert summary["matched_feasible_correct"] == 1
        assert summary["eos_terminated_matched_feasible"] == 1
    assert decode_metrics(panels["free"])["valid_action_all"] == 1
    assert decode_metrics(panels["trie"])["valid_action_all"] == 0.5


def test_native_cache_parity():
    torch=pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    pytest.importorskip("tokenizers")
    pytest.importorskip("psutil")
    from datagoblin.goblinbench_bf02.native import AlephNativeModel, NativeScorer

    torch.set_num_threads(1)
    torch.manual_seed(137)
    model=AlephNativeModel(width=32,vocab=257,heads=4,kv=2,core_ff=64).eval()
    for k in (1,2,3,4):
        scorer=NativeScorer(model,k)
        state,full=scorer.prefill([1,2,3,4])
        prefix,_=scorer.prefill([1,2,3])
        cached,logits=scorer.advance(prefix,4)
        assert state[0]==cached[0]==4
        assert len(state[1])==len(cached[1])==4+10*k
        assert torch.allclose(torch.tensor(full),torch.tensor(logits),atol=1e-4,rtol=1e-4)
