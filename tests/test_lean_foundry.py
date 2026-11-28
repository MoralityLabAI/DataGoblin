"""Offline proof corpus, recurrent model and replay checks."""
import gzip
import json

import pytest
import torch

from datagoblin.training_gym.lean_foundry_corpus import (
    SCHEMA, collate, rank_examples, sha_file, write,
)
from datagoblin.training_gym.lean_foundry_model import (
    RECIPES, ProofTransformer, admit_row, batch, losses, train_tournament,
)
from datagoblin.training_gym.lean_foundry_search import render_certificate, replay


def synthetic_root(split, suffix, a=0, b=1):
    stmt=f"∀ (P{a} P{b} : Prop) (h0 : P{a}) (r0 : P{a} → P{b}), P{b}"
    return {"tid":suffix,"split":split,"canonical_hash":suffix,"statement":stmt,
            "root":f"P{b}","family":"fixture","depth":2,
            "table":{f"P{b}":{"apply r0":[f"P{a}"]},f"P{a}":{"apply h0":[]}},
            "size":{f"P{b}":2,f"P{a}":1},
            "proof":{"script":["apply r0","apply h0"],"repl_kernel":{"ok":True,"axioms":[]}},
            "certificate":{"status":"passed","source_sha256":"fixture","lean_version":"fixture"}}


def fake_pack(tmp_path):
    # Entirely synthetic serialization regression, no kernel check claim.
    upstream=tmp_path/"upstream"
    upstream.mkdir()
    shards=[]
    for split,r in [("train",synthetic_root("train","t",0,1)),
                    ("val",synthetic_root("val","v",2,3))]:
        p=upstream/split/"shard_00000.jsonl.gz"
        p.parent.mkdir()
        with gzip.open(p,"wt",encoding="utf-8") as h:
            h.write(json.dumps(r)+"\n")
        shards.append({"split":split,"shard":p.name,"sha256":sha_file(p),"theorems":1})
    m=upstream/"manifest.json"
    write(m,{"format":"lcgrt-shards-v1","shards":shards})
    adm={"sources":[{"id":"fixture","adapter":"lcgrt_shards","manifest":str(m),
                     "manifest_sha256":sha_file(m),"approved_for_training":True,
                     "research_only":False,"teacher_derived":False,"reviewer":"fixture",
                     "rights_basis":"synthetic test only","lineage_review":"fixture"}]}
    dest=tmp_path/"pack"
    report=collate(adm,dest)
    return dest,report


def test_collation(tmp_path):
    pack,m=fake_pack(tmp_path)
    assert m["schema"]==SCHEMA and m["roots_loaded"]==2
    assert m["rows_by_split"]=={"train":2,"development":2}
    assert m["teacher_data_included"] is False
    assert "development" in m["evaluator_graphs"]
    assert (pack/"train.jsonl").is_file()


def test_real_forward_backward():
    r=synthetic_root("train","t")
    root={"source":"fixture","source_kind":"lcgrt_shards","split":"train",
          "source_split":"train","lineage":"lcgrt:t","statement":r["statement"],
          "family":"fixture","depth":2,"artifact_sha256":"a","manifest_sha256":"m",
          "source_row":r}
    examples=list(rank_examples(root))
    data=[]
    for i,x in enumerate(examples):
        x["example_id"]=str(i)
        data.append(admit_row(x,256,32))
    model=ProofTransformer(RECIPES["value_aux"],width=32,slots=2,max_tokens=256)
    loss=losses(model,batch(data),3,"value_aux")
    assert torch.isfinite(loss)
    loss.backward()
    assert model.embedding.weight.grad is not None


def test_replay_and_grammar():
    r=synthetic_root("val","v")
    result=replay(r,lambda goal,candidates:candidates,2)
    assert result["closed"] and result["actions_tried"]==2
    assert not replay(r,lambda goal,candidates:candidates,1)["closed"]
    source=render_certificate(r["statement"],result["proof"])
    assert "#print axioms foundry_certificate" in source
    with pytest.raises(ValueError):
        render_certificate(r["statement"],["sorry"])
    with pytest.raises(ValueError):
        render_certificate(r["statement"]+"\n#eval 1",["apply h0"])


def test_small_training_integration(tmp_path):
    pack,_=fake_pack(tmp_path)
    result=train_tournament(pack,tmp_path/"run",arms=["flat","tied"],seeds=[137],
                            steps=2,batch_size=2,width=32,slots=2,
                            train_cap=8,eval_cap=8,max_tokens=256,max_actions=32,
                            wall_seconds=120)
    assert result["completed_cells"]==2
    assert all(len(r["depth_curve"])==7 for r in result["results"])
