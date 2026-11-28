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


def test_fable_raw_response_preservation_and_archive(tmp_path):
    from datagoblin.training_gym.dg_cotp_02.fable_client import extract_response_content
    from datagoblin.training_gym.fable_archive import build_deduplicated_archive, parse_raw_batch_lines

    msg = {
        "id": "msg_test_001",
        "model": "claude-fable-5-2",
        "stop_reason": "max_tokens",
        "content": [
            {"type": "thinking", "thinking": "", "signature": "sig_abc"},
            {"type": "text", "text": "visible proof sketch"},
        ],
        "usage": {
            "input_tokens": 1000,
            "output_tokens": 5000,
            "output_tokens_details": {"thinking_tokens": 3500},
        },
    }
    ext = extract_response_content(msg)
    assert ext["visible_text"] == "visible proof sketch"
    assert ext["truncated"] is True
    assert ext["refused"] is False
    assert len(ext["thinking_blocks"]) == 1
    assert ext["returned_thinking_chars"] == 0

    raw_line = json.dumps({"custom_id": "dglean01_test1", "result": {"type": "succeeded", "message": msg}})
    recs = parse_raw_batch_lines(batch_id="msgbatch_test1", raw_lines=[raw_line, raw_line])
    assert len(recs) == 2
    manifest = build_deduplicated_archive(
        records=recs,
        batch_manifests=[{"batch_id": "msgbatch_test1", "recovered": True}],
        ledger_audits=[],
        out_dir=tmp_path / "archive",
    )
    assert manifest["custody"] == "research_only"
    assert manifest["training_eligible"] is False
    assert manifest["totals"]["unique_records"] == 1
    assert manifest["totals"]["duplicates_dropped"] == 1
    assert manifest["totals"]["billed_output_tokens"] == 5000
    assert manifest["totals"]["billed_thinking_tokens"] == 3500
    assert manifest["totals"]["retained_returned_thinking_chars"] == 0
    assert manifest["totals"]["unavailable_thinking_tokens_billed"] == 3500
    assert (tmp_path / "archive" / "fable_complete_archive.jsonl.gz").is_file()


def test_discover_regex_and_draft_review_newlines():
    import re
    from pathlib import Path
    script_text = Path("scripts/run_lean_foundry.py").read_text(encoding="utf-8")
    assert r'r"github\\.com' not in script_text
    assert r'"\\n".join(lines[:n])' not in script_text
    pat = re.compile(r"github\.com[:/]([^/]+)/([^/]+?)(?:\.git)?$", re.I)
    assert pat.search("https://github.com/MoralityLabAI/DataGoblin.git").groups() == ("MoralityLabAI", "DataGoblin")
    assert pat.search("git@github.com:patrickdugan/MathCan.git").groups() == ("patrickdugan", "MathCan")


def test_all_novel_architectures_forward_backward_and_symbolic():
    from datagoblin.training_gym.lean_foundry_model import NOVEL_ARCHITECTURE_ARMS, evaluate, compute_visit_transitions
    from datagoblin.training_gym.lean_foundry_search import symbolic_horn_order

    r = synthetic_root("train", "t_novel")
    root = {"source": "fixture", "source_kind": "lcgrt_shards", "split": "train",
            "source_split": "train", "lineage": "lcgrt:t_novel", "statement": r["statement"],
            "family": "fixture", "depth": 2, "artifact_sha256": "a", "manifest_sha256": "m",
            "source_row": r}
    examples = list(rank_examples(root))
    data = []
    for i, x in enumerate(examples):
        x["example_id"] = str(i)
        data.append(admit_row(x, 256, 32))

    for arm in ["mlp_bag", *NOVEL_ARCHITECTURE_ARMS]:
        model = ProofTransformer(RECIPES[arm], width=32, slots=4, max_tokens=256)
        loss = losses(model, batch(data), 3, arm)
        assert torch.isfinite(loss), f"nonfinite loss for {arm}"
        loss.backward()
        assert model.embedding.weight.grad is not None, f"no grad for {arm}"
        ev1, h1 = evaluate(model, data, 1, batch_size=2)
        ev2, h2 = evaluate(model, data, 2, batch_size=2)
        assert ev1["rows"] == len(data)
        tr = compute_visit_transitions({1: h1, 2: h2})
        assert "1->2" in tr

    # Verify strong symbolic Horn baseline solves synthetic root in exact minimal steps
    sym = replay(r, symbolic_horn_order(r["statement"]), 4)
    assert sym["closed"] is True
    assert sym["actions_tried"] == 2
    assert sym["failed_tactics"] == 0


def test_mathlib_trace_adapter_and_fenced_decision_repair(tmp_path):
    from datagoblin.training_gym.dg_cotp_02.fable_client import extract_json_object
    from datagoblin.training_gym.lean_foundry_corpus import digest

    # 1. Verify mathlib trace adapter collates kernel-checked candidate trials cleanly
    mdir = tmp_path / "mathlib_fixture"
    mdir.mkdir()
    for sp, decl, ok_val in (("train", "Nat.add_zero", True), ("val", "Nat.zero_add", False)):
        row = {
            "tactic": "rfl",
            "goals_before": ["n : Nat\n|- n + 0 = n"],
            "goals_after": [],
            "decl": decl,
            "file": f"Mathlib/Data/{sp}.lean",
            "family": "Data",
            "axioms": [],
            "split": sp,
            "candidates": [
                {"tactic": "rfl", "ok": ok_val},
                {"tactic": "omega", "ok": True},
            ],
        }
        gz = mdir / f"{sp}.jsonl.gz"
        with gzip.open(gz, "wt", encoding="utf-8") as h:
            h.write(json.dumps(row) + "\n")
    mf = mdir / "manifest.json"
    write(
        mf,
        {
            "format": "lcgrt-mathlib-trace-v1",
            "split_sha256": {
                "train": sha_file(mdir / "train.jsonl.gz"),
                "val": sha_file(mdir / "val.jsonl.gz"),
            },
        },
    )
    adm = {
        "sources": [
            {
                "id": "mathlib_fix",
                "adapter": "lcgrt_mathlib_trace",
                "manifest": str(mf),
                "manifest_sha256": sha_file(mf),
                "approved_for_training": True,
                "research_only": False,
                "teacher_derived": False,
                "reviewer": "fixture",
                "rights_basis": "test",
                "lineage_review": "test",
            }
        ]
    }
    res = collate(adm, tmp_path / "mpack")
    assert res["rows_by_split"] == {"train": 1, "development": 1}
    assert res["rows_by_source"] == {"mathlib_fix": 2}

    # 2. Verify fenced JSON parsing + newline digest consistency (repaired from draft_review bug)
    fenced = '```json\n{"action": "coprime", "decision_proxy": "test", "predictions": {"top1": 0.5}}\n```'
    parsed = extract_json_object(fenced)
    assert parsed["action"] == "coprime"
    lines = ["line1", "line2"]
    assert digest("\n".join(lines)) != digest("\\n".join(lines))


def test_dg_lean_01_committed_artifacts_and_custody_integrity():
    import re
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    reports = repo / "reports" / "dg_lean_01"
    data_dir = repo / "training" / "data" / "lean_foundry"

    rc = json.loads((reports / "campaign_receipt.json").read_text(encoding="utf-8"))
    assert rc["campaign"] == "DG-LEAN-01"
    assert rc["custody"] == "research_only"
    assert rc["training_eligible"] is False
    assert rc["teacher_data_included_in_training"] is False
    assert rc["gpu_allocated"] is False
    assert rc["live_aleph_modified"] is False
    assert rc["pilot_training"]["completed_cells"] == 8
    assert rc["lean435_proof_search"]["total_closed"] == rc["lean435_proof_search"]["total_kernel_certified"]
    assert rc["lean435_proof_search"]["total_kernel_certified"] == 312
    assert rc["fable_decisions"]["round1_action"] == "reread"
    assert rc["fable_decisions"]["round2_next_action"] == "value_aux"

    for name in (
        "DG_LEAN_01_MONOGRAPH.md",
        "pilot_r1_protocol.json",
        "pilot_r1_report.json",
        "search_r1_report.json",
        "search_r1_receipts_summary.json",
        "model_config.json",
        "decision_r1_frozen.json",
        "decision_r2_critique.json",
    ):
        assert (reports / name).is_file(), f"Missing {name}"

    d1 = json.loads((reports / "decision_r1_frozen.json").read_text(encoding="utf-8"))
    d2 = json.loads((reports / "decision_r2_critique.json").read_text(encoding="utf-8"))
    assert d1["custody"] == "research_only" and d1["training_eligible"] is False
    assert d2["custody"] == "research_only" and d2["training_eligible"] is False

    # Verify zero leaked local paths or secrets across committed manifests and reports
    secret_re = re.compile(r"(C:\\Users|C:/Users|D:\\|D:/|sk-ant-|hf_[A-Za-z0-9]{10,})")
    for base in (reports, data_dir):
        for p in base.rglob("*"):
            if p.is_file():
                txt = p.read_text(encoding="utf-8", errors="ignore")
                assert secret_re.search(txt) is None, f"Sensitive path/token found in {p}"
