#!/usr/bin/env python3
"""Persist exact review-only candidate records from pinned Actions artifacts."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import re
import unicodedata

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "content_screen_17"
PIN = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
TOKENIZER = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
LEDGER = "047242d803aaf0621b7b33c0cd11619285dcdd7be223666b2da0c6a5c7336a08"
INPUTS = {
    "mlrt14-auto": {
        "run": 46583587984, "artifact": 15455851731,
        "text": "808b9246e92ee590d1179061f2fa7481544415bede91a1a5451b568a482c95fc",
        "receipt": "08a7d3a0b92e2eebdc165de981fdbd9d639baa5a36dd7328423389811ff2bcc6",
        "records": 65, "tokens": 10996,
        "expected": {"priority_theory_review": [17,3595], "empirical_and_other_review": [44,6804],
                     "operational_or_protocol_hold": [3,347], "external_attribution_hold": [1,250]},
    },
    "mlrt16-contextual": {
        "run": 46591171444, "artifact": 15459826180,
        "text": "3a1c64ba51c0e02f5499252de5a7337d4c3fc814d722a9095847ac9d0de9325a",
        "receipt": "bb84e94494b151559ddfe927083ca78e527c40851557ccb08d06be6ee4fd96ea",
        "records": 237, "tokens": 159389,
        "expected": {"priority_theory_review": [55,60538], "empirical_and_other_review": [152,77539],
                     "operational_or_protocol_hold": [17,4965], "persona_or_agent_interface_hold": [8,4592],
                     "external_attribution_hold": [5,11755]},
    },
}
ALLOW = {"MoralityLabAI/BPD","MoralityLabAI/EvalMath","MoralityLabAI/percolation-interp","MoralityLabAI/Pixieology"}
RISK = re.compile(
    r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|[A-Za-z]:[\\/]Users[\\/]|/(?:home|Users)/[^/\s]+/|"
    r"\b(?:\d{1,3}\.){3}\d{1,3}\b|-----BEGIN [A-Z ]*PRIVATE KEY-----|"
    r"\b(?:sk-(?:proj-|ant-)?|ghp_|github_pat_|hf_|xox[baprs]-|AKIA|AIza)[A-Za-z0-9_-]{16,}|"
    r"\b(?:answer[- ]?keys?|hidden test (?:items|questions|answers)|do not train|not for training|"
    r"confidential|private dataset|all rights reserved|not for redistribution)\b",re.I)
MAX_SHARD_BYTES = 180000


def sha(b):
    return hashlib.sha256(b).hexdigest()


def rows(p):
    return [json.loads(s) for s in p.read_text(encoding="utf-8").splitlines() if s.strip()]


def line(x):
    return (json.dumps(x,sort_keys=True,ensure_ascii=True,separators=(",",":"))+"\n").encode()


def norm(x):
    return " ".join(unicodedata.normalize("NFKC",x).casefold().split())


def lane(r):
    p=r["source"]["path"].lower()
    headings=" ".join(s["section"] for s in r["spans"]).lower()
    if re.search(r"jinn|beast|lora_pixie_village|captain_rowan|conversation_contract|resident_contract|/ui/|game_integration|agent contract",p+" "+headings):
        return "persona_or_agent_interface_hold"
    if re.search(r"referee|_atlas\.md$|goodfire_pitch|adoption\.md$|literature|bibliograph|survey",p):
        return "external_attribution_hold"
    if re.search(r"trainer_plan|analysis_plan|preflight|prereg|amendment|deviation|/evidence/contract|sources\.md$|source_bound|/hosted\.md$",p):
        return "operational_or_protocol_hold"
    if re.search(r"/(theory|math)\.md$|optimal_basis_and_masks|energyfiberrank|^paper/|^research/interventional_compactification/research\.md$|^papers/",p):
        return "priority_theory_review"
    return "empirical_and_other_review"


def write_shards(out, label, records):
    shards=[]
    buf=[]
    size=0
    def flush():
        nonlocal buf,size
        if not buf:
            return
        p=out/f"{label}_{len(shards):03d}.jsonl"
        data=b"".join(line(r) for r in buf)
        assert len(data)<=MAX_SHARD_BYTES
        p.write_bytes(data)
        shards.append({"path":"content_screen_17/"+p.name,"sha256":sha(data),
                       "bytes":len(data),"records":len(buf),"core_tokens":sum(r["core_tokens"] for r in buf)})
        buf=[]
        size=0
    for r in records:
        b=line(r)
        assert len(b)<=MAX_SHARD_BYTES
        if size+len(b)>MAX_SHARD_BYTES:
            flush()
        buf.append(r)
        size+=len(b)
    flush()
    return shards


def run(ledger,auto,context,tokenizer,out,manifest):
    import tokenizers
    assert sha(ledger.read_bytes())==LEDGER
    assert sha(tokenizer.read_bytes())==TOKENIZER and tokenizers.__version__=="0.22.2"
    tok=tokenizers.Tokenizer.from_file(str(tokenizer))
    tok.no_padding()
    tok.no_truncation()
    def count(t):
        return len(tok.encode(t,add_special_tokens=False).ids)
    ledger_rows=rows(ledger)
    assert len(ledger_rows)==4118
    sources={r["blob_sha"]:r for r in ledger_rows}
    assert len(sources)==4118
    m=json.loads(manifest.read_text(encoding="utf-8"))
    reg=m["scope_trim_candidate_registry"]
    assert reg["schema"]=="mlrt13-16-isolated-candidate-registry-v1"
    assert reg["gross_committed_review_and_candidate_records"]==174
    assert reg["gross_committed_review_and_candidate_with_contrast_tokens"]==137589
    assert reg["training_approved_tokens"]==0
    prior_paths=(m["active_review_shards"]+m["mlrt08_excerpt_review"]["shards"]+m["mlrt11_bulk_prose"]["shards"]+
        m["mlrt12_bulk_review"]["shards"]+["content_screen_13/scope_trim_000.jsonl",
        "content_screen_14/manual_theory_000.jsonl","content_screen_15/manual_theory_000.jsonl",
        "content_screen_15/manual_theory_001.jsonl"])
    prior=[r for p in prior_paths for r in rows(ROOT/p)]
    assert len(prior)==174
    prior_blobs={r["source"]["blob_sha"] for r in prior}
    prior_ids={r["id"] for r in prior}
    # Check complete normalized fields and long paragraphs; do not claim semantic equivalence.
    prior_fields=set()
    for r in prior:
        assert r.get("training_admission",r.get("review",{}).get("training_admission")) is False
        ff=[r["text"]] if "text" in r else [r[k] for k in ("prompt","response","research_lesson")]
        for f in ff:
            for part in [f]+f.split("\n\n"):
                if len(norm(part))>120:
                    prior_fields.add(norm(part))
    accepted_by_lane=collections.defaultdict(list)
    dispositions=[]
    results={}
    seen_ids=set(prior_ids)
    seen_blobs=set()
    seen_fields=set(prior_fields)
    for label,folder in [("mlrt14-auto",auto),("mlrt16-contextual",context)]:
        spec=INPUTS[label]
        candidate_file=folder/"candidates.jsonl"
        receipt_file=folder/"source_receipts.jsonl"
        assert sha(candidate_file.read_bytes())==spec["text"]
        assert sha(receipt_file.read_bytes())==spec["receipt"]
        summary=json.loads((folder/"summary.json").read_text())
        assert summary["tokenizer_revision"]==PIN and summary["tokenizer_sha256"]==TOKENIZER
        assert summary["training_admission"] is False and summary["training_approved_tokens"]==0
        rr=rows(candidate_file)
        assert len(rr)==spec["records"] and sum(r["core_tokens"] for r in rr)==spec["tokens"]
        sr={r["source_blob"]:r for r in rows(receipt_file)}
        counts=collections.defaultdict(lambda:[0,0])
        accepted=[]
        duplicate_holds=[]
        for r in rr:
            s=r["source"]; blob=s["blob_sha"]; q=sources[blob]; audit=sr[blob]
            assert s["repository"] in ALLOW and q["source_verified"] is True
            assert q["status"]=="verified_review_required" and q["training_admission"] is False
            assert all(s[k]==q[j] for k,j in [("repository","repository"),("commit","source_commit"),("path","path"),("raw_sha256","raw_sha256")])
            assert r["training_admission"] is False and r["rights_review"] is False
            assert r["independent_review"] is False and r["semantic_decontamination_review"] is False
            assert r["prior_hold_retained"] is True and r["split"]=="exposed_development"
            assert r["source_scope_flag"]==q["protected_scope_terms"]
            assert r["id"] not in seen_ids and blob not in seen_blobs
            seen_ids.add(r["id"]); seen_blobs.add(blob)
            assert len(r["text"])==r["core_characters"] and sha(r["text"].encode())==r["text_sha256"]
            assert count(r["text"])==r["core_tokens"]
            assert audit.get("candidate_tokens",audit.get("core_tokens"))==r["core_tokens"]
            assert audit["spans"]==len(r["spans"])
            assert "\n\n".join(sp["text"] for sp in r["spans"])==r["text"]
            last=0
            for sp in r["spans"]:
                assert last<sp["start_line"]<=sp["end_line"]
                last=sp["end_line"]
                assert sha(sp["text"].encode())==sp["text_sha256"]
            disposition=lane(r)
            counts[disposition][0]+=1
            counts[disposition][1]+=r["core_tokens"]
            final=disposition
            if not disposition.endswith("_hold"):
                assert not RISK.search(r["text"])
                # Same-source earlier excerpts may have distinct spans. Preserve the flag and
                # require review rather than silently claiming a novel source.
                fields={norm(x) for x in [r["text"]]+r["text"].split("\n\n") if len(norm(x))>120}
                if fields & seen_fields:
                    final="exact_long_field_overlap_hold"
                    duplicate_holds.append(r)
                else:
                    seen_fields.update(fields)
                    accepted.append(r)
                    accepted_by_lane[(label,disposition)].append(r)
            dispositions.append({"id":r["id"],"source_blob":blob,"repository":s["repository"],"path":s["path"],
                "text_sha256":r["text_sha256"],"core_tokens":r["core_tokens"],"input_lane":label,
                "path_heading_disposition":disposition,"final_disposition":final,
                "prior_source_overlap":blob in prior_blobs,"training_admission":False})
        assert dict(counts)==spec["expected"]
        results[label]={"source_run":spec["run"],"source_artifact":spec["artifact"],"input_records":len(rr),
                        "input_tokens":spec["tokens"],"path_heading_dispositions":dict(counts),
                        "committed_records":len(accepted),"committed_core_tokens":sum(r["core_tokens"] for r in accepted),
                        "exact_long_field_overlap_holds":len(duplicate_holds),
                        "exact_long_field_overlap_hold_tokens":sum(r["core_tokens"] for r in duplicate_holds),
                        "prior_source_overlap_records":sum(r["source"]["blob_sha"] in prior_blobs for r in accepted),
                        "shards":[]}
    out.mkdir(parents=True,exist_ok=True)
    assert not (out/"durable_receipt.json").exists()
    for (label,disposition),rs in sorted(accepted_by_lane.items()):
        prefix=label.replace("-","_")+"_"+("theory" if disposition=="priority_theory_review" else "empirical")
        results[label]["shards"].extend(write_shards(out,prefix,rs))
    disp_path=out/"durable_dispositions.jsonl"
    disp_path.write_bytes(b"".join(line(r) for r in dispositions))
    nc=sum(r["committed_records"] for r in results.values())
    nt=sum(r["committed_core_tokens"] for r in results.values())
    assert nc<=268 and nt<=148476
    receipt={"schema":"mlrt17-durable-review-receipt-v1","records_recounted":302,
             "input_candidate_tokens":170385,"committed_records":nc,"committed_core_tokens":nt,
             "disposition_records":len(dispositions),"disposition_sha256":sha(disp_path.read_bytes()),
             "inputs":results,"tokenizer_revision":PIN,"tokenizer_sha256":TOKENIZER,
             "training_admission":False,"training_approved_tokens":0,
             "limitations":"Exact frozen-tokenizer recount, source-ledger identity, text/span digest and long-field exact overlap checks. Original held records retained in input artifacts only; no semantic, independent scientific or rights clearance."}
    (out/"durable_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
    old_gross=reg["gross_committed_review_and_candidate_with_contrast_tokens"]
    old_net=reg["committed_review_and_candidate_with_contrast_tokens_excluding_mlrt15_overlap_holds"]
    m["mlrt17_durable_review"]={
        "receipt":"content_screen_17/durable_receipt.json",
        "dispositions":"content_screen_17/durable_dispositions.jsonl",
        "records":nc,"core_tokens":nt,"inputs":results,
        "gross_committed_review_and_candidate_records":174+nc,
        "gross_committed_review_and_candidate_with_contrast_tokens":old_gross+nt,
        "committed_review_and_candidate_records_excluding_mlrt15_overlap_holds":171+nc,
        "committed_review_and_candidate_with_contrast_tokens_excluding_mlrt15_overlap_holds":old_net+nt,
        "training_approved_tokens":0,"training_admitted_records":0,
        "scope":"Supersedes temporary-artifact accounting for MLRT14 automatic and MLRT16 contextual retained review text. All new records remain isolated candidates; no final unique-token claim."}
    reg["schema"]="mlrt13-17-isolated-candidate-registry-v1"
    for item in reg["lanes"]:
        if item["id"] in results:
            z=results[item["id"]]
            item["storage"]="retained_review_records_committed_holds_in_original_artifact"
            item["durable_records"]=z["committed_records"]
            item["durable_core_tokens"]=z["committed_core_tokens"]
            item["durable_shards"]=[s["path"] for s in z["shards"]]
    reg["gross_committed_review_and_candidate_records"]=174+nc
    reg["gross_committed_review_and_candidate_with_contrast_tokens"]=old_gross+nt
    reg["committed_review_and_candidate_with_contrast_tokens_excluding_mlrt15_overlap_holds"]=old_net+nt
    reg["current_retained_records_excluding_known_holds"]=171+nc
    reg["current_retained_with_contrast_tokens_excluding_known_holds"]=old_net+nt
    reg["durable_receipt"]="content_screen_17/durable_receipt.json"
    reg["scope"]="Gross historical counts preserve original extraction receipts. Current retained totals use committed candidate shards only, with prior MLRT15 overlap holds excluded. All records review-only; no final unique-token or training approval claim."
    manifest.write_text(json.dumps(m,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in receipt.items() if k!="inputs"},sort_keys=True))
    print(json.dumps({"committed_review_tokens_excluding_known_holds":old_net+nt,"committed_retained_records_excluding_known_holds":171+nc,
                      "shards":sum(len(r["shards"]) for r in results.values()),
                      "new_by_lane":{k:{x:y for x,y in v.items() if x!="shards"} for k,v in results.items()}},sort_keys=True))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("ledger","auto","context","tokenizer"):
        p.add_argument("--"+name,type=pathlib.Path,required=True)
    p.add_argument("--out",type=pathlib.Path,default=OUT)
    p.add_argument("--manifest",type=pathlib.Path,default=ROOT/"manifest.json")
    a=p.parse_args()
    run(a.ledger,a.auto,a.context,a.tokenizer,a.out,a.manifest)
