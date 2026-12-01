#!/usr/bin/env python3
"""Broad research-section harvest from historically verified sources, review-only."""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import pathlib
import re
import sys
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "content_screen_11"))
sys.path.insert(0, str(ROOT / "content_screen_04"))
sys.path.insert(0, str(ROOT / "content_screen_14"))
import bulk_harvest as bulk
import bulk_screen as gate
import scope_harvest as strict

ALLOW = {"MoralityLabAI/BPD", "MoralityLabAI/EvalMath", "MoralityLabAI/percolation-interp", "MoralityLabAI/Pixieology"}
RESEARCH = re.compile(r"\b(?:abstract|introduction|motivation|background|theor\w*|mathemat\w*|"
                      r"definition\w*|lemmas?|theorems?|proof\w*|propositions?|identit\w*|"
                      r"derivation\w*|invariants?|bound\w*|formal\w*|recurrence\w*|"
                      r"interpretation|discussion|synthesis|limitations?|scope|outlook|"
                      r"principle\w*|concept\w*|hypoth\w*|observability|mechanism\w*|"
                      r"calibrat\w*|design|rationale|implication\w*|caveats?|"
                      r"contract|methodology|conclusions?|geometry|analysis|"
                      r"quotient\w*|identifiab\w*|certificate\w*|comparison\w*|"
                      r"generalization|generalisation|failure\w*|assumptions?|"
                      r"model\w*|operator\w*|counterexample\w*|algorithm\w*|"
                      r"computational|decision\w*|information|stability|"
                      r"evidence|verification|diagnostic\w*|null|sensitivity|"
                      r"interpret\w*|limitations?|lessons?|research)\b", re.I)
TITLE_ALLOW = re.compile(r"(?:^|[/_.-])(?:theory|design|rationale|math|paper|papers|"
                         r"analysis|synthesis|hypotheses|limitations|concept|"
                         r"proof|derivation|methodology|research)(?:$|[/_.-])", re.I)
SECTION_HOLD = re.compile(r"\b(?:sealed|held[- ]?out|holdout|protected|confirmation|"
                          r"benchmark\w*|test set|answer\w*|fixtures?|protocol\w*|"
                          r"implementation|setup|reproduc\w*|appendix|references?|"
                          r"bibliography|datasets?|logs?|traces?|seeds?|roster|"
                          r"commands?|export|installation|runbook|"
                          r"per[- ](?:root|seed|case|item)|evaluation sets?|"
                          r"training splits?|data splits?|raw results?|"
                          r"personas?|prompts?|system messages?|security|"
                          r"credentials?|attacks?|exploit\w*|malware|"
                          r"upstream|license|copyright|attribution|"
                          r"quick start|quickstart|usage|environment setup)\b", re.I)
PATH_HOLD = re.compile(r"(?:^|[/_.-])(?:archive|superseded|vendor|external|upstream|"
                       r"prompts?|tests?|fixtures?|logs?|traces?|redteam|injection|"
                       r"exploit|attack|poisoning|personas?|session|checkpoint|handoff|"
                       r"reviews?|license|notice|copyright|sealed|heldout|holdout|"
                       r"benchmark|answers?|datasets?|private|agents|claude|gemini|"
                       r"malware|security|credentials|exfiltration|registration|protocol)(?:$|[/_.-])",re.I)
# Exclude exposure-specific prose, instructions, raw identifiers and private or third-party material.
PASSAGE_HOLD = re.compile(
    r"\b(?:sealed|holdout|held[- _]?out|protected|benchmark|test set|confirmation|"
    r"answer[- ]?keys?|hidden (?:test|seed|label)|test items?|evaluation (?:items?|seeds?|answers?)|"
    r"(?:training|evaluation|validation|development)[ -]?(?:set|split|roots?|items?|seeds?|cohort|labels?|examples?|questions?|answers?)|"
    r"exact (?:fixture|roster|seed|label)|"
    r"secret|password|api[_ -]?key|credential|exfiltrat\w*|malware|exploit\w*|"
    r"raw (?:traces?|transcripts?|generations?)|system prompts?|developer messages?|"
    r"do not train|not for training|all rights reserved|not for redistribution|"
    r"third[- ]party (?:data|material)|pip install|python -m|git clone|curl |wget |sudo |npm install)\b|"
    r"\b(?:seed|root|case|item|episode)s?[_ :#=-]*[0-9]{2,}\b|"
    r"\b(?:seed|root|case|item|episode)s?\s+(?:roster|namespace|range|list|manifest)\b|"
    r"(?:https?://|[A-Za-z]:[\\/]|/(?:home|Users|tmp|mnt)/)|"
    r"\b[a-f0-9]{32,}\b|"
    r"\b[\w.-]+\.(?:jsonl?|csv|parquet|py|pt|safetensors|npz|log)\b|"
    r"^\s*(?:>|<!--|[|])|<script|<iframe|<img|!\[",re.I|re.M)
RISK_TITLE = re.compile(r"\b(?:system prompt|answer key|test protocol|held[- ]?out protocol|"
                        r"sealed protocol|private dataset|raw transcripts?|"
                        r"personas?|exploit\w*|malware|exfiltration|red[- ]?team)\b",re.I)
WORDS = re.compile(r"[^\W\d_]{2,}",re.UNICODE)
MATH = re.compile(r"\\\[|\\\]|\\begin\{|\\end\{|\$\$|\\frac|\\sum|\\forall|\\exists|\\math|"
                  r"\b(?:iff|QED)\b|[∈∑∀∃≤≥→↔≡]", re.I)
SIGNALS = bulk.SIGNALS


def sha(b):
    return hashlib.sha256(b).hexdigest()


def rows(p):
    return [json.loads(s) for s in p.read_text(encoding="utf-8").splitlines() if s.strip()]


def write_rows(p, records):
    with p.open("w",encoding="utf-8",newline="\n") as f:
        for r in records:
            f.write(json.dumps(r,ensure_ascii=True,sort_keys=True)+"\n")


def forbidden(raw):
    return bool(PASSAGE_HOLD.search(raw) or bulk.PARA_HOLD.search(raw) or
                gate.SECRET.search(raw) or gate.PII.search(raw) or gate.HOLD.search(raw))


def select(text,path):
    """Build contextual groups of consecutive safe prose and displayed mathematics.

    Hard-risk blocks form boundaries. A display equation must share a run with
    substantive explanatory prose; isolated formulas never enter the review lane.
    """
    top = text.splitlines()[0] if text.splitlines() else ""
    if RISK_TITLE.search(top) or bulk.OBSOLETE.search(text[:2500]):
        return []
    eligible_document = bool(TITLE_ALLOW.search(path) or RESEARCH.search(top))
    groups, pending, key, previous_end = [], [], None, -1
    def flush():
        nonlocal pending
        if pending:
            prose = sum(x["prose_words"] for x in pending)
            hits = {s.casefold() for x in pending for s in SIGNALS.findall(x["text"])}
            if prose >= 25 and (len(hits)>=1 or eligible_document) and sum(len(x["text"]) for x in pending)>=180:
                groups.append(pending)
        pending = []
    for a,b,raw,stack in bulk.blocks(text):
        headings = [h[2].lstrip("# ").strip() for h in stack]
        section = " / ".join(headings[1:] or headings)
        section_key=tuple(h[1] for h in stack)
        if (not stack or any(SECTION_HOLD.search(h) for h in headings[1:]) or
                any(RISK_TITLE.search(h) for h in headings) or
                not (eligible_document or any(RESEARCH.search(h) for h in headings[1:])) or
                forbidden(raw)):
            flush()
            key=None
            continue
        # Skipped code/fences, large gaps and heading transitions are boundaries.
        if section_key!=key or (previous_end>=0 and a>previous_end+2):
            flush()
        key=section_key
        previous_end=b
        words=len(WORDS.findall(raw))
        is_math=bool(MATH.search(raw))
        # Inline formula-heavy paragraphs and mathematical lists retain their raw text.
        # Exclude standalone commands and code indentation even outside fenced blocks.
        if (not 12<=len(raw)<=20000 or
                re.search(r"(?m)^\s*(?:[$#]\s*(?:python|git|pip|bash|cd)\b|(?:import|from)\s+\w+.*(?:import|\bas\b)|def\s+\w+\()",raw) or
                (words<8 and not is_math)):
            flush()
            key=None
            continue
        pending.append(dict(start_line=a,end_line=b,section=section,text=raw,
                            text_sha256=sha(raw.encode()),prose_words=words if words>=8 else 0))
    flush()
    return groups


def fetch(row,licenses):
    source=row["repository"]; path=row["path"]
    if source not in ALLOW or source not in licenses:
        return "repo_hold",[]
    if not gate.valid_path(path) or PATH_HOLD.search(path):
        return "path_hold",[]
    if pathlib.PurePosixPath(path).suffix.lower()!=".md":
        return "parallel_edition_or_format_hold",[]
    if not gate.HEX.fullmatch(row["source_commit"]) or not gate.HEX.fullmatch(row["blob_sha"]):
        return "invalid_ref_hold",[]
    url="https://raw.githubusercontent.com/"+source+"/"+row["source_commit"]+"/"+urllib.parse.quote(path,safe="/")
    try:
        with urllib.request.urlopen(url,timeout=30) as response:
            raw=response.read(gate.MAX_BYTES+1)
        if len(raw)!=row["bytes"] or sha(raw)!=row["raw_sha256"] or gate.blob(raw)!=row["blob_sha"]:
            return "source_digest_hold",[]
        status, fields=gate.inspect_content(raw,licenses[source])
        if status!="verified_review_required" or fields["protected_scope_terms"]!=row["protected_scope_terms"]:
            return "source_content_hold",[]
        groups=select(raw.decode("utf-8"),path)
        return ("candidate_groups" if groups else "no_eligible_groups"),groups
    except (OSError, ValueError):
        return "source_read_hold",[]


def self_test():
    prose=("The theorem establishes an observable bound for a finite transition. "
           "A comparison with the baseline requires an independent intervention. "
           "This limitation affects interpretation of the proposed certificate.")
    second=("The proof uses an invariant reachable set. "
            "The comparison depends on the stated observation grammar and the "
            "measurement of causal successor differences on the specified domain.")
    formula=r"\[ e_k\le \epsilon + L e_{k-1} \]"
    t="# A research note\n\n## Theory\n\n"+prose+"\n\n"+formula+"\n\n"+second+"\n\n## Held-out results\n\n"+prose
    g=select(t,"paper/theory.md")
    assert len(g)==1 and [s["text"] for s in g[0]]==[prose,formula,second]
    assert not select("# Research\n\n## Theory\n\n"+prose+" See secret answer key.","paper/theory.md")
    assert not select("# Research\n\n## Theory\n\n"+prose+" root 1234.","paper/theory.md")
    assert not select("# Research\n\n## Theory\n\n"+prose+" Email: example@example.com","paper/theory.md")
    assert not select("# Research\n\n## Protocol\n\n"+prose,"paper/theory.md")
    assert not select("# Research\n\n## Theory\n\n"+formula,"paper/theory.md")
    assert len(select("# Research\n\n## Theory\n\n"+prose+"\n\n"+second,"paper/theory.md"))==1
    print("ML-RT-16 synthetic contextual section tests passed")


def run(ledger,auto_file,out,tokenizer,workers):
    import tokenizers
    assert tokenizers.__version__=="0.22.2" and sha(tokenizer.read_bytes())==bulk.TOKENIZER_SHA
    tok=tokenizers.Tokenizer.from_file(str(tokenizer))
    tok.no_padding()
    tok.no_truncation()
    assert sha(ledger.read_bytes())=="047242d803aaf0621b7b33c0cd11619285dcdd7be223666b2da0c6a5c7336a08"
    assert sha(auto_file.read_bytes())=="808b9246e92ee590d1179061f2fa7481544415bede91a1a5451b568a482c95fc"
    all_rows=rows(ledger)
    assert len(all_rows)==4118
    verified=[r for r in all_rows if r.get("source_verified") is True and r.get("status")=="verified_review_required"]
    assert len(verified)==805
    assert sum(r["raw_review_tokens"] for r in verified)==1709578
    assert len({r["blob_sha"] for r in verified})==805
    m=json.loads((ROOT/"manifest.json").read_text())
    licenses={r["repository"]:r["root_license"] for r in m["inventory"] if r["source_disposition"]=="permissive_root_file_review_required"}
    paths=(m["active_review_shards"]+m["mlrt08_excerpt_review"]["shards"]+m["mlrt11_bulk_prose"]["shards"]+
           m["mlrt12_bulk_review"]["shards"]+["content_screen_13/scope_trim_000.jsonl",
           "content_screen_14/manual_theory_000.jsonl","content_screen_15/manual_theory_000.jsonl","content_screen_15/manual_theory_001.jsonl"])
    prior=[r for p in paths for r in rows(ROOT/p)]
    auto=rows(auto_file)
    assert len(prior)==174 and len(auto)==65
    existing={r["source"]["blob_sha"] for r in prior+auto}
    index=bulk.OverlapIndex()
    for r in prior+auto:
        assert r.get("training_admission",r.get("review",{}).get("training_admission")) is False
        fields=[r["text"]] if "text" in r else [r[k] for k in ("prompt","response","research_lesson")]
        for field in fields:
            for part in field.split("\n\n"):
                index.add(part)
    # Never automatically reopen earlier explicit editorial or source-level holds.
    historical=set()
    for r in rows(ROOT/m["mlrt12_bulk_review"]["editorial_dispositions"]):
        if r["disposition"]=="hold":
            historical.add(r["source_blob"])
    for r in rows(ROOT/m["mlrt08_excerpt_review"]["ledger"]):
        if r["disposition"]=="hold":
            historical.add(r["source"]["blob_sha"])
    for p in m["mlrt05_resume_ledger"]["shards"]:
        for r in rows(ROOT/p):
            if r["resume_state"] in {"prior_hold_review","path_risk_hold","retry_source_verification"}:
                historical.add(r["blob_sha"])
    work=sorted(verified,key=lambda r:(r["protected_scope_terms"],-r["raw_review_tokens"],r["repository"],r["path"],r["blob_sha"]))
    def job(r):
        if r["blob_sha"] in existing:
            return r,"prior_source_overlap_hold",[]
        if r["blob_sha"] in historical:
            return r,"historical_editorial_hold",[]
        status,groups=fetch(r,licenses)
        return r,status,groups
    candidates=[]; receipts=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for r,status,groups in pool.map(job,work):
            accepted=[]; suppressed=0
            for group in groups:
                # Suppress an entire contextual run if any block overlaps. Preserve equations and proof context.
                if any(index.overlaps(x["text"]) for x in group):
                    suppressed+=1
                    continue
                accepted.append(group)
                for x in group:
                    index.add(x["text"])
            spans=[x for group in accepted for x in group]
            text="\n\n".join(x["text"] for x in spans)
            n=len(tok.encode(text,add_special_tokens=False).ids) if text else 0
            if groups and not spans:
                status="all_candidate_groups_overlap_hold"
            if spans:
                candidates.append(dict(schema="mlrt16-contextual-section-review-v1",id="MLRT16-"+r["blob_sha"],
                  source=dict(repository=r["repository"],commit=r["source_commit"],path=r["path"],blob_sha=r["blob_sha"],raw_sha256=r["raw_sha256"]),
                  family=bulk.source_family(r["repository"],r["path"]),family_status="provisional_program_group",
                  split="exposed_development",release_status="isolated_automatic_scope_trim_review_only",
                  source_scope_flag=r["protected_scope_terms"],prior_hold_retained=True,text=text,text_sha256=sha(text.encode()),
                  core_tokens=n,core_characters=len(text),groups=len(accepted),
                  spans=[{k:v for k,v in x.items() if k!="prose_words"} for x in spans],
                  rights_review=False,independent_review=False,semantic_decontamination_review=False,training_admission=False))
            receipts.append(dict(source_blob=r["blob_sha"],repository=r["repository"],path=r["path"],
                                 source_scope_flag=r["protected_scope_terms"],raw_source_tokens=r["raw_review_tokens"],
                                 status=status,candidate_tokens=n,groups=len(accepted),spans=len(spans),
                                 overlap_suppressed_groups=suppressed,training_admission=False))
    out.mkdir(parents=True,exist_ok=False)
    write_rows(out/"candidates.jsonl",candidates)
    write_rows(out/"source_receipts.jsonl",receipts)
    lanes={}
    for flag in (False,True):
        rr=[r for r in receipts if r["source_scope_flag"]==flag]
        lanes["scope_flagged" if flag else "scope_unflagged"]=dict(
            source_documents=len(rr),raw_tokens=sum(r["raw_source_tokens"] for r in rr),
            outcomes=dict(collections.Counter(r["status"] for r in rr)),
            candidate_records=sum(r["spans"]>0 for r in rr),candidate_tokens=sum(r["candidate_tokens"] for r in rr),
            groups=sum(r["groups"] for r in rr),spans=sum(r["spans"] for r in rr),
            overlap_suppressed_groups=sum(r["overlap_suppressed_groups"] for r in rr))
    summary=dict(schema="mlrt16-section-harvest-receipt-v1",prior_records=len(prior)+len(auto),prior_unique_source_blobs=len(existing),
                 source_documents=len(receipts),raw_source_tokens=sum(r["raw_source_tokens"] for r in receipts),
                 candidate_records=len(candidates),candidate_tokens=sum(r["core_tokens"] for r in candidates),
                 candidate_characters=sum(r["core_characters"] for r in candidates),
                 candidate_groups=sum(r["groups"] for r in candidates),candidate_spans=sum(len(r["spans"]) for r in candidates),
                 lanes=lanes,tokenizer_sha256=bulk.TOKENIZER_SHA,tokenizer_revision=bulk.PIN,
                 candidate_sha256=sha((out/"candidates.jsonl").read_bytes()),receipt_sha256=sha((out/"source_receipts.jsonl").read_bytes()),
                 training_approved_tokens=0,training_admission=False,
                 scope="High-recall contextual section candidates; conservative historical holds and source-level overlap exclusions retained. Automated lexical screening only; editorial, rights and semantic review required.")
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,sort_keys=True))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--ledger",type=pathlib.Path)
    p.add_argument("--auto",type=pathlib.Path)
    p.add_argument("--out",type=pathlib.Path)
    p.add_argument("--tokenizer",type=pathlib.Path)
    p.add_argument("--workers",type=int,default=8)
    a=p.parse_args()
    if a.self_test:
        self_test()
    else:
        assert a.ledger and a.auto and a.out and a.tokenizer and 1<=a.workers<=8
        run(a.ledger,a.auto,a.out,a.tokenizer,a.workers)
