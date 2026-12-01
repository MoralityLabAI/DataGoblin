#!/usr/bin/env python3
"""Scope-flagged research prose triage; all outputs remain isolated review candidates."""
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
import bulk_harvest as bulk
import bulk_screen as gate

ALLOW = {"MoralityLabAI/BPD", "MoralityLabAI/EvalMath", "MoralityLabAI/percolation-interp", "MoralityLabAI/Pixieology"}
SECTION = re.compile(
    r"\b(?:abstract|introduction|motivation|theor\w*|definition\w*|lemma\w*|proof\w*|"
    r"proposition\w*|mathemat\w*|model|identifiability|assumption\w*|identity|identities|"
    r"derivation|bound\w*|recurrence|interpretation|discussion|synthesis|limitations?|"
    r"scope|outlook|principle\w*|concept\w*|hypoth\w*|observability|"
    r"mechanism\w*|calibrat\w*|design|rationale|implication\w*|caveat\w*|"
    r"contract|methodology|formalism|conclusion\w*)\b", re.I
)
SECTION_BLOCK = re.compile(
    r"\b(?:benchmark\w*|confirmation|sealed|held[- ]?out|holdout|protected|"
    r"results?|fixtures?|protocol\w*|implementation|setup|reproduction|reproduce|"
    r"appendix|references?|bibliography|datasets?|logs?|traces?|"
    r"seeds?|roster|commands?|audit|export|installation|runbook|metrics?|"
    r"case study|per[- ](?:root|seed|case|item)|experiments?|evaluation sets?)\b", re.I
)
PATH_BLOCK = re.compile(
    r"(?:^|[/_.-])(?:archive|superseded|vendor|external|upstream|prompts?|tests?|"
    r"fixtures?|logs?|traces?|redteam|injection|exploit|attack|poisoning|personas?|"
    r"session|checkpoint|handoff|reviews?|license|notice|copyright|sealed|"
    r"heldout|holdout|benchmark|answers?|datasets?|private|agents|claude|gemini|"
    r"malware|security|credentials|exfiltration)(?:$|[/_.-])", re.I
)
PASSAGE_BLOCK = re.compile(
    r"\b(?:sealed|holdout|held[- _]?out|protected|benchmark|test set|confirmation|"
    r"answer[- ]?keys?|(?:training|evaluation|validation|development)[ -]?(?:set|split|roots?|items?|seeds?|"
    r"cohort|labels?|examples?|questions?|answers?)|"
    r"exact (?:fixture|roster|seed|label)|hidden (?:test|seed|label)|"
    r"secret|password|api[_ -]?key|credential|exfiltrat\w*|malware|exploit\w*|"
    r"raw (?:traces?|transcripts?|generations?)|"
    r"system prompts?|developer messages?|do not train|not for training|all rights reserved|"
    r"not for redistribution|third[- ]party (?:data|material))\b|"
    r"\b(?:seed|root|case|item|episode)[_ :#=-]*[0-9]{2,}\b|"
    r"\b(?:seed|root|case|item|episode)s?\s+(?:roster|namespace|range|list|manifest)\b|"
    r"(?:https?://|[A-Za-z]:[\\/]|/(?:home|Users|tmp|mnt)/)|"
    r"\b[a-f0-9]{32,}\b|"
    r"\b[\w.-]+\.(?:jsonl?|csv|parquet|py|pt|safetensors|npz|log)\b|"
    r"^\s*(?:>|<!--|[|]|[-*+]\s|[0-9]+[.)]\s|[ ]{4,}|\t)|"
    r"<(?:script|iframe|img)|!\[", re.I | re.M
)
# Match actual natural-language sentences, excluding most structural and math-only fragments.
WORDS = re.compile(r"[^\W\d_]{3,}", re.UNICODE)
SENTENCE = re.compile(r"[.!?](?:[\"')*]+)?(?:\s|$)")
SIGNAL = bulk.SIGNALS


def sha(b):
    return hashlib.sha256(b).hexdigest()


def rows(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]


def write_rows(path, records):
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=True, sort_keys=True) + "\n")


def select(text):
    """Keep only standalone prose in research sections; reject ambiguous scope paragraphs."""
    selected = []
    for a, b, raw, stack in bulk.blocks(text):
        if len(stack) < 2:
            continue
        headings = [h[2].lstrip("# ").strip() for h in stack[1:]]
        if not any(SECTION.search(h) for h in headings):
            continue
        if any(SECTION_BLOCK.search(h) or PASSAGE_BLOCK.search(h) for h in headings):
            continue
        if bulk.PARA_HOLD.search(raw) or PASSAGE_BLOCK.search(raw) or gate.SECRET.search(raw) or gate.PII.search(raw) or gate.HOLD.search(raw):
            continue
        if not 160 <= len(raw) <= 8000 or len(WORDS.findall(raw)) < 28 or not SENTENCE.search(raw):
            continue
        if len({s.casefold() for s in SIGNAL.findall(raw)}) < 2:
            continue
        selected.append((a, b, raw, headings[-1]))
    return selected


def fetch(row, licenses):
    source = row["repository"]
    if source not in ALLOW or source not in licenses:
        return "repo_hold", []
    path = row["path"]
    if not gate.valid_path(path) or PATH_BLOCK.search(path):
        return "path_hold", []
    if pathlib.PurePosixPath(path).suffix.lower() != ".md":
        return "format_or_parallel_edition_hold", []
    if not gate.HEX.fullmatch(row["source_commit"]) or not gate.HEX.fullmatch(row["blob_sha"]):
        return "invalid_ref_hold", []
    url = "https://raw.githubusercontent.com/" + source + "/" + row["source_commit"] + "/" + urllib.parse.quote(path, safe="/")
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            raw = response.read(gate.MAX_BYTES + 1)
        if len(raw) != row["bytes"] or sha(raw) != row["raw_sha256"] or gate.blob(raw) != row["blob_sha"]:
            return "source_digest_hold", []
        status, fields = gate.inspect_content(raw, licenses[source])
        if status != "verified_review_required" or fields["protected_scope_terms"] is not True:
            return "source_content_hold", []
        text = raw.decode("utf-8")
        # Preserve raw line breaks used by the previous source-span verifier.
        passages = select(text)
        return ("candidate_passages" if passages else "no_eligible_passages"), passages
    except (OSError, ValueError):
        return "source_read_hold", []


def self_test():
    good = ("The theorem establishes an observable bound for a finite transition. "
            "The proof depends on a fixed observation grammar and the causal comparison "
            "requires an independent intervention. This limitation changes the interpretation "
            "of the proposed certificate and motivates a replication.")
    text = "# Research note\n\n## Theory\n\n"+good+"\n\n## Protected results\n\n"+good+"\n\n## Discussion\n\n"+good+" This includes the held-out test set.\n"
    got = select(text)
    assert len(got) == 1 and got[0][2] == good
    assert not select("# Research note\n\n## Theory\n\n"+good+"\nSee file results.jsonl.")
    assert not select("# Research note\n\n## Theory\n\n"+good+" The root 1234 follows.")
    assert not select("# Research note\n\n## Theory\n\n- "+good)
    assert not select("# Research note\n\n## Theory\n\n"+good+" Email: example@example.com")
    assert not select("# Research note\n\n## Theory\n\n"+good+"\n"+(" " * 4)+"raw trace")
    assert not select("# Research note\n\n## Theory\n\n"+good+" The answer key follows.")
    assert not select("# Research note\n\n## Theory\n\n"+good+" Here is a system prompt.")
    assert select("# Research note\n\n## Theory\n\n"+good)
    print("ML-RT-14 synthetic selector fixtures passed")


def run(ledger, out, tokenizer, workers):
    import tokenizers
    assert tokenizers.__version__ == "0.22.2"
    assert sha(tokenizer.read_bytes()) == bulk.TOKENIZER_SHA
    tok = tokenizers.Tokenizer.from_file(str(tokenizer))
    tok.no_padding()
    tok.no_truncation()
    m = json.loads((ROOT/"manifest.json").read_text())
    priority = json.loads((ROOT/"content_screen_14/priority.json").read_text())
    assert sha(ledger.read_bytes()) == priority["source_receipt_sha256"]
    all_rows = rows(ledger)
    flagged = [r for r in all_rows if r.get("source_verified") is True and r.get("protected_scope_terms") is True and r.get("status") == "verified_review_required"]
    assert len(all_rows) == 4118
    assert len(flagged) == 575 and sum(r["raw_review_tokens"] for r in flagged) == 1304191
    by_prefix = {r["blob_sha"][:10]: r for r in flagged}
    assert len(by_prefix) == len(flagged)
    work = []
    for lane, spec in priority["lanes"].items():
        selected = [by_prefix[x] for x in spec["prefixes"]]
        assert len(selected) == spec["count"] and sum(r["raw_review_tokens"] for r in selected) == spec["raw_tokens"]
        work += [(lane, r) for r in selected]
    assert len(work) == len({r["blob_sha"] for _, r in work}) == 372
    licenses = {r["repository"]:r["root_license"] for r in m["inventory"] if r["source_disposition"]=="permissive_root_file_review_required"}
    prior_paths = (m["active_review_shards"] + m["mlrt08_excerpt_review"]["shards"] +
                   m["mlrt11_bulk_prose"]["shards"] + m["mlrt12_bulk_review"]["shards"] +
                   ["content_screen_13/scope_trim_000.jsonl"])
    prior = [r for p in prior_paths for r in rows(ROOT/p)]
    assert len(prior) == 158
    existing = {r["source"]["blob_sha"] for r in prior}
    index = bulk.OverlapIndex()
    for r in prior:
        assert r.get("training_admission",r.get("review",{}).get("training_admission")) is False
        fields = [r["text"]] if "text" in r else [r[k] for k in ("prompt","response","research_lesson")]
        for f in fields:
            for part in f.split("\n\n"):
                index.add(part)
    receipts, candidates = [], []
    def job(item):
        lane, r = item
        status, passages = ("prior_source_overlap_hold", []) if r["blob_sha"] in existing else fetch(r, licenses)
        return lane, r, status, passages
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for lane, r, status, passages in pool.map(job, work):
            spans = []
            suppressed = 0
            for a, b, raw, section in passages:
                if index.overlaps(raw):
                    suppressed += 1
                    continue
                spans.append({"start_line":a,"end_line":b,"section":section,"text_sha256":sha(raw.encode()),"text":raw})
                index.add(raw)
            text = "\n\n".join(s["text"] for s in spans)
            n = len(tok.encode(text,add_special_tokens=False).ids) if spans else 0
            if status == "candidate_passages" and not spans:
                status = "all_candidate_passages_overlap_hold"
            if spans:
                candidates.append({
                    "schema":"mlrt14-auto-scope-trim-review-v1",
                    "id":"MLRT14-"+r["blob_sha"],
                    "source":{"repository":r["repository"],"commit":r["source_commit"],"path":r["path"],"blob_sha":r["blob_sha"],"raw_sha256":r["raw_sha256"]},
                    "lane":lane,"family":bulk.source_family(r["repository"],r["path"]),
                    "family_status":"provisional_program_group","split":"exposed_development",
                    "release_status":"isolated_automatic_scope_trim_review_only","source_scope_flag":True,
                    "prior_hold_retained":True,"text":text,"text_sha256":sha(text.encode()),"core_tokens":n,
                    "core_characters":len(text),"spans":spans,
                    "rights_review":False,"independent_review":False,"semantic_decontamination_review":False,"training_admission":False
                })
            receipts.append({"source_blob":r["blob_sha"],"repository":r["repository"],"path":r["path"],"lane":lane,"status":status,
                             "raw_source_tokens":r["raw_review_tokens"],"core_tokens":n,"spans":len(spans),"overlap_suppressed":suppressed,
                             "training_admission":False})
    out.mkdir(parents=True,exist_ok=False)
    write_rows(out/"candidates.jsonl",candidates)
    write_rows(out/"source_receipts.jsonl",receipts)
    by_lane = {}
    for lane in priority["lanes"]:
        rr = [r for r in receipts if r["lane"] == lane]
        by_lane[lane] = {"source_documents":len(rr),"raw_tokens":sum(r["raw_source_tokens"] for r in rr),
                         "outcomes":dict(collections.Counter(r["status"] for r in rr)),
                         "candidate_records":sum(r["spans"]>0 for r in rr),"candidate_tokens":sum(r["core_tokens"] for r in rr),
                         "candidate_spans":sum(r["spans"] for r in rr),"overlap_suppressed":sum(r["overlap_suppressed"] for r in rr)}
    summary = {"schema":"mlrt14-auto-scope-review-receipt-v1","prior_review_records":len(prior),
               "source_documents":len(receipts),"raw_source_tokens":sum(r["raw_source_tokens"] for r in receipts),
               "candidate_records":len(candidates),"candidate_tokens":sum(r["core_tokens"] for r in candidates),
               "candidate_characters":sum(r["core_characters"] for r in candidates),"candidate_spans":sum(len(r["spans"]) for r in candidates),
               "lanes":by_lane,"tokenizer_sha256":bulk.TOKENIZER_SHA,"tokenizer_revision":bulk.PIN,
               "candidate_sha256":sha((out/"candidates.jsonl").read_bytes()),"receipt_sha256":sha((out/"source_receipts.jsonl").read_bytes()),
               "training_approved_tokens":0,"training_admission":False,"limitations":"Automatic conservative passage screening, source holds retained. Full source context, rights, scientific and cross-corpus semantic review required. Not admitted or added to committed inventory."}
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,sort_keys=True))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--ledger",type=pathlib.Path)
    p.add_argument("--out",type=pathlib.Path)
    p.add_argument("--tokenizer",type=pathlib.Path)
    p.add_argument("--workers",type=int,default=6)
    a=p.parse_args()
    if a.self_test:
        self_test()
    else:
        assert a.ledger and a.out and a.tokenizer and 1<=a.workers<=8
        run(a.ledger,a.out,a.tokenizer,a.workers)
