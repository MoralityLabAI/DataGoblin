#!/usr/bin/env python3
"""High-recall public research prose harvesting; isolated review-only lane."""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALLOW = {"BPD", "EvalMath", "percolation-interp", "Pixieology"}
PIN = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
TOKENIZER_SHA = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
PATH_HOLD = re.compile(
    r"(?:^|[/_.-])(?:archive|superseded|vendor|external|upstream|prompts?|tests?|"
    r"fixtures?|logs?|traces?|redteam|injection|exploit|attack|poisoning|personas?|"
    r"session|checkpoint|handoff|readme|reviews?|license|notice|copyright|sealed|"
    r"heldout|holdout|benchmark|answers?|datasets?|private|agents|claude|gemini)(?:$|[/_.-])",
    re.I,
)
DOC_HOLD = re.compile(
    r"\b(?:answer[- ]?keys?|hidden (?:test|seed|label)|test items?|protected (?:roots?|cohort|split)|"
    r"sealed (?:data|roots?|cohort|test)|raw (?:traces?|transcripts?|generations?)|"
    r"system prompts?|developer messages?|do not train|not for training|all rights reserved|"
    r"not for redistribution|third[- ]party (?:data|material)|"
    r"evaluation (?:items?|seeds?|answers?)|secret ending)\b",
    re.I,
)
PARA_HOLD = re.compile(
    r"\b(?:seed(?:s|ed)?|roots?|cases?|episodes?|items?)\s*(?:[ _:#=-]+)?\d{4,}\b|"
    r"\b(?:seed|root)\s+(?:roster|namespace|range|list|manifest)\b|"
    r"\b(?:pip install|python -m|git clone|curl |wget |sudo |npm install|"
    r"OPENBLAS_NUM_THREADS|PYTHONPATH)\b|"
    r"(?:[A-Za-z]:[\\/]|/(?:home|Users|tmp|mnt)/)|\b[a-f0-9]{40,}\b|"
    r"\b[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}\b|"
    r"^\s*>|<!--|<script|<iframe|<img|!\[/",
    re.I | re.M,
)
SECTION_HOLD = re.compile(
    r"reproduc|source (?:hashes|files|references)|bibliograph|review gates|commands|"
    r"artifact (?:hashes|locations|paths)|install|source code|test commands|"
    r"per[- ](?:root|seed|case|item)|raw (?:records|results|data)|"
    r"dependencies|changelog|quickstart|usage|environment setup",
    re.I,
)
OBSOLETE = re.compile(r"historical specification|this (?:document|note|report|protocol) is superseded", re.I)
SIGNALS = re.compile(
    r"\b(?:theorem|proof|bound|hypoth\w*|experiment\w*|evidence|baseline|control\w*|"
    r"calibrat\w*|replicat\w*|counterexample|falsif\w*|identifiab\w*|certificate|"
    r"uncertainty|limitation\w*|failure|causal\w*|transfer|measurement|regret|"
    r"optimization|quotient|observer|decision|risk|utility|invariant\w*|"
    r"comparison|approximation|reconstruct\w*|generaliz\w*)\b",
    re.I,
)
HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(.+)$")
FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
WORD = re.compile(r"[^\W_]+", re.UNICODE)


def sha(value):
    return hashlib.sha256(value).hexdigest()


def norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def shingles(text):
    words = WORD.findall(norm(text))
    return {tuple(words[i:i + 5]) for i in range(len(words) - 4)}


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def safe_path(root, name):
    path = (root / name).resolve()
    if root.resolve() not in path.parents or path.suffix != ".jsonl":
        raise ValueError("unsafe input shard")
    return path


class OverlapIndex:
    """Deterministic lexical screening; no semantic equivalence claim."""

    def __init__(self):
        self.exact = set()
        self.sizes = []
        self.postings = collections.defaultdict(set)

    def add(self, text):
        digest = sha(norm(text).encode())
        if digest in self.exact:
            return
        self.exact.add(digest)
        words = shingles(text)
        if len(words) < 12:
            return
        idx = len(self.sizes)
        self.sizes.append(len(words))
        for w in words:
            self.postings[w].add(idx)

    def overlaps(self, text):
        if sha(norm(text).encode()) in self.exact:
            return True
        words = shingles(text)
        if len(words) < 12:
            return False
        matches = collections.Counter()
        for w in words:
            matches.update(self.postings.get(w, ()))
        return any(
            common / (len(words) + self.sizes[idx] - common) >= .45
            or common / min(len(words), self.sizes[idx]) >= .85
            for idx, common in matches.items()
        )


def blocks(text):
    """Return raw prose/math blocks, without fenced code or blocked heading subtrees."""
    lines = text.splitlines()
    fence, comment, frontmatter = None, False, False
    stack = []
    pending = []
    start = 0

    def flush():
        if not pending:
            return None
        raw = "\n".join(pending)
        result = (start, start + len(pending) - 1, raw, tuple(stack))
        pending.clear()
        return result

    for i, line in enumerate(lines, 1):
        if i == 1 and line.strip() == "---":
            frontmatter = True
            continue
        if frontmatter:
            if line.strip() in {"---", "..."}:
                frontmatter = False
            continue
        if comment or "<!--" in line:
            part = flush()
            if part:
                yield part
            comment = "-->" not in line
            continue
        f = FENCE.match(line)
        if f:
            part = flush()
            if part:
                yield part
            marker = f.group(1)
            if fence is None:
                fence = marker
            elif marker[0] == fence[0] and len(marker) >= len(fence):
                fence = None
            continue
        if fence:
            continue
        h = HEADING.match(line)
        if h or not line.strip():
            part = flush()
            if part:
                yield part
            if h:
                level = len(h.group(1))
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, i, line))
            continue
        if any(SECTION_HOLD.search(h[2]) for h in stack):
            continue
        if not pending:
            start = i
        pending.append(line)
    part = flush()
    if part:
        yield part


def harvest(text, index):
    if DOC_HOLD.search(text) or OBSOLETE.search(text[:2500]):
        return "document_hold", "", []
    if len(set(SIGNALS.findall(text.casefold()))) < 2:
        return "low_research_signal_hold", "", []
    kept, spans, seen_headings = [], [], set()
    for start, end, raw, stack in blocks(text):
        clean = raw.strip()
        if PARA_HOLD.search(raw) or DOC_HOLD.search(raw):
            continue
        if any(SECTION_HOLD.search(h[2]) for h in stack):
            continue
        if len(clean) < 24 or len(WORD.findall(clean)) < 5:
            continue
        if index.overlaps(clean):
            continue
        for _, line, heading in stack:
            if line not in seen_headings and not PARA_HOLD.search(heading):
                kept.append(heading)
                spans.append({"start_line": line, "end_line": line, "kind": "heading",
                              "source_span_sha256": sha(heading.encode()), "text_sha256": sha(heading.encode())})
                seen_headings.add(line)
        kept.append(clean)
        spans.append({"start_line": start, "end_line": end, "kind": "paragraph",
                      "source_span_sha256": sha(raw.encode()), "text_sha256": sha(clean.encode())})
        index.add(clean)
    text_out = "\n\n".join(kept)
    if len(text_out) < 400:
        return "no_substantial_novel_prose", "", []
    return "review_candidate", text_out, spans


def source_family(repo, path):
    stem = repo.rsplit("/", 1)[-1].lower()
    name = path.lower()
    if "game_comp" in name:
        return "game-comp-research-decision"
    if "edge_reconstruction" in name:
        return "bpd-edge-reconstruction"
    if "collatz" in name:
        return "bpd-collatz-observability"
    if "holonomy" in name:
        return "pixie-holonomy-validation" if stem == "pixieology" else "percolation-holonomy"
    if "causal_observable_masks" in name or "transported_mask" in name:
        return "block-bpd-observable-mask"
    if "vesc" in name:
        return "vesc-verification-economics"
    # Coarse provisional group prevents pretending that every document is a separate family.
    return stem + ":" + "/".join(path.split("/")[:-1])


def run(manifest_path, receipts_path, tokenizer_path, output, workers, direct_only=False):
    for name in ("content_screen_04", "content_screen_05", "content_screen_03"):
        sys.path.insert(0, str(ROOT / name))
    import bulk_screen as gate
    import hosted_screen as hosted
    import tokenizers

    if sha(tokenizer_path.read_bytes()) != TOKENIZER_SHA or tokenizers.__version__ != "0.22.2":
        raise ValueError("frozen tokenizer identity mismatch")
    tok = tokenizers.Tokenizer.from_file(str(tokenizer_path))
    tok.no_padding()
    tok.no_truncation()

    def encode(text):
        return len(tok.encode(text, add_special_tokens=False).ids)

    m, allow, queue = hosted.load_manifest(manifest_path)
    root = manifest_path.parent.resolve()
    qindex = {r["blob_sha"]: r for r in queue}
    if receipts_path is None:
        ledger = m["mlrt12_frozen_source_ledger"]
        frozen_bytes = b"".join(safe_path(root, name).read_bytes() for name in ledger["shards"])
        if sha(frozen_bytes) != "1a29e0fe0ddc33359d2c3f5f329df9cc60e08117f2dfc8d621bcdd1998a22121":
            raise ValueError("frozen source ledger digest mismatch")
        receipts = [json.loads(line) for line in frozen_bytes.splitlines() if line.strip()]
        if (len(receipts) != 230 or len({r["blob_sha"] for r in receipts}) != 230
                or sum(r["raw_review_tokens"] for r in receipts) != 405387
                or any(r["status"] != "verified_review_required" or r.get("source_verified") is not True
                       or r.get("protected_scope_terms") is not False for r in receipts)):
            raise ValueError("frozen source ledger selection mismatch")
    else:
        receipts = jsonl(receipts_path)
        if len(receipts) != len(qindex) or {r["blob_sha"] for r in receipts} != set(qindex):
            raise ValueError("hosted receipt queue mismatch")
    for row in receipts:
        ref = qindex[row["blob_sha"]]
        if row.get("training_admission") is not False or any(
            row[k] != ref[k] for k in ("repository", "source_commit", "path", "bytes")
        ):
            raise ValueError("receipt provenance mismatch")
    by_blob = {r["blob_sha"]: r for r in receipts}
    existing, ids, index = set(), set(), OverlapIndex()
    historical = set()
    for path in m["active_review_shards"] + m["mlrt08_excerpt_review"]["shards"]:
        for r in jsonl(safe_path(root, path)):
            if r.get("training_admission", r.get("review", {}).get("training_admission")) is not False:
                raise ValueError("existing row admission flag")
            existing.add(r["source"]["blob_sha"])
            ids.add(r["id"])
            fields = [r["text"]] if "text" in r else [r[k] for k in ("prompt", "response", "research_lesson")]
            for field in fields:
                for part in field.split("\n\n"):
                    index.add(part)
    for path in m["mlrt05_resume_ledger"]["shards"]:
        for r in jsonl(safe_path(root, path)):
            if r["resume_state"] in {"prior_hold_review", "path_risk_hold", "retry_source_verification"}:
                historical.add(r["blob_sha"])
    for r in jsonl(safe_path(root, m["mlrt08_excerpt_review"]["ledger"])):
        if r["disposition"] == "hold":
            historical.add(r["source"]["blob_sha"])
    direct = m["mlrt11_bulk_prose"]
    direct_receipt = json.loads((root / direct["receipt"]).read_text(encoding="utf-8"))
    direct_rows = []
    for path, digest in zip(direct["shards"], direct_receipt["shard_sha256"], strict=True):
        f = safe_path(root, path)
        if sha(f.read_bytes()) != digest:
            raise ValueError("direct shard hash mismatch")
        for r in jsonl(f):
            source = r["source"]
            hosted_row = by_blob[source["blob_sha"]]
            if (r["training_admission"] is not False or r["release_status"] != "bulk_prose_review_only"
                    or r["id"] in ids or source["blob_sha"] in existing
                    or hosted_row["status"] != "verified_review_required"
                    or hosted_row.get("protected_scope_terms") is not False
                    or hosted_row["raw_sha256"] != source["raw_sha256"]
                    or any(source[k] != hosted_row[j] for k, j in (
                        ("repository", "repository"), ("commit", "source_commit"), ("path", "path")
                    ))
                    or sha(r["text"].encode()) != r["text_sha256"] or len(r["text"]) != r["core_characters"]):
                raise ValueError("invalid direct record")
            ids.add(r["id"])
            existing.add(source["blob_sha"])
            for part in r["text"].split("\n\n"):
                index.add(part)
            direct_rows.append({"id": r["id"], "source_blob": source["blob_sha"],
                                "text_sha256": r["text_sha256"], "core_characters": r["core_characters"],
                                "core_tokens": encode(r["text"]), "training_admission": False})
    if (len(direct_rows) != direct["records"]
            or sum(r["core_characters"] for r in direct_rows) != direct["core_characters"]):
        raise ValueError("direct manifest total mismatch")

    reviewed = m.get("mlrt12_bulk_review")
    reviewed_records = []
    if reviewed:
        for name in reviewed["shards"]:
            for r in jsonl(safe_path(root, name)):
                source = r["source"]
                hosted_row = by_blob[source["blob_sha"]]
                if (r["training_admission"] is not False or r["release_status"] != "bulk_prose_review_only"
                        or r["id"] in ids or source["blob_sha"] in existing
                        or hosted_row["raw_sha256"] != source["raw_sha256"]
                        or sha(r["text"].encode()) != r["text_sha256"]
                        or len(r["text"]) != r["core_characters"] or encode(r["text"]) != r["core_tokens"]):
                    raise ValueError("invalid previously reviewed bulk record")
                existing.add(source["blob_sha"])
                ids.add(r["id"])
                for part in r["text"].split("\n\n"):
                    index.add(part)
                reviewed_records.append(r)
        if (len(reviewed_records) != reviewed["records"]
                or sum(r["core_tokens"] for r in reviewed_records) != reviewed["core_tokens"]):
            raise ValueError("reviewed bulk registry mismatch")
        for r in jsonl(safe_path(root, reviewed["editorial_dispositions"])):
            if r["disposition"] == "hold":
                historical.add(r["source_blob"])

    def state(r):
        if r["status"] != "verified_review_required" or r.get("source_verified") is not True:
            return "source_gate_hold"
        if r["blob_sha"] in existing:
            return "already_has_review_derivative"
        if r["blob_sha"] in historical:
            return "historical_hold"
        if r.get("protected_scope_terms") is not False:
            return "protected_scope_hold"
        if (r["repository"] not in allow or r["repository"].rsplit("/", 1)[-1] not in ALLOW
                or PATH_HOLD.search(r["path"]) or not r["path"].lower().endswith(".md")):
            return "path_or_repository_hold"
        return "eligible"

    states = collections.Counter(state(r) for r in receipts)
    candidates = [] if direct_only else [r for r in receipts if state(r) == "eligible"]
    candidates.sort(key=lambda r: (-r["raw_review_tokens"], r["repository"], r["path"]))

    def fetch(r):
        try:
            raw = hosted.download(hosted.raw_url(r["repository"], r["source_commit"], r["path"]), r["bytes"])
            if len(raw) != r["bytes"] or gate.blob(raw) != r["blob_sha"] or sha(raw) != r["raw_sha256"]:
                return r, None, "source_digest_mismatch"
            status, fields = gate.inspect_content(raw, allow[r["repository"]][0])
            if status != "verified_review_required" or not fields or fields["protected_scope_terms"] is not False:
                return r, None, "source_content_hold"
            return r, raw.decode("utf-8"), None
        except (OSError, ValueError):
            return r, None, "source_read_failure"

    output.mkdir(parents=True, exist_ok=False)
    summary = {"schema": "mlrt11-bulk-prose-summary-v1", "direct_records": len(direct_rows),
               "source_ledger_mode": "frozen" if receipts_path is None else "live", "direct_only": direct_only,
               "previously_reviewed_bulk_records": len(reviewed_records),
               "previously_reviewed_bulk_tokens": sum(r["core_tokens"] for r in reviewed_records),
               "direct_core_tokens": sum(r["core_tokens"] for r in direct_rows),
               "direct_core_characters": sum(r["core_characters"] for r in direct_rows),
               "triage_counts": dict(states), "attempted_documents": len(candidates),
               "attempted_raw_source_tokens": sum(r["raw_review_tokens"] for r in candidates),
               "new_records": 0, "new_core_tokens": 0, "new_core_characters": 0,
               "new_spans": 0, "tokenizer_revision": PIN, "tokenizer_sha256": TOKENIZER_SHA,
               "tokenizers_version": tokenizers.__version__, "training_approved_tokens": 0,
               "training_admission": False, "scope": "review-only source-derived long-form text; "
               "protected-scope documents excluded; per-file rights and independent review still pending"}
    (output / "direct_token_receipt.json").write_text(
        json.dumps({"schema": "mlrt11-direct-token-receipt-v1", "records": direct_rows,
                    "core_tokens": summary["direct_core_tokens"], "tokenizer_revision": PIN,
                    "tokenizer_sha256": TOKENIZER_SHA, "training_admission": False}, indent=2) + "\n",
        encoding="utf-8",
    )
    outcomes = collections.Counter()
    with (output / "bulk_candidates.jsonl").open("x", encoding="utf-8") as dest, (
        output / "bulk_receipts.jsonl"
    ).open("x", encoding="utf-8") as audit, concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for r, raw, error in pool.map(fetch, candidates):
            if error:
                status, text, spans = error, "", []
            else:
                status, text, spans = harvest(raw, index)
            n = encode(text) if text else 0
            if text:
                result = {"schema": "mlrt11-bulk-research-prose-review-v1", "id": "MLRT11B-" + r["blob_sha"],
                          "source": {"repository": r["repository"], "commit": r["source_commit"],
                                     "path": r["path"], "blob_sha": r["blob_sha"], "raw_sha256": r["raw_sha256"]},
                          "family": source_family(r["repository"], r["path"]),
                          "family_status": "provisional_program_group", "split": "exposed_development",
                          "release_status": "bulk_prose_review_only", "text": text,
                          "text_sha256": sha(text.encode()), "core_characters": len(text), "core_tokens": n,
                          "source_raw_review_tokens": r["raw_review_tokens"], "spans": spans,
                          "rights_review": False, "independent_review": False,
                          "semantic_decontamination_review": False, "training_admission": False}
                dest.write(json.dumps(result, ensure_ascii=True) + "\n")
                summary["new_records"] += 1
                summary["new_core_tokens"] += n
                summary["new_core_characters"] += len(text)
                summary["new_spans"] += len(spans)
            outcomes[status] += 1
            audit.write(json.dumps({"source_blob": r["blob_sha"], "repository": r["repository"],
                                    "path": r["path"], "status": status, "core_tokens": n,
                                    "characters": len(text), "training_admission": False}) + "\n")
    summary["document_outcomes"] = dict(outcomes)
    summary["all_new_and_direct_core_tokens"] = summary["new_core_tokens"] + summary["direct_core_tokens"]
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))


def self_test():
    paragraph = (
        "The theorem establishes an observable bound for every finite transition. "
        "The controlled experiment compares the measured risk against a cheap baseline. "
        "This proof assumes that the stated observation grammar remains fixed during the experiment. "
        "The authors must preserve the limitations of the proposed certificate."
    )
    other = (
        "The counterexample explains why conditional calibration and marginal accuracy are distinct. "
        "A causal comparison requires independent roots and matched costs. "
        "The research decision follows the observed uncertainty and the explicit budget. "
        "These finite results need further replication before a broader scientific claim is justified."
    )
    sample = (
        "# Theory\n\n" + paragraph + "\n\n## Lemma\n\n" + other
        + "\n\n```python\nprivate code fixture\n```\n\n## Reproduce\n\n"
        + "Do not execute the synthetic shell command.\n\n### Nested commands\n\n" + paragraph
    )
    idx = OverlapIndex()
    status, selected, spans = harvest(sample, idx)
    assert status == "review_candidate" and paragraph in selected and other in selected
    assert "private code fixture" not in selected and "Nested commands" not in selected
    assert selected.count(paragraph) == 1
    assert len(spans) == 4
    assert harvest(sample, idx)[0] == "no_substantial_novel_prose"
    assert harvest(sample + "\n\nThe answer key follows.", OverlapIndex())[0] == "document_hold"
    assert harvest("This document is superseded.\n" + sample, OverlapIndex())[0] == "document_hold"
    assert idx.overlaps(paragraph.upper())
    print("MLRT11 bulk extraction fixtures passed (synthetic source, no tokenizer or network)")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=ROOT / "manifest.json")
    p.add_argument("--receipts", type=Path, help="live full receipt ledger; omit to use frozen verified subset")
    p.add_argument("--direct-only", action="store_true", help="count committed text without source network reads")
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.tokenizer or not args.out or not 1 <= args.workers <= 8:
        p.error("--tokenizer, --out, workers 1..8 required")
    run(args.manifest, args.receipts, args.tokenizer, args.out, args.workers, args.direct_only)


if __name__ == "__main__":
    main()
