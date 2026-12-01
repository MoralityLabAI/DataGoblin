#!/usr/bin/env python3
"""Extract review-only research prose from previously verified public Git blobs."""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
ALLOW = {"BPD", "EvalMath", "percolation-interp", "Pixieology", "trm_observability_harness"}
PATH_RISK = re.compile(
    r"(?:^|[/_.-])(?:archive|vendor|external|upstream|prompts?|traces?|logs?|fixtures?|"
    r"tests?|testdata|heldout|holdout|benchmark|sealed|answers?|datasets?|private|"
    r"injection|exploit|attack|redteam|poisoning|session|checkpoint|handoff|"
    r"readme|agents|claude|gemini|license|notice|copyright)(?:$|[/_.-])", re.I
)
DOC_RISK = re.compile(
    r"\b(?:answer[- ]?keys?|hidden (?:test|seed|label)|test items?|protected (?:roots?|cohort|split)|"
    r"sealed (?:data|root|cohort|test)|raw (?:traces?|transcripts?)|system prompts?|"
    r"developer messages?|do not train|not for training|all rights reserved|"
    r"licensed under|reproduced from|third[- ]party (?:data|material)|not for redistribution|"
    r"raw generations?|evaluation (?:items?|seeds?|answers?)|secret ending)\b", re.I
)
PARA_RISK = re.compile(
    r"https?://|file://|`|<[^>]+>|\[\^\w+\]|\[[^\]]+\]\(|\\begin\{|\\end\{|"
    r"\b[0-9a-f]{24,}\b|\b(?:seed|root|item|case)[ _:#-]*\d{3,}\b|"
    r"\b[\w.-]+\.(?:py|jsonl?|ya?ml|csv|safetensors|gguf|zip|log|sh|ps1)\b|"
    r"(?:[A-Za-z]:[\\/]|/(?:home|Users|tmp|mnt)/)|"
    r"\b(?:pip install|python -m|git clone|curl |wget |sudo |npm install)\b|"
    r"\b(?:SPDX-License-Identifier|copyright|all rights reserved)\b",
    re.I,
)
IDENTIFIER = re.compile(r"\b[A-Z][A-Z0-9_]{7,}\b")
SIGNAL = re.compile(
    r"\b(?:evidence|experiment\w*|hypoth\w*|ablation|baseline|control\w*|calibrat\w*|"
    r"replicat\w*|counterexample|falsif\w*|identifiab\w*|theorem|proof|certificate|"
    r"uncertainty|limitation\w*|failure|negative result|interpret\w*|mechanis\w*|"
    r"decision|regret|causal\w*|transfer|measurement|cost|utility|risk|invariant\w*|"
    r"comparison|approximation|bound\w*|reconstruct\w*|observable|generaliz\w*)\b", re.I
)
SECTION = re.compile(
    r"result|interpret|limit|discussion|evidence|method|theor|proof|analysis|conclusion|"
    r"comparison|audit|failure|decision|design|scope|hypoth|experiment", re.I
)
SKIP_SECTION = re.compile(
    r"reproduc|commands?|install|setup|artifacts?|file list|changelog|usage|quickstart|"
    r"per[- ]root|raw |references|bibliography|source hashes|appendix", re.I
)
STRUCTURE = re.compile(r"^\s*(?:[-*+]\s|\d+[.)]\s|\||>|<|(?:---+|===+|\*\*\*+)\s*$)")
FENCE = re.compile(r"^\s*(`{3,}|~{3,}|\$\$)\s*.*$")
HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.*)$")
WORD = re.compile(r"[^\W_]+", re.UNICODE)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git_blob(raw):
    return hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def shingles(text, width=5):
    words = WORD.findall(normalize(text))
    return {tuple(words[i:i + width]) for i in range(len(words) - width + 1)}


def near(a, b):
    if not a or not b:
        return False
    common = len(a & b)
    return common / len(a | b) >= 0.45 or common / min(len(a), len(b)) >= 0.85


def paragraphs(text):
    """Return whole, source-ordered prose spans with 1-based inclusive line numbers."""
    heading, marker, html_comment = "", None, False
    skip_continuation = False
    pending = []
    frontmatter = False

    def flush():
        if not pending:
            return None
        start, end = pending[0][0], pending[-1][0]
        raw = "\n".join(line for _, line in pending)
        pending.clear()
        return start, end, heading, raw, " ".join(raw.split())

    for i, line in enumerate(text.splitlines(), 1):
        if i == 1 and line.strip() == "---":
            frontmatter = True
            continue
        if frontmatter:
            if line.strip() in {"---", "..."}:
                frontmatter = False
            continue
        if html_comment or "<!--" in line:
            item = flush()
            if item:
                yield item
            html_comment = "-->" not in line
            continue
        match = FENCE.match(line)
        if match:
            item = flush()
            if item:
                yield item
            fence = match.group(1)
            if marker is None:
                marker = fence
            elif fence[0] == marker[0] and len(fence) >= len(marker):
                marker = None
            continue
        if marker is not None:
            continue
        title = HEADING.match(line)
        if not line.strip() or title:
            skip_continuation = False
        elif STRUCTURE.match(line) or line.startswith(("    ", "\t")):
            skip_continuation = True
        structural = not line.strip() or skip_continuation
        if title or structural:
            item = flush()
            if item:
                yield item
            if title:
                heading = title.group(1).strip()
            continue
        pending.append((i, line))
    item = flush()
    if item:
        yield item


def select(text, max_paragraphs=8):
    if DOC_RISK.search(text):
        return "document_scope_hold", []
    choices = []
    for start, end, heading, raw, clean in paragraphs(text):
        if not 160 <= len(clean) <= 2200 or len(WORD.findall(clean)) < 28:
            continue
        if SKIP_SECTION.search(heading) or PARA_RISK.search(clean) or IDENTIFIER.search(clean):
            continue
        if not re.search(r"[.!?]([\"')*]+)?$", clean):
            continue
        hits = {x.casefold() for x in SIGNAL.findall(clean)}
        if len(hits) < (2 if SECTION.search(heading) else 3):
            continue
        choices.append({
            "start_line": start, "end_line": end, "source_span_sha256": sha(raw.encode()),
            "text_sha256": sha(clean.encode()), "text": clean,
            "signal_count": len(hits), "rank": len(hits) + bool(SECTION.search(heading)),
        })
    best = sorted(choices, key=lambda x: (-x["rank"], x["start_line"]))[:max_paragraphs]
    return "eligible" if best else "no_eligible_paragraph", sorted(best, key=lambda x: x["start_line"])


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def existing(manifest_path, manifest):
    active, fingerprints = set(), []
    root = manifest_path.parent.resolve()
    shards = manifest["active_review_shards"]
    if len(shards) != len(set(shards)):
        raise ValueError("duplicate active shard")
    count = 0
    for name in shards:
        path = (root / name).resolve()
        if root not in path.parents or path.suffix != ".jsonl":
            raise ValueError("unsafe shard path")
        for r in rows(path):
            count += 1
            if r.get("release_status") != "review_required" or r.get(
                "training_admission", r.get("review", {}).get("training_admission")
            ) is not False:
                raise ValueError("unexpected active state")
            active.add(r["source"]["blob_sha"])
            fields = [r["text"]] if "text" in r else [r[k] for k in ("prompt", "response", "research_lesson")]
            for field in fields:
                for part in field.split("\n\n"):
                    fingerprints.append(shingles(part))
    if count != manifest["staged_text_records_total"]:
        raise ValueError("active record total mismatch")
    return active, fingerprints


def queue_state(row, active, historical_holds):
    if row["status"] != "verified_review_required" or row.get("source_verified") is not True:
        return "source_not_eligible"
    if row["blob_sha"] in historical_holds:
        return "historical_hold"
    if row["blob_sha"] in active:
        return "already_has_active_derivative"
    if row.get("protected_scope_terms") is not False:
        return "protected_scope_hold"
    repo = row["repository"].split("/")[-1]
    path = row["path"]
    if repo not in ALLOW or PATH_RISK.search(path) or PurePosixPath(path).suffix.lower() not in {".md", ".rst", ".txt"}:
        return "path_or_repository_hold"
    return "eligible"


def verified_text(row, read, gate, url):
    raw = read(url, row["bytes"])
    if len(raw) != row["bytes"] or git_blob(raw) != row["blob_sha"] or sha(raw) != row["raw_sha256"]:
        raise ValueError("source digest mismatch")
    status, fields = gate.inspect_content(raw, row["license_id"])
    if status != "verified_review_required" or not fields or fields.get("protected_scope_terms") is not False:
        raise ValueError("source no longer satisfies content gate")
    return raw.decode("utf-8", errors="strict")


def run(manifest_path, receipt_path, out, tokenizer_path, workers, emit_text=False):
    sys.path.insert(0, str(ROOT / "content_screen_04"))
    sys.path.insert(0, str(ROOT / "content_screen_05"))
    import bulk_screen as gate
    import hosted_screen as hosted
    sys.path.insert(0, str(ROOT / "content_screen_03"))
    import count_review_tokens as frozen
    import tokenizers

    if frozen.sha(tokenizer_path.read_bytes()) != frozen.TOKENIZER_SHA:
        raise ValueError("tokenizer SHA-256 mismatch")
    if tokenizers.__version__ != frozen.TOKENIZERS_VERSION:
        raise ValueError("tokenizers version mismatch")
    tok = tokenizers.Tokenizer.from_file(str(tokenizer_path))
    tok.no_padding()
    tok.no_truncation()
    manifest, allow, inventory = hosted.load_manifest(manifest_path)
    expected = {r["blob_sha"]: r for r in inventory}
    receipts = rows(receipt_path)
    if len(receipts) != len(expected) or {r["blob_sha"] for r in receipts} != set(expected):
        raise ValueError("receipt queue mismatch")
    for r in receipts:
        source = expected[r["blob_sha"]]
        if r.get("training_admission") is not False or any(
            r[k] != source[k] for k in ("repository", "source_commit", "path", "bytes")
        ):
            raise ValueError("receipt provenance mismatch")
    active, seen = existing(manifest_path, manifest)
    historical_holds = set()
    for name in manifest.get("mlrt05_resume_ledger", {}).get("shards", []):
        p = (manifest_path.parent / name).resolve()
        if manifest_path.parent.resolve() not in p.parents:
            raise ValueError("unsafe historical queue path")
        historical_holds.update(r["blob_sha"] for r in rows(p) if r.get("resume_state") in {
            "prior_hold_review", "path_risk_hold", "retry_source_verification"
        })
    counts = collections.Counter()
    candidates = []
    for r in receipts:
        state = queue_state(r, active, historical_holds)
        counts[state] += 1
        if state == "eligible":
            if r["repository"] not in allow:
                raise ValueError("eligible source outside rights allowlist")
            candidates.append(dict(r, license_id=allow[r["repository"]][0]))
    # Stable source ordering makes duplicate selection deterministic across worker counts.
    candidates.sort(key=lambda r: (r["repository"], r["path"], r["blob_sha"]))

    def extract(row):
        try:
            text = verified_text(row, hosted.download, gate, hosted.raw_url(
                row["repository"], row["source_commit"], row["path"]
            ))
            return row, *select(text)
        except (OSError, ValueError):
            return row, "source_read_or_integrity_hold", []

    out.mkdir(parents=True, exist_ok=False)
    outcome, record_count, paragraph_count, token_count, chars = collections.Counter(), 0, 0, 0, 0
    with (out / "document_receipts.jsonl").open("x", encoding="utf-8") as audit, (
        out / "review_candidates.jsonl"
    ).open("x", encoding="utf-8") as dest, concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for row, status, selected in pool.map(extract, candidates):
            keep = []
            for p in selected:
                fingerprint = shingles(p["text"])
                if any(near(fingerprint, other) for other in seen):
                    continue
                seen.append(fingerprint)
                keep.append(p)
            if status == "eligible" and not keep:
                status = "lexical_duplicate_hold"
            if keep:
                status = "review_candidate"
                text = "\n\n".join(p["text"] for p in keep)
                n = len(tok.encode(text, add_special_tokens=False).ids)
                record_count += 1
                paragraph_count += len(keep)
                token_count += n
                chars += len(text)
                result = {
                    "schema": "mlrt07-auto-prose-review-v1", "id": "MLRT07P-" + row["blob_sha"],
                    "source": {"repository": row["repository"], "commit": row["source_commit"],
                               "path": row["path"], "blob_sha": row["blob_sha"],
                               "raw_sha256": row["raw_sha256"]},
                    "family": "unresolved-source-" + row["blob_sha"],
                    "family_status": "unresolved_do_not_split_or_admit", "split": "exposed_development",
                    "spans": [{k: v for k, v in p.items() if k not in {"text", "rank"}} for p in keep],
                    "text_sha256": sha(text.encode()), "core_characters": len(text), "core_tokens": n,
                    "license_status": "per_file_review_required", "release_status": "automatic_review_only",
                    "training_admission": False, "independent_review": False,
                }
                if emit_text:
                    result["text"] = text
                dest.write(json.dumps(result, ensure_ascii=True) + "\n")
            outcome[status] += 1
            audit.write(json.dumps({"blob_sha": row["blob_sha"], "repository": row["repository"],
                                    "path": row["path"], "status": status, "kept_spans": len(keep),
                                    "training_admission": False}, ensure_ascii=True) + "\n")
    summary = {"schema": "mlrt07-auto-prose-review-summary-v1", "input_receipt_sha256": sha(receipt_path.read_bytes()),
               "input_registry_records": manifest["staged_text_records_total"], "source_queue_records": len(receipts),
               "triage_counts": dict(counts),
               "candidate_source_tokens": sum(r["raw_review_tokens"] for r in candidates),
               "attempted_documents": len(candidates), "document_outcomes": dict(outcome),
               "review_records": record_count, "review_paragraphs": paragraph_count, "review_characters": chars,
               "review_tokens": token_count, "tokenizer_sha256": frozen.TOKENIZER_SHA,
               "tokenizer_revision": frozen.PIN, "text_emitted": emit_text, "training_approved_tokens": 0,
               "training_admission": False, "scope": "automated extractive review candidates only; exact pinned blobs; "
               "no source from scope-flagged or prior-held documents; five-word lexical overlap screening against "
               "active registry and current candidates; per-file rights, semantic and family review still required"}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))


def self_test():
    good = ("The experimental evidence supports the calibrated baseline within the stated observation regime. "
            "The independent comparison identifies a causal limitation and motivates a different measurement design. "
            "The intervention should be repeated on fresh independently sampled models.")
    other = ("The theoretical proof establishes a bound under fixed transition assumptions. "
             "The counterexample identifies an observable failure of the proposed mechanism, "
             "so a new causal experiment must measure the change. "
             "The exact mathematical assumptions define the scope of this result.")
    sample = f"# Results\n\n{good}\n\n```python\n{other}\n```\n\n## Interpretation\n\n{other}\n"
    state, selected = select(sample)
    assert state == "eligible" and len(selected) == 2
    assert selected[0]["start_line"] == 3 and selected[1]["start_line"] == 11
    assert selected[0]["source_span_sha256"] == sha(good.encode())
    assert not select(sample + "\nThe answer key follows.")[1]
    assert not select("# Reproduce\n\n" + good)[1]
    assert not select("# Results\n\n" + good + " See `run.py`.")[1]
    assert near(shingles(good), shingles(good.upper()))
    assert not near(shingles(good), shingles(other))
    row = {"status": "verified_review_required", "source_verified": True, "blob_sha": "a" * 40,
           "protected_scope_terms": False, "repository": "MoralityLabAI/BPD", "path": "study/results.md"}
    assert queue_state(row, set(), set()) == "eligible"
    assert queue_state(row, {row["blob_sha"]}, set()) == "already_has_active_derivative"
    assert queue_state(row, set(), {row["blob_sha"]}) == "historical_hold"
    assert queue_state(dict(row, protected_scope_terms=True), set(), set()) == "protected_scope_hold"
    assert queue_state(dict(row, path="study/fixtures/data.md"), set(), set()) == "path_or_repository_hold"
    assert queue_state(dict(row, repository="MoralityLabAI/BlueBeam"), set(), set()) == "path_or_repository_hold"
    assert not select("# Results\n\n- An example.\n  " + good)[1]
    assert not select("# Results\n\n<!--\n" + good + "\n-->\n")[1]
    print("MLRT07 selector fixture: 16 assertions passed; synthetic text only")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "manifest.json")
    parser.add_argument("--receipts", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--emit-text", action="store_true", help="include screened review text, never training-approved"
    )
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.receipts or not args.tokenizer or not args.out or not 1 <= args.workers <= 8:
        parser.error("--receipts, --tokenizer, --out, and workers 1..8 required")
    run(args.manifest, args.receipts, args.out, args.tokenizer, args.workers, args.emit_text)


if __name__ == "__main__":
    main()
