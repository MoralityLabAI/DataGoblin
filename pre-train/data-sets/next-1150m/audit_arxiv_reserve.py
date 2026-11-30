"""Whole-shard audit of pinned CC0 Common Pile arXiv abstracts.

Source data stays upstream. Public receipts contain hashes and counts only.
The research_taste allocation remains unchanged until private corpus dedup.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sqlite3
from collections import Counter
from pathlib import Path

from audit_wholesale_sources import digest, fetch, lines, sha
from harvest_public_code import PRIVATE_PATH, SECRET, tokenizer

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "arxiv-abstracts-reserve.json").read_text(encoding="utf-8"))
SOURCE = SPEC["source"]
ARXIV_ID = re.compile(
    r"(?i)^(?:(?:oai:arxiv\.org:|arxiv:))?"
    r"(\d{4}\.\d{4,5}|[a-z][a-z0-9.-]*/\d{7})(?:v\d+)?$"
)


def canonical_id(row):
    for value in (row.get("id"), (row.get("metadata") or {}).get("id")
                  if isinstance(row.get("metadata"), dict) else None):
        if isinstance(value, str) and (match := ARXIV_ID.fullmatch(value.strip())):
            return match.group(1).lower()
    return None


def jsonline(stream, row):
    stream.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")


def audit(member_no, out):
    out.mkdir(parents=True, exist_ok=False)
    member = SOURCE["files"][member_no]
    path = fetch(SOURCE, member)
    if path.stat().st_size != member["bytes"]:
        raise ValueError("source member size mismatch")
    tok = tokenizer()
    counts = Counter()
    with (
        lines(path, SOURCE["format"]) as stream,
        gzip.open(out / "rows.jsonl.gz", "wt", encoding="utf-8", compresslevel=3) as index,
    ):
        batch = []

        def flush():
            encs = tok.encode_batch([x[2] for x in batch], add_special_tokens=False)
            for (ordinal, row, text), enc in zip(batch, encs, strict=True):
                n = len(enc.ids)
                aid = canonical_id(row)
                counts["tokenized_rows"] += 1
                counts["gross_positions"] += n
                if n < 32:
                    decision = "too_short"
                elif SECRET.search(text) or PRIVATE_PATH.search(text) or "\x00" in text:
                    decision = "sensitive_or_binary"
                elif aid is None:
                    decision = "provenance_hold"
                else:
                    decision = "metadata_candidate"
                counts[decision + "_rows"] += 1
                counts[decision + "_positions"] += n
                jsonline(index, {
                    "row": ordinal, "arxiv_id": aid, "text_sha256": sha(text), "positions": n,
                    "decision": decision, "training_ready": False,
                })
            batch.clear()

        for number, line in enumerate(stream):
            if not line.strip():
                continue
            row = json.loads(line)
            counts["rows"] += 1
            text = row.get("text")
            if not isinstance(text, str) or not text.strip():
                counts["empty_or_invalid_rows"] += 1
                continue
            batch.append((number, row, text))
            if len(batch) >= 1024:
                flush()
        if batch:
            flush()
    result = {
        "schema": "aleph.wholesale.arxiv-shard-audit.v1", "member_no": member_no,
        "source": SOURCE["repo"], "revision": SOURCE["revision"], "file": member,
        "counts": dict(counts), "row_index_sha256": digest(out / "rows.jsonl.gz"),
        "tokenizer_sha256": SPEC["tokenizer_sha256"],
        "pins_sha256": digest(HERE / "arxiv-abstracts-reserve.json"),
        "training_ready": False, "admitted_positions": 0,
    }
    (out / "receipt.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


def combine(root, out):
    out.mkdir(parents=True, exist_ok=False)
    receipts = []
    for path in sorted(root.rglob("receipt.json")):
        rec = json.loads(path.read_text())
        receipts.append((rec, path.parent / "rows.jsonl.gz"))
    if sorted(r["member_no"] for r, _ in receipts) != [0, 1]:
        raise ValueError("incomplete two-file audit")
    db = sqlite3.connect(out / ".seen.sqlite")
    db.executescript("CREATE TABLE hashes(h TEXT PRIMARY KEY); CREATE TABLE roots(id TEXT PRIMARY KEY);")
    counts = Counter()
    try:
        with gzip.open(out / "selected-rows.jsonl.gz", "wt", encoding="utf-8", compresslevel=3) as f:
            for rec, path in sorted(receipts, key=lambda item: item[0]["member_no"]):
                if (digest(path) != rec["row_index_sha256"] or rec["revision"] != SOURCE["revision"]
                        or rec["tokenizer_sha256"] != SPEC["tokenizer_sha256"]
                        or rec["pins_sha256"] != digest(HERE / "arxiv-abstracts-reserve.json")):
                    raise ValueError("audit receipt mismatch")
                counts.update(rec["counts"])
                with gzip.open(path, "rt", encoding="utf-8") as stream:
                    for line in stream:
                        row = json.loads(line)
                        if row["decision"] != "metadata_candidate":
                            continue
                        n = row["positions"]
                        duplicate_text = db.execute("SELECT 1 FROM hashes WHERE h=?",
                                                    (row["text_sha256"],)).fetchone()
                        duplicate_root = db.execute("SELECT 1 FROM roots WHERE id=?",
                                                    (row["arxiv_id"],)).fetchone()
                        if duplicate_text or duplicate_root:
                            counts["duplicate_positions"] += n
                            counts["duplicate_rows"] += 1
                            continue
                        db.execute("INSERT INTO hashes VALUES (?)", (row["text_sha256"],))
                        db.execute("INSERT INTO roots VALUES (?)", (row["arxiv_id"],))
                        counts["selected_positions"] += n
                        counts["selected_rows"] += 1
                        jsonline(f, {
                            "member_no": rec["member_no"], **row,
                            "root": "arxiv:" + row["arxiv_id"],
                            "rights": "CC0-1.0", "rights_status": "source_metadata_candidate",
                        })
                db.commit()
    finally:
        db.close()
        (out / ".seen.sqlite").unlink(missing_ok=True)
    if counts["rows"] != SOURCE["published_documents"]:
        raise ValueError("upstream published row count differs from pinned partition")
    if counts["metadata_candidate_positions"] != counts["selected_positions"] + counts["duplicate_positions"]:
        raise ValueError("reconciled candidate token counts disagree")
    result = {
        "schema": "aleph.wholesale.arxiv-combined-audit.v1", "source": SOURCE["repo"],
        "revision": SOURCE["revision"], "counts": dict(counts),
        "selected_row_index_sha256": digest(out / "selected-rows.jsonl.gz"),
        "tokenizer_sha256": SPEC["tokenizer_sha256"], "training_ready": False, "admitted_positions": 0,
        "boundary": "Entire pinned abstract partition; private corpus overlap and source approval pending.",
    }
    (out / "receipt.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


def self_test():
    assert canonical_id({"id": "2301.12345v2"}) == "2301.12345"
    assert canonical_id({"id": "oai:arXiv.org:hep-th/9901001"}) == "hep-th/9901001"
    assert canonical_id({"id": "unrecognized"}) is None
    assert canonical_id({"metadata": {"id": "arXiv:2301.1234"}}) == "2301.1234"
    assert hashlib.sha256(b"").hexdigest() == sha("")
    print("PASS: 5 arXiv reserve policy checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "combine", "self-test"))
    parser.add_argument("--member", type=int, choices=(0, 1))
    parser.add_argument("--input", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.action == "self-test":
        self_test()
    elif args.action == "audit":
        audit(args.member, args.out)
    else:
        combine(args.input, args.out)
