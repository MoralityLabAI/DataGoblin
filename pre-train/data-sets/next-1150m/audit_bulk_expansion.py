"""Measure additional whole public source partitions with the frozen tokenizer.

Resolve every source to an immutable HF revision and LFS SHA-256 before data
acquisition. Preserve logical roots and row-level provenance evidence. Only
metadata is written to the repository; underlying text stays upstream.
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

from audit_wholesale_sources import (
    digest,
    fetch,
    license_bucket,
    lines,
    metadata,
    sha,
    stack_evidence,
)
from harvest_public_code import PRIVATE_PATH, SECRET, tokenizer

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE / "bulk-expansion-plan.json").read_text(encoding="utf-8"))
HEX64 = re.compile(r"^[a-f0-9]{64}$")
HEX40 = re.compile(r"^[a-f0-9]{40}$")
EVAL = re.compile(
    r"(?i)(?:^|[/_.-])(?:heldout|sealed|mini[fF]2[fF]|proofnet|coqgym|"
    r"benchmark[-_]data|eval[-_]data|reference[-_]answers|gold[-_]labels|"
    r"answer[-_]key|testdata|fixtures?)(?:$|[/_.-])"
)


def resolve(source):
    from huggingface_hub import HfApi

    api = HfApi()
    info = api.dataset_info(source["repo"], revision=source["revision"], token=False)
    rev = info.sha
    if not isinstance(rev, str) or not HEX40.fullmatch(rev):
        raise ValueError("unresolved immutable dataset revision")
    if source["revision"] is not None and rev != source["revision"]:
        raise ValueError("fixed source revision mismatch")
    pattern = re.compile(source["file_pattern"])
    entries = []
    for entry in api.list_repo_tree(
        source["repo"], path_in_repo=source["directory"] or None,
        recursive=False, repo_type="dataset", revision=rev, token=False,
    ):
        if not pattern.fullmatch(Path(entry.path).name):
            continue
        lfs = getattr(entry, "lfs", None)
        size = getattr(entry, "size", None)
        oid = getattr(lfs, "sha256", None)
        if not isinstance(oid, str) or not HEX64.fullmatch(oid) or not isinstance(size, int) or size <= 0:
            raise ValueError("source member lacks an immutable LFS digest")
        entries.append({"path": entry.path, "sha256": oid, "bytes": size})
    if not entries:
        raise ValueError("no matching source objects")
    entries.sort(key=lambda x: x["path"])
    if source["selection"] == "all_matching_train_objects":
        chosen = entries
    else:
        chosen, size = [], 0
        # Hash rank selects whole members across the source rather than just the first alphabetical books.
        for item in sorted(entries, key=lambda x: hashlib.sha256(x["path"].encode()).digest()):
            if (len(chosen) >= source["max_members"] or size + item["bytes"] > source["max_compressed_bytes"]):
                continue
            chosen.append(item)
            size += item["bytes"]
        if not chosen:
            raise ValueError("no whole member fits declared compressed budget")
        chosen.sort(key=lambda x: x["path"])
    return {**source, "revision": rev, "files": chosen, "upstream_members": len(entries),
            "upstream_compressed_bytes": sum(x["bytes"] for x in entries),
            "chosen_compressed_bytes": sum(x["bytes"] for x in chosen)}


def origin(source, row):
    meta = metadata(row)
    rights = license_bucket(row, meta)
    if source["source_kind"] == "stack":
        evidence = stack_evidence(meta)
        if not evidence:
            return None, rights, "provenance_hold"
        if any(EVAL.search(e["repo"]) or EVAL.search(e["path"]) for e in evidence):
            return None, rights, "eval_path_hold"
        selected = evidence[0]
        root = "git:" + selected["repo"].casefold() + ":" + selected["path"]
        return {
            "root": root, "source_repo": selected["repo"], "source_revision": selected["revision"],
            "source_path": selected["path"], "license_evidence": evidence,
        }, rights, None
    item_id = row.get("id")
    uri = meta.get("url") or meta.get("book_url")
    book = meta.get("book_id") or meta.get("book_url")
    if not isinstance(item_id, (str, int)) or not str(item_id).strip():
        return None, rights, "provenance_hold"
    if not (isinstance(uri, str) and uri.strip()) and not (isinstance(book, str) and book.strip()):
        return None, rights, "provenance_hold"
    # The immutable source row retains full authorship, license and book metadata.
    root = f"{source['id']}:{item_id}"
    return {"root": root, "source_id": str(item_id), "family_sha256": sha(str(book or uri)),
            "attribution_sha256": sha(json.dumps(meta, sort_keys=True, ensure_ascii=False))}, rights, None


def audit(source, out):
    out.mkdir(parents=True, exist_ok=False)
    pin = resolve(source)
    (out / "source-pin.json").write_text(json.dumps(pin, indent=2) + "\n", encoding="utf-8")
    tok = tokenizer()
    counts, licenses = Counter(), Counter()
    selected_by_repo = Counter()
    db = sqlite3.connect(out / ".seen.sqlite")
    db.execute("CREATE TABLE seen_text(sha TEXT PRIMARY KEY)")
    db.execute("CREATE TABLE seen_root(root TEXT PRIMARY KEY)")
    files = []
    try:
        with gzip.open(out / "selected-rows.jsonl.gz", "wt", encoding="utf-8", compresslevel=5) as dest:
            for member in pin["files"]:
                local = Counter()
                source_path = fetch(pin, member)
                if source_path.stat().st_size != member["bytes"]:
                    raise ValueError("compressed source length mismatch")
                batch = []
                chars = 0

                def flush(batch, local=local, member=member):
                    if not batch:
                        return
                    encs = tok.encode_batch([x[2] for x in batch], add_special_tokens=False)
                    for (ordinal, row, text), enc in zip(batch, encs, strict=True):
                        n = len(enc.ids)
                        local["gross_positions"] += n
                        local["tokenized_rows"] += 1
                        identity, rights, reason = origin(pin, row)
                        licenses[rights + "_positions"] += n
                        content_sha = sha(text)
                        if n < 32:
                            reason = "too_short"
                        elif SECRET.search(text) or PRIVATE_PATH.search(text) or "\x00" in text:
                            reason = "sensitive_or_binary"
                        elif rights in {"missing", "other_or_ambiguous"}:
                            reason = "rights_hold"
                        elif reason is None:
                            if db.execute("SELECT 1 FROM seen_text WHERE sha=?", (content_sha,)).fetchone():
                                reason = "duplicate_text"
                            elif db.execute("SELECT 1 FROM seen_root WHERE root=?", (identity["root"],)).fetchone():
                                reason = "duplicate_root"
                        if reason is not None:
                            local[reason + "_rows"] += 1
                            local[reason + "_positions"] += n
                            continue
                        db.execute("INSERT INTO seen_text VALUES (?)", (content_sha,))
                        db.execute("INSERT INTO seen_root VALUES (?)", (identity["root"],))
                        local["candidate_positions"] += n
                        local["candidate_rows"] += 1
                        if identity.get("source_repo"):
                            selected_by_repo[identity["source_repo"]] += n
                        rec = {
                            "file": member["path"], "row": ordinal, "text_sha256": content_sha,
                            "positions": n, "rights_bucket": rights, "lane": pin["lane"],
                            "dataset_revision": pin["revision"], "rights_status": "pending_review",
                            "verification": "none", **identity,
                        }
                        dest.write(json.dumps(rec, sort_keys=True, separators=(",", ":")) + "\n")
                    db.commit()

                with lines(source_path, pin["format"]) as stream:
                    for i, line in enumerate(stream):
                        if not line.strip():
                            continue
                        local["rows"] += 1
                        row = json.loads(line)
                        text = row.get("text")
                        if not isinstance(text, str) or not text.strip():
                            local["invalid_rows"] += 1
                            continue
                        if batch and (chars + len(text) > 2_000_000 or len(batch) >= 512):
                            flush(batch)
                            batch, chars = [], 0
                        batch.append((i, row, text))
                        chars += len(text)
                    flush(batch)
                if sum(v for k, v in local.items() if k.endswith("_positions")
                       and k != "gross_positions") != local["gross_positions"]:
                    raise ValueError("token dispositions do not reconcile")
                counts.update(local)
                files.append({"path": member["path"], **local})
                print(json.dumps(files[-1]), flush=True)
    finally:
        db.close()
        (out / ".seen.sqlite").unlink(missing_ok=True)
    if "published_documents" in pin and counts["rows"] != pin["published_documents"]:
        raise ValueError("whole-source documented row count mismatch")
    receipt = {
        "schema": "aleph.bulk-expansion.source-audit.v1", "id": pin["id"], "lane": pin["lane"],
        "repo": pin["repo"], "revision": pin["revision"], "counts": dict(counts),
        "license_positions": dict(licenses), "files": files,
        "source_repo_count": len(selected_by_repo), "top_repositories": dict(selected_by_repo.most_common(25)),
        "source_pin_sha256": digest(out / "source-pin.json"),
        "selected_index_sha256": digest(out / "selected-rows.jsonl.gz"),
        "tokenizer_sha256": PLAN["tokenizer_sha256"], "admitted_positions": 0, "training_ready": False,
        "boundary": "Whole selected objects screened. Source approval, cross-source and prior corpus dedup remain.",
    }
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in receipt.items() if k != "files"}), flush=True)


def self_test():
    row = {"id": "x", "metadata": {"url": "https://example.org/a", "license": "CC BY 4.0"}}
    origin_row, rights, reason = origin({"id": "oer", "source_kind": "common_pile"}, row)
    assert origin_row["root"] == "oer:x" and rights == "cc-by-4.0" and reason is None
    row["metadata"]["url"] = None
    assert origin({"id": "oer", "source_kind": "common_pile"}, row)[2] == "provenance_hold"
    assert EVAL.search("testdata/fixture.agda")
    assert not EVAL.search("src/optimization.jl")
    print("PASS: source identity and screening checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=tuple(x["id"] for x in PLAN["sources"]))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        audit(next(x for x in PLAN["sources"] if x["id"] == args.source), args.out)
