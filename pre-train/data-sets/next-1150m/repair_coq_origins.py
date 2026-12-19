"""Repair Coq source origins while preserving all existing row token counts.

Re-read pinned compressed source bytes; join each nonempty document to the
v2 audit by member, ordinal and SHA-256. The historical path mapping is
documented by EleutherAI/math-lm proof_pile_2/algebraic_stack/process_github.py.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from audit_wholesale_sources import coq_origin, digest, fetch, get_source, lines, metadata, sha


def repair(old, out):
    out.mkdir(parents=True, exist_ok=False)
    receipt = json.loads((old / "receipt.json").read_text(encoding="utf-8"))
    if receipt["source"] != "coq" or digest(old / "rows.jsonl") != receipt["row_index_sha256"]:
        raise ValueError("old audit identity mismatch")
    source = get_source("coq")
    if receipt["revision"] != source["revision"]:
        raise ValueError("source revision mismatch")
    counts = Counter()
    repos = Counter()
    kinds = Counter()
    with ((old / "rows.jsonl").open(encoding="utf-8") as old_index,
          (out / "rows.jsonl").open("w", encoding="utf-8") as output):
        for member in source["files"]:
            with lines(fetch(source, member), source["format"]) as stream:
                for number, line in enumerate(stream):
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    text = row.get("text")
                    if not isinstance(text, str) or not text.strip():
                        continue
                    rec = json.loads(next(old_index))
                    if (rec["file"] != member["path"] or rec["row"] != number
                            or rec["text_sha256"] != sha(text)):
                        raise ValueError("source pointer/text digest mismatch")
                    counts["rows"] += 1
                    counts["positions"] += rec["positions"]
                    origin = coq_origin(metadata(row), text)
                    if origin:
                        rec["coq_origin"] = origin
                        repos[origin["repo"]] += rec["positions"]
                        kinds["blob_match" if origin["sha_matches_blob"] else "historical_sha"] += 1
                        counts["origin_positions"] += rec["positions"]
                    else:
                        kinds["unresolved"] += 1
                        counts["unresolved_origin_positions"] += rec["positions"]
                    output.write(json.dumps(rec, sort_keys=True) + "\n")
        if next(old_index, None) is not None:
            raise ValueError("old index contains extra rows")
    if (counts["positions"] != receipt["counts"]["gross_positions"]
            or counts["rows"] != receipt["counts"]["tokenized_rows"]):
        raise ValueError("repaired audit lost rows or positions")
    receipt.update({
        "source_row_index_sha256": receipt["row_index_sha256"],
        "row_index_sha256": digest(out / "rows.jsonl"),
        "coq_sha_kinds": dict(kinds), "coq_repo_count": len(repos),
        "coq_top_repos": dict(repos.most_common(20)), "origin_repair_counts": dict(counts),
        "origin_schema": "owner_repo_historical_commit_archive_relative_v3",
        "upstream_schema_source": "https://github.com/EleutherAI/math-lm/blob/main/"
                                  "proof_pile_2/algebraic_stack/process_github.py",
    })
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "schema": "aleph.wholesale.coq-origin-repair.v1", "counts": dict(counts),
        "repositories": len(repos), "sha_kinds": dict(kinds), "top_repos": dict(repos.most_common(20)),
        "row_index_sha256": receipt["row_index_sha256"],
    }), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    repair(args.audit, args.out)
