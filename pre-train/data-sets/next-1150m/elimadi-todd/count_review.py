"""Count actual committed review text using the pinned Aleph tokenizer.

The output is a review-only private staging payload, never an admission ledger.
No imported candidate code is executed. License notices stay with each record.
"""
import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from harvest_public_code import TOKENIZER_SHA, tokenizer  # noqa: E402

SENSITIVE = re.compile(
    r"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----|"
    r"(?:ghp_|github_pat_|hf_|sk-(?:proj-|ant-)?)[A-Za-z0-9_-]{20,}|"
    r"AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{35}|xox[baprs]-[A-Za-z0-9-]{10,}|"
    r"(?:[A-Z]:[\\/]Users[\\/][^\\/\s]+|/home/[^/\s]+|/Users/[^/\s]+)",
    re.I,
)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prior-text-sha256", type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    root = HERE.parents[3]
    if out == root or root in out.parents:
        raise ValueError("review output must be outside repository")
    out.mkdir(parents=True, exist_ok=True)
    tok = tokenizer()
    seen = set(args.prior_text_sha256.read_text().split()) if args.prior_text_sha256 else set()
    blobs = set()
    counts, docs, byte_counts, rejects = Counter(), Counter(), Counter(), Counter()
    records = []
    files = {}
    with (out / "review-candidates.jsonl").open("w", encoding="utf-8") as f:
        for p in sorted((HERE / "review-shards").glob("*.jsonl")):
            files[p.name] = digest(p.read_bytes())
            for line in p.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                text = row["text"]
                if row["custody"] != "review" or row["rights_status"] != "review":
                    raise ValueError("invalid custody state")
                if row["license"] != "MIT" or "Permission is hereby granted" not in row["license_text"]:
                    raise ValueError("missing MIT notice")
                if (row["lane"] not in {"code", "research_taste"}
                        or not re.fullmatch(r"[a-f0-9]{40}", row["git_blob_sha1"])):
                    raise ValueError("invalid source identity or lane")
                if SENSITIVE.search(text) or "\x00" in text or len(text) < 100:
                    rejects["content_gate"] += 1
                    continue
                normalized = "\n".join(s.rstrip() for s in text.splitlines()).strip()
                key = digest(normalized.encode("utf-8"))
                if key in seen or row["git_blob_sha1"] in blobs:
                    rejects["exact_duplicate"] += 1
                    continue
                seen.add(key)
                blobs.add(row["git_blob_sha1"])
                n = len(tok.encode(text, add_special_tokens=False).ids)
                if not n:
                    rejects["zero_tokens"] += 1
                    continue
                row["token_count"] = n
                row["text_sha256"] = digest(text.encode("utf-8"))
                row["normalized_text_sha256"] = key
                row["tokenizer_sha256"] = TOKENIZER_SHA
                counts[row["lane"]] += n
                docs[row["lane"]] += 1
                byte_counts[row["lane"]] += len(text.encode("utf-8"))
                records.append({k: v for k, v in row.items() if k not in {"text", "license_text"}})
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "schema": "aleph.elimadi-todd.review-count.v1",
        "candidate_documents": sum(docs.values()),
        "candidate_tokens": sum(counts.values()),
        "candidate_positions": sum(counts.values()),
        "candidate_tokens_by_lane": dict(counts),
        "documents_by_lane": dict(docs),
        "candidate_bytes_by_lane": dict(byte_counts),
        "admitted_positions": 0, "training_ready": False,
        "prior_text_ledger_supplied": bool(args.prior_text_sha256),
        "tokenizer_sha256": TOKENIZER_SHA,
        "shard_sha256": files, "rejects": dict(rejects),
        "payload_sha256": digest((out / "review-candidates.jsonl").read_bytes()),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    inventory = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    (out / "inventory.jsonl").write_text(inventory, encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if not counts:
        raise ValueError("no surviving candidate tokens")


if __name__ == "__main__":
    main()
