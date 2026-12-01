"""Count the candidate text with the existing pinned Aleph tokenizer. No admission."""
from __future__ import annotations
import hashlib
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NEXT = ROOT.parents[2] / "next-1150m"

def norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).lower().split())

def count(root, tok):
    seen = set()
    ids = set()
    results = []
    totals = Counter()
    for path in sorted(set(root.glob("pruned/wave*/research-methods.candidates.jsonl")) | set(root.glob("structured/pilot*/*.candidates.jsonl"))):
        raw = path.read_bytes()
        stats = Counter()
        for line in raw.decode("utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            assert row["id"] not in ids, "duplicate record id"
            ids.add(row["id"])
            assert row["accepted_tokens"] == 0, "unexpected admission"
            text = row["text"]
            assert isinstance(text, str) and text.strip()
            stats["records"] += 1
            stats["utf8_bytes"] += len(text.encode("utf-8"))
            key = hashlib.sha256(norm(text).encode("utf-8")).hexdigest()
            if key in seen:
                stats["duplicate_records"] += 1
                continue
            seen.add(key)
            stats["unique_records"] += 1
            stats["candidate_positions"] += len(tok.encode(text, add_special_tokens=False).ids)
        results.append({"path": str(path.relative_to(root)), "sha256": hashlib.sha256(raw).hexdigest(), **stats})
        totals.update(stats)
    assert results, "no candidate shards found"
    return {"schema": "dg-spar-mats-exact-count-v1", "scope": "candidate text only (prose and structured pilot game replays); no packing EOS or metadata; normalized exact text dedup within this intake", "tokenizer_sha256": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c", "waves": results, "totals": dict(totals), "admitted_positions": 0, "training_ready": False}

if __name__ == "__main__":
    sys.path.insert(0, str(NEXT))
    from harvest_public_code import tokenizer
    print(json.dumps(count(ROOT, tokenizer()), indent=2, sort_keys=True))
