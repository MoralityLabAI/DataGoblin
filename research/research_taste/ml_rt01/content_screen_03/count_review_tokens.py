#!/usr/bin/env python3
"""Count review-only text at the frozen DataGoblin tokenizer, without training export."""
from __future__ import annotations
import argparse
import hashlib
import json
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PIN = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
TOKENIZER_SHA = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
TOKENIZERS_VERSION = "0.22.2"
CORE_FIELDS = ("prompt", "response", "research_lesson")
OPTIONAL_FIELDS = ("tempting_incorrect_decision", "rejection_rationale")

def sha(data):
    return hashlib.sha256(data).hexdigest()

def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())

def fields(row):
    gate = row.get("training_admission", row.get("review", {}).get("training_admission"))
    if gate is not False or row.get("review", {}).get("training_admission", False) is not False:
        raise ValueError("unexpected training gate: " + str(row.get("id")))
    if row.get("release_status") != "review_required":
        raise ValueError("unexpected release state")
    if "text" in row:
        core = [row["text"]]
        extra = []
    else:
        core = [row[k] for k in CORE_FIELDS]
        extra = [row[k] for k in OPTIONAL_FIELDS if row.get(k)]
        if not extra:
            review = row.get("evalmath_review", {})
            extra = [review[k] for k in ("tempting_wrong_decision", "why_reject") if review.get(k)]
    if any(not isinstance(s, str) or not s.strip() for s in core + extra):
        raise ValueError("empty or invalid text")
    return core, extra

def count_rows(rows, encode):
    seen_ids, seen_text = set(), {}
    records = []
    for row in rows:
        ident = row["id"]
        if ident in seen_ids:
            raise ValueError("duplicate id: " + ident)
        seen_ids.add(ident)
        core, extra = fields(row)
        # Explicit formatting contract; no prompt templates, EOS, packing or metadata.
        core_text = "\n\n".join(core)
        full_text = "\n\n".join(core + extra)
        norm = sha(normalize(core_text).encode("utf-8"))
        rec = {"id": ident, "family": row["family"],
               "source_blob": row["source"]["blob_sha"],
               "core_characters": sum(map(len, core)),
               "contrast_characters": sum(map(len, extra)),
               "core_text_sha256": sha(core_text.encode("utf-8")),
               "normalized_core_sha256": norm,
               "core_tokens": len(encode(core_text)),
               "with_contrast_tokens": len(encode(full_text)),
               "training_admission": False}
        if norm in seen_text:
            rec["normalized_duplicate_of"] = seen_text[norm]
        else:
            seen_text[norm] = ident
        records.append(rec)
    unique = [r for r in records if "normalized_duplicate_of" not in r]
    return {"records": len(records), "normalized_unique_records": len(unique),
            "core_characters": sum(r["core_characters"] for r in records),
            "contrast_characters": sum(r["contrast_characters"] for r in records),
            "core_tokens": sum(r["core_tokens"] for r in unique),
            "with_contrast_tokens": sum(r["with_contrast_tokens"] for r in unique),
            "training_approved_tokens": 0, "record_receipts": records}

def load_rows():
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    shards = (manifest["seed_shards"] + manifest["prose_pilot"]["shards"]
              + manifest.get("connector_prose_wave_01", {}).get("shards", [])
              + manifest.get("connector_decision_cards_01", {}).get("shards", [])
              + manifest.get("connector_content_screen_03", {}).get("shards", []))
    if len(shards) != len(set(shards)):
        raise ValueError("duplicate manifest shard")
    for name in shards:
        path = (ROOT / name).resolve()
        if ROOT.resolve() not in path.parents:
            raise ValueError("shard escapes root")
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                yield json.loads(line)

def self_test():
    row = {"id": "x", "family": "f", "source": {"blob_sha": "a"*40},
           "release_status": "review_required", "training_admission": False,
           "text": "An example."}
    other = dict(row, id="y", text="  AN example. ")
    result = count_rows([row, other], lambda s: s.split())
    assert result["records"] == 2 and result["normalized_unique_records"] == 1
    assert result["core_tokens"] == 2 and result["training_approved_tokens"] == 0
    for bad in (dict(row, training_admission=True), dict(row, release_status="approved")):
        try:
            fields(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("unsafe state accepted")
    print("self-test PASS (mock whitespace encoder, not tokenizer validation)")

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokenizer", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.tokenizer or not args.out:
        ap.error("--tokenizer and --out are required")
    if sha(args.tokenizer.read_bytes()) != TOKENIZER_SHA:
        raise SystemExit("frozen tokenizer SHA-256 mismatch")
    import tokenizers
    if tokenizers.__version__ != TOKENIZERS_VERSION:
        raise SystemExit("tokenizers version mismatch")
    tokenizer = tokenizers.Tokenizer.from_file(str(args.tokenizer))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    receipt = count_rows(load_rows(), lambda s: tokenizer.encode(s, add_special_tokens=False).ids)
    receipt.update(schema="ml-rt03-tokenizer-receipt-v1", tokenizer_revision=PIN,
                   tokenizer_sha256=TOKENIZER_SHA, tokenizers_version=TOKENIZERS_VERSION,
                   formatting="each row independently; two newline separators; no special tokens, padding, truncation or packing")
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(json.dumps({k: v for k, v in receipt.items() if k != "record_receipts"}))

if __name__ == "__main__":
    main()
