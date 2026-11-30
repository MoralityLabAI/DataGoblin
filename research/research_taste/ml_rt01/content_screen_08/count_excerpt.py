#!/usr/bin/env python3
"""Validate and count the isolated MLRT08 review lane; never export training text."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

PIN = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
TOKENIZER_SHA = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
TOKENIZERS_VERSION = "0.22.2"
HERE = Path(__file__).resolve().parent


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def rows(raw):
    return [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]


def count(root, encode=None):
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    prose_raw = (root / "reviewed_excerpt_candidates.jsonl").read_bytes()
    ledger_raw = (root / "editorial_dispositions.jsonl").read_bytes()
    if sha(prose_raw) != summary["reviewed_excerpt_candidates_jsonl_sha256"]:
        raise ValueError("prose file hash mismatch")
    if sha(ledger_raw) != summary["editorial_dispositions_jsonl_sha256"]:
        raise ValueError("ledger file hash mismatch")
    prose, ledger = rows(prose_raw), rows(ledger_raw)
    index = {r["candidate_id"]: r for r in ledger}
    if len(index) != len(ledger) or len(prose) != len({r["id"] for r in prose}):
        raise ValueError("duplicate ID")
    if any(r.get("training_admission") is not False for r in ledger):
        raise ValueError("ledger admission flag changed")
    kept = {r["candidate_id"] for r in ledger if r["disposition"] == "excerpt_review_candidate"}
    if kept != {r["id"] for r in prose}:
        raise ValueError("ledger selection mismatch")
    if any(r["disposition"] not in {"excerpt_review_candidate", "hold"} for r in ledger):
        raise ValueError("invalid disposition")
    receipts = []
    for r in prose:
        a = index[r["id"]]
        if r.get("training_admission") is not False or r["release_status"] != "excerpt_review_only":
            raise ValueError("invalid release state")
        if r["review"].get("training_admission") is not False:
            raise ValueError("nested admission flag changed")
        if a["source"] != r["source"] or a["family"] != r["family"] or a["selected_spans"] != r["spans"]:
            raise ValueError("source, family or span mismatch")
        text = r["text"]
        parts = text.split("\n\n")
        digest = sha(text.encode())
        if digest != r["text_sha256"] or digest != a["selected_text_sha256"]:
            raise ValueError("record text hash mismatch")
        if len(text) != r["core_characters"] or len(text) != a["selected_characters"]:
            raise ValueError("record character mismatch")
        if len(parts) != len(r["spans"]) or len(parts) != len(a["keep_span_indices"]):
            raise ValueError("paragraph count mismatch")
        for p, span in zip(parts, r["spans"], strict=True):
            if sha(p.encode()) != span["text_sha256"]:
                raise ValueError("paragraph text hash mismatch")
        tokens = len(encode(text)) if encode is not None else None
        if tokens is not None and r["core_tokens"] is not None and tokens != r["core_tokens"]:
            raise ValueError("unchanged record token count mismatch")
        receipts.append({"id": r["id"], "blob_sha": r["source"]["blob_sha"], "text_sha256": digest,
                         "characters": len(text), "paragraphs": len(parts), "tokens": tokens,
                         "training_admission": False})
    if len(prose) != summary["excerpt_review_records"] or len(ledger) != summary["input_records"]:
        raise ValueError("manifest count mismatch")
    chars = sum(r["characters"] for r in receipts)
    paragraphs = sum(r["paragraphs"] for r in receipts)
    if chars != summary["excerpt_review_characters"] or paragraphs != summary["excerpt_review_paragraphs"]:
        raise ValueError("manifest character or paragraph count mismatch")
    return {"schema": "mlrt08-excerpt-token-receipt-v1", "records": len(prose),
            "held_records": len(ledger) - len(prose), "characters": chars, "paragraphs": paragraphs,
            "source_shard_sha256": sha(prose_raw), "editorial_ledger_sha256": sha(ledger_raw),
            "core_tokens": sum(r["tokens"] for r in receipts) if encode is not None else None,
            "tokenizer_revision": PIN if encode is not None else None,
            "tokenizer_sha256": TOKENIZER_SHA if encode is not None else None,
            "tokenizers_version": TOKENIZERS_VERSION if encode is not None else None,
            "format": "each record independently; no special tokens, padding, truncation or packing",
            "training_approved_tokens": 0, "training_admission": False, "record_receipts": receipts}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HERE)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--validate-only", action="store_true")
    args = p.parse_args()
    encode = None
    if not args.validate_only:
        if args.tokenizer is None or args.out is None:
            p.error("--tokenizer and --out required for exact count")
        if sha(args.tokenizer.read_bytes()) != TOKENIZER_SHA:
            raise ValueError("tokenizer identity mismatch")
        import tokenizers
        if tokenizers.__version__ != TOKENIZERS_VERSION:
            raise ValueError("tokenizers version mismatch")
        tok = tokenizers.Tokenizer.from_file(str(args.tokenizer))
        tok.no_padding()
        tok.no_truncation()

        def encode(text):
            return tok.encode(text, add_special_tokens=False).ids
    receipt = count(args.root, encode)
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(receipt, f, indent=2)
            f.write("\n")
    print(json.dumps({k: v for k, v in receipt.items() if k != "record_receipts"}, sort_keys=True))


if __name__ == "__main__":
    main()
