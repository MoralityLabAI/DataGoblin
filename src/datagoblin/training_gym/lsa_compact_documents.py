"""Lossless grouped document view of the quality-pruned LSA training roots."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from . import lsa_candidate_prune as prune
from . import lsa_candidate_release as c
from . import lsa_research_corpus as v1

SCHEMA = "dg.lsa_grouped_documents.v1"
MAX_DOCUMENT_TOKENS = 2046
MAX_ROOTS_PER_DOCUMENT = 8
GROUP_INSTRUCTION = "\n\nSolve each independent problem using the task definition above. Each explanation and answer applies to its own problem.\n"


def prefix_for(row):
    prefix, sep, payload = row["prompt"].partition("\nInputs: ")
    c.require(bool(sep) and payload == v1.canonical(row["payload"]), "prompt/payload mismatch")
    return prefix


def token_count(tokenizer, text):
    return len(tokenizer.encode(text, add_special_tokens=False).ids)


def render(pairs):
    c.require(bool(pairs), "empty document")
    first, _ = pairs[0]
    family = first["family"]
    prefix = prefix_for(first)
    parts = [prefix + GROUP_INSTRUCTION]
    offset = len(parts[0])
    spans = []
    for row, label in pairs:
        c.require(row["split"] == "train" and row["family"] == family, "mixed family or split")
        c.require(prefix_for(row) == prefix and row["id"] == label["id"], "incompatible contract")
        prompt = "\nProblem:\n" + v1.canonical(row["payload"]) + "\n"
        target = "Explanation:\n" + label["explanation"] + "\nAnswer:\n" + v1.canonical(label["answer"]) + "\n"
        spans.append({"root": row["id"], "input_start": offset,
                      "input_end": offset + len(prompt),
                      "target_start": offset + len(prompt),
                      "target_end": offset + len(prompt) + len(target)})
        parts.extend((prompt, target))
        offset += len(prompt) + len(target)
    return "".join(parts), spans


def document(pairs, tokenizer, source_pin):
    text, spans = render(pairs)
    roots = [span["root"] for span in spans]
    count = token_count(tokenizer, text)
    c.require(0 < count <= MAX_DOCUMENT_TOKENS, "document exceeds token limit")
    c.require(0 < len(roots) <= MAX_ROOTS_PER_DOCUMENT, "root count")
    return {"schema": SCHEMA, "document_id": v1.sha([SCHEMA, source_pin, roots, text]),
            "source_manifest_sha256": source_pin, "split": "train",
            "family": pairs[0][0]["family"], "roots": roots, "text": text,
            "character_spans": spans, "tokens": count, **c.CUSTODY}


def grouped(pairs, tokenizer, source_pin):
    """Deterministic hash order within family; greedy grouping by exact tokens."""
    families = defaultdict(list)
    seen = set()
    for row, label in pairs:
        c.validate_pair(row, label)
        c.require(row["split"] == "train" and row["id"] not in seen, "nontrain or repeated root")
        seen.add(row["id"])
        families[row["family"]].append((row, label))
    docs = []
    for family, rows in sorted(families.items()):
        rows.sort(key=lambda pair: v1.sha(["lsa-group-v1", pair[0]["id"]]))
        current = []
        for pair in rows:
            candidate = current + [pair]
            fits = (len(candidate) <= MAX_ROOTS_PER_DOCUMENT and
                    token_count(tokenizer, render(candidate)[0]) <= MAX_DOCUMENT_TOKENS)
            if not fits:
                c.require(bool(current), f"single root exceeds context: {family}")
                docs.append(document(current, tokenizer, source_pin))
                current = [pair]
            else:
                current = candidate
        if current:
            docs.append(document(current, tokenizer, source_pin))
    docs.sort(key=lambda doc: v1.sha(["lsa-document-order-v1", doc["document_id"]]))
    return docs


def stats(docs, source):
    families = {}
    for doc in docs:
        f = doc["family"]
        entry = families.setdefault(f, {"documents": 0, "roots": 0, "grouped_tokens": 0,
                                        "maximum_document_tokens": 0})
        entry["documents"] += 1
        entry["roots"] += len(doc["roots"])
        entry["grouped_tokens"] += doc["tokens"]
        entry["maximum_document_tokens"] = max(entry["maximum_document_tokens"], doc["tokens"])
    for f, data in source["train_families"].items():
        entry = families.setdefault(f, {"documents": 0, "roots": 0, "grouped_tokens": 0,
                                        "maximum_document_tokens": 0})
        c.require(entry["roots"] == data["records"], "family root mismatch")
        entry["original_tokens"] = data["tokens"]
        entry["token_difference"] = data["tokens"] - entry["grouped_tokens"]
    return families


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build(pruned, out, tokenizer):
    pruned, out = Path(pruned), Path(out)
    source = json.loads((pruned/"manifest.json").read_text(encoding="utf-8"))
    c.require(source["schema"] == "dg.lsa_pruned_candidate.v1", "source schema")
    c.require(c.hashes(pruned/"train") == source["files"]["train"], "source file mismatch")
    pin = v1.sha(source)
    docs = grouped(c.pairs(pruned, "train"), tokenizer, pin)
    families = stats(docs, source)
    out.mkdir(parents=True, exist_ok=False)
    path = out/"train_documents.jsonl"
    with path.open("x", encoding="utf-8", newline="\n") as f:
        for doc in docs:
            f.write(v1.canonical(doc)+"\n")
    report = {"schema": SCHEMA, "source_manifest_sha256": pin,
              "tokenizer_sha256": v1.TOKENIZER_SHA256, "vocab": v1.TOKENIZER_VOCAB,
              "maximum_document_tokens": MAX_DOCUMENT_TOKENS,
              "maximum_roots_per_document": MAX_ROOTS_PER_DOCUMENT,
              "original_train_tokens": source["train_tokens"],
              "grouped_train_tokens": sum(d["tokens"] for d in docs),
              "train_roots": sum(len(d["roots"]) for d in docs),
              "documents": len(docs), "families": families,
              "train_documents_sha256": file_hash(path), "bytes": path.stat().st_size,
              "view_policy": "replacement_for_ungrouped_train_view_never_combine",
              "token_scope": "exact document encoding without padding or special tokens",
              "span_scope": "Python Unicode character indices; not token-level loss masks",
              **c.CUSTODY}
    report["token_difference"] = report["original_train_tokens"] - report["grouped_train_tokens"]
    (out/"manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    return report


def verify(pruned, out, tokenizer):
    pruned, out = Path(pruned), Path(out)
    source = json.loads((pruned/"manifest.json").read_text(encoding="utf-8"))
    report = json.loads((out/"manifest.json").read_text(encoding="utf-8"))
    pin = v1.sha(source)
    c.require(pin == report["source_manifest_sha256"], "source manifest pin")
    c.require(c.hashes(pruned/"train") == source["files"]["train"], "source file mismatch")
    path = out/"train_documents.jsonl"
    c.require(file_hash(path) == report["train_documents_sha256"] and
              path.stat().st_size == report["bytes"], "document file mismatch")
    original = {}
    original_count = 0
    for row, label in c.pairs(pruned, "train"):
        c.validate_pair(row, label)
        c.require(row["id"] not in original and row["split"] == "train", "source lineage")
        original[row["id"]] = (row, label)
        original_count += c.token_count(tokenizer, row, label)
    c.require(original_count == source["train_tokens"] == report["original_train_tokens"], "source token total")
    expected = grouped(original.values(), tokenizer, pin)
    actual = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    c.require(actual == expected, "grouped document replay mismatch")
    roots = [root for doc in actual for root in doc["roots"]]
    c.require(len(roots) == len(set(roots)) == len(original) == report["train_roots"], "root count")
    c.require(set(roots) == set(original), "root coverage")
    c.require(stats(actual, source) == report["families"], "family ledger mismatch")
    count = sum(d["tokens"] for d in actual)
    c.require(count == report["grouped_train_tokens"] and len(actual) == report["documents"], "document totals")
    c.require(report["token_difference"] == original_count-count, "token difference")
    c.require(report["teacher_data_included"] is False and
              report["training_admission"] == "pending_independent_review", "custody")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original", required=True)
    p.add_argument("--pruned", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tokenizer-path", required=True)
    p.add_argument("--verify-only", action="store_true")
    a = p.parse_args()
    tokenizer = v1.load_tokenizer(a.tokenizer_path)
    # Require the pruned source to be independently replay-verified against
    # the original release, including preserved heldout hashes.
    prune.verify(a.original, a.pruned, tokenizer)
    if not a.verify_only:
        build(a.pruned, a.out, tokenizer)
    print(json.dumps(verify(a.pruned, a.out, tokenizer), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
