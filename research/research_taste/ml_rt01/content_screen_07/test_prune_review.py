#!/usr/bin/env python3
"""Offline fixture for review-candidate extraction; no real tokenizer or network."""
import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import types
from pathlib import Path

spec = importlib.util.spec_from_file_location("prune", Path(__file__).with_name("prune_review.py"))
prune = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prune)

GOOD = ("The experimental evidence supports the calibrated baseline within the stated observation regime. "
        "The independent comparison identifies a causal limitation and motivates a different measurement design. "
        "The intervention should be repeated on fresh independently sampled models.")
OTHER = ("The theoretical proof establishes a bound under fixed transition assumptions. "
         "The counterexample identifies an observable failure of the proposed mechanism, "
         "so a new causal experiment must measure the change. "
         "The exact mathematical assumptions define the scope of this result.")
REPO = "MoralityLabAI/BPD"
COMMIT = "a" * 40


def dump(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")


def dump_rows(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def fixture(root):
    manifest = root / "manifest.json"
    token_path = root / "tokenizer.json"
    token_path.write_bytes(b"mock tokenizer identity")
    documents = {
        "a.md": ("# Results\n\n" + GOOD + "\n").encode(),
        "b.md": ("# Discussion\n\n" + GOOD + "\n").encode(),
        "c.md": ("# Results\n\n" + OTHER + "\n").encode(),
        "d.md": ("# Results\n\n" + OTHER + "\n\nThe answer key follows.\n").encode(),
        "e.md": ("# Results\n\n" + OTHER + "\n\nAn extra sentence.\n").encode(),
        "f.md": ("# Results\n\n" + OTHER + "\n\nProtected notes.\n").encode(),
    }
    receipts = []
    for name, raw in documents.items():
        receipts.append({"repository": REPO, "source_commit": COMMIT, "path": name,
                         "blob_sha": prune.git_blob(raw), "bytes": len(raw),
                         "raw_sha256": prune.sha(raw), "status": "verified_review_required",
                         "source_verified": True, "protected_scope_terms": name == "f.md",
                         "raw_review_tokens": len(raw.split()), "training_admission": False})
    manifest_obj = {"active_review_shards": [], "staged_text_records_total": 0}
    dump(manifest, manifest_obj)
    receipt_file = root / "receipts.jsonl"
    dump_rows(receipt_file, receipts)

    hosted = types.ModuleType("hosted_screen")
    hosted.load_manifest = lambda _: (manifest_obj, {REPO: ("MIT", "b" * 40)}, receipts)
    hosted.raw_url = lambda repo, commit, path: path
    hosted.download = lambda url, limit: documents[url] if url != "e.md" else b"wrong bytes"
    gate = types.ModuleType("bulk_screen")
    gate.inspect_content = lambda raw, lic: ("verified_review_required", {"protected_scope_terms": False})
    frozen = types.ModuleType("count_review_tokens")
    frozen.sha = prune.sha
    frozen.TOKENIZER_SHA = prune.sha(token_path.read_bytes())
    frozen.TOKENIZERS_VERSION = "fixture"
    frozen.PIN = "fixture"
    tok = types.ModuleType("tokenizers")
    tok.__version__ = "fixture"

    class MockTokenizer:
        @classmethod
        def from_file(cls, path):
            return cls()

        def no_padding(self):
            pass

        def no_truncation(self):
            pass

        def encode(self, text, add_special_tokens=False):
            return types.SimpleNamespace(ids=text.split())

    tok.Tokenizer = MockTokenizer
    sys.modules.update(hosted_screen=hosted, bulk_screen=gate, count_review_tokens=frozen, tokenizers=tok)
    for n, emit in enumerate((False, True)):
        output = root / f"out{n}"
        with contextlib.redirect_stdout(io.StringIO()):
            prune.run(manifest, receipt_file, output, token_path, 2, emit)
        report = json.loads((output / "summary.json").read_text())
        candidates = prune.rows(output / "review_candidates.jsonl")
        assert report["attempted_documents"] == 5
        assert report["review_records"] == 2
        assert report["review_paragraphs"] == 2
        assert report["document_outcomes"] == {"review_candidate": 2, "lexical_duplicate_hold": 1,
                                               "document_scope_hold": 1, "source_read_or_integrity_hold": 1}
        assert report["triage_counts"]["protected_scope_hold"] == 1
        assert all(r["training_admission"] is False and ("text" in r) == emit for r in candidates)
        assert report["review_tokens"] == len(GOOD.split()) + len(OTHER.split())
        if emit:
            assert {r["text"] for r in candidates} == {GOOD, OTHER}
        try:
            prune.run(manifest, receipt_file, output, token_path, 2, emit)
        except FileExistsError:
            pass
        else:
            raise AssertionError("overwrote existing output")
    bad = [dict(r) for r in receipts]
    bad[0]["path"] = "wrong.md"
    dump_rows(receipt_file, bad)
    try:
        prune.run(manifest, receipt_file, root / "bad", token_path, 2)
    except ValueError as e:
        assert "provenance" in str(e)
    else:
        raise AssertionError("accepted mismatching receipt")


if __name__ == "__main__":
    prune.self_test()
    with tempfile.TemporaryDirectory() as tmp:
        fixture(Path(tmp))
    print("MLRT07 end-to-end offline fixture PASS (mock HTTP, gate, and tokenizer; no real source or model)")
