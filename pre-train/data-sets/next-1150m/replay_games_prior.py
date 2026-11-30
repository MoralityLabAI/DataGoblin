"""Shared candidate-only exact and sampled-window exclusions for original synthetic v1-v4."""
from __future__ import annotations

import gzip
import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from audit_checked_v2_diversity import disposition, prior_keys, restore_family
from dedup import window_keys
from generate_checked_v2 import FAMILIES as OLD_FAMILIES

HERE = Path(__file__).resolve().parent


def sha(x):
    return hashlib.sha256(x.encode() if isinstance(x, str) else x).hexdigest()


def need(ok, message):
    if not ok:
        raise ValueError(message)


def synthetic_prior(indexes, tok):
    old_roots, old_hashes, old_windows, prior = prior_keys(indexes, tok)
    v2 = Counter()
    with tempfile.TemporaryDirectory(prefix="aleph-v3-prior-") as td:
        for family in OLD_FAMILIES:
            path, manifest = restore_family(family, Path(td))
            counts = Counter()
            with gzip.open(path, "rt", encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    ids = np.asarray(tok.encode(row["text"], add_special_tokens=False).ids,
                                     dtype=np.uint32)
                    need(len(ids) == row["frozen_tokenizer_positions"], "v2 token mismatch")
                    need(sha(row["text"]) == row["source_sha256"], "v2 source digest mismatch")
                    need(row["root"] not in old_roots, "v2 repeated root")
                    old_roots.add(row["root"])
                    old_hashes.add(sha(ids.tobytes()))
                    old_windows.update(int(x) for x in window_keys(ids))
                    counts["rows"] += 1
                    counts["positions"] += len(ids)
            need(counts["rows"] == manifest["unique_roots"], "v2 row count")
            need(counts["positions"] == manifest["counts"]["positions"], "v2 token count")
            v2.update(counts)
    need(v2["rows"] == 63098 and v2["positions"] == 15997276, "incomplete v2 corpus")
    v3 = Counter()
    v3dir = HERE / "checked-v3-payload"
    summary = json.loads((v3dir / "SUMMARY.json").read_text())
    need(summary["candidate_positions"] == 11997411 and summary["unique_roots"] == 47658,
         "unexpected checked-v3 baseline")
    for report in summary["families"]:
        path = v3dir / report["family"] / "rows.jsonl.gz"
        need(path.stat().st_size == report["compressed_bytes"]
             and sha(path.read_bytes()) == report["compressed_sha256"], "v3 compressed digest mismatch")
        counts = Counter()
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                ids = np.asarray(tok.encode(row["text"], add_special_tokens=False).ids,
                                 dtype=np.uint32)
                need(len(ids) == row["frozen_tokenizer_positions"]
                     and sha(row["text"]) == row["source_sha256"], "v3 text/count mismatch")
                need(row["root"] not in old_roots, "v3 repeated root")
                old_roots.add(row["root"])
                old_hashes.add(sha(ids.tobytes()))
                old_windows.update(int(x) for x in window_keys(ids))
                counts["rows"] += 1
                counts["positions"] += len(ids)
        need(counts["rows"] == report["counts"]["selected_rows"]
             and counts["positions"] == report["counts"]["selected_positions"], "v3 accounting mismatch")
        v3.update(counts)
    need(v3["rows"] == 47658 and v3["positions"] == 11997411, "incomplete v3 corpus")

    v4 = Counter()
    v4dir = HERE / "storyworld-v4-payload"
    summary = json.loads((v4dir / "SUMMARY.json").read_text())
    need(summary["candidate_positions"] == 11999328 and summary["unique_roots"] == 7258,
         "unexpected Storyworld baseline")
    for report in summary["families"]:
        path = v4dir / report["family"] / "rows.jsonl.gz"
        need(path.stat().st_size == report["compressed_bytes"]
             and sha(path.read_bytes()) == report["compressed_sha256"], "v4 compressed digest mismatch")
        counts = Counter()
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                ids = np.asarray(tok.encode(row["text"], add_special_tokens=False).ids,
                                 dtype=np.uint32)
                need(len(ids) == row["frozen_tokenizer_positions"]
                     and sha(row["text"]) == row["source_sha256"], "v4 text/count mismatch")
                need(row["root"] not in old_roots, "v4 repeated root")
                old_roots.add(row["root"])
                old_hashes.add(sha(ids.tobytes()))
                old_windows.update(int(x) for x in window_keys(ids))
                counts["rows"] += 1
                counts["positions"] += len(ids)
        need(counts["rows"] == report["counts"]["selected_rows"]
             and counts["positions"] == report["counts"]["selected_positions"], "v4 accounting mismatch")
        v4.update(counts)
    need(v4["rows"] == 7258 and v4["positions"] == 11999328, "incomplete v4 corpus")
    report = {"v1": prior, "v2": dict(v2), "v3": dict(v3), "v4": dict(v4)}
    return old_roots, old_hashes, old_windows, report


class Screen:
    def __init__(self, prior):
        self.prior = prior
        self.roots, self.hashes, self.windows = set(), set(), set()

    def evaluate(self, root, ids):
        why, key, keys = disposition({"root": root}, ids, *self.prior[:3],
                                     self.roots, self.hashes, self.windows)
        if why == "selected":
            self.roots.add(root)
            self.hashes.add(key)
            self.windows.update(keys)
        return why
