#!/usr/bin/env python3
"""Local CPU-only RT-02 admission preflight.

Requires frozen tokenizer, stage receipts, local source-bound approvals,
reference corpus and sealed evaluation manifests. Outputs candidate views and
accounting into a NEW directory; never uploads or changes trainer schedules.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from datagoblin.research_taste.gates import scan_and_redact_text, matches_eval_benchmark
from datagoblin.research_taste.rt02 import (
    admission_error, bound_receipt, canonical, decision_error, decision_windows,
    passage_keys, raw_windows,
)
from datagoblin.research_taste.schema import EXPECTED_TOKENIZER_SHA256, EXPECTED_TOKENIZER_VOCAB


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verified(path, digest):
    if file_hash(path) != digest:
        raise ValueError("digest mismatch: " + path.name)
    return path


def jsonl(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def keyed(path, key):
    result = {}
    for item in jsonl(path):
        k = item[key]
        if k in result:
            raise ValueError("duplicate sidecar key")
        result[k] = item
    return result


def rows(path):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
            yield from batch.to_pylist()
    elif path.suffix == ".jsonl":
        yield from jsonl(path)
    else:
        raise ValueError("reference must be parquet or JSONL")


class PassageIndex:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE keys (hash TEXT PRIMARY KEY, owner TEXT NOT NULL)")
    def overlaps(self, keys):
        for k in keys:
            if self.db.execute("SELECT 1 FROM keys WHERE hash=?", (k,)).fetchone():
                return True
        return False
    def add(self, keys, owner):
        self.db.executemany("INSERT OR IGNORE INTO keys VALUES (?,?)", ((k, owner) for k in keys))
    def close(self):
        self.db.commit()
        self.db.close()


def clean_text(text):
    if not isinstance(text, str) or not text.strip():
        return False
    scan = scan_and_redact_text(text)
    return scan.ok and scan.cleaned_text == text and not matches_eval_benchmark(text)


def window_record(row, arm, seq, ids, first_target):
    return {
        "root": row["canonical_root"], "component": row["component_id"],
        "episode_id": row["episode_id"], "arm": arm, "window": seq,
        "parent_lane": row["parent_lane"], "input_ids": ids,
        "labels": [-100] * first_target + ids[first_target:],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--approvals", type=Path, required=True, help="local independently stewarded JSONL keyed by episode_id")
    p.add_argument("--decisions", type=Path, required=True, help="local source-event decision JSONL keyed by episode_id; may be empty")
    p.add_argument("--references", type=Path, required=True, help="JSON manifest of local prior and held-out reference files")
    p.add_argument("--prior-exposure", type=Path, required=True, help="JSONL actual prior exposure ledger, explicitly empty if none")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise ValueError("output must be new")
    from tokenizers import Tokenizer
    verified(args.tokenizer, EXPECTED_TOKENIZER_SHA256)
    tok = Tokenizer.from_file(str(args.tokenizer))
    if tok.get_vocab_size() != EXPECTED_TOKENIZER_VOCAB:
        raise ValueError("tokenizer vocabulary mismatch")
    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids

    stage = args.stage
    manifest = json.loads((stage / "accepted_manifest.json").read_text())
    if manifest.get("schema") != "dg-research-taste-accepted-manifest-v1":
        raise ValueError("wrong stage schema")
    custody_path = verified(stage / "root_custody.jsonl",
                            manifest["receipts"]["root_custody.jsonl"]["sha256"])
    custody = keyed(custody_path, "episode_id")
    root_splits = {}
    component_splits = {}
    for r in custody.values():
        for key, seen in (("canonical_root", root_splits), ("component_id", component_splits)):
            k = r[key]
            if not k or (k in seen and seen[k] != r["assigned_split"]):
                raise ValueError("custody conflict")
            seen[k] = r["assigned_split"]

    approvals = keyed(args.approvals, "episode_id")
    decisions = keyed(args.decisions, "episode_id")
    prior = keyed(args.prior_exposure, "canonical_root")
    prior_components = {r["component_id"] for r in prior.values()}
    if "" in prior_components or None in prior_components:
        raise ValueError("prior exposure lacks component")
    ref_manifest = json.loads(args.references.read_text())
    entries = ref_manifest["files"]
    kinds = {x["kind"] for x in entries}
    if not {"prior_corpus", "sealed_eval", "stage_test"} <= kinds:
        raise ValueError("missing reference class")
    reference_roots = set()
    reference_components = set()
    expected_test = {r["canonical_root"] for r in custody.values() if r["assigned_split"] in {"test", "official_test"}}
    seen_test = set()
    reasons = Counter()
    counts = Counter()
    arm_totals: dict[str, Counter] = {}
    parent_totals: dict[str, Counter] = {}
    raw_matched_roots = 0
    train_roots_seen = set()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="rt02-", dir=args.out.parent) as tmp:
        temp = Path(tmp)
        index = PassageIndex(temp / "passages.sqlite")
        for entry in entries:
            path = Path(entry["path"])
            if not path.is_absolute():
                path = args.references.parent / path
            if entry["kind"] == "stage_test" and entry["sha256"] != manifest["jsonl_exports"]["restricted_test.jsonl"]["sha256"]:
                raise ValueError("stage test digest differs from original custody receipt")
            for r in rows(verified(path, entry["sha256"])):
                if not isinstance(r.get("text"), str) or not r["text"].strip():
                    raise ValueError("missing reference text")
                identity = r.get("identity") or {}
                root = r.get("canonical_root") or identity.get("canonical_root")
                comp = r.get("component_id") or identity.get("component_id")
                if root:
                    reference_roots.add(root)
                if comp:
                    reference_components.add(comp)
                if entry["kind"] == "stage_test":
                    if not root or root not in expected_test:
                        raise ValueError("invalid test reference root")
                    c = custody[r["episode_id"]]
                    if c["canonical_root"] != root or c["component_id"] != comp or c["content_sha256"] != (r.get("content_sha256") or identity.get("content_sha256")):
                        raise ValueError("test reference custody mismatch")
                    seen_test.add(root)
                index.add(passage_keys(r["text"]), "reference")
                counts["reference_rows"] += 1
        if seen_test != expected_test:
            raise ValueError("incomplete stage test coverage")

        shard_paths = []
        for shard in manifest["shards"]:
            if shard["split"] not in ("train", "dev"):
                continue
            name = Path(shard["file"])
            if name.is_absolute() or ".." in name.parts:
                raise ValueError("unsafe shard path")
            path = verified(stage / name, shard["sha256"])
            if shard["split"] == "dev":
                for r in rows(path):
                    c = custody[r["episode_id"]]
                    if any(r[k] != c[k] for k in ("assigned_split", "canonical_root", "component_id", "content_sha256")) or r["assigned_split"] != "dev":
                        raise ValueError("dev shard custody mismatch")
                    index.add(passage_keys(r["text"]), "dev")
                    reference_roots.add(r["canonical_root"])
                    reference_components.add(r["component_id"])
                    counts["dev_reference_rows"] += 1
            else:
                shard_paths.append(path)
        if not shard_paths:
            raise ValueError("no train shards")
        arms = ("raw_2048", "matched_raw_2048", "compact_512_full", "compact_2048_full",
                "decision_512_masked", "decision_2048_masked")
        handles = {a: (temp / (a + ".jsonl")).open("w", encoding="utf-8") for a in arms}
        ledger = (temp / "candidate_roots.jsonl").open("w", encoding="utf-8")
        try:
            def emit(row, arm, seq, ids, first):
                handles[arm].write(canonical(window_record(row, arm, seq, ids, first)) + "\n")
                sums = arm_totals.setdefault(arm, Counter())
                sums.update({"windows": 1, "processed_positions": len(ids), "loss_bearing_positions": len(ids)-first})
                parent_totals.setdefault(arm, Counter())[row["parent_lane"]] += len(ids)

            for path in shard_paths:
                for row in rows(path):
                    counts["stage_train_rows"] += 1
                    root, comp = row["canonical_root"], row["component_id"]
                    c = custody[row["episode_id"]]
                    if any(row[k] != c[k] for k in ("assigned_split", "canonical_root", "component_id", "content_sha256")) or row["assigned_split"] != "train":
                        raise ValueError("train shard custody mismatch")
                    if root in train_roots_seen:
                        raise ValueError("duplicate staged root")
                    train_roots_seen.add(root)
                    if root in prior or comp in prior_components:
                        reasons["prior_exposure"] += 1
                        continue
                    approval = approvals.get(row["episode_id"])
                    error = admission_error(row, approval)
                    if error:
                        reasons[error] += 1
                        continue
                    if not clean_text(row["text"]):
                        reasons["etiquette_or_benchmark_marker"] += 1
                        continue
                    keys = passage_keys(row["text"])
                    if root in reference_roots or comp in reference_components or index.overlaps(keys):
                        reasons["reference_or_passage_overlap"] += 1
                        continue
                    ids = encode(row["text"])
                    if len(ids) < 2:
                        reasons["too_short"] += 1
                        continue
                    # Stage identity is independent of token counts; remeasure exact serialized text.
                    counts["candidate_unique_source_tokens"] += len(ids)
                    counts["candidate_roots"] += 1
                    for j, (part, first) in enumerate(raw_windows(ids)):
                        emit(row, "raw_2048", j, part, first)
                    ledger.write(canonical({"canonical_root": root, "component_id": comp,
                                            "episode_binding": bound_receipt(row),
                                            "source_tokens": len(ids), "parent_lane": row["parent_lane"]}) + "\n")
                    d = decisions.get(row["episode_id"])
                    if d is None:
                        reasons["missing_decision_sidecar"] += 1
                        index.add(keys, "accepted")
                        continue
                    error = decision_error(row, d, approval)
                    if error or not clean_text(d["context"]) or not clean_text(d["target"]):
                        reasons[error or "decision_etiquette"] += 1
                        index.add(keys, "accepted")
                        continue
                    dkeys = passage_keys(d["context"]) | passage_keys(d["target"])
                    if index.overlaps(dkeys):
                        reasons["decision_reference_overlap"] += 1
                        index.add(keys, "accepted")
                        continue
                    try:
                        views = decision_windows(encode(d["context"]), encode(d["target"]),
                                                 encode("\n\nDecision target:\n"))
                    except ValueError:
                        reasons["decision_overlength_or_empty"] += 1
                        index.add(keys, "accepted")
                        continue
                    raw_matched_roots += 1
                    for j, (part, first) in enumerate(raw_windows(ids)):
                        emit(row, "matched_raw_2048", j, part, first)
                    for cap, (part, first) in views.items():
                        emit(row, f"compact_{cap}_full", 0, part, 1)
                        emit(row, f"decision_{cap}_masked", 0, part, first)
                    index.add(keys | dkeys, "accepted")
            if train_roots_seen != {r["canonical_root"] for r in custody.values() if r["assigned_split"] == "train"}:
                raise ValueError("incomplete train shard coverage")
        finally:
            for f in handles.values():
                f.close()
            ledger.close()
            index.close()
        (temp / "passages.sqlite").unlink()
        receipt = {
            "status": "candidate_preflight_pending_independent_release",
            "training_ready": False, "admitted_processed_positions": 0,
            "stage_manifest_sha256": file_hash(stage / "accepted_manifest.json"),
            "tokenizer_sha256": EXPECTED_TOKENIZER_SHA256,
            "approval_file_sha256": file_hash(args.approvals),
            "decision_file_sha256": file_hash(args.decisions),
            "reference_manifest_sha256": file_hash(args.references),
            "prior_exposure_sha256": file_hash(args.prior_exposure),
            "counts": dict(counts), "exclusions": dict(reasons), "matched_roots": raw_matched_roots,
            "arms": {a: dict(v) for a, v in arm_totals.items()},
            "parent_lane_debits_if_selected": {a: dict(v) for a, v in parent_totals.items()},
            "arms_are_alternatives": True,
            "reference_audit": "sampled exact passage fingerprints, not semantic or exhaustive",
            "payloads": {f.name: file_hash(f) for f in temp.glob("*.jsonl")},
        }
        (temp / "rt02_preflight.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        # Atomic destination on same filesystem; temporary context does not remove moved directory.
        temp.rename(args.out)
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
