"""Audit and stage original checked-v2 data from Git-resident shards.

Independently regenerate original solutions, preserve the generating commit
and digest, verify all counts, and measure candidate-only diversity against
the earlier procedural payload and new candidate documents. This cannot
stand in for private historical or sealed-evaluation custody.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from audit_wholesale_sources import digest
from collect_candidates import PartWriter
from dedup import window_keys
from generate_checked_v2 import FAMILIES, NAMESPACE, SEED, TOKENIZER_SHA, instance, sha
from harvest_public_code import tokenizer
from replay_remaining_lanes import synthetic_rows
from stage_first_tranche import review_path, validate_parts

HERE = Path(__file__).resolve().parent
PAYLOAD = HERE / "checked-v2-payload"
PIN = json.loads((HERE / "checked-v2-reproduction-pin.json").read_text())
SUMMARY = json.loads((PAYLOAD / "SUMMARY.json").read_text())
PRIOR_THRESHOLD = 0.20
CROSS_THRESHOLD = 0.50


def jsonbytes(obj):
    return (json.dumps(obj, sort_keys=True, indent=2) + "\n").encode()


def restore_family(family, scratch):
    base = PAYLOAD / family
    manifest = json.loads((base / "SHARDS.json").read_text())
    if (manifest["family"] != family or manifest["lane"] != FAMILIES[family][0]
            or manifest["namespace"] != NAMESPACE or manifest["generator_sha256"] != PIN["generator_sha256"]
            or manifest["tokenizer_sha256"] != TOKENIZER_SHA or manifest["admitted_positions"] != 0):
        raise ValueError("source manifest binding mismatch")
    path = scratch / (family + ".jsonl.gz")
    with path.open("wb") as out:
        for i, part in enumerate(manifest["parts"]):
            if part["path"] != f"rows.jsonl.gz.part-{i:03d}":
                raise ValueError("unexpected shard path")
            p = base / part["path"]
            if p.stat().st_size != part["bytes"] or digest(p) != part["sha256"]:
                raise ValueError("shard integrity failure")
            out.write(p.read_bytes())
    if path.stat().st_size != manifest["compressed_bytes"] or digest(path) != manifest["compressed_sha256"]:
        raise ValueError("combined payload digest failure")
    return path, manifest


def prior_keys(indexes, tok):
    roots, hashes, windows = set(), set(), set()
    counts = Counter()
    for row, n in synthetic_rows(indexes):
        ids = np.asarray(tok.encode(row["text"], add_special_tokens=False).ids, dtype=np.uint32)
        if len(ids) != n:
            raise ValueError("prior procedural token count mismatch")
        roots.add(row["root"])
        hashes.add(hashlib.sha256(ids.tobytes()).hexdigest())
        windows.update(int(x) for x in window_keys(ids))
        counts["rows"] += 1
        counts["positions"] += n
    if counts["positions"] != 4_997_421 or counts["rows"] != 21_513:
        raise ValueError("incomplete earlier procedural payload")
    return roots, hashes, windows, dict(counts)


def validate_row(row, family, tok):
    family_id = list(FAMILIES).index(family)
    label, seq = row["source_path"].split("/")
    seed = SEED + family_id * 10_000_000 + int(seq)
    root, text, proof, lane = instance(family, seed)
    if (label != family or row["generator_seed"] != seed or root != row["root"]
            or root != row["canonical_root"] or root != row["doc_id"] or text != row["text"]
            or sha(text) != row["source_sha256"] or proof != row["verification_receipt_sha256"]
            or lane != row["lane"] or row["family"] != family or row["source_revision"] != PIN["generator_sha256"]
            or row["generator_namespace"] != NAMESPACE or row["rights"] != "original_generated_synthetic"
            or row["rights_status"] != "pending_intake_review" or row["custody"] != "candidate"
            or row["verification"] != "dual_exact_check"):
        raise ValueError("original generation identity mismatch")
    ids = np.asarray(tok.encode(text, add_special_tokens=False).ids, dtype=np.uint32)
    if len(ids) != row["frozen_tokenizer_positions"]:
        raise ValueError("original token count mismatch")
    return ids


def difficulty(row):
    answer = json.loads(row["text"].rsplit("\nAnswer: ", 1)[1])
    family = row["family"]
    if family == "dfa_equivalence":
        witness = answer["shortest_lexicographic_witness"]
        if witness == "":
            return "empty_word_witness"
        return "equivalent" if witness is None else f"witness_length_{len(witness)}"
    if family == "generalized_crt":
        return "consistent" if answer["consistent"] else "inconsistent"
    if family == "hidden_markov_exact":
        return "exact_posterior"
    if family == "directed_flow_cut":
        return "flow_positive" if answer["max_flow"] else "flow_zero"
    return f"trajectory_length_{len(answer['trajectory'])}"


def disposition(row, ids, old_roots, old_hashes, old_windows, new_roots, new_hashes, new_windows):
    key = hashlib.sha256(ids.tobytes()).hexdigest()
    root = row["root"]
    keys = {int(x) for x in window_keys(ids)}
    if root in old_roots or key in old_hashes:
        return "prior_candidate_exact", key, keys
    if root in new_roots or key in new_hashes:
        return "new_exact", key, keys
    if keys and len(keys & old_windows) / len(keys) >= PRIOR_THRESHOLD:
        return "prior_candidate_overlap", key, keys
    if keys and len(keys & new_windows) / len(keys) >= CROSS_THRESHOLD:
        return "new_overlap", key, keys
    return "selected", key, keys


def audit(indexes, work, approve):
    work.mkdir(parents=True, exist_ok=True)
    tok = tokenizer()
    old_roots, old_hashes, old_windows, prior = prior_keys(indexes, tok)
    roots, hashes, windows, all_roots = set(), set(), set(), set()
    reports, totals = [], Counter()
    bindings = {}
    with tempfile.TemporaryDirectory(prefix=".checked-v2-", dir=work) as td:
        scratch = Path(td)
        selected_dir = scratch / "selected"
        selected_dir.mkdir()
        # Global deterministic family order; compare against every surviving
        # previously selected candidate rather than just matching family.
        writers = {lane: PartWriter(selected_dir / lane) for lane in sorted({x[0] for x in FAMILIES.values()})}
        for family in FAMILIES:
            path, manifest = restore_family(family, scratch)
            bindings[family] = digest(PAYLOAD / family / "SHARDS.json")
            counts, buckets, selected_buckets = Counter(), Counter(), Counter()
            with gzip.open(path, "rt", encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    ids = validate_row(row, family, tok)
                    n = len(ids)
                    if row["root"] in all_roots:
                        raise ValueError("duplicate original generation root")
                    all_roots.add(row["root"])
                    counts["scanned_rows"] += 1
                    counts["scanned_positions"] += n
                    bucket = difficulty(row)
                    buckets[bucket] += 1
                    # Screen degenerate immediate DFA disagreements. Preserve
                    # their measured counts rather than pretending all are hard.
                    if bucket == "empty_word_witness":
                        counts["trivial_rows"] += 1
                        counts["trivial_positions"] += n
                        continue
                    reason, key, keys = disposition(
                        row, ids, old_roots, old_hashes, old_windows, roots, hashes, windows,
                    )
                    counts[reason + "_rows"] += 1
                    counts[reason + "_positions"] += n
                    if reason != "selected":
                        continue
                    roots.add(row["root"])
                    hashes.add(key)
                    windows.update(keys)
                    selected_buckets[bucket] += 1
                    writers[row["lane"]].write(row)
            if (counts["scanned_rows"] != manifest["unique_roots"]
                    or counts["scanned_positions"] != manifest["counts"]["positions"]):
                raise ValueError("family accounting mismatch")
            reports.append({"family": family, "lane": manifest["lane"], "counts": dict(counts),
                            "difficulty_rows": dict(buckets), "selected_difficulty_rows": dict(selected_buckets)})
            totals.update(counts)
        for writer in writers.values():
            writer.close()
        if totals["scanned_positions"] != PIN["candidate_positions"] or len(all_roots) != PIN["unique_roots"]:
            raise ValueError("full pilot accounting mismatch")
        by_lane = Counter()
        for report in reports:
            by_lane[report["lane"]] += report["counts"].get("selected_positions", 0)
        result = {
            "schema": "aleph.checked-v2.diversity-audit.v1", "generator_pin": PIN,
            "prior_procedural": prior, "input_manifests": bindings, "families": reports,
            "counts": dict(totals), "selected_positions_by_lane": dict(by_lane),
            "cross_root_overlap_threshold": CROSS_THRESHOLD, "prior_candidate_overlap_threshold": PRIOR_THRESHOLD,
            "admitted_positions": 0, "training_ready": False,
            "boundary": "Candidate-only novelty screen against one prior synthetic dataset; "
                        "private history/eval pending.",
        }
        # Install complete replay only after regeneration and quality checks.
        review = {
            "schema": "aleph.original-generated-review.v1", "namespace": NAMESPACE,
            "input_manifests": bindings, "generator_sha256": PIN["generator_sha256"],
            "audit_sha256": hashlib.sha256(jsonbytes(result)).hexdigest(),
            "scope": "Original regenerated selected instances only; caller explicitly opted into candidate promotion.",
        }
        review_file = scratch / "review.json"
        review_file.write_bytes(jsonbytes(review))
        review_sha = digest(review_file)
        if approve:
            review_path(work, review_file, review_sha)
        for lane in writers:
            lane_dir = selected_dir / lane
            rows = sum(x["counts"].get("selected_rows", 0) for x in reports if x["lane"] == lane)
            if not rows:
                raise ValueError("lane has no surviving selected candidates")
            out = scratch / "completed" / lane
            writer = PartWriter(out)
            for part in sorted(lane_dir.glob("part-*.jsonl")):
                marker = json.loads(part.with_name(part.name + ".done").read_text())
                if digest(part) != marker["sha256"]:
                    raise ValueError("temporary candidate checksum mismatch")
                with part.open(encoding="utf-8") as f:
                    for line in f:
                        row = json.loads(line)
                        row.update({
                            "custody": "train" if approve else "candidate",
                            "rights_status": "cleared" if approve else "pending_review",
                            "review_receipt_sha256": review_sha if approve else None,
                        })
                        writer.write(row)
            writer.close()
            complete = {
                "schema": "aleph.checked-v2.stage.v1", "lane": lane,
                "mode": "train_candidate" if approve else "review_candidate",
                "counts": {"rows": rows, "positions": by_lane[lane]},
                "audit_sha256": review["audit_sha256"], "review_receipt_sha256": review_sha if approve else None,
                "admitted_positions": 0, "training_ready": False,
            }
            validate_parts(out, complete)
            (out / "COMPLETE.json").write_bytes(jsonbytes(complete))
            target = work / ("candidates" if approve else "review_candidates") / lane / "checked-v2-diversity"
            if target.exists():
                if digest(target / "COMPLETE.json") != digest(out / "COMPLETE.json"):
                    raise FileExistsError("existing complete stage differs")
                validate_parts(target, complete)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                os.rename(out, target)
        (work / "CHECKED_V2_DIVERSITY.json").write_bytes(jsonbytes(result))
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--indexes", required=True, type=Path)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--approve-original-generated", action="store_true")
    a = p.parse_args()
    audit(a.indexes, a.work, a.approve_original_generated)
