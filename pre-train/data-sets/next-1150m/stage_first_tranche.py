"""Unified candidate bundle verification and fail-closed local staging.

Public artifacts contain source indexes and original generated data only.
Review approvals must be supplied by the corpus owner for external sources.
Stage full replay under a temporary work directory, then atomically install
the completed source directory. No private data is uploaded; no training starts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import replay_public_handoff as public
import replay_remaining_lanes as remaining
from audit_wholesale_sources import digest

HERE = Path(__file__).resolve().parent
LEDGER = json.loads((HERE / "first-tranche-unified-bundle.json").read_text(encoding="utf-8"))
PACKAGES = {p["id"]: p for p in LEDGER["packages"]}
PUBLIC_IDS = tuple(public.PACKAGES)
REMAINING_IDS = (*remaining.PACKAGES, "procedural")


def verify_bundle(root):
    if set(PACKAGES) != set(PUBLIC_IDS) | set(REMAINING_IDS):
        raise ValueError("source registries disagree")
    reports = []
    for name, package in PACKAGES.items():
        path = root / package["artifact"] / package["manifest"]
        if digest(path) != package["manifest_sha256"]:
            raise ValueError("source manifest mismatch: " + name)
        if package.get("evidence"):
            public.checked_manifest(root, package["evidence"])
        if name == "procedural":
            remaining.verify_generated_receipt(path.parent)
        reports.append({
            "id": name, "lane": package["lane"], "manifest_sha256": digest(path),
            "candidate_positions": package["candidate_positions"],
        })
    receipt = {
        "schema": "aleph.first-tranche.verified-bundle.v1",
        "ledger_sha256": digest(HERE / "first-tranche-unified-bundle.json"),
        "packages": reports, "total_candidate_positions": sum(p["candidate_positions"] for p in reports),
        "admitted_positions": 0, "training_ready": False,
    }
    print(json.dumps(receipt), flush=True)
    return receipt


def download(root):
    public.fetch_indexes(root, list(PUBLIC_IDS))
    remaining.download_indexes(root, list(REMAINING_IDS))
    receipt = verify_bundle(root)
    (root / "BUNDLE_VERIFIED.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


def review_path(work, review, expected):
    if digest(review) != expected:
        raise ValueError("review receipt identity mismatch")
    destination = work / "reviews" / (expected + ".json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if digest(destination) != expected:
            raise ValueError("existing review receipt differs")
    else:
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as tmp:
            tmp.write(review.read_bytes())
            temp = Path(tmp.name)
        os.replace(temp, destination)
    return destination


def validate_parts(directory, receipt):
    rows = 0
    parts = sorted(directory.glob("part-*.jsonl"))
    if not parts:
        raise ValueError("no candidate parts")
    if len(parts) != len(list(directory.glob("part-*.jsonl.done"))):
        raise ValueError("orphan part or marker")
    for part in parts:
        info = json.loads(part.with_name(part.name + ".done").read_text())
        if digest(part) != info["sha256"]:
            raise ValueError("part digest mismatch")
        rows += info["records"]
    if rows != receipt["counts"]["rows"]:
        raise ValueError("candidate part counts differ from complete receipt")


def commit_source(stage, work, name, approval, approve_generated):
    candidates = list(stage.glob("candidates/*/*/COMPLETE.json"))
    reviews = list(stage.glob("review_candidates/*/*/COMPLETE.json"))
    if len(candidates) + len(reviews) != 1:
        raise ValueError("expected exactly one completed source")
    path = (candidates + reviews)[0]
    receipt = json.loads(path.read_text())
    package = PACKAGES[name]
    train = bool(approval or approve_generated)
    expected_mode = "train_candidate" if train else "review_candidate"
    expected_dir = "candidates" if train else "review_candidates"
    if (receipt["source"] != name or receipt["mode"] != expected_mode
            or receipt["manifest_sha256"] != package["manifest_sha256"]
            or receipt["counts"]["scanned_positions"] != package["candidate_positions"]
            or not receipt.get("token_counts_rechecked") or receipt.get("max_documents") is not None
            or receipt.get("max_positions") is not None or receipt["admitted_positions"] != 0
            or path.relative_to(stage).parts[0] != expected_dir
            or path.relative_to(stage).parts[1] != package["lane"]):
        raise ValueError("source replay is incomplete or inconsistent")
    validate_parts(path.parent, receipt)
    if train:
        review = approval if approval else stage / "reviews" / "original-procedural.json"
        review_path(work, review, receipt["review_receipt_sha256"])
    dest = work / path.parent.relative_to(stage)
    if dest.exists():
        complete = dest / "COMPLETE.json"
        if not complete.is_file() or digest(complete) != digest(path):
            raise FileExistsError("existing source stage differs: " + str(dest))
        validate_parts(dest, receipt)
        return receipt
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.rename(path.parent, dest)
    return receipt


def existing_source(work, name, approval, approve_generated):
    package = PACKAGES[name]
    train = bool(approval or approve_generated)
    root = work / ("candidates" if train else "review_candidates") / package["lane"]
    for path in sorted(root.glob(name + "-*/COMPLETE.json")):
        receipt = json.loads(path.read_text())
        if (receipt.get("source") != name or receipt.get("manifest_sha256") != package["manifest_sha256"]
                or receipt.get("mode") != ("train_candidate" if train else "review_candidate")
                or receipt.get("counts", {}).get("scanned_positions") != package["candidate_positions"]
                or receipt.get("max_documents") is not None or receipt.get("max_positions") is not None
                or not receipt.get("token_counts_rechecked") or receipt.get("admitted_positions") != 0):
            continue
        if approval and receipt.get("review_receipt_sha256") != digest(approval):
            continue
        if train:
            receipt_sha = receipt["review_receipt_sha256"]
            review = work / "reviews" / (receipt_sha + ".json")
            if not review.is_file() or digest(review) != receipt_sha:
                continue
        validate_parts(path.parent, receipt)
        return receipt
    return None


def stage_one(indexes, work, name, approvals, approve_generated):
    approval = None
    if name != "procedural" and approvals is not None:
        candidate = approvals / (name + ".json")
        if candidate.exists():
            approval = candidate
    approve_original = name == "procedural" and approve_generated
    previous = existing_source(work, name, approval, approve_original)
    if previous is not None:
        print(json.dumps({"source": name, "status": "already_complete"}), flush=True)
        return previous
    with tempfile.TemporaryDirectory(prefix=".source-stage-", dir=work) as td:
        stage = Path(td)
        if name in PUBLIC_IDS:
            public.replay(name, indexes, stage, approval, None, None, True)
        else:
            remaining.replay(name, indexes, stage, approval, None, approve_original)
        return commit_source(stage, work, name, approval, approve_original)


def stage_all(args):
    verify_bundle(args.indexes)
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    results = []
    for name in args.source or list(PACKAGES):
        results.append(stage_one(args.indexes, work, name, args.approvals, args.approve_original_generated))
    counts = Counter()
    for receipt in results:
        lane = PACKAGES[receipt["source"]]["lane"]
        if receipt["mode"] == "train_candidate":
            counts[lane] += receipt["counts"]["positions"]
    result = {
        "schema": "aleph.first-tranche.local-stage.v1",
        "results": results, "approved_candidate_positions_by_lane": dict(counts),
        "admitted_positions": 0, "training_ready": False,
        "boundary": "Ready for private custody admission only; no packed shards or training GO.",
    }
    (work / "FIRST_TRANCHE_STAGE.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


def self_test():
    # Failed or incomplete staging must leave no input in the live intake tree.
    with tempfile.TemporaryDirectory() as td:
        work = Path(td) / "live"
        work.mkdir()
        stage = Path(td) / "temp"
        stage.mkdir()
        path = stage / "candidates" / "code" / "original_code-review"
        path.mkdir(parents=True)
        (path / "part-000000.jsonl").write_text("{}\n")
        try:
            commit_source(stage, work, "original_code", None, False)
        except ValueError:
            pass
        else:
            raise AssertionError("partial replay was installed")
        assert not (work / "candidates").exists()
        payload = b"{}\n"
        part = path / "part-000000.jsonl"
        (path / "part-000000.jsonl.done").write_text(json.dumps({
            "sha256": hashlib.sha256(payload).hexdigest(), "records": 1,
        }))
        validate_parts(path, {"counts": {"rows": 1}})
        part.write_text("bad\n")
        try:
            validate_parts(path, {"counts": {"rows": 1}})
        except ValueError:
            pass
        else:
            raise AssertionError("corrupted part passed")
    assert len(PACKAGES) == 12
    print("PASS: incomplete/corrupt replay stays out of live intake; twelve pinned packages")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fetch", "verify", "stage", "self-test"))
    parser.add_argument("--indexes", type=Path)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--source", choices=PACKAGES, action="append")
    parser.add_argument("--approvals", type=Path)
    parser.add_argument("--approve-original-generated", action="store_true")
    args = parser.parse_args()
    if args.action == "self-test":
        self_test()
    elif args.indexes is None:
        parser.error("--indexes required")
    elif args.action == "fetch":
        download(args.indexes)
    elif args.action == "verify":
        verify_bundle(args.indexes)
    else:
        if args.work is None:
            parser.error("stage requires --work")
        stage_all(args)
