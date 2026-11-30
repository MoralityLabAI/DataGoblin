"""Replay remaining first-tranche source indexes into deterministic candidate parts.

External source approvals are explicit and bound to manifest hashes. Original
synthetic material is independently regenerated, checked and tokenized before
an explicit local promotion. Final admission still requires the private corpus.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from audit_frontier_research import SPEC as FABLE
from audit_frontier_research import project_trace
from audit_openthoughts3_reserve import SOURCE as OT3
from audit_openthoughts3_reserve import project
from audit_wholesale_sources import digest, sha
from collect_candidates import PartWriter
from generate_verified_procedural import FAMILIES, NAMESPACE, SEED, item
from harvest_public_code import Blobs, git, tokenizer, tree_entries
from prune_indexed_sources import select_license
from replay_public_handoff import (
    EVAL_PATH,
    PRIVATE_PATH,
    SECRET,
    approval_for,
    checked_manifest,
    cleared,
    read_json,
    row_iter,
    source_row,
)

HERE = Path(__file__).resolve().parent
RECEIPTS = read_json(HERE / "missing-lane-audit-receipts.json")
SPEC = read_json(HERE / "remaining-lane-replay.json")
PACKAGES = {p["id"]: p for p in RECEIPTS["packages"]}
PACKAGES["ot3_science"] = SPEC["science"]
if SPEC["math"].get("manifest_sha256"):
    PACKAGES["ot3_math"] = SPEC["math"]
GENERATED = read_json(HERE / SPEC["generated"]["receipt_file"])
REPO = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
HEX40 = re.compile(r"^[a-f0-9]{40}$")


def download_indexes(root, ids):
    root.mkdir(parents=True, exist_ok=True)
    for source in ids:
        pkg = SPEC["generated"] if source == "procedural" else PACKAGES[source]
        target = root / pkg["artifact"]
        path = target / pkg["manifest"]
        if not path.is_file():
            target.mkdir(exist_ok=True)
            subprocess.run([
                "gh", "run", "download", str(pkg["run"]), "--repo", "MoralityLabAI/DataGoblin",
                "--name", pkg["artifact"], "--dir", str(target),
            ], check=True)
        if source == "procedural":
            verify_generated_receipt(target)
        else:
            checked_manifest(root, pkg)
        print(json.dumps({"source": source, "status": "index_verified"}), flush=True)


def public_file(repo, revision, path, expected_hash, expected_size=None):
    from huggingface_hub import hf_hub_download

    result = Path(hf_hub_download(repo, path, repo_type="dataset", revision=revision, token=False))
    if digest(result) != expected_hash:
        raise ValueError("upstream source digest mismatch")
    if expected_size is not None and result.stat().st_size != expected_size:
        raise ValueError("upstream source size mismatch")
    return result


def trace_rows(source, package, indexes):
    path = checked_manifest(indexes, package)
    if source == "fable_research":
        rows = {row["row"]: row for row in row_iter(path)}
        file = public_file(FABLE["repo"], FABLE["revision"], FABLE["file"], FABLE["sha256"])
        with file.open(encoding="utf-8") as stream:
            for ordinal, line in enumerate(stream):
                rec = rows.pop(ordinal, None)
                if rec is None:
                    continue
                data, reason = project_trace(json.loads(line))
                if reason or data["root"] != rec["root"] or data["text_sha256"] != rec["text_sha256"]:
                    raise ValueError("Fable projection identity mismatch")
                yield source_row(
                    package, data["root"], "fable-" + data["family"], FABLE["repo"],
                    f"https://huggingface.co/datasets/{FABLE['repo']}", FABLE["revision"],
                    f"{FABLE['file']}#row={ordinal}", data["text"], FABLE["license_metadata"],
                    parent_lane="frontier_reasoning", verification="unverified_public_trace",
                ), rec["positions"]
        if rows:
            raise ValueError("Fable selected row missing")
        return

    import pyarrow.parquet as pq

    grouped = defaultdict(dict)
    for rec in row_iter(path):
        grouped[rec["member"]][rec["row"]] = rec
    for member in OT3["files"]:
        rows = grouped.pop(member["path"], {})
        if not rows:
            continue
        file = public_file(OT3["repo"], OT3["revision"], member["path"], member["sha256"], member["bytes"])
        ordinal = 0
        for batch in pq.ParquetFile(file).iter_batches(
            batch_size=128, columns=["domain", "source", "difficulty", "conversations"],
        ):
            for original in batch.to_pylist():
                current = ordinal
                ordinal += 1
                rec = rows.pop(current, None)
                if rec is None:
                    continue
                data, reason = project(original)
                if reason or data["root"] != rec["root"] or data["text_sha256"] != rec["text_sha256"]:
                    raise ValueError("OpenThoughts3 projection identity mismatch")
                yield source_row(
                    package, data["root"], "ot3-" + data["domain"], OT3["repo"],
                    f"https://huggingface.co/datasets/{OT3['repo']}", OT3["revision"],
                    f"{member['path']}#row={current}", data["text"], OT3["license_metadata"],
                    parent_lane="frontier_reasoning", verification="unverified_public_trace",
                    source_label=data["source_label"],
                ), rec["positions"]
        if rows:
            raise ValueError("OpenThoughts3 selected row missing")
    if grouped:
        raise ValueError("OpenThoughts3 index contains unknown source member")


def git_rows(source, package, indexes):
    grouped = defaultdict(list)
    for row in row_iter(checked_manifest(indexes, package)):
        grouped[(row["repo"], row["commit"], row["tree_sha"])].append(row)
    for (name, commit, tree), rows in sorted(grouped.items()):
        if not REPO.fullmatch(name) or not HEX40.fullmatch(commit) or not HEX40.fullmatch(tree):
            raise ValueError("invalid source pin")
        with tempfile.TemporaryDirectory(prefix="aleph-lane-replay-") as td:
            repo = Path(td)
            git(repo, "init", "--bare")
            git(repo, "fetch", "--no-tags", "--depth=1", "https://github.com/" + name + ".git",
                commit, timeout=300)
            if git(repo, "rev-parse", "FETCH_HEAD").decode().strip() != commit:
                raise ValueError("source commit mismatch")
            if git(repo, "rev-parse", "FETCH_HEAD^{tree}").decode().strip() != tree:
                raise ValueError("source tree mismatch")
            entries = {
                p: (oid, size) for p, oid, size in tree_entries(git(repo, "ls-tree", "-r", "-l", "-z", commit))
            }
            blobs = Blobs(repo)
            try:
                for rec in sorted(rows, key=lambda x: x["path"]):
                    path = rec["path"]
                    oid, size = entries[path]
                    if oid != rec["git_blob_sha1"]:
                        raise ValueError("source blob mismatch")
                    raw = blobs.read(oid, size)
                    if hashlib.sha256(raw).hexdigest() != rec["source_sha256"]:
                        raise ValueError("source content mismatch")
                    if source == "metta":
                        notice = select_license(blobs, entries, rec["rights"])
                        if notice is None or hashlib.sha256(notice[1]).hexdigest() != rec["license_notice_sha256"]:
                            raise ValueError("source license evidence mismatch")
                    root = f"git:{name.casefold()}:{path}"
                    if root != rec["root"]:
                        raise ValueError("source root mismatch")
                    yield source_row(
                        package, root, name.casefold(), name, f"https://github.com/{name}/blob/{commit}/{path}",
                        commit, path, raw.decode("utf-8"), rec["rights"], git_source=True,
                        parent_lane="symbolic_programs" if source == "metta" else "research_mechinterp",
                        license_evidence=rec.get("license_notice_sha256"),
                    ), rec["positions"]
            finally:
                blobs.close()


def verify_generated_receipt(target):
    artifact = read_json(target / "receipt.json")
    expected = {k: v for k, v in GENERATED.items() if k not in {
        "source_run", "source_commit", "artifact_id", "artifact_url", "generator_reproduction_note",
    }}
    actual = {k: v for k, v in artifact.items() if k != "parts"}
    if actual != expected or not artifact.get("parts"):
        raise ValueError("procedural artifact receipt mismatch")
    names = set()
    count = 0
    for entry in artifact["parts"]:
        name = entry["part"]
        if not re.fullmatch(r"part-\d{6}\.jsonl", name) or name in names:
            raise ValueError("unexpected procedural part name")
        names.add(name)
        path = target / "parts" / name
        if digest(path) != entry["sha256"]:
            raise ValueError("procedural part hash mismatch")
        done = read_json(path.with_name(path.name + ".done"))
        if done != {k: v for k, v in entry.items() if k != "part"}:
            raise ValueError("procedural done receipt mismatch")
        count += entry["records"]
    if count != GENERATED["rows"]:
        raise ValueError("procedural row count mismatch")
    return artifact


def synthetic_rows(indexes):
    target = indexes / SPEC["generated"]["artifact"]
    receipt = verify_generated_receipt(target)
    seen = set()
    counts = Counter()
    for entry in receipt["parts"]:
        for row in row_iter(target / "parts" / entry["part"]):
            family, seq = row["source_path"].split("/")
            if family not in FAMILIES:
                raise ValueError("unknown procedural family")
            seed = SEED + FAMILIES.index(family) * 10_000_000 + int(seq)
            identity, text, proof_sha = item(family, seed)
            root = f"procedural:{family}:{identity}"
            if (root != row["root"] or root != row["canonical_root"] or root in seen
                    or text != row["text"] or sha(text) != row["source_sha256"]
                    or row["verification_receipt_sha256"] != proof_sha or row["generator_seed"] != seed
                    or row["generator_namespace"] != NAMESPACE or row["source_revision"] != receipt["generator_sha256"]
                    or row["rights"] != "original_generated_synthetic" or row["custody"] != "candidate"
                    or row["lane"] != "games_verified_synthetic" or row["verification"] != "dual_exact_check"):
                raise ValueError("procedural regeneration mismatch")
            seen.add(root)
            n = row["frozen_tokenizer_positions"]
            counts[family] += n
            yield row, n
    if len(seen) != receipt["unique_roots"] or dict(counts) != receipt["by_family"]:
        raise ValueError("procedural replay totals mismatch")


def replay(source, indexes, work, approval_path, max_documents, original_generated):
    is_generated = source == "procedural"
    if is_generated:
        if approval_path:
            raise ValueError("procedural promotion uses explicit original-generated flag")
        package = dict(SPEC["generated"])
        package["manifest_sha256"] = digest(indexes / package["artifact"] / "receipt.json")
        approval = None
        review_sha = None
        if original_generated:
            proof = {
                "schema": "aleph.original-generated-review.v1", "source": source,
                "namespace": NAMESPACE, "manifest_sha256": package["manifest_sha256"],
                "generator_sha256": GENERATED["generator_sha256"],
                "scope": "Only exact regenerated original instances; no external-source approval.",
            }
            proof_dir = work / "reviews"
            proof_dir.mkdir(parents=True, exist_ok=True)
            proof_path = proof_dir / "original-procedural.json"
            proof_path.write_text(json.dumps(proof, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            review_sha = digest(proof_path)
    else:
        if original_generated:
            raise ValueError("original-generated flag is restricted to the procedural artifact")
        package = PACKAGES[source]
        approval, review_sha = approval_for(approval_path, source, package)
    train = bool(approval or (is_generated and original_generated))
    slug = source + "-" + (review_sha[:12] if review_sha else "review")
    if max_documents is not None:
        slug += f"-smoke{max_documents}"
    if train and max_documents is not None:
        raise ValueError("capped smoke cannot be promoted to train candidates")
    dest = work / ("candidates" if train else "review_candidates") / package["lane"] / slug
    if (dest / "COMPLETE.json").exists():
        raise FileExistsError("staging batch already completed")
    writer = PartWriter(dest)
    tok = tokenizer()
    counts = Counter()
    if is_generated:
        stream = synthetic_rows(indexes)
    elif source in {"metta", "native"}:
        stream = git_rows(source, package, indexes)
    else:
        stream = trace_rows(source, package, indexes)
    try:
        for row, n in stream:
            counts["scanned_rows"] += 1
            counts["scanned_positions"] += n
            if (EVAL_PATH.search(row["source_repo"]) or EVAL_PATH.search(row["source_path"])
                    or SECRET.search(row["text"]) or PRIVATE_PATH.search(row["text"]) or "\x00" in row["text"]):
                counts["screen_hold_positions"] += n
                continue
            if approval is not None and not cleared(approval, row):
                counts["review_hold_positions"] += n
                continue
            if len(tok.encode(row["text"], add_special_tokens=False).ids) != n:
                raise ValueError("frozen token count mismatch")
            row.update({
                "custody": "train" if train else "candidate",
                "rights_status": "cleared" if train else "pending_review",
                "review_receipt_sha256": review_sha, "frozen_tokenizer_positions": n,
            })
            writer.write(row)
            counts["rows"] += 1
            counts["positions"] += n
            if max_documents is not None and counts["rows"] >= max_documents:
                break
    finally:
        stream.close()
    writer.close()
    if not counts["rows"]:
        raise ValueError("no selected rows survived")
    if max_documents is None and counts["scanned_positions"] != package["candidate_positions"]:
        raise ValueError("full replay selected positions differ from the pinned manifest")
    receipt = {
        "schema": "aleph.remaining-lane.replay.v1", "source": source, "lane": package["lane"],
        "mode": "train_candidate" if train else "review_candidate", "counts": dict(counts),
        "manifest_sha256": package["manifest_sha256"], "review_receipt_sha256": review_sha,
        "max_documents": max_documents, "token_counts_rechecked": True,
        "training_ready": False, "admitted_positions": 0,
    }
    (dest / "COMPLETE.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fetch-indexes", "replay"))
    parser.add_argument("--source", choices=(*PACKAGES, "procedural"), action="append", required=True)
    parser.add_argument("--indexes", type=Path, required=True)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--max-documents", type=int)
    parser.add_argument("--approve-original-generated", action="store_true")
    args = parser.parse_args()
    if args.action == "fetch-indexes":
        download_indexes(args.indexes, args.source)
    else:
        if len(args.source) != 1 or args.work is None:
            parser.error("replay requires one source and --work")
        replay(args.source[0], args.indexes, args.work, args.approval,
               args.max_documents, args.approve_original_generated)
