"""Audit pinned MeTTa and native research sources for the remaining first-tranche lanes.

Read Git objects without checking out or executing source code. Public artifacts
contain only reproducible source pointers, hashes, and counts. No licensing,
proof validity or prior-corpus novelty is inferred from repository ownership.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from collections import Counter
from pathlib import Path, PurePosixPath

from harvest_public_code import (
    HEX40,
    PRIVATE_PATH,
    SECRET,
    Blobs,
    content_gate,
    git,
    sha,
    tokenizer,
    tree_entries,
)
from prune_indexed_sources import normalize, repetitive, select_license

HERE = Path(__file__).resolve().parent
PINS = json.loads((HERE / "missing-lane-source-pins.json").read_text(encoding="utf-8"))
METTA = json.loads((HERE / PINS["metta"]["registry"]).read_text(encoding="utf-8"))
TOKENIZER_SHA = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
REPO = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
PATH_BLOCK = re.compile(
    r"(?i)(?:^|/)(?:heldout|sealed|benchmark[s]?|eval[s]?|dev|test_data|testdata|"
    r"dataset[s]?|vendor|vendored|third_party|third-party|node_modules|build|dist|"
    r"logs?|session_logs|transcript[s]?|private|secrets?|\.claude|\.gemini|"
    r"chat_history|credentials?|\.git|\.github|v3_archive|goblinbench)(?:/|$)"
)
NAME_BLOCK = re.compile(
    r"(?i)(?:^|[/_.-])(?:heldout|sealed|answer_key|reference_answer|ground_truth|"
    r"gold_labels|transcript|credentials|session_logs|chat_history)(?:$|[/_.-])"
)
REPORT_PATH = re.compile(
    r"(?i)(?:research|report|results?|paper|experiment|analysis|atlas|monograph|"
    r"findings|method|notes|theor|proof|ablation|qualification|architecture|readme)"
)
EVIDENCE = re.compile(
    r"(?i)\b(?:ablation|baseline|held.?out|experiment|theorem|proof|"
    r"accuracy|error|counterexample|method|hypothesis|result|verification|"
    r"confidence interval|replay|convergence|limitation|parameter|"
    r"measurement|seed|throughput|optimizer|architecture)\b"
)
BULK_FACTS = re.compile(r"(?m)^\s*\((?:[A-Za-z][\w:-]*\s+){2,}[^\n]*\)\s*$")


def blocked(path):
    return bool(PATH_BLOCK.search(path) or NAME_BLOCK.search(path))


PERSONAL_NATIVE_REPOS = frozenset({"patrickdugan/mathcan", "patrickdugan/tensor-lab"})


def native_repo_allowed(name):
    normalized = name.casefold()
    return normalized.startswith("moralitylabai/") or normalized in PERSONAL_NATIVE_REPOS


def eligible(path, size, lane):
    if blocked(path) or size < 64 or size > 128_000:
        return False
    suffix = PurePosixPath(path).suffix.lower()
    if lane == "metta":
        return suffix == ".metta"
    return suffix in {".md", ".rst", ".tex"} and bool(REPORT_PATH.search(path))


def report_score(path, text):
    matches = {m.group(0).casefold() for m in EVIDENCE.finditer(text)}
    return len(matches) + (3 if REPORT_PATH.search(path) else 0)


def metta_quality(text):
    # Keep programs and declarative examples; reject large unstructured fact dumps.
    if repetitive(text):
        return False
    nonempty = [line for line in text.splitlines() if line.strip()]
    return not (len(nonempty) > 100 and len(BULK_FACTS.findall(text)) > len(nonempty) * 0.85
                and not re.search(r"(?m)^\s*(?:!|\(=|\(:|;)", text))


def inventory_checkout():
    """Fetch the exact prior registry commit to read the reviewed tree inventories."""
    tmp = tempfile.TemporaryDirectory(prefix="aleph-metta-inventories-")
    repo = Path(tmp.name)
    git(repo, "init", "--bare")
    commit = METTA["source_report_commit"]
    git(repo, "fetch", "--no-tags", "--depth=1", "https://github.com/MoralityLabAI/DataGoblin.git",
        commit, timeout=300)
    if git(repo, "rev-parse", "FETCH_HEAD").decode().strip() != commit:
        tmp.cleanup()
        raise ValueError("MeTTa inventory source commit mismatch")
    return tmp, repo, commit


def metta_entries(repo, commit, source):
    obj = json.loads(git(repo, "show", f"{commit}:{source['inventory_path']}"))
    if obj["repository"].casefold() != source["repository"].casefold() or obj["commit"] != source["commit"]:
        raise ValueError("MeTTa discovery inventory mismatch")
    return {
        row["path"]: row for row in obj["files"]
        if row["kind_guess"] == "source_or_test" and not row["review_flags"]
        and eligible(row["path"], row["bytes"], "metta")
    }


def source_rows(source, lane, budget, known, tok, inventory=None):
    name = source.get("repository", source.get("repo"))
    commit = source["commit"]
    if not REPO.fullmatch(name) or not HEX40.fullmatch(commit):
        raise ValueError("invalid pinned Git source")
    counts, rows, norms = Counter(), [], set()
    with tempfile.TemporaryDirectory(prefix="aleph-lane-source-") as td:
        repo = Path(td)
        git(repo, "init", "--bare")
        git(repo, "fetch", "--no-tags", "--depth=1", "https://github.com/" + name + ".git",
            commit, timeout=300)
        if git(repo, "rev-parse", "FETCH_HEAD").decode().strip() != commit:
            raise ValueError("source commit mismatch")
        tree = git(repo, "rev-parse", "FETCH_HEAD^{tree}").decode().strip()
        if source.get("tree_sha") and tree != source["tree_sha"]:
            raise ValueError("source tree mismatch")
        entries = {
            path: (oid, size) for path, oid, size in tree_entries(git(repo, "ls-tree", "-r", "-l", "-z", commit))
        }
        blobs = Blobs(repo)
        try:
            if lane == "metta":
                notice = select_license(blobs, entries, source["license_spdx"])
                if notice is None:
                    return [], set(), {"repo": name, "status": "license_hold", "positions": 0}
                rights = source["license_spdx"]
                notice_sha = sha(notice[1])
                notice_path = notice[2]
                if inventory is None:
                    raise ValueError("missing pinned MeTTa inventory")
                files = metta_entries(*inventory, source)
                choices = []
                for path, rec in files.items():
                    if entries.get(path) != (rec["git_blob_sha1"], rec["bytes"]):
                        raise ValueError("MeTTa inventory blob mismatch")
                    choices.append((path, rec["git_blob_sha1"], rec["bytes"]))
            else:
                if not native_repo_allowed(name):
                    raise ValueError("native research ownership scope mismatch")
                if name.casefold() in PERSONAL_NATIVE_REPOS and (
                    source.get("status") != "public_owned_review_pending"
                    or not HEX40.fullmatch(source.get("tree_sha", ""))
                ):
                    raise ValueError("personal native source requires explicit review-pending tree pin")
                rights = "owned_repository_review_pending"
                notice_sha = notice_path = None
                choices = [(path, oid, size) for path, (oid, size) in entries.items()
                           if eligible(path, size, lane)]
            # Preserve small diverse programs and papers before larger material.
            choices.sort(key=lambda row: (row[2] // 4096, hashlib.sha256(row[0].encode()).digest()))
            for path, oid, size in choices:
                if counts["positions"] >= budget - 32:
                    break
                counts["scanned"] += 1
                raw = blobs.read(oid, size)
                if lane == "metta" and (reason := content_gate(raw, rights)):
                    counts[reason] += 1
                    continue
                try:
                    text = raw.decode("utf-8")
                except UnicodeDecodeError:
                    counts["invalid_utf8"] += 1
                    continue
                if "\x00" in text or SECRET.search(text) or PRIVATE_PATH.search(text):
                    counts["sensitive_or_binary"] += 1
                    continue
                if lane == "metta":
                    if not metta_quality(text):
                        counts["bulk_or_repetitive"] += 1
                        continue
                elif report_score(path, text) < 7 or repetitive(text):
                    counts["low_research_signal"] += 1
                    continue
                norm = sha(normalize(text).encode())
                if norm in known or norm in norms:
                    counts["duplicate"] += 1
                    continue
                n = len(tok.encode(text, add_special_tokens=False).ids)
                if not 32 <= n <= min(32_000, budget - counts["positions"]):
                    counts["token_budget_or_length"] += 1
                    continue
                rows.append({
                    "repo": name, "commit": commit, "tree_sha": tree, "path": path,
                    "git_blob_sha1": oid, "source_sha256": sha(raw), "normalized_sha256": norm,
                    "root": f"git:{name.casefold()}:{path}", "positions": n,
                    "lane": "metta_symbolic" if lane == "metta" else "native_research",
                    "rights": rights, "license_notice_sha256": notice_sha, "license_notice_path": notice_path,
                    "rights_status": "pending_review", "verification": "none", "training_ready": False,
                })
                counts["positions"] += n
                counts["files"] += 1
                norms.add(norm)
        finally:
            blobs.close()
    return rows, norms, {"repo": name, "status": "candidate_only", **dict(counts)}


def audit(out, lane):
    out.mkdir(parents=True, exist_ok=False)
    tok = tokenizer()
    target = PINS[lane]["candidate_budget"]
    counts, reports, known = Counter(), [], set()
    if lane == "metta":
        sources = [
            x for x in METTA["sources"] if x.get("admission_status") == "candidate_path_review_required"
            and x.get("license_spdx") in {"MIT", "Apache-2.0"}
            and x.get("inventory_path")
        ]
        tmp, inv_repo, inv_commit = inventory_checkout()
        inventory = (inv_repo, inv_commit)
    else:
        sources = [x for x in PINS["native"]["repositories"] if x.get("commit")]
        tmp = None
        inventory = None
    try:
        with (out / "selected-files.jsonl").open("w", encoding="utf-8") as f:
            for source in sorted(sources, key=lambda x: x.get("repository", x.get("repo")).casefold()):
                remaining = target - counts["positions"]
                if remaining < 32:
                    break
                per_repo = min(1_200_000 if lane == "metta" else 900_000, remaining)
                name = source.get("repository", source.get("repo"))
                try:
                    rows, norms, result = source_rows(source, lane, per_repo, known, tok, inventory)
                except (ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
                    reports.append({"repo": name, "status": "source_hold", "error": type(exc).__name__})
                    continue
                known.update(norms)
                for row in rows:
                    f.write(json.dumps(row, sort_keys=True) + "\n")
                counts["positions"] += result.get("positions", 0)
                counts["files"] += result.get("files", 0)
                reports.append(result)
                print(json.dumps(result), flush=True)
    finally:
        if tmp is not None:
            tmp.cleanup()
    receipt = {
        "schema": "aleph.first-tranche.git-source-audit.v1", "source_lane": lane,
        "counts": dict(counts), "candidate_budget": target, "tokenizer_sha256": TOKENIZER_SHA,
        "selected_index_sha256": sha((out / "selected-files.jsonl").read_bytes()),
        "repositories": reports, "admitted_positions": 0, "training_ready": False,
        "boundary": "Pinned bytes and exact token counts; rights review and corpus dedup pending.",
    }
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in receipt.items() if k != "repositories"}), flush=True)


def self_test():
    assert eligible("lib/logic.metta", 1000, "metta")
    assert not eligible("benchmarks/answers.metta", 1000, "metta")
    assert not eligible("graphs/big.metta", 500_000, "metta")
    assert eligible("research/RESULTS.md", 1000, "native")
    assert not eligible("session_logs/chat.md", 1000, "native")
    assert report_score("research/results.md", "baseline accuracy error experiment measurement") >= 7
    assert native_repo_allowed("patrickdugan/MathCan")
    assert native_repo_allowed("patrickdugan/tensor-lab")
    assert native_repo_allowed("MoralityLabAI/DataGoblin")
    assert not native_repo_allowed("patrickdugan/unreviewed")
    assert not native_repo_allowed("other/MathCan")
    assert not native_repo_allowed("patrickdugan/MathCan-fork")
    print("PASS: 12 MeTTa/native source selection checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lane", choices=("metta", "native"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        audit(args.out, args.lane)
