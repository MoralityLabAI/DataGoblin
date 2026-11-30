"""Read actual pinned source bytes and prune the indexed research expansion.

The public artifact contains hashes, exact frozen-tokenizer counts and
reproduction metadata. It does not contain source text or admitted rows.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from harvest_public_code import (
    HEX40,
    LICENSE,
    Blobs,
    content_gate,
    git,
    root_license,
    sha,
    tokenizer,
    tree_entries,
)

HERE = Path(__file__).resolve().parent
GROUP_CAPS = {
    "looped-recurrent": 6_000_000,
    "mechanistic-interpretability": 3_000_000,
    "learning-theory-math": 20_000_000,
    "evaluation-verifiers-agents": 22_000_000,
    "ml-training-data": 45_000_000,
    "inference-kernels": 24_000_000,
}
REPO_CAP = 4_000_000
KERNEL_REPO_CAP = 2_000_000
REVIEW_CAP = 500_000
CORE = {"core_code", "research_docs"}
METHOD = re.compile(
    r"(?i)(?:scor|metric|harness|runner|protocol|executor|environment|grader|"
    r"evaluat|verif|oracle|assert|optimizer|generaliz|loss|train|attention|"
    r"recurr|reason|proof|invariant|gradient|scheduler|sampl|test_)"
)
METHOD_BLOCK = re.compile(
    r"(?i)(?:^|/)(?:questions?|prompts?|tasks?|solutions?|golden|answers?|"
    r"fixtures?|testdata|heldout|sealed|datasets?)(?:[._/-]|$)"
)
GENERATED_PATH = re.compile(
    r"(?i)(?:^|/)(?:generated|autogen|instantiations?|prebuilt|vendored|"
    r"__generated__)(?:[._/-]|$)|(?:_generated|_autogen|_pb2|\.min)\."
)
LARGE_LITERAL = re.compile(r"(?m)^(?:[ \t]*[0-9a-fA-Fx,.\-+]{20,}[ \t]*)$")
KERNEL_EXT = {".cu", ".cuh", ".c", ".cc", ".cpp", ".h", ".hh", ".hpp", ".metal", ".s", ".asm"}
TOKENIZER_SHA = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def put_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def emit(f, row):
    f.write(json.dumps(row, sort_keys=True) + "\n")


def normalize(text):
    # Comparison only. Original source text and tokenization are preserved.
    return "\n".join(line.rstrip() for line in text.splitlines()).strip("\n")


def family(path):
    p = PurePosixPath(path)
    # Bound heavily parameterized kernel families without treating them as identical.
    stem = re.sub(r"(?i)(?:sm|fp|bf|int|head|tile|block|dim|dtype)?\d+", "#", p.stem)
    stem = re.sub(r"(?i)(?:float|half|bf16|fp16|fp32|fp8|int8|int4)", "dtype", stem)
    if p.suffix.lower() in KERNEL_EXT:
        return str(p.parent) + "/" + stem
    return str(p.parent) + "/" + p.suffix.lower()


def role(row):
    tier, path = row["tier"], row["path"]
    if GENERATED_PATH.search(path):
        return "exclude_generated_path"
    if tier in CORE:
        return "core"
    if tier in {"review_tests_eval", "review_data_pipeline"}:
        if (METHOD.search(path) and not METHOD_BLOCK.search(path)
                and PurePosixPath(path).suffix.lower() in {
                    ".py", ".pyi", ".rs", ".lean", ".v", ".ml", ".jl", ".ts", ".js",
                    ".c", ".cc", ".cpp", ".h", ".cu", ".cuh",
                }):
            return "method_review"
    return "exclude_review_only"


def repetitive(text):
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    if len(lines) < 80:
        return False
    counts = Counter(lines)
    return (len(counts) / len(lines) < 0.15
            or sum(n for line, n in counts.items() if LARGE_LITERAL.fullmatch(line)) > 0.5 * len(lines))


def ranked_key(row):
    path = row["path"]
    return (
        0 if role(row) == "core" else 1,
        0 if METHOD.search(path) else 1,
        0 if row["tier"] == "research_docs" else 1,
        0 if row["priority"] == 1 else 1,
        hashlib.sha256(path.encode()).digest(),
    )


def source_rows(index_dir, group):
    summary = read_json(index_dir / "summary.json")
    if (not summary["baseline_exclusion_complete"]
            or summary["baseline_original_trees_complete"] != 49
            or summary["baseline_identity_count"] != 78
            or not summary["previous_harvest_artifact"]["verified"]):
        raise ValueError("prior custody inventory is incomplete")
    path = index_dir / "file-index.jsonl"
    if digest(path) != summary["file_index_sha256"]:
        raise ValueError("source index checksum mismatch")
    prior = set((index_dir / "prior-blob-sha1.txt").read_text().splitlines())
    baseline = read_json(index_dir / "baseline.json")
    if len(prior) != baseline["prior_unique_blobs"]:
        raise ValueError("prior blob count mismatch")
    by_repo = defaultdict(list)
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["group"] != group or role(row).startswith("exclude"):
                continue
            if row["git_blob_sha1"] in prior:
                raise ValueError("prior blob leaked into selected index")
            by_repo[row["repo"]].append(row)
    repos = {x["repo"]: x for x in summary["repositories"] if x["group"] == group}
    return summary, by_repo, repos, prior


def select_license(blobs, entries, indexed_license):
    possible = []
    for path, (oid, size) in sorted(entries.items()):
        if "/" not in path and LICENSE.fullmatch(path) and size <= 100_000:
            raw = blobs.read(oid, size)
            label = root_license(raw.decode("utf-8", errors="replace"))
            possible.append((label, raw, path))
    if not possible or any(label != indexed_license for label, _, _ in possible):
        return None
    return possible[0]


def process_repo(repo_meta, rows, group, budget, tok, known):
    name, commit, tree = repo_meta["repo"], repo_meta["commit"], repo_meta["tree_sha"]
    if not HEX40.fullmatch(commit) or not HEX40.fullmatch(tree):
        raise ValueError("invalid immutable source pin")
    counts = Counter()
    selected = []
    new_norm = set()
    families = Counter()
    limit = min(budget, KERNEL_REPO_CAP if group == "inference-kernels" else REPO_CAP)
    result = {"repo": name, "commit": commit, "tree_sha": tree, "group": group}
    with tempfile.TemporaryDirectory(prefix="aleph-expansion-git-") as td:
        repo = Path(td)
        git(repo, "init", "--bare")
        git(repo, "fetch", "--no-tags", "--depth=1", "https://github.com/" + name + ".git", commit, timeout=300)
        if git(repo, "rev-parse", "FETCH_HEAD").decode().strip() != commit:
            raise ValueError("fetched commit differs from census")
        if git(repo, "rev-parse", "FETCH_HEAD^{tree}").decode().strip() != tree:
            raise ValueError("fetched tree differs from census")
        entries = {
            path: (oid, size) for path, oid, size in tree_entries(git(repo, "ls-tree", "-r", "-l", "-z", commit))
        }
        blobs = Blobs(repo)
        try:
            license_info = select_license(blobs, entries, repo_meta["license_spdx"])
            if license_info is None:
                return {**result, "status": "root_license_review_required", "counts": dict(counts)}, [], set()
            license_id, license_bytes, license_path = license_info
            license_sha = sha(license_bytes)
            for row in sorted(rows, key=ranked_key):
                if counts["positions"] >= limit:
                    break
                counts["scanned_files"] += 1
                path, oid, size = row["path"], row["git_blob_sha1"], row["bytes"]
                if row["commit"] != commit or row["tree_sha"] != tree or entries.get(path) != (oid, size):
                    raise ValueError("file index does not match pinned tree")
                kind = role(row)
                if kind.startswith("exclude"):
                    counts[kind] += 1
                    continue
                if kind == "method_review" and counts["method_review_positions"] >= REVIEW_CAP:
                    counts["review_cap"] += 1
                    continue
                fam = family(path)
                family_cap = 150_000 if group == "inference-kernels" else 500_000
                if families[fam] >= family_cap:
                    counts["family_cap"] += 1
                    continue
                raw = blobs.read(oid, size)
                reason = content_gate(raw, license_id)
                if reason:
                    counts[reason] += 1
                    continue
                text = raw.decode("utf-8")
                if repetitive(text):
                    counts["repetitive_lines_or_literals"] += 1
                    continue
                norm = sha(normalize(text).encode())
                if norm in known or norm in new_norm:
                    counts["normalized_duplicate"] += 1
                    continue
                n = len(tok.encode(text, add_special_tokens=False).ids)
                if n < 32 or n > 100_000:
                    counts["length"] += 1
                    continue
                if (counts["positions"] + n > limit or families[fam] + n > family_cap
                        or (kind == "method_review" and counts["method_review_positions"] + n > REVIEW_CAP)):
                    counts["budget"] += 1
                    continue
                selected.append({
                    **row, "source_sha256": sha(raw), "normalized_sha256": norm,
                    "frozen_tokenizer_positions": n, "selection": kind,
                    "license_notice_sha256": license_sha, "license_notice_path": license_path,
                    "rights_status": "pending_file_review", "custody": "candidate",
                    "verification": "none", "training_ready": False,
                    "admitted_positions": 0, "family": fam,
                })
                new_norm.add(norm)
                families[fam] += n
                counts["positions"] += n
                counts[kind + "_positions"] += n
                counts[kind + "_files"] += 1
        finally:
            blobs.close()
    result.update({"status": "candidate_only", "counts": dict(counts), "source_budget": limit})
    return result, selected, new_norm


def prune(index_dir, out, group):
    out.mkdir(parents=True, exist_ok=False)
    summary, by_repo, repos, prior = source_rows(index_dir, group)
    tok = tokenizer()
    reports, known = [], set()
    totals = Counter()
    ordering = sorted(by_repo, key=lambda name: (repos[name]["priority"], repos[name]["core_candidate_bytes"], name))
    with (out / "selected-files.jsonl").open("w", encoding="utf-8") as f:
        for name in ordering:
            remaining = GROUP_CAPS[group] - totals["positions"]
            if remaining < 32:
                break
            try:
                report, rows, local = process_repo(repos[name], by_repo[name], group, remaining, tok, known)
            except (ValueError, OSError, subprocess.SubprocessError) as exc:
                report = {"repo": name, "status": "fetch_or_validation_hold", "error_type": type(exc).__name__}
                rows, local = [], set()
            for row in rows:
                emit(f, row)
            known.update(local)
            counts = Counter(report.get("counts", {}))
            totals.update(counts)
            reports.append(report)
            print(json.dumps({"repo": name, "status": report["status"], **dict(counts)}), flush=True)
    receipt = {
        "schema": "aleph.research-expansion.content-prune.v1", "group": group,
        "source_index_sha256": summary["file_index_sha256"], "tokenizer_sha256": TOKENIZER_SHA,
        "prior_blob_count": len(prior), "repo_count": len(reports), "group_cap": GROUP_CAPS[group],
        "counts": dict(totals), "selected_index_sha256": digest(out / "selected-files.jsonl"),
        "repositories": reports, "training_ready": False, "admitted_positions": 0,
        "boundary": "Actual pinned bytes and token counts. Rights/eval/root review and prior corpus pending.",
    }
    put_json(out / "receipt.json", receipt)
    print(json.dumps({k: v for k, v in receipt.items() if k != "repositories"}), flush=True)


def combine(input_dir, out):
    out.mkdir(parents=True, exist_ok=False)
    seen, totals, groups = set(), Counter(), {}
    files = sorted(input_dir.rglob("receipt.json"))
    if len(files) != len(GROUP_CAPS):
        raise ValueError("missing group receipts")
    receipts = [read_json(p) for p in files]
    if set(r["group"] for r in receipts) != set(GROUP_CAPS):
        raise ValueError("group receipt mismatch")
    if len({r["source_index_sha256"] for r in receipts}) != 1:
        raise ValueError("inconsistent source indexes")
    with (out / "selected-files.jsonl").open("w", encoding="utf-8") as fp:
        # Favor core documents over review variants across groups.
        for selection in ("core", "method_review"):
            for p, rec in sorted(zip(files, receipts, strict=True), key=lambda v: v[1]["group"]):
                path = p.parent / "selected-files.jsonl"
                if digest(path) != rec["selected_index_sha256"] or rec["tokenizer_sha256"] != TOKENIZER_SHA:
                    raise ValueError("content-prune index checksum mismatch")
                count = groups.setdefault(rec["group"], Counter())
                with path.open(encoding="utf-8") as f:
                    for line in f:
                        row = json.loads(line)
                        if row["selection"] != selection:
                            continue
                        n = row["frozen_tokenizer_positions"]
                        norm = row["normalized_sha256"]
                        if norm in seen:
                            count["cross_group_normalized_duplicate_positions"] += n
                            continue
                        seen.add(norm)
                        count[selection + "_positions"] += n
                        count["positions"] += n
                        count["files"] += 1
                        emit(fp, row)
    for count in groups.values():
        totals.update(count)
    result = {
        "schema": "aleph.research-expansion.content-prune.combined.v1",
        "source_index_sha256": receipts[0]["source_index_sha256"], "tokenizer_sha256": TOKENIZER_SHA,
        "counts": dict(totals), "by_group": {k: dict(v) for k, v in groups.items()},
        "selected_index_sha256": digest(out / "selected-files.jsonl"),
        "repo_count_attempted": sum(r["repo_count"] for r in receipts),
        "training_ready": False, "admitted_positions": 0,
        "boundary": "Replayable candidate file manifest. No payload persistence, rights clearance, or final corpus admission.",
    }
    put_json(out / "receipt.json", result)
    print(json.dumps(result), flush=True)


def self_test():
    assert normalize("x = 1 \r\n    y = 2\r\n") == "x = 1\n    y = 2"
    assert normalize("    x = 1") != normalize("x = 1")
    assert family("csrc/kernel_sm80_fp16.cu") == family("csrc/kernel_sm90_fp16.cu")
    assert role({"tier": "core_code", "path": "src/model.py"}) == "core"
    assert role({"tier": "core_code", "path": "src/generated/kernel.cu"}) == "exclude_generated_path"
    assert role({"tier": "review_tests_eval", "path": "evaluation/scorer.py"}) == "method_review"
    assert role({"tier": "review_tests_eval", "path": "tasks/scorer.py"}) == "exclude_review_only"
    assert repetitive("value = 0\n" * 120)
    assert not repetitive("\n".join("value = " + str(i) for i in range(120)))
    print("PASS: 9 content pruning checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prune", "combine", "self-test"))
    parser.add_argument("--index", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--group", choices=GROUP_CAPS)
    args = parser.parse_args()
    if args.action == "self-test":
        self_test()
    elif args.action == "combine":
        combine(args.index, args.out)
    else:
        prune(args.index, args.out, args.group)
