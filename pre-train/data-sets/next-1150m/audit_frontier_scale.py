"""Scale the existing OpenThoughts3 reserve using pinned train members.

Each worker reads a disjoint set of members and selects one screened response
per problem. The reconciler deduplicates across workers and the prior manifest
before enforcing the new token budget. Store only source pointers and receipts.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from audit_openthoughts3_reserve import POLICY, project, sha
from audit_wholesale_sources import digest
from harvest_public_code import tokenizer

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE / "frontier-scale-plan.json").read_text(encoding="utf-8"))
HEX64 = re.compile(r"^[a-f0-9]{64}$")


def write(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def prior(root):
    roots, texts = set(), set()
    for spec in PLAN["prior_indexes"]:
        path = root / spec["artifact"] / spec["manifest"]
        if digest(path) != spec["sha256"]:
            raise ValueError("prior reasoning index digest mismatch")
        count = 0
        with path.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                roots.add(row["root"])
                texts.add(row["text_sha256"])
                count += 1
        if count != spec["rows"]:
            raise ValueError("prior reasoning index row count mismatch")
    return roots, texts


def members(group):
    from huggingface_hub import HfApi

    api = HfApi()
    repo, rev = PLAN["source_repo"], PLAN["revision"]
    if api.dataset_info(repo, revision=rev, token=False).sha != rev:
        raise ValueError("immutable source revision mismatch")
    expected = {
        f"data/train-{n:05d}-of-00120.parquet": ("math" if n < 110 else "science")
        for n in PLAN["member_groups"][group]
    }
    result = []
    for item in api.list_repo_tree(repo, path_in_repo="data", repo_type="dataset", revision=rev, token=False):
        if item.path not in expected:
            continue
        lfs = getattr(item, "lfs", None)
        oid = getattr(lfs, "sha256", None)
        if not isinstance(oid, str) or not HEX64.fullmatch(oid) or not isinstance(item.size, int):
            raise ValueError("source object has no pinned SHA-256")
        result.append({"path": item.path, "sha256": oid, "bytes": item.size, "domain": expected[item.path]})
    if {x["path"] for x in result} != set(expected):
        raise ValueError("incomplete pinned member listing")
    return sorted(result, key=lambda x: x["path"])


def complete(text):
    # The upstream corpus uses several thinking delimiters. Keep the final
    # response intact; do not fabricate a missing conclusion or truncate it.
    response = text.split("\n\nAssistant:\n", 1)[-1]
    if "<think>" in response:
        return ("</think>" in response and bool(response.rsplit("</think>", 1)[-1].strip()))
    return bool(response.strip())


def scan(group, prior_dir, out):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    out.mkdir(parents=True, exist_ok=False)
    roots, texts = prior(prior_dir)
    selected = {}
    tok = tokenizer()
    counts, reports = Counter(), []
    pin = members(group)
    write(out / "source-pins.json", {"repo": PLAN["source_repo"], "revision": PLAN["revision"], "members": pin})
    for member in pin:
        path = Path(hf_hub_download(
            PLAN["source_repo"], member["path"], repo_type="dataset",
            revision=PLAN["revision"], token=False,
        ))
        if path.stat().st_size != member["bytes"] or digest(path) != member["sha256"]:
            raise ValueError("source object digest mismatch")
        local = Counter()
        ordinal = 0
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=128, columns=["domain", "source", "difficulty", "conversations"],
        ):
            for row in batch.to_pylist():
                number = ordinal
                ordinal += 1
                local["rows"] += 1
                data, reason = project(row)
                if reason:
                    local[reason] += 1
                    continue
                if data["domain"] != member["domain"]:
                    local["unexpected_domain"] += 1
                    continue
                root, text_sha = data["root"], data["text_sha256"]
                if root in roots or text_sha in texts:
                    local["previous_index"] += 1
                    continue
                if root in selected:
                    local["alternate_response"] += 1
                    continue
                text = data.pop("text")
                if not complete(text):
                    local["incomplete_trace"] += 1
                    continue
                n = len(tok.encode(text, add_special_tokens=False).ids)
                if not POLICY["min_trace_positions"] <= n <= POLICY["max_trace_positions"]:
                    local["length_hold"] += 1
                    continue
                selected[root] = {
                    **data, "row": number, "member": member["path"], "positions": n,
                    "source_revision": PLAN["revision"], "rights_status": "pending_review",
                    "verification": "unverified_public_trace",
                }
                local["candidate_positions"] += n
                local["candidate_rows"] += 1
        if ordinal != 10000:
            raise ValueError("unexpected train member row count")
        if local["unexpected_domain"]:
            raise ValueError("pinned member domain differs from expected partition")
        counts.update(local)
        reports.append({"member": member["path"], **local})
        print(json.dumps(reports[-1]), flush=True)
    idx = out / "selected-rows.jsonl"
    with idx.open("w", encoding="utf-8") as f:
        for row in sorted(selected.values(), key=lambda x: x["root"]):
            f.write(json.dumps(row, sort_keys=True) + "\n")
    if counts["candidate_rows"] != len(selected):
        raise ValueError("candidate row accounting mismatch")
    receipt = {
        "schema": "aleph.frontier-scale.worker.v1", "group": group, "revision": PLAN["revision"],
        "counts": dict(counts), "members": reports, "prior_roots": len(roots),
        "source_pins_sha256": digest(out / "source-pins.json"), "index_sha256": digest(idx),
        "tokenizer_sha256": PLAN["tokenizer_sha256"], "training_ready": False, "admitted_positions": 0,
    }
    write(out / "receipt.json", receipt)
    print(json.dumps({k: v for k, v in receipt.items() if k != "members"}), flush=True)


def reconcile(root, prior_dir, out):
    out.mkdir(parents=True, exist_ok=False)
    old_roots, old_texts = prior(prior_dir)
    unique = {}
    source_pins = []
    counts = Counter()
    for group in range(len(PLAN["member_groups"])):
        base = root / f"frontier-scale-{group}"
        receipt = json.loads((base / "receipt.json").read_text())
        idx = base / "selected-rows.jsonl"
        pins = base / "source-pins.json"
        if (receipt["group"] != group or receipt["revision"] != PLAN["revision"]
                or receipt["tokenizer_sha256"] != PLAN["tokenizer_sha256"]
                or receipt["index_sha256"] != digest(idx)
                or receipt["source_pins_sha256"] != digest(pins)):
            raise ValueError("worker custody mismatch")
        source_pins.extend(json.loads(pins.read_text())["members"])
        worker_rows, worker_positions = 0, 0
        with idx.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                worker_rows += 1
                worker_positions += row["positions"]
                if row["root"] in old_roots or row["text_sha256"] in old_texts:
                    raise ValueError("previously selected root or text leaked into worker output")
                # Prefer the earliest immutable member/row for duplicate roots.
                old = unique.get(row["root"])
                if old is None or (row["member"], row["row"]) < (old["member"], old["row"]):
                    unique[row["root"]] = row
        if (worker_rows != receipt["counts"]["candidate_rows"]
                or worker_positions != receipt["counts"]["candidate_positions"]):
            raise ValueError("worker row/position accounting mismatch")
        counts["scanned_rows"] += receipt["counts"]["rows"]
        counts["worker_candidate_positions"] += worker_positions
        counts["worker_candidate_rows"] += worker_rows
    if len({p["path"] for p in source_pins}) != sum(len(g) for g in PLAN["member_groups"]):
        raise ValueError("source pin coverage mismatch")
    by_domain, by_source = Counter(), Counter()
    seen_text = set()
    idx = out / "selected-rows.jsonl"
    with idx.open("w", encoding="utf-8") as f:
        # Fixed root hash rank independent of worker completion order.
        for row in sorted(unique.values(), key=lambda x: sha("frontier-scale-v1:" + x["root"])):
            n, domain = row["positions"], row["domain"]
            if row["text_sha256"] in seen_text:
                counts["duplicate_text_positions"] += n
                continue
            if (by_domain[domain] + n > PLAN["domain_ceilings"][domain]
                    or counts["selected_positions"] + n > PLAN["max_new_positions"]):
                counts["budget_hold_positions"] += n
                continue
            seen_text.add(row["text_sha256"])
            by_domain[domain] += n
            by_source[row["source_label"]] += n
            counts["selected_positions"] += n
            counts["selected_rows"] += 1
            f.write(json.dumps(row, sort_keys=True) + "\n")
    counts["cross_worker_duplicate_rows"] = counts["worker_candidate_rows"] - len(unique)
    counts["unique_before_budget"] = len(unique)
    write(out / "source-pins.json", {
        "repo": PLAN["source_repo"], "revision": PLAN["revision"], "members": source_pins,
    })
    result = {
        "schema": "aleph.frontier-scale.combined.v1", "counts": dict(counts),
        "by_domain_positions": dict(by_domain), "by_source_positions": dict(by_source),
        "prior_index_roots": len(old_roots), "source_members": len(source_pins),
        "source_pins_sha256": digest(out / "source-pins.json"), "selected_index_sha256": digest(idx),
        "tokenizer_sha256": PLAN["tokenizer_sha256"],
        "plan_sha256": digest(HERE / "frontier-scale-plan.json"),
        "admitted_positions": 0, "training_ready": False,
        "boundary": "New source candidates only. Underlying rights, historical corpus and private eval checks remain.",
    }
    write(out / "receipt.json", result)
    print(json.dumps(result), flush=True)


def self_test():
    assert complete("User task:\nx\n\nAssistant:\n<think>reason</think> answer")
    assert not complete("User task:\nx\n\nAssistant:\n<think>unfinished")
    assert not complete("User task:\nx\n\nAssistant:\n<think>reason</think>")
    assert len({n for g in PLAN["member_groups"] for n in g}) == 70
    assert sum(len(g) for g in PLAN["member_groups"]) == 70
    print("PASS: complete-trace gate and disjoint source-member assignment")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("scan", "reconcile", "self-test"))
    p.add_argument("--group", type=int, choices=range(len(PLAN["member_groups"])))
    p.add_argument("--prior", type=Path)
    p.add_argument("--input", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.action == "self-test":
        self_test()
    elif a.action == "scan":
        scan(a.group, a.prior, a.out)
    else:
        reconcile(a.input, a.prior, a.out)
