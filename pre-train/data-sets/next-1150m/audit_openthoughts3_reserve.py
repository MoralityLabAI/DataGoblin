"""Bounded math/science reasoning reserve from immutable OpenThoughts3 objects.

One response per canonical question root, exact frozen-tokenizer counts and
source-member pointers. Dataset rights metadata is not per-record clearance;
synthetic responses are unverified, not proof certificates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from audit_wholesale_sources import digest
from harvest_public_code import PRIVATE_PATH, SECRET, tokenizer

HERE = Path(__file__).resolve().parent
PINS = json.loads((HERE / "openthoughts3-reserve-pins.json").read_text(encoding="utf-8"))
SOURCE, POLICY = PINS["source"], PINS["policy"]
BENCHMARK = re.compile(
    r"(?i)(?:^|[\W_])(?:aime|amc(?:10|12|23)|gpqa|gsm8k|math500|"
    r"mini[fF]2[fF]|proofnet|human.eval|livecodebench|swe.bench|"
    r"mmlu|held.?out|test.split|benchmark.answers)(?:$|[\W_])"
)
SENSITIVE = re.compile(
    r"(?i)\b(?:credential theft|exfiltrat\w*|malware|ransomware|"
    r"phishing|exploit chain|private key|api key)\b"
)
EVIDENCE = re.compile(
    r"(?i)\b(?:therefore|because|derive|assume|equation|verify|check|"
    r"result|solution|condition|proof|calculate|substitut\w*|conclude)\b"
)


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def project(row):
    domain = str(row.get("domain") or "").strip().casefold()
    source = str(row.get("source") or "").strip()
    if domain not in POLICY["domains"]:
        return None, "domain_hold"
    if not source or BENCHMARK.search(source):
        return None, "source_hold"
    conversations = row.get("conversations")
    if not isinstance(conversations, list) or len(conversations) != 2:
        return None, "schema_hold"
    first, second = conversations
    if (not isinstance(first, dict) or not isinstance(second, dict)
            or first.get("from") != "human" or second.get("from") not in {"gpt", "assistant"}):
        return None, "schema_hold"
    prompt, response = first.get("value"), second.get("value")
    if not isinstance(prompt, str) or not isinstance(response, str):
        return None, "schema_hold"
    prompt, response = prompt.strip(), response.strip()
    if not prompt or not response or BENCHMARK.search(prompt) or SENSITIVE.search(prompt):
        return None, "task_hold"
    text = f"User task:\n{prompt}\n\nAssistant:\n{response}"
    if SECRET.search(text) or PRIVATE_PATH.search(text) or "\x00" in text:
        return None, "sensitive_or_binary"
    if len(set(m.group(0).casefold() for m in EVIDENCE.finditer(response))) < 2:
        return None, "weak_reasoning_signal"
    canonical = " ".join(prompt.casefold().split())
    return {
        "domain": domain, "source_label": source, "difficulty": row.get("difficulty"),
        "root": "frontier-task:" + sha(canonical), "prompt_sha256": sha(canonical),
        "text": text, "text_sha256": sha(text),
    }, None


def audit(domain, out):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    out.mkdir(parents=True, exist_ok=False)
    tok = tokenizer()
    counts, by_source = Counter(), Counter()
    selected_roots = set()
    reports = []
    with (out / "selected-rows.jsonl").open("w", encoding="utf-8") as output:
        for member in SOURCE["files"]:
            if member["expected_domain"] != domain:
                continue
            path = Path(hf_hub_download(SOURCE["repo"], member["path"], repo_type="dataset",
                                        revision=SOURCE["revision"], token=False))
            if path.stat().st_size != member["bytes"] or digest(path) != member["sha256"]:
                raise ValueError("pinned OpenThoughts3 member mismatch")
            candidates = {}
            local = Counter()
            ordinal = 0
            for batch in pq.ParquetFile(path).iter_batches(
                batch_size=128, columns=["domain", "source", "difficulty", "conversations"],
            ):
                for row in batch.to_pylist():
                    row_no = ordinal
                    ordinal += 1
                    local["rows"] += 1
                    projected, reason = project(row)
                    if reason:
                        local[reason] += 1
                        continue
                    if projected["domain"] != domain:
                        local["unexpected_domain"] += 1
                        continue
                    root = projected["root"]
                    if root in selected_roots or root in candidates:
                        local["alternate_response"] += 1
                        continue
                    n = len(tok.encode(projected.pop("text"), add_special_tokens=False).ids)
                    if not POLICY["min_trace_positions"] <= n <= POLICY["max_trace_positions"]:
                        local["length_hold"] += 1
                        continue
                    candidates[root] = {
                        **projected, "row": row_no, "member": member["path"],
                        "source_revision": SOURCE["revision"], "positions": n,
                        "rights_status": "pending_review", "verification": "unverified_public_trace",
                    }
            if ordinal != 10000:
                raise ValueError("unexpected parquet member row count")
            local["eligible_unique_roots"] = len(candidates)
            local["eligible_unique_positions"] = sum(row["positions"] for row in candidates.values())
            # Fixed hash rank avoids selecting only the first questions or longest responses.
            for row in sorted(candidates.values(), key=lambda x: sha(x["root"])):
                if local["selected_positions"] + row["positions"] > POLICY["per_member_positions"]:
                    continue
                if counts["selected_positions"] + local["selected_positions"] + row["positions"] > (
                    POLICY["per_domain_positions"]
                ):
                    continue
                selected_roots.add(row["root"])
                local["selected_positions"] += row["positions"]
                local["selected_rows"] += 1
                by_source[row["source_label"]] += row["positions"]
                output.write(json.dumps(row, sort_keys=True) + "\n")
            counts.update(local)
            reports.append({"member": member["path"], "sha256": member["sha256"], **local})
            print(json.dumps(reports[-1]), flush=True)
    result = {
        "schema": "aleph.openthoughts3.frontier-reserve.v1", "domain": domain,
        "repo": SOURCE["repo"], "revision": SOURCE["revision"], "counts": dict(counts),
        "unique_selected_roots": len(selected_roots), "by_source_positions": dict(by_source),
        "members": reports, "selected_index_sha256": digest(out / "selected-rows.jsonl"),
        "tokenizer_sha256": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
        "training_ready": False, "admitted_positions": 0,
        "boundary": "One unverified response per selected task; upstream rights and private corpus review pending.",
    }
    (out / "receipt.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "members"}), flush=True)


def combine(root, out):
    out.mkdir(parents=True, exist_ok=False)
    counts, by_domain = Counter(), Counter()
    seen = set()
    receipts = [json.loads(p.read_text()) for p in sorted(root.rglob("receipt.json"))]
    if {x["domain"] for x in receipts} != set(POLICY["domains"]) or len(receipts) != 2:
        raise ValueError("missing domain receipt")
    with (out / "selected-rows.jsonl").open("w", encoding="utf-8") as f:
        for domain in ("science", "math"):
            receipt = next(x for x in receipts if x["domain"] == domain)
            path = root / f"openthoughts3-{domain}" / "selected-rows.jsonl"
            if digest(path) != receipt["selected_index_sha256"]:
                raise ValueError("domain index mismatch")
            actual = Counter()
            with path.open(encoding="utf-8") as source:
                for line in source:
                    row = json.loads(line)
                    actual["rows"] += 1
                    actual["positions"] += row["positions"]
                    if row["root"] in seen:
                        counts["duplicate_root_positions"] += row["positions"]
                        continue
                    seen.add(row["root"])
                    by_domain[domain] += row["positions"]
                    counts["selected_positions"] += row["positions"]
                    counts["selected_rows"] += 1
                    f.write(json.dumps(row, sort_keys=True) + "\n")
            if (actual["rows"] != receipt["counts"].get("selected_rows", 0)
                    or actual["positions"] != receipt["counts"].get("selected_positions", 0)):
                raise ValueError("domain receipt counts mismatch")
    result = {
        "schema": "aleph.openthoughts3.frontier-reserve.combined.v1", "repo": SOURCE["repo"],
        "revision": SOURCE["revision"], "counts": dict(counts), "by_domain_positions": dict(by_domain),
        "unique_roots": len(seen), "selected_index_sha256": digest(out / "selected-rows.jsonl"),
        "source_pin_sha256": digest(HERE / "openthoughts3-reserve-pins.json"),
        "training_ready": False, "admitted_positions": 0,
        "boundary": "Provisional candidates; historical OpenThoughts gold and private eval dedup required.",
    }
    (out / "receipt.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


def self_test():
    row = {
        "domain": "science", "source": "physics_stackexchange", "difficulty": 8,
        "conversations": [
            {"from": "human", "value": "Compute the energy of a particle."},
            {"from": "gpt", "value": "Assume a stationary particle. Calculate energy and verify the result."},
        ],
    }
    a, reason = project(row)
    assert a and reason is None
    assert project({**row, "source": "GPQA"})[1] == "source_hold"
    assert project({**row, "domain": "code"})[1] == "domain_hold"
    assert project({**row, "conversations": []})[1] == "schema_hold"
    print("PASS: OpenThoughts3 projection and exclusion checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "combine", "self-test"))
    parser.add_argument("--domain", choices=("math", "science"))
    parser.add_argument("--input", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.action == "self-test":
        self_test()
    elif args.action == "audit":
        audit(args.domain, args.out)
    else:
        combine(args.input, args.out)
