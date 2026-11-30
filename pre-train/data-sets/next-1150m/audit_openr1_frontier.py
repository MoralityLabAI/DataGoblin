"""Pinned OpenR1 math-answer-checked frontier candidates; no admission."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from audit_frontier_scale import complete
from audit_openthoughts3_reserve import project, sha
from audit_wholesale_sources import digest
from harvest_public_code import tokenizer
from replay_frontier_scale import load_index
from replay_remaining_lanes import public_file

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE / "openr1-frontier-plan.json").read_text())
REPO, REV = PLAN["repo"], PLAN["revision"]
TOKENIZER = PLAN["tokenizer_sha256"]
COLS = ["problem", "answer", "question_type", "source", "uuid", "problem_type",
        "generations", "correctness_math_verify", "is_reasoning_complete", "finish_reasons"]


def need(ok, message):
    if not ok:
        raise ValueError(message)


def write(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, indent=2)+"\n", encoding="utf-8")


def prior(indexes):
    ledger = json.loads((HERE / "first-tranche-unified-bundle.json").read_text())
    roots, texts, prompts = set(), set(), set()
    for p in ledger["packages"]:
        if p["id"] not in {"ot3_science", "ot3_math", "fable_research"}:
            continue
        path = indexes / p["artifact"] / p["manifest"]
        need(digest(path) == p["manifest_sha256"], "prior manifest mismatch")
        n = 0
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            roots.add(r["root"])
            texts.add(r["text_sha256"])
            if r.get("prompt_sha256"):
                prompts.add(r["prompt_sha256"])
            n += r["positions"]
        need(n == p["candidate_positions"], "prior positions mismatch")
    need(len(roots) == 3749, "incomplete prior root index")
    receipt, _, rows = load_index()
    need(receipt["counts"]["selected_positions"] == 118648391, "unexpected scale baseline")
    for r in rows:
        roots.add(r["root"])
        texts.add(r["text_sha256"])
        prompts.add(r["prompt_sha256"])
    need(len(roots) == 16007, "frontier index root overlap or incompleteness")
    return roots, texts, prompts, receipt["selected_index_sha256"]


def pinned_members(group):
    from huggingface_hub import HfApi

    api = HfApi()
    info = api.dataset_info(REPO, revision=REV, token=False)
    need(info.sha == REV, "source revision mismatch")
    expected = {f"data/train-{n:05d}-of-00010.parquet" for n in PLAN["groups"][group]}
    result = []
    for f in api.list_repo_tree(REPO, path_in_repo="data", repo_type="dataset",
                                revision=REV, token=False):
        if f.path not in expected:
            continue
        oid = getattr(getattr(f, "lfs", None), "sha256", None)
        need(isinstance(oid, str) and re.fullmatch("[0-9a-f]{64}", oid) is not None
             and isinstance(f.size, int), "missing immutable source hash")
        result.append({"path": f.path, "sha256": oid, "bytes": f.size})
    need({m["path"] for m in result} == expected, "incomplete default member list")
    return sorted(result, key=lambda x: x["path"])


def eligible(row, tok):
    source = row.get("source")
    if source not in PLAN["source_allowlist"]:
        return None, "source_hold"
    if row.get("question_type") != "math-word-problem":
        return None, "question_type_hold"
    prompt, answer = row.get("problem"), row.get("answer")
    if not isinstance(prompt, str) or not isinstance(answer, str) or not answer.strip():
        return None, "answer_or_prompt_hold"
    g = row.get("generations")
    v = row.get("correctness_math_verify")
    c = row.get("is_reasoning_complete")
    finish = row.get("finish_reasons")
    if not all(isinstance(x, list) for x in (g, v, c)) or len(g) != len(v) or len(g) != len(c):
        return None, "verification_schema_hold"
    if finish is not None and (not isinstance(finish, list) or len(finish) != len(g)):
        return None, "finish_schema_hold"
    choices = []
    for i, response in enumerate(g):
        if v[i] is not True or c[i] is not True or not isinstance(response, str):
            continue
        if finish is not None and finish[i] != "stop":
            continue
        data, reason = project({"domain": "math", "source": source, "difficulty": None,
                                "conversations": [{"from": "human", "value": prompt},
                                                  {"from": "gpt", "value": response}]})
        if reason or not complete(data["text"]):
            continue
        if "<think>" not in response or "</think>" not in response:
            continue
        n = len(tok.encode(data["text"], add_special_tokens=False).ids)
        if not PLAN["min_positions"] <= n <= PLAN["max_positions"]:
            continue
        choices.append((n, i, data))
    if not choices:
        return None, "no_complete_math_verify_pass"
    n, i, data = min(choices, key=lambda x: (x[0], x[1]))
    return {**data, "positions": n, "generation": i,
            "answer_sha256": sha(answer.strip()), "uuid": row.get("uuid"),
            "problem_type": row.get("problem_type"),
            "source_revision": REV, "verification": "upstream_math_verify_answer_pass",
            "rights_status": "pending_review"}, None


def scan(group, indexes, out):
    import pyarrow.parquet as pq

    out.mkdir(parents=True, exist_ok=False)
    old, texts, prompts, baseline = prior(indexes)
    tok = tokenizer()
    pins = pinned_members(group)
    write(out / "source-pins.json", {"repo": REPO, "revision": REV, "members": pins})
    chosen, counts = {}, Counter()
    for m in pins:
        path = public_file(REPO, REV, m["path"], m["sha256"], m["bytes"])
        local = Counter()
        ordinal = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=COLS):
            for row in batch.to_pylist():
                current = ordinal
                ordinal += 1
                local["rows"] += 1
                data, reason = eligible(row, tok)
                if reason:
                    local[reason] += 1
                    continue
                root, text_hash = data["root"], data["text_sha256"]
                n = data["positions"]
                if root in old or text_hash in texts or data["prompt_sha256"] in prompts:
                    local["prior_positions"] += n
                    continue
                data.pop("text")
                rec = {**data, "member": m["path"], "row": current}
                prev = chosen.get(root)
                if prev is None or (n, m["path"], current) < (prev["positions"], prev["member"], prev["row"]):
                    chosen[root] = rec
                local["eligible_rows"] += 1
                local["eligible_positions"] += n
        need(ordinal == pq.ParquetFile(path).metadata.num_rows, "incomplete parquet scan")
        counts.update(local)
        print(json.dumps({"member": m["path"], **local}), flush=True)
    idx = out / "selected-rows.jsonl"
    with idx.open("w", encoding="utf-8") as f:
        for rec in sorted(chosen.values(), key=lambda r: r["root"]):
            f.write(json.dumps(rec, sort_keys=True)+"\n")
    receipt = {"schema": "aleph.openr1.worker.v1", "group": group, "revision": REV,
               "tokenizer_sha256": TOKENIZER, "prior_scale_index_sha256": baseline,
               "counts": dict(counts), "unique_rows": len(chosen),
               "unique_positions": sum(r["positions"] for r in chosen.values()),
               "index_sha256": digest(idx), "pins_sha256": digest(out / "source-pins.json"),
               "admitted_positions": 0, "training_ready": False}
    write(out / "receipt.json", receipt)
    print(json.dumps(receipt), flush=True)


def reconcile(indexes, groups, out):
    out.mkdir(parents=True, exist_ok=False)
    old, texts, prompts, baseline = prior(indexes)
    unique, pins, counts = {}, [], Counter()
    for group in range(len(PLAN["groups"])):
        src = groups / f"openr1-group-{group}"
        r = json.loads((src / "receipt.json").read_text())
        idx = src / "selected-rows.jsonl"
        pin = src / "source-pins.json"
        need(r["group"] == group and r["revision"] == REV and r["tokenizer_sha256"] == TOKENIZER
             and r["prior_scale_index_sha256"] == baseline and r["index_sha256"] == digest(idx)
             and r["pins_sha256"] == digest(pin), "worker receipt mismatch")
        members = json.loads(pin.read_text())["members"]
        need({m["path"] for m in members} ==
             {f"data/train-{n:05d}-of-00010.parquet" for n in PLAN["groups"][group]},
             "unexpected partition pins")
        pins.extend(members)
        rows, positions = 0, 0
        with idx.open(encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                root, n = rec["root"], rec["positions"]
                need(root not in old and rec["text_sha256"] not in texts
                     and rec["prompt_sha256"] not in prompts, "prior overlap")
                rows += 1
                positions += n
                prev = unique.get(root)
                if prev is None or (n, rec["member"], rec["row"]) < (
                        prev["positions"], prev["member"], prev["row"]):
                    unique[root] = rec
        need(rows == r["unique_rows"] and positions == r["unique_positions"], "worker accounting")
        counts.update(r["counts"])
        counts["worker_unique_rows"] += rows
    need(len({p["path"] for p in pins}) == 10 and counts["rows"] == 93733,
         "incomplete default train split")
    counts["cross_worker_root_duplicates"] = counts["worker_unique_rows"]-len(unique)
    by_source, by_type = Counter(), Counter()
    seen = set()
    idx = out / "selected-rows.jsonl.gz"
    plain = hashlib.sha256()
    with idx.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as f:
        for rec in sorted(unique.values(), key=lambda x: sha("openr1-frontier-v1:"+x["root"])):
            n, label = rec["positions"], rec["source_label"]
            if rec["text_sha256"] in seen:
                counts["duplicate_text_positions"] += n
                continue
            if (counts["selected_positions"]+n > PLAN["max_candidate_positions"]
                    or by_source[label]+n > PLAN["per_source_positions"]):
                counts["budget_hold_positions"] += n
                continue
            seen.add(rec["text_sha256"])
            by_source[label] += n
            by_type[str(rec["problem_type"])] += n
            counts["selected_positions"] += n
            counts["selected_rows"] += 1
            line = (json.dumps(rec, sort_keys=True)+"\n").encode()
            plain.update(line)
            f.write(line)
    need(counts["selected_rows"] > 0 and idx.stat().st_size < 20*1024*1024, "empty or oversized index")
    write(out / "source-pins.json", {"repo": REPO, "revision": REV, "members": pins})
    result = {"schema": "aleph.openr1.frontier.v1", "counts": dict(counts),
              "by_source_positions": dict(by_source), "by_problem_type_positions": dict(by_type),
              "prior_scale_index_sha256": baseline, "prior_roots": len(old),
              "compressed_sha256": digest(idx), "index_sha256": plain.hexdigest(),
              "source_pins_sha256": digest(out / "source-pins.json"),
              "plan_sha256": digest(HERE / "openr1-frontier-plan.json"),
              "tokenizer_sha256": TOKENIZER, "admitted_positions": 0, "training_ready": False,
              "boundary": "Upstream symbolic final-answer match only; not independently checked here. "
                          "Underlying source rights and private history/evaluation review mandatory."}
    write(out / "receipt.json", result)
    print(json.dumps(result), flush=True)


def replay(index, out, max_documents):
    import pyarrow.parquet as pq
    from collect_candidates import PartWriter
    from replay_public_handoff import source_row
    from stage_first_tranche import validate_parts

    r = json.loads((index / "receipt.json").read_text())
    p = json.loads((index / "source-pins.json").read_text())
    idx = index / "selected-rows.jsonl.gz"
    need(digest(idx) == r["compressed_sha256"] and digest(index / "source-pins.json") == r["source_pins_sha256"]
         and digest(HERE / "openr1-frontier-plan.json") == r["plan_sha256"]
         and r["tokenizer_sha256"] == TOKENIZER and p["repo"] == REPO and p["revision"] == REV,
         "source manifest mismatch")
    h = hashlib.sha256()
    roots, rows = set(), []
    with gzip.open(idx, "rb") as f:
        for line in f:
            h.update(line)
            rec = json.loads(line)
            need(rec["root"] not in roots, "duplicate replay root")
            roots.add(rec["root"])
            rows.append(rec)
    need(h.hexdigest() == r["index_sha256"] and len(rows) == r["counts"]["selected_rows"]
         and sum(x["positions"] for x in rows) == r["counts"]["selected_positions"], "index count mismatch")
    chosen = rows if max_documents is None else rows[:max_documents]
    grouped = defaultdict(dict)
    for rec in chosen:
        grouped[rec["member"]][rec["row"]] = rec
    tok = tokenizer()
    out.mkdir(parents=True, exist_ok=False)
    writer = PartWriter(out)
    counts = Counter()
    for m in p["members"]:
        expected = grouped.pop(m["path"], {})
        if not expected:
            continue
        path = public_file(REPO, REV, m["path"], m["sha256"], m["bytes"])
        ordinal = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=COLS):
            for orig in batch.to_pylist():
                rec = expected.pop(ordinal, None)
                ordinal += 1
                if rec is None:
                    continue
                data, reason = eligible(orig, tok)
                need(reason is None and all(data[k] == rec[k] for k in (
                    "root", "text_sha256", "generation", "positions", "answer_sha256",
                    "source_label", "uuid")), "original row replay mismatch")
                row = source_row({"lane": "frontier_reasoning"}, rec["root"], "openr1-math",
                                 REPO, f"https://huggingface.co/datasets/{REPO}", REV,
                                 f"{m['path']}#row={rec['row']}&generation={rec['generation']}",
                                 data["text"], PLAN["license_metadata"], parent_lane="frontier_reasoning",
                                 verification=rec["verification"], source_label=rec["source_label"])
                row.update({"custody": "candidate", "rights_status": "pending_review",
                            "frozen_tokenizer_positions": rec["positions"], "train_designated": True,
                            "review_receipt_sha256": None})
                writer.write(row)
                counts["rows"] += 1
                counts["positions"] += rec["positions"]
            if not expected:
                break
        need(not expected, "missing pinned rows")
    need(not grouped and counts["rows"] == len(chosen)
         and counts["positions"] == sum(x["positions"] for x in chosen), "incomplete replay")
    writer.close()
    report = {"schema": "aleph.openr1.replay.v1", "source": "openr1_frontier",
              "mode": "review_candidate", "lane": "frontier_reasoning", "counts": dict(counts),
              "manifest_sha256": r["index_sha256"], "max_documents": max_documents,
              "token_counts_rechecked": True, "admitted_positions": 0, "training_ready": False}
    validate_parts(out, report)
    write(out / "COMPLETE.json", report)
    print(json.dumps(report), flush=True)


def self_test():
    need(sorted(x for g in PLAN["groups"] for x in g) == list(range(10)), "partition coverage")
    class FakeTokenizer:
        def encode(self, text, add_special_tokens=False):
            return type("Encoded", (), {"ids": [0]*1000})()
    tok = FakeTokenizer()
    row = {"source": "aops_forum", "question_type": "math-word-problem",
           "problem": "Determine a positive integer satisfying x+1=3.", "answer": "2",
           "generations": ["<think>Assume x is positive. Subtract one to derive the result.</think> x=2"],
           "correctness_math_verify": [True], "is_reasoning_complete": [True],
           "finish_reasons": ["stop"], "uuid": "fixture", "problem_type": "Algebra"}
    data, reason = eligible(row, tok)
    need(data and reason is None and data["generation"] == 0, "valid fixture")
    for change in ({"correctness_math_verify": [False]}, {"is_reasoning_complete": [False]},
                   {"finish_reasons": ["length"]}, {"source": "amc_aime"},
                   {"question_type": "MCQ"}, {"generations": ["<think>derive result"]}):
        need(eligible({**row, **change}, tok)[0] is None, "invalid fixture accepted")
    print("PASS: partition, answer verifier, completeness, source and schema fixtures")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("scan", "reconcile", "replay", "self-test"))
    p.add_argument("--group", type=int, choices=range(len(PLAN["groups"])))
    p.add_argument("--indexes", type=Path)
    p.add_argument("--groups", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--index", type=Path)
    p.add_argument("--max-documents", type=int)
    a = p.parse_args()
    if a.action == "self-test":
        self_test()
    elif a.action == "scan":
        scan(a.group, a.indexes, a.out)
    elif a.action == "reconcile":
        reconcile(a.indexes, a.groups, a.out)
    else:
        replay(a.index, a.out, a.max_documents)
