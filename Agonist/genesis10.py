"""GEN-10: offline, review-only curriculum candidates with root provenance.

No automatic training admission; no model text or external data is copied.
Optionally reconstruct verified train-root observations from operator journals.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from collections import Counter
from pathlib import Path

from Agonist import genesis01 as g1
from Agonist import genesis02 as g2
from Agonist import genesis06 as g6
from Agonist import genesis08 as g8
from Agonist.tinker_gym import canonical, digest

VERSION = "genesis10.v1"


def candidate(task, campaign, generator, prompt, target, semantic, evidence=None):
    if task["split"] != "train":
        raise ValueError("only training roots may be exported")
    messages = g1.sft_row(task, prompt, target)
    return {"schema": VERSION, "campaign": campaign, "generator": generator,
            "root": task["root"], "split": "train", "semantic_sha256": digest(semantic),
            "example_sha256": digest(messages), "prompt_sha256": digest(prompt),
            "messages": messages, "label_source": "local_exact_oracle",
            "evidence": evidence, "training_ready": False}


def reason_candidate(task, campaign, version, evidence=None):
    return candidate(task, campaign, version, g1.reason_prompt(task),
                     {"answer": task["answer"]}, task["public"], evidence)


def oracle_candidates(count):
    if not 1 <= count <= 64:
        raise ValueError("count must be 1..64")
    for i in range(count):
        t = g1.reasoning("train", i)
        yield reason_candidate(t, "GEN-01", g1.VERSION)
        r = g2.research_task("train", i)
        yield candidate(r, "GEN-02", g2.VERSION, g2.research_prompt(r),
                        {"action": g2.best_action(g2.decision_values(r))},
                        json.loads(g2.research_prompt(r)))
        m = g1.memory("train", i)
        yield candidate(m, "GEN-03", g1.VERSION, g1.compress_prompt(m),
                        {"state": m["state"]}, json.loads(g1.compress_prompt(m)))
        f = g6.task_at("train", g6.FAMILIES[i % 2], g6.BANDS[(i // 2) % 2], i // 4)
        yield reason_candidate(f, "GEN-06", g6.VERSION)
        x = g8.task_at("train", i)
        yield candidate(x, "GEN-08", g8.VERSION, g8.prompt(x, g8.DOMAINS[i % 2]),
                        {"answer": x["answer"]},
                        {k: x[k] for k in ("tables", "program", "start")})


def read_journal(directory):
    path = (Path(directory) / "journal.sqlite").resolve()
    if not path.is_file():
        raise ValueError("missing journal")
    # Read a consistent snapshot, without creating or mutating the operator journal.
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    try:
        db.execute("BEGIN")
        mode = db.execute("SELECT value FROM metadata WHERE key='mode'").fetchone()
        if mode != ("clean",):
            raise ValueError("only clean journals are eligible")
        if db.execute("SELECT 1 FROM calls WHERE state!='complete' LIMIT 1").fetchone():
            raise ValueError("unresolved journal calls")
        raw = db.execute("SELECT body FROM events WHERE id='genesis:contract'").fetchone()
        if not raw:
            raise ValueError("missing contract")
        contract = json.loads(raw[0])
        if contract.get("model") != g1.FREE:
            raise ValueError("unexpected model contract")
        entries = {}
        for key, fingerprint, result in db.execute(
            "SELECT id,fingerprint,result FROM calls WHERE provider='tinker-free'"
        ):
            entries[key] = (fingerprint, json.loads(result))
            if len(entries) > 2000:
                raise ValueError("journal exceeds bounded export size")
        return contract, entries
    finally:
        db.close()


def observation(contract, entries, key, expected_effort, cap):
    if key not in entries:
        return None
    fingerprint, result = entries[key]
    if not isinstance(result, dict):
        raise ValueError("invalid observation")
    tokens = result.get("output_tokens")
    if (result.get("effort") != expected_effort or type(tokens) is not int
            or not 0 <= tokens <= cap or type(result.get("clean")) is not bool):
        raise ValueError("observation violates sampling contract")
    evidence = {"kind": "journal_observation", "contract_sha256": digest(contract),
                "call_id": key, "request_fingerprint": fingerprint,
                "result_sha256": digest(result), "output_tokens": tokens,
                "clean": result["clean"], "model": g1.FREE,
                "source_authentication": "operator_supplied_journal"}
    return result, evidence


def observed_candidates(directory):
    contract, entries = read_journal(directory)
    if (contract.get("version"), contract.get("mode")) == (g1.VERSION, "reason"):
        n = contract.get("train")
        if type(n) is not int or not 4 <= n <= 64:
            raise ValueError("invalid reason train count")
        for i in range(n):
            task = g1.reasoning("train", i)
            item = observation(contract, entries, "teacher:" + task["root"], g1.HIGH, 2048)
            if item is None:
                continue
            result, evidence = item
            if result["clean"] and g1.grade_reason(task, result.get("object"), True):
                evidence["outcome"] = "exact_certificate_pass"
                yield reason_candidate(task, "GEN-01", g1.VERSION, evidence)
    elif (contract.get("version"), contract.get("mode")) == (g6.VERSION, "curriculum"):
        n = contract.get("pool_per_cell")
        if type(n) is not int or not 1 <= n <= 16:
            raise ValueError("invalid curriculum pool size")
        for family in g6.FAMILIES:
            for band in g6.BANDS[:2]:
                for i in range(n):
                    task = g6.task_at("train", family, band, i)
                    key = "curriculum:pool:" + task["root"]
                    item = observation(contract, entries, key, g1.LOW, g6.CAP)
                    if item is None:
                        continue
                    result, evidence = item
                    obj = result.get("object")
                    # Require a clean, well-typed answer, not a truncated/invalid reply.
                    if not result["clean"] or not isinstance(obj, dict) or type(obj.get("answer")) is not int:
                        continue
                    evidence["outcome"] = ("verified_success" if g1.grade_reason(task, obj)
                                           else "verified_wrong_answer")
                    yield reason_candidate(task, "GEN-06", g6.VERSION, evidence)
    else:
        raise ValueError("unsupported journal contract; no implicit ingestion")


def export(out, count=16, journals=()):
    if not 0 <= count <= 64 or len(journals) > 8:
        raise ValueError("bounded export required")
    if out.exists():
        raise ValueError("output directory must be fresh")
    observed = []
    for directory in journals:
        observed.extend(observed_candidates(directory))
    # Prefer measured eligibility receipts to generator-only versions of the same row.
    candidates = observed + (list(oracle_candidates(count)) if count else [])
    rows, roots, semantics, prompts = [], set(), set(), set()
    rejected = 0
    for row in candidates:
        if (row["root"] in roots or row["semantic_sha256"] in semantics
                or row["prompt_sha256"] in prompts):
            rejected += 1
            continue
        rows.append(row)
        roots.add(row["root"])
        semantics.add(row["semantic_sha256"])
        prompts.add(row["prompt_sha256"])
    if not rows:
        raise ValueError("no eligible candidates")
    data = "".join(canonical(row) + "\n" for row in rows).encode("utf-8")
    # Hash the exact generator bytes so independently checked-out code can reproduce
    # the candidate records. This is not a signed provider attestation.
    source_hashes = {Path(m.__file__).name: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
                     for m in (g1, g2, g6, g8)}
    manifest = {"schema": VERSION, "training_ready": False, "rows": len(rows),
                "unique_roots": len(roots), "duplicates_rejected": rejected,
                "by_campaign": dict(Counter(r["campaign"] for r in rows)),
                "observed_rows": sum(r["evidence"] is not None for r in rows),
                "oracle_only_rows": sum(r["evidence"] is None for r in rows),
                "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
                "generator_source_sha256": source_hashes,
                "unresolved_admission_gates": [
                    "source_rights_review", "cross_corpus_root_and_content_dedup",
                    "independent_split_audit", "actual_tokenizer_accounting", "operator_admission"]}
    out.mkdir(parents=True, exist_ok=False)
    (out / "candidates.jsonl").write_bytes(data)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                                       encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=16, help="generator-only rows per supported campaign")
    parser.add_argument("--journal", type=Path, action="append", default=[])
    args = parser.parse_args()
    print(canonical(export(args.out, args.count, args.journal)))


if __name__ == "__main__":
    main()
