"""Recover oversized planning/proof traces and compute a stage-balanced sampling plan."""
from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter
from fractions import Fraction
from pathlib import Path

from . import taste_corpus as c
from . import taste_open as o
from . import taste_release as r
from . import taste_segments as s
from . import taste_transfer as t

VERSION = "dg-taste-recovered-release-v1"
CAPACITY = 4
RECOVERABLE = {4, 12}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def planning(payload, measure, cap):
    """Split normal/stress plans, checking every public certificate first."""
    p, answer = payload["observation"], payload["response"]
    require(set(answer) == {"policy", "certificate", "stress_policy", "stress_certificate", "notes"},
            "unexpected planning response")
    require(s.notes_valid(answer["notes"]), "invalid planning notes")
    for stress, prefix in ((False, ""), (True, "stress_")):
        planner = o.Planner(p, stress)
        policy = answer[prefix+"policy"]
        cert = planner.certificate(policy)
        require(s.equal(cert, answer[prefix+"certificate"]), "planning certificate mismatch")
        require(cert["tree"]["regret"] == "0/1", "nonoptimal reference policy")
        # Each branch has the original public problem and the specified
        # counterfactual. It never receives an actual hidden regime or outcome.
        obs = {"world": p, "stress": stress}
        req = {"kind": "policy", "policy": policy, "receipt": cert}
        if not stress:
            req["notes"] = answer["notes"]
        yield from s.split_turn(obs, req, measure, cap)


def proof_stream(payload, measure, cap, length):
    """Recompute indexed transport and expose only preceding verified memory."""
    receipts = payload["receipts"]
    require(isinstance(receipts, list) and len(receipts) == length, "wrong stream length")
    worlds = [x["observation"] for x in receipts]
    require([p["step"] for p in worlds] == list(range(length)), "noncontiguous stream")
    require(len({p["id"] for p in worlds}) == length, "duplicate proof problem")
    require(len({p["stream_id"] for p in worlds}) == 1, "mixed stream")
    _, _, replayed = t.run(worlds, "indexed", CAPACITY, collect=True, work=True)
    require(s.equal(receipts, replayed), "proof transport replay mismatch")
    memory = []
    for receipt in receipts:
        p = receipt["observation"]
        proof = receipt["proof"]
        ids = proof["indices"]
        require(t.verify(p["rows"], p["target"], proof), "invalid proof")
        removed = receipt["stress"]["remove_index"]
        reduced = [x for i, x in enumerate(p["rows"]) if i != removed]
        require(t.verify(reduced, p["target"], receipt["stress"]["proof"]), "invalid counterfactual proof")
        example = {
            "input": {"observation": p, "memory_capacity": CAPACITY, "memory": memory,
                      "instruction": "Use indexed verified certificate transport in role coordinates. "
                      "Return proof, value, source, attempts, work counts and the premise-removal stress proof."},
            "target": {k: v for k, v in receipt.items() if k != "observation"},
        }
        text = c.canonical(example)
        count = measure(text)
        yield {"kind": "proof_transport", "text": text, "text_tokens": count,
               "disposition": "candidate" if count <= cap else "oversized"}
        rows, target, _ = t.decode(p)
        support = sorted(rows[i] for i in ids)
        memory = [x for x in memory if (x["target"], x["support"]) != (target, support)]
        memory.append({"id": p["id"], "step": p["step"], "target": target, "support": support})
        memory = memory[-CAPACITY:]


def recover(row, measure, cap, length):
    require(row["origin"] == "source_document" and row["source_sha256"] == row["sha256"],
            "expected original quarantined source")
    payload = json.loads(row["text"])
    if row["stage"] == 4:
        c.check_observation(payload["observation"], row["level"])
        require(payload["observation"]["id"] == row["source_id"], "planning source mismatch")
        parts = list(planning(payload, measure, cap))
    else:
        for receipt in payload["receipts"]:
            p = receipt["observation"]
            c.check_observation(p, row["level"])
            require(p["stream_id"] == row["source_id"], "proof source mismatch")
        parts = list(proof_stream(payload, measure, cap, length))
    require(bool(parts), "empty recovery")
    if any(x["disposition"] != "candidate" or x["text_tokens"] > cap for x in parts):
        return None
    return [{
        **row, **part, "schema": VERSION, "origin": "quarantine_recovery",
        "source_sha256": row["sha256"], "sha256": c.digest(part["text"].encode()),
        "recovery_index": i, "recovery_parts": len(parts), "disposition": "candidate",
    } for i, part in enumerate(parts)]


def balanced_plan(tokens, share=Fraction(1, 5)):
    """Expected stage cap with no oversampling; keep or drop complete parent groups."""
    totals = {k: v for k, v in tokens.items() if v > 0}
    require(bool(totals) and 0 < share <= 1, "invalid balance inputs")
    require(len(totals)*share >= 1, "stage share infeasible")
    lo, hi = 1, max(totals.values())
    while lo < hi:
        mid = (lo+hi+1)//2
        if mid <= share*sum(min(mid, n) for n in totals.values()):
            lo = mid
        else:
            hi = mid-1
    target = {k: min(n, lo) for k, n in totals.items()}
    total = sum(target.values())
    require(max(target.values()) <= share*total, "balance cap impossible")
    return {"target_max_expected_stage_share": str(share), "cap_tokens_per_stage": lo,
            "expected_research_tokens": total, "available_research_tokens": sum(totals.values()),
            "selection_unit": "entire source parent; Bernoulli retain with stage probability",
            "stages": {str(k): {"available_tokens": n, "expected_tokens": target[k],
                                "retain_probability": str(Fraction(target[k], n)),
                                "expected_share": str(Fraction(target[k], total))}
                       for k, n in sorted(totals.items())},
            "note": "Expected counts only; no balanced subset has been materialized. Decision lane is separate."}


def rows(source, meta, measure):
    seen_files = set()
    totals = Counter()
    for shard in meta["shards"]:
        name = shard["file"]
        require(name not in seen_files, "duplicate shard")
        seen_files.add(name)
        path = s.validate_shard(source, shard)
        count, tokens, size = 0, 0, 0
        with path.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                require(row["schema"] == r.VERSION and row["split"] == "train", "not a release training row")
                require(row["lane"] in ("research_trace", "decision_supervision"), "invalid lane")
                require(row["disposition"] in ("candidate", "quarantine"), "invalid disposition")
                require(row["stage"] in c.STAGES and row["level"] in c.STAGES[row["stage"]][1], "invalid level")
                group = row["lane"]+"-"+row["disposition"]
                expected_name = f'taste{row["stage"]:02d}-l{row["level"]}-{group}.jsonl'
                require(name == expected_name, "shard identity mismatch")
                raw = row["text"].encode()
                n = measure(row["text"])
                require(c.digest(raw) == row["sha256"] and n == row["text_tokens"], "text count or hash mismatch")
                count += 1
                tokens += n
                size += len(raw)
                totals.update({group+"_documents": 1, group+"_tokens": n, group+"_text_bytes": len(raw)})
                yield row
        require((count, tokens, size) == (shard["documents"], shard["tokens"], shard["text_bytes"]),
                "shard accounting mismatch")
    actual = {k: v for k, v in meta["totals"].items() if k.startswith(("research_trace-", "decision_supervision-"))}
    require(dict(totals) == actual, "release totals mismatch")


def export(source, dest, measure, info, cap, share):
    require(not dest.exists() and cap > 0, "invalid output or cap")
    meta, source_sha = r.manifest(source, r.VERSION, info)
    require(meta["max_text_tokens"] == cap, "recovery cap must equal source release cap")
    totals, stage_tokens = Counter(), Counter()
    seen, shards = set(), []
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".taste-recovery-", dir=dest.parent) as tmp:
        package = Path(tmp)/"package"
        package.mkdir()
        handles, counts = {}, {}
        try:
            for row in rows(source, meta, measure):
                totals["input_documents"] += 1
                totals["input_tokens"] += row["text_tokens"]
                outputs = None
                if (row["lane"] == "research_trace" and row["disposition"] == "quarantine"
                        and row["stage"] in RECOVERABLE):
                    outputs = recover(row, measure, cap, meta["transfer_stream_length"])
                    if outputs is not None:
                        totals["recovered_parents"] += 1
                        totals["recovered_parent_tokens"] += row["text_tokens"]
                        totals["recovered_documents"] += len(outputs)
                        totals["recovered_tokens"] += sum(x["text_tokens"] for x in outputs)
                    else:
                        totals["unrecovered_supported_parents"] += 1
                if outputs is None:
                    outputs = [{**row, "schema": VERSION}]
                for out in outputs:
                    require(out["sha256"] not in seen, "duplicate output text")
                    seen.add(out["sha256"])
                    n = out["text_tokens"]
                    require(out["disposition"] != "candidate" or n <= cap, "oversized candidate")
                    group = out["lane"]+"-"+out["disposition"]
                    name = f'taste{out["stage"]:02d}-l{out["level"]}-{group}.jsonl'
                    if name not in handles:
                        handles[name] = (package/name).open("x", encoding="utf-8", newline="\n")
                        counts[name] = Counter()
                    handles[name].write(c.canonical(out)+"\n")
                    v = {"documents": 1, "tokens": n, "text_bytes": len(out["text"].encode())}
                    counts[name].update(v)
                    totals.update({group+"_"+k: value for k, value in v.items()})
                    if group == "research_trace-candidate":
                        stage_tokens[out["stage"]] += n
        finally:
            for f in handles.values():
                f.close()
        for name, count in sorted(counts.items()):
            shards.append({"file": name, **count, **c.file_summary(package/name)})
        sampling = balanced_plan(stage_tokens, share)
        (package/"sampling.json").write_text(json.dumps(sampling, indent=2, sort_keys=True)+"\n", encoding="utf-8")
        report = {"schema": VERSION, "split": "train", "source_commit": meta["source_commit"],
                  "source_release_manifest_sha256": source_sha, "tokenizer": info, "max_text_tokens": cap,
                  "count_per_context_level": meta["count_per_context_level"],
                  "transfer_stream_length": meta["transfer_stream_length"], "plan": meta["plan"],
                  "source_rows": meta["totals"]["source_rows"], "totals": dict(totals), "shards": shards,
                  "sampling": sampling, "sampling_file": c.file_summary(package/"sampling.json"),
                  "admission": "candidate_only", "token_scope": "text only, excludes packing and model template"}
        (package/"manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True)+"\n", encoding="utf-8")
        require(not dest.exists(), "destination appeared")
        package.rename(dest)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer-json", type=Path)
    parser.add_argument("--max-stage-share", default="1/5")
    args = parser.parse_args(argv)
    source = args.input.resolve()
    meta = json.loads((source/"manifest.json").read_text(encoding="utf-8"))
    info = meta["tokenizer"]
    if info["kind"] == "reference_tiktoken":
        measure, actual = c.tokenizer(encoding=info["encoding"])
    elif info["kind"] == "local_tokenizer_json" and args.tokenizer_json:
        measure, actual = c.tokenizer(tokenizer_json=args.tokenizer_json, expected_sha=info["sha256"])
    else:
        parser.error("exact source tokenizer required")
    report = export(source, args.output.resolve(), measure, actual, meta["max_text_tokens"],
                    Fraction(args.max_stage_share))
    print(json.dumps({"totals": report["totals"], "sampling": report["sampling"]}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
