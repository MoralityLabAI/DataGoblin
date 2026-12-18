"""Assemble train-only taste releases, replacing interactive parent documents."""
from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from . import taste_corpus as c
from . import taste_segments as s

VERSION = "dg-taste-release-v1"
INTERACTIVE = {5, 6, 7, 8}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def manifest(path, schema, info):
    data = (path / "manifest.json").read_bytes()
    obj = json.loads(data)
    require(obj.get("schema") == schema and obj.get("split") == "train", "invalid train manifest")
    require(c.canonical(obj["tokenizer"]) == c.canonical(info), "tokenizer mismatch")
    return obj, c.digest(data)


def read_rows(path, meta, measure, segmented=False):
    """Check hashes, every exact text count, and shard totals before admission."""
    files = set()
    for shard in meta["shards"]:
        require(shard["file"] not in files, "duplicate shard")
        files.add(shard["file"])
        file = s.validate_shard(path, shard)
        n, tokens, size = 0, 0, 0
        with file.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                require(row.get("split") == "train" and row.get("schema") == (
                    s.VERSION if segmented else c.VERSION), "wrong record schema/split")
                require(row["stage"] == shard["stage"] and row["level"] == shard["level"], "wrong shard identity")
                require(isinstance(row["source_id"], str) and bool(row["source_id"]), "missing source id")
                raw = row["text"].encode()
                count = measure(row["text"])
                require(row["sha256"] == c.digest(raw) and row["text_tokens"] == count, "text accounting mismatch")
                if segmented:
                    require(row["disposition"] == shard["group"], "wrong segment disposition")
                else:
                    require(row["lane"] + "-" + row["disposition"] == shard["group"], "wrong source lane")
                    require(row["lane"] in ("research_trace", "decision_supervision"), "unknown source lane")
                n += 1
                size += len(raw)
                tokens += count
                yield row
        require((n, tokens, size) == (shard["documents"], shard["tokens"], shard["text_bytes"]),
                "shard totals mismatch")


def parent_key(row):
    return row["stage"], row["level"], row["source_id"], row.get("source_sha256", row["sha256"])


def complete_parts(rows, expected_turns=None):
    """Validate contiguous turns and exact part coverage; never use incomplete parents."""
    turns = defaultdict(list)
    for row in rows:
        require(type(row["turn"]) is int and row["turn"] >= 0, "invalid turn")
        require(type(row["part"]) is int and type(row["parts"]) is int and row["parts"] > 0, "invalid part")
        require(row["kind"] in ("action", "certificate", "complete_request"), "unknown segment kind")
        turns[row["turn"]].append(row)
    require(bool(turns) and sorted(turns) == list(range(len(turns))), "noncontiguous turns")
    if expected_turns is not None:
        require(len(turns) == expected_turns, "missing source request")
    for items in turns.values():
        n = items[0]["parts"]
        require(all(r["parts"] == n for r in items) and sorted(r["part"] for r in items) == list(range(n)),
                "missing or repeated request parts")
        kinds = [r["kind"] for r in sorted(items, key=lambda x: x["part"])]
        require(kinds == ["complete_request"] or (
            kinds[0] == "action" and all(x == "certificate" for x in kinds[1:])), "invalid part sequence")


def reconcile(source, segments, measure, info, cap, require_all_interactive):
    raw, raw_sha = manifest(source, c.VERSION, info)
    originals = list(read_rows(source, raw, measure))
    keys = [(r["stage"], r["level"], r["source_id"], r["lane"]) for r in originals]
    require(len(keys) == len(set(keys)), "duplicate source identity")
    actual_groups = Counter()
    for row in originals:
        group = row["lane"] + "-" + row["disposition"]
        actual_groups[group+"_documents"] += 1
        actual_groups[group+"_tokens"] += row["text_tokens"]
        actual_groups[group+"_text_bytes"] += len(row["text"].encode())
    require(all(raw["totals"].get(k) == v for k, v in actual_groups.items()), "source manifest totals mismatch")
    require(all(k in actual_groups for k, v in raw["totals"].items()
                if k.endswith(("_documents", "_tokens", "_text_bytes")) and v), "unexpected source totals")
    selected = {parent_key(r) for r in originals if r["stage"] in INTERACTIVE and r["lane"] == "research_trace"}
    groups = defaultdict(list)
    segment_sha = None
    if segments is not None:
        sm, segment_sha = manifest(segments, s.VERSION, info)
        require(sm["source_manifest_sha256"] == raw_sha and sm["source_commit"] == raw["source_commit"],
                "segments belong to another source package")
        policy = sm["source_policy"]
        require(policy in ("all_interactive", "oversized_interactive_only"), "unknown segment selection policy")
        if policy == "oversized_interactive_only":
            require(not require_all_interactive, "all interactive documents must be segmented")
            selected = {parent_key(r) for r in originals if parent_key(r) in selected
                        and r["disposition"] == "oversized"}
        require(sm["verification"] == "public_receipt_replay_and_exact_request_reconstruction",
                "missing public replay claim")
        for row in read_rows(segments, sm, measure, True):
            key = parent_key(row)
            require(key in selected, "foreign or unselected segment parent")
            groups[key].append(row)
        require(set(groups) == selected, "missing segmented parent")
        for row in originals:
            key = parent_key(row)
            if key in groups:
                complete_parts(groups[key], len(json.loads(row["text"])["transcript"]))
        require(sm["totals"]["source_documents"] == len(groups), "wrong segmented parent count")
        require(sm["totals"]["verified_public_requests"] == sum(
            len({r["turn"] for r in items}) for items in groups.values()), "wrong request count")
    elif require_all_interactive and selected:
        raise ValueError("interactive source has no segments")
    results = []
    summary = Counter(source_documents=len(originals), source_tokens=sum(r["text_tokens"] for r in originals))
    for row in originals:
        key = parent_key(row)
        if key in groups:
            items = groups[key]
            if all(r["disposition"] == "candidate" and r["text_tokens"] <= cap for r in items):
                summary["replaced_parents"] += 1
                summary["replaced_parent_tokens"] += row["text_tokens"]
                for r in sorted(items, key=lambda x: (x["turn"], x["part"])):
                    results.append({**r, "schema": VERSION, "lane": "research_trace", "origin": "segment",
                                    "disposition": "candidate"})
                continue
            # Preserve the entire original as quarantined, rather than admitting partial work.
            summary["incomplete_replacements"] += 1
            disposition = "quarantine"
        else:
            disposition = "candidate" if row["disposition"] == "candidate" and row["text_tokens"] <= cap else (
                "quarantine")
        results.append({**row, "schema": VERSION, "origin": "source_document",
                        "source_sha256": row["sha256"], "disposition": disposition})
    return raw, raw_sha, segment_sha, results, summary


def assemble(pairs, dest, measure, info, cap, require_all=False):
    require(not dest.exists() and cap > 0 and bool(pairs), "invalid release destination or cap")
    dest.parent.mkdir(parents=True, exist_ok=True)
    summary, sources, shards = Counter(), [], []
    configurations, seen, commits, counts, lengths = set(), set(), set(), set(), set()
    with tempfile.TemporaryDirectory(prefix=".taste-release-", dir=dest.parent) as tmp:
        package = Path(tmp)/"package"
        package.mkdir()
        for source, segments in pairs:
            meta, raw_sha, seg_sha, rows, tally = reconcile(source, segments, measure, info, cap, require_all)
            plan = {tuple(x) for x in meta["plan"]}
            require(len(plan) == len(meta["plan"]) and not configurations & plan, "overlapping generation plans")
            require(all(stage in c.STAGES and level in c.STAGES[stage][1] for stage, level in plan), "invalid plan")
            require({(r["stage"], r["level"]) for r in rows} == plan, "missing plan coverage")
            configurations |= plan
            commits.add(meta["source_commit"])
            counts.add(meta["count_per_context_level"])
            lengths.add(meta["transfer_stream_length"])
            summary.update(tally)
            summary["source_rows"] += meta["totals"]["source_rows"]
            sources.append({"source_manifest_sha256": raw_sha, "segment_manifest_sha256": seg_sha,
                            "plan": sorted(plan), "source_rows": meta["totals"]["source_rows"]})
            handles, stats = {}, {}
            try:
                for row in rows:
                    if row["sha256"] in seen:
                        summary["exact_output_duplicates_removed"] += 1
                        continue
                    seen.add(row["sha256"])
                    group = f'{row["lane"]}-{row["disposition"]}'
                    name = f'taste{row["stage"]:02d}-l{row["level"]}-{group}.jsonl'
                    if name not in handles:
                        handles[name] = (package/name).open("x", encoding="utf-8", newline="\n")
                        stats[name] = Counter()
                    handles[name].write(c.canonical(row)+"\n")
                    values = {"documents": 1, "tokens": row["text_tokens"], "text_bytes": len(row["text"].encode())}
                    stats[name].update(values)
                    summary.update({group+"_"+k: v for k, v in values.items()})
            finally:
                for f in handles.values():
                    f.close()
            for name, values in sorted(stats.items()):
                shards.append({"file": name, **values, **c.file_summary(package/name)})
        require(len(commits) == len(counts) == len(lengths) == 1, "mixed source revisions or generation settings")
        if require_all:
            require(configurations == {(k, d) for k, v in c.STAGES.items() for d in v[1]}, "incomplete curriculum")
        count = next(iter(counts))
        require(summary["source_rows"] == len(configurations)*12*count, "source record count mismatch")
        report = {"schema": VERSION, "split": "train", "source_commit": next(iter(commits)),
                  "tokenizer": info, "max_text_tokens": cap, "count_per_context_level": count,
                  "transfer_stream_length": next(iter(lengths)), "plan": sorted(configurations),
                  "sources": sources, "totals": dict(summary), "shards": shards,
                  "admission": "candidate_only", "token_scope": "exact text; excludes model template and packing",
                  "dedup": "exact output text hashes; no semantic or cross-corpus clearance"}
        (package/"manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True)+"\n", encoding="utf-8")
        require(not dest.exists(), "destination appeared")
        package.rename(dest)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts", type=Path, required=True, help="directory of stage artifact directories")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, default=10000)
    parser.add_argument("--require-all", action="store_true")
    parser.add_argument("--tokenizer-json", type=Path)
    args = parser.parse_args(argv)
    parts = sorted(p for p in args.parts.iterdir() if p.is_dir() and (p/"source"/"manifest.json").is_file())
    require(bool(parts), "no source packages")
    info = json.loads((parts[0]/"source"/"manifest.json").read_text(encoding="utf-8"))["tokenizer"]
    if info["kind"] == "reference_tiktoken":
        measure, actual = c.tokenizer(encoding=info["encoding"])
    elif info["kind"] == "local_tokenizer_json" and args.tokenizer_json:
        measure, actual = c.tokenizer(tokenizer_json=args.tokenizer_json, expected_sha=info["sha256"])
    else:
        parser.error("exact source tokenizer required")
    report = assemble([(p/"source", p/"segments" if (p/"segments").is_dir() else None) for p in parts],
                      args.output.resolve(), measure, actual, args.max_tokens, args.require_all)
    print(json.dumps(report["totals"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
