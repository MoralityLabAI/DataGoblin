"""Audit and deduplicate a regenerated CI-12+ train-only export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datagoblin.creative_induction.distill import _tokenizer
from datagoblin.hashing import sha256_file, sha256_json


def read_roots(path):
    roots = {}
    for line in path.open(encoding="utf-8"):
        world = json.loads(line)["world"]
        roots[world["seed"]] = sha256_json([world["n"], sorted(world["target"])])
    return roots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--followup", type=Path, required=True)
    parser.add_argument("--legacy-export", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    encode, tokenizer = _tokenizer(options.tokenizer)
    train = read_roots(options.followup / "train.jsonl")
    heldout = set()
    for run in (options.initial, options.followup):
        if json.loads((run / "manifest.json").read_text(encoding="utf-8"))["verified"] is not True:
            raise ValueError("CI-12+ replay did not pass")
        heldout.update(read_roots(run / "confirmation.jsonl").values())
    if set(train.values()) & heldout:
        raise ValueError("CI-12+ train roots overlap evaluation")
    options.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    manifest = options.out / "manifest.json"
    if manifest.exists():
        raise ValueError("intake manifest already exists")
    shards = {}
    targets = (10_000, 100_000, 1_000_000)
    prefixes = {}
    total_tokens = 0
    for name in ("policy_values.jsonl", "operator_demos.jsonl"):
        incoming = options.legacy_export / name
        output = options.out / name
        temporary = output.with_suffix(".tmp")
        seen = set()
        duplicate_count, tokens = 0, 0
        with incoming.open(encoding="utf-8") as reader, temporary.open("w", encoding="utf-8", newline="\n") as writer:
            for line in reader:
                value = json.loads(line)
                if value["world_id"] not in train:
                    raise ValueError("CI-12+ export includes a non-train root")
                key = sha256_json([value["state"], value.get("target", value.get("targets"))])
                if key in seen:
                    duplicate_count += 1
                    continue
                seen.add(key)
                writer.write(line)
                n = encode(line)
                tokens += n
                total_tokens += n
                for cap in targets:
                    if total_tokens <= cap:
                        prefixes[cap] = {"through_shard": name, "rows_in_shard": len(seen), "tokens": total_tokens}
        temporary.replace(output)
        shards[name] = {"sha256": sha256_file(output), "bytes": output.stat().st_size, "records": len(seen),
                        "tokens": tokens, "duplicate_state_targets_removed": duplicate_count,
                        "legacy_sha256": sha256_file(incoming)}
    result = {"campaign": "CI-12+", "split": "train", "schema": "ci12-replay-intake-v1",
              "train_roots": len(train), "tokenizer": {**tokenizer, "serialization":
                                                       "legacy UTF-8 JSONL with newline, no special tokens"},
              "heldout_semantic_commitment": sha256_json(sorted(heldout)), "shards": shards,
              "serialized_tokens": total_tokens, "ordered_prefixes": prefixes}
    temporary_manifest = manifest.with_suffix(".tmp")
    temporary_manifest.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary_manifest.replace(manifest)


if __name__ == "__main__":
    main()
