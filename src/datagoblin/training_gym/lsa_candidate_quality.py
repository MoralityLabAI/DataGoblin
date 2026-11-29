"""Quality audit of a measured LSA candidate; no automatic admission."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from . import lsa_candidate_release as c
from . import lsa_research_corpus as v1

DISCRETE_FIELDS = {
    "optimizer_guard": ("reference_usable", "weight"),
    "decision": ("replicated", "gates.effect", "gates.sign", "gates.holm"),
    "attachment": ("valid_schedule",),
    "factorial": ("passes", "gates.joint", "gates.architecture"),
    "forecast_revision": ("winner",),
}
SAMPLE_COUNT = 8


def field_value(answer, name):
    for part in name.split("."):
        answer = answer[part]
    return v1.canonical(answer)


def mode(counts):
    if not counts:
        return None
    return min(counts, key=lambda v: (-counts[v], v))


def tokens(tokenizer, value):
    return len(tokenizer.encode(value, add_special_tokens=False).ids)


def blank():
    return {"records": 0, "record_tokens": 0, "prompt_tokens_standalone": 0,
            "payload_tokens_standalone": 0, "explanation_tokens_standalone": 0,
            "answer_tokens_standalone": 0, "prefix_counts": Counter(),
            "answer_counts": Counter(), "field_counts": {}}


def review_row(row, label, count, reason):
    return {"family": row["family"], "id": row["id"], "split": "train",
            "selection": reason, "record_tokens": count, "prompt": row["prompt"],
            "answer": label["answer"], "explanation": label["explanation"],
            "teacher_data_included": False, "training_admission": "pending_independent_review"}


def audit(folder, out, tokenizer, *, replay=True):
    folder, out = Path(folder), Path(out)
    manifest = c.verify(folder, tokenizer) if replay else json.loads(
        (folder/"manifest.json").read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=False)
    summaries = {}
    samples = {f: [] for f in c.FAMILIES}
    # Fit constant-output baselines on training answers only.
    for split in ("train", "dev", "ood"):
        family_stats = {f: blank() for f in c.FAMILIES}
        for row, label in c.pairs(folder, split):
            f = row["family"]
            stats = family_stats[f]
            prompt = row["prompt"]
            prefix, sep, payload = prompt.partition("\nInputs: ")
            c.require(bool(sep) and payload == v1.canonical(row["payload"]), "prompt payload mismatch")
            count = c.token_count(tokenizer, row, label)
            answer = v1.canonical(label["answer"])
            stats["records"] += 1
            stats["record_tokens"] += count
            stats["prompt_tokens_standalone"] += tokens(tokenizer, prompt)
            stats["payload_tokens_standalone"] += tokens(tokenizer, payload)
            stats["explanation_tokens_standalone"] += tokens(tokenizer, label["explanation"])
            stats["answer_tokens_standalone"] += tokens(tokenizer, answer)
            stats["prefix_counts"][prefix] += 1
            stats["answer_counts"][answer] += 1
            for name in DISCRETE_FIELDS.get(f, ()):
                stats["field_counts"].setdefault(name, Counter())[field_value(label["answer"], name)] += 1
            if split == "train":
                # Keep a bounded hash sample plus both tails of token length.
                sample = (v1.sha(["review-v1", row["id"]]), count, row, label)
                pool = samples[f]
                pool.append(sample)
                if len(pool) > 3*SAMPLE_COUNT:
                    keys = sorted(pool, key=lambda x: x[0])[:SAMPLE_COUNT]
                    short = sorted(pool, key=lambda x: (x[1], x[0]))[:SAMPLE_COUNT]
                    long = sorted(pool, key=lambda x: (-x[1], x[0]))[:SAMPLE_COUNT]
                    samples[f] = list({x[2]["id"]: x for x in keys+short+long}.values())
        summaries[split] = family_stats
    report = {"schema": "dg.lsa_candidate_quality.v1",
              "candidate_manifest_sha256": v1.sha(manifest),
              "tokenizer_sha256": v1.TOKENIZER_SHA256,
              "scope": "descriptive template and shortcut audit; no independent source-rights or semantic review",
              "token_note": "Standalone segment token counts are not additive; BPE boundaries differ.",
              "repeated_prefix_note": "Sum of standalone token lengths of exact repeated instruction prefixes, counting all but the first occurrence of each per split/family.",
              "splits": {}, **c.CUSTODY}
    for split, families in summaries.items():
        report["splits"][split] = {}
        for f, stats in families.items():
            n = stats["records"]
            train = summaries["train"][f]
            constant = mode(train["answer_counts"])
            fields = {}
            for name, counts in stats["field_counts"].items():
                train_mode = mode(train["field_counts"].get(name, {}))
                fields[name] = {"counts": dict(counts), "train_mode": train_mode,
                                "train_mode_accuracy": counts.get(train_mode, 0)/n if n else None}
            entry = {
                **{k: v for k, v in stats.items()
                   if k not in ("prefix_counts", "answer_counts", "field_counts")},
                "distinct_instruction_prefixes": len(stats["prefix_counts"]),
                "repeated_prefix_tokens_standalone": sum(
                    (num-1)*tokens(tokenizer, prefix) for prefix, num in stats["prefix_counts"].items()),
                "distinct_full_answers": len(stats["answer_counts"]),
                "full_answer_train_mode_accuracy": stats["answer_counts"].get(constant, 0)/n if n else None,
                "discrete_shortcuts": fields,
            }
            c.require(entry["record_tokens"] == manifest["splits"][split]["families"][f]["tokens"],
                      "token ledger mismatch")
            report["splits"][split][f] = entry
    with (out/"train_review_samples.jsonl").open("x", encoding="utf-8") as dst:
        for f, pool in samples.items():
            selected = {}
            for reason, group in (
                    ("hash_sample", sorted(pool, key=lambda x: x[0])[:4]),
                    ("short", sorted(pool, key=lambda x: (x[1], x[0]))[:2]),
                    ("long", sorted(pool, key=lambda x: (-x[1], x[0]))[:2])):
                for _, count, row, label in group:
                    selected.setdefault(row["id"], review_row(row, label, count, reason))
            for sample in selected.values():
                dst.write(v1.canonical(sample)+"\n")
    with (out/"audit.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tokenizer-path", required=True)
    a = p.parse_args()
    report = audit(a.candidate, a.out, v1.load_tokenizer(a.tokenizer_path))
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
