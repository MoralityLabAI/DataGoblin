"""Deterministic train-only pruning and balanced factorial diagnostics."""
from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from . import lsa_candidate_quality as quality
from . import lsa_candidate_release as c
from . import lsa_compositional_corpus as v2
from . import lsa_research_corpus as v1

SOURCE_PIN = "12e8311d762f0304108f13f57c5353b0b30a50c453195df640dafdabd759b1b4"
CAPS = {"optimizer_guard": 16, "sign_test": 8}
FACTORIAL_NEGATIVE_RATIO = 2
CHALLENGE_PER_LABEL = 64
CHALLENGE_SEEDS = {"dev": 330201, "ood": 330202}


def rank(root):
    return v1.sha(["lsa-prune-v1", root])


def select(pairs, *, caps=CAPS, negative_ratio=FACTORIAL_NEGATIVE_RATIO):
    """Return selected original train IDs; no answer-dependent weighting elsewhere."""
    keep = set()
    buckets = defaultdict(list)
    positives = []
    negative = defaultdict(list)
    before = Counter()
    for row, label in pairs:
        c.require(row["split"] == "train", "selection is train-only")
        family, root = row["family"], row["id"]
        before[family] += 1
        answer = label["answer"]
        if family in caps:
            buckets[(family, v1.sha(answer))].append(root)
        elif family == "factorial":
            if answer["passes"]:
                positives.append(root)
            else:
                gates = answer["gates"]
                negative[(gates["joint"], gates["architecture"])].append(root)
        else:
            keep.add(root)
    for (family, _), ids in sorted(buckets.items()):
        keep.update(sorted(ids, key=rank)[:caps[family]])
    keep.update(positives)
    # Round-robin failure patterns instead of taking the most common gate failure.
    queue = {k: iter(sorted(v, key=rank)) for k, v in sorted(negative.items())}
    budget = negative_ratio * len(positives)
    retained = 0
    while retained < budget and queue:
        for k in list(queue):
            if retained >= budget:
                break
            root = next(queue[k], None)
            if root is None:
                del queue[k]
                continue
            keep.add(root)
            retained += 1
    return keep, dict(before)


def family_stats(pairs, tokenizer):
    stats = {f: {"records": 0, "tokens": 0, "max_record_tokens": 0,
                 "answer_counts": Counter(), "fields": defaultdict(Counter)}
             for f in c.FAMILIES}
    for row, label in pairs:
        family = row["family"]
        s = stats[family]
        count = c.token_count(tokenizer, row, label)
        s["records"] += 1
        s["tokens"] += count
        s["max_record_tokens"] = max(s["max_record_tokens"], count)
        s["answer_counts"][v1.sha(label["answer"])] += 1
        for field in quality.DISCRETE_FIELDS.get(family, ()):
            value = quality.field_value(label["answer"], field)
            s["fields"][field][value] += 1
    result = {}
    for family, s in stats.items():
        n = s["records"]
        counts = s["answer_counts"]
        result[family] = {
            "records": n, "tokens": s["tokens"], "max_record_tokens": s["max_record_tokens"],
            "distinct_full_answers": len(counts),
            "max_full_answer_count": max(counts.values(), default=0),
            "full_answer_mode_accuracy": max(counts.values(), default=0)/n if n else None,
            "discrete_fields": {k: dict(v) for k, v in sorted(s["fields"].items())},
        }
    return result


def challenge_payload(rng, split, desired):
    """Conditional synthetic factorial panel with prechosen threshold and gate pattern."""
    n = 5 if split == "dev" else 7
    count = rng.choice((64, 128, 256))
    j_min = rng.choice((-4, -2, 0, 2, 4))
    a_min = rng.choice((-2, 0, 2, 4))
    j0, a0 = j_min*count//32, a_min*count//32
    scale = count//16
    joint, architecture = desired
    j_offsets = [j0+rng.randrange(0, scale+1) for _ in range(n)]
    if not joint:
        for i in rng.sample(range(n), rng.randint(1, n)):
            j_offsets[i] = j0-rng.randint(1, scale)
    # Sample mixed signed offsets until the mean meets the desired gate.
    for _ in range(256):
        a_offsets = [a0+rng.randint(-scale, scale) for _ in range(n)]
        if (sum(a_offsets) >= n*a0) == architecture:
            break
    else:
        raise ValueError("architecture gate sampling exhausted")
    rows = []
    for j, a in zip(j_offsets, a_offsets):
        base = rng.randint(count//4, 3*count//4)
        recipe = rng.randint(-scale, scale)
        rows.append({"AA": base+j, "AB": base+a, "BA": base+recipe, "BB": base})
    c.require(all(0 <= value <= count for row in rows for value in row.values()), "invalid counts")
    return {"eval_count": count, "seeds": rows,
            "joint_min": str(Fraction(j_min, 32)), "architecture_min": str(Fraction(a_min, 32))}


def build_challenge(source, out, tokenizer, *, per_label=CHALLENGE_PER_LABEL):
    """Fresh balanced diagnostic challenge; original evaluation files stay untouched."""
    seen = c.Seen()
    for split in ("ood", "dev", "train"):
        for row, _ in c.pairs(source, split):
            seen.add(row)
    out.mkdir()
    report = {}
    for split, seed in CHALLENGE_SEEDS.items():
        rng = random.Random(seed)
        counts = Counter()
        total = 0
        patterns = ((False, True), (True, False), (False, False))
        desired_patterns = [(True, True)] * per_label + [patterns[i % 3] for i in range(per_label)]
        rng.shuffle(desired_patterns)
        with c.Writer(out/split) as writer:
            for desired in desired_patterns:
                for _ in range(256):
                    payload = challenge_payload(rng, split, desired)
                    row, label = v2.make("factorial", split, payload)
                    if seen.reason(row) is None:
                        break
                else:
                    raise ValueError("challenge uniqueness exhausted")
                gates = label["answer"]["gates"]
                c.require((gates["joint"], gates["architecture"]) == desired, "challenge gate mismatch")
                c.require(label["answer"]["passes"] == all(desired), "challenge label mismatch")
                count = c.token_count(tokenizer, row, label)
                c.require(0 < count <= c.MAX_RECORD_TOKENS, "challenge length")
                writer.write(row, label)
                seen.add(row)
                counts[str(all(desired)).lower()] += 1
                total += count
        report[split] = {"records": 2*per_label, "tokens": total, "labels": dict(counts),
                         "files": c.hashes(out/split)}
    return report


def build(source, out, tokenizer, *, source_pin=SOURCE_PIN, caps=CAPS,
          negative_ratio=FACTORIAL_NEGATIVE_RATIO, per_label=CHALLENGE_PER_LABEL):
    source, out = Path(source), Path(out)
    manifest = c.verify(source, tokenizer)
    c.require(v1.sha(manifest) == source_pin, "candidate manifest pin mismatch")
    selected, before = select(c.pairs(source, "train"), caps=caps, negative_ratio=negative_ratio)
    out.mkdir(parents=True, exist_ok=False)
    with c.Writer(out/"train") as writer:
        for row, label in c.pairs(source, "train"):
            if row["id"] in selected:
                writer.write(row, label)
    for split in ("dev", "ood"):
        (out/split).mkdir()
        for filename in ("public.jsonl", "gold.jsonl"):
            shutil.copyfile(source/split/filename, out/split/filename)
        c.require(c.hashes(source/split) == c.hashes(out/split), "original holdout changed")
    stats = family_stats(c.pairs(out, "train"), tokenizer)
    total = sum(s["tokens"] for s in stats.values())
    report = {"schema": "dg.lsa_pruned_candidate.v1", "source_manifest_sha256": source_pin,
              "tokenizer_sha256": v1.TOKENIZER_SHA256, "vocab": v1.TOKENIZER_VOCAB,
              "policy": {"answer_caps": caps, "factorial_negative_ratio": negative_ratio},
              "before_records": before, "train_records": len(selected), "train_tokens": total,
              "source_train_tokens": manifest["train_tokens"],
              "removed_train_tokens": manifest["train_tokens"]-total,
              "train_families": stats,
              "files": {s: c.hashes(out/s) for s in ("train", "dev", "ood")},
              "factorial_challenge": build_challenge(source, out/"factorial_challenge", tokenizer,
                                                     per_label=per_label),
              "challenge_policy": "diagnostic_evaluation_only_conditioned_on_gate_outcome",
              **c.CUSTODY}
    (out/"manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    return report


def verify(source, out, tokenizer):
    source, out = Path(source), Path(out)
    report = json.loads((out/"manifest.json").read_text(encoding="utf-8"))
    source_report = json.loads((source/"manifest.json").read_text(encoding="utf-8"))
    c.require(v1.sha(source_report) == report["source_manifest_sha256"], "source pin")
    c.require(source_report["train_tokens"] == report["source_train_tokens"], "source token ledger")
    caps = report["policy"]["answer_caps"]
    ratio = report["policy"]["factorial_negative_ratio"]
    selected, before = select(c.pairs(source, "train"), caps=caps, negative_ratio=ratio)
    c.require(before == report["before_records"], "source record count")
    expected = ((row, label) for row, label in c.pairs(source, "train") if row["id"] in selected)
    import itertools
    actual_ids = set()
    for left, right in itertools.zip_longest(expected, c.pairs(out, "train")):
        c.require(left is not None and left == right, "pruned selection mismatch")
        actual_ids.add(right[0]["id"])
    c.require(actual_ids == selected and len(selected) == report["train_records"], "selected roots")
    for split in ("train", "dev", "ood"):
        c.require(c.hashes(out/split) == report["files"][split], "release hash")
        if split != "train":
            c.require(c.hashes(source/split) == report["files"][split], "heldout bytes changed")
    stats = family_stats(c.pairs(out, "train"), tokenizer)
    c.require(stats == report["train_families"], "train ledger mismatch")
    c.require(sum(s["tokens"] for s in stats.values()) == report["train_tokens"], "token count")
    c.require(report["removed_train_tokens"] == report["source_train_tokens"]-report["train_tokens"], "shortfall")
    for family, cap in caps.items():
        c.require(stats[family]["max_full_answer_count"] <= cap, "answer cap")
    labels = stats["factorial"]["discrete_fields"].get("passes", {})
    c.require(labels.get("false", 0) <= ratio*labels.get("true", 0), "factorial balance")
    seen = c.Seen()
    for split in ("ood", "dev", "train"):
        for row, _ in c.pairs(source, split):
            seen.add(row)
    challenge = out/"factorial_challenge"
    for split, spec in report["factorial_challenge"].items():
        counts = Counter()
        total = 0
        c.require(c.hashes(challenge/split) == spec["files"], "challenge hash")
        for row, label in c.pairs(challenge, split):
            c.validate_pair(row, label)
            c.require(row["family"] == "factorial" and seen.reason(row) is None, "challenge leakage")
            seen.add(row)
            counts[str(label["answer"]["passes"]).lower()] += 1
            total += c.token_count(tokenizer, row, label)
        c.require(dict(counts) == spec["labels"] and counts["false"] == counts["true"], "challenge balance")
        c.require(sum(counts.values()) == spec["records"] and total == spec["tokens"], "challenge totals")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tokenizer-path", required=True)
    p.add_argument("--verify-only", action="store_true")
    a = p.parse_args()
    tokenizer = v1.load_tokenizer(a.tokenizer_path)
    if not a.verify_only:
        build(a.source, a.out, tokenizer)
    print(json.dumps(verify(a.source, a.out, tokenizer), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
