"""Build a bounded 20M-token LSA candidate from independent exact exercises.

Reconstruct the verified sources, reserve evaluation roots, and reject known
equivalent payloads before counting training tokens. Pending admission review.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import random
from collections import Counter
from pathlib import Path

from . import lsa_compositional_corpus as v2
from . import lsa_research_corpus as v1

FAMILIES = v1.FAMILIES + v2.FAMILIES
SOURCE_PINS = {
    "v1": "a45bf52b49d583329125c2bfc807abe4f192cb6558f3b9bc67532ecf7027b642",
    "v2": "a71d32f26df9a80929229c4f3f816259ff34d0154887e8373c8953660599012f",
}
SOURCE_TOKENS = {"v1": 1424998, "v2": 4789946}
QUOTAS = {
    **dict.fromkeys(v1.FAMILIES, 1_000_000),
    **{f: 2_333_333 + int(i < 2) for i, f in enumerate(v2.FAMILIES)},
}
TOKEN_GOAL = sum(QUOTAS.values())
MAX_ROWS_PER_FAMILY = 12000
MAX_MISSES = 512
MAX_RECORD_TOKENS = 2048
CUSTODY = {**v1.CUSTODY, "evaluation_policy": "dev_and_ood_evaluation_only"}
EQUIVALENCE_VERSION = "known_equivalences_v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def source_for(family):
    if family in v1.FAMILIES:
        return v1
    if family in v2.FAMILIES:
        return v2
    raise ValueError(f"unknown family: {family}")


def key(x):
    return v1.sha(x)


def normalize_counts(counts):
    divisor = math.gcd(*counts)
    return [x//divisor for x in counts]


def relabel(values):
    mapping = {}
    return [mapping.setdefault(v, len(mapping)) for v in values]


def equivalent_payload(family, payload):
    """Conservative known transformations; not a general semantic equivalence oracle."""
    x = json.loads(v1.canonical(payload))
    if family == "accounting":
        x["word"] = relabel(x["word"])
    elif family == "dispatch":
        x["modules"] = dict(zip("ABC", relabel([x["modules"][s] for s in "ABC"])))
    elif family == "calibration":
        x["bin_counts"] = normalize_counts(x["bin_counts"])
    elif family == "optimizer_guard":
        ref = x["trials"][0]
        x["reference_usable"] = ref["descent"] > 0 and ref["loss_decrease"] >= 0
        x["trials"] = [
            {"weight_units": row["weight_units"], "descent": row["descent"]-ref["descent"],
             "loss_decrease": row["loss_decrease"]-ref["loss_decrease"]}
            for row in x["trials"]
        ]
    elif family == "sign_test":
        d = x.pop("seed_block_deltas")
        x["sign_counts"] = [sum(v < 0 for v in d), sum(v == 0 for v in d), sum(v > 0 for v in d)]
        x["other_p"] = sorted(x["other_p"])
    elif family == "decision":
        panels = x["panel_effects"]
        # All panel permutations (2-4 panels); sort common seed columns.
        candidates = []
        for order in itertools.permutations(panels):
            columns = sorted(zip(*order))
            candidates.append(tuple(zip(*columns)))
        x["panel_effects"] = min(candidates)
        x["other_p"] = sorted(x["other_p"])
    elif family == "attachment":
        x["traces"] = sorted(x["traces"])
    elif family == "factorial":
        x["seeds"] = sorted(x["seeds"], key=v1.canonical)
    elif family == "forecast_revision":
        for row in x["observations"]:
            for arm in ("A", "B"):
                row[arm]["counts"] = normalize_counts(row[arm]["counts"])
        x["observations"] = sorted(x["observations"], key=v1.canonical)
    elif family == "matched_design":
        x["rows"] = sorted(({k: v for k, v in row.items() if k != "id"} for row in x["rows"]),
                           key=v1.canonical)
    # Trace geometry is already exact-rational; portfolio order affects tie-breaks.
    return x


def equivalent_key(row):
    return key([EQUIVALENCE_VERSION, row["family"], equivalent_payload(row["family"], row["payload"])])


def identity_keys(row):
    return row["id"], key(row["prompt"]), equivalent_key(row)


class Seen:
    def __init__(self):
        self.roots = set()
        self.prompts = set()
        self.equivalents = set()

    def reason(self, row):
        root, prompt, equiv = identity_keys(row)
        if root in self.roots:
            return "exact_root"
        if prompt in self.prompts:
            return "exact_prompt"
        if equiv in self.equivalents:
            return "known_equivalent"
        return None

    def add(self, row):
        root, prompt, equiv = identity_keys(row)
        self.roots.add(root)
        self.prompts.add(prompt)
        self.equivalents.add(equiv)


def pairs(folder, split):
    folder = Path(folder)/split
    with (folder/"public.jsonl").open(encoding="utf-8") as pub, (
            folder/"gold.jsonl").open(encoding="utf-8") as gold:
        for a, b in itertools.zip_longest(pub, gold):
            require(a is not None and b is not None, "public/gold length mismatch")
            row, label = json.loads(a), json.loads(b)
            require(row["split"] == split and row["id"] == label["id"], "row lineage mismatch")
            yield row, label


def validate_pair(row, label):
    require(source_for(row["family"]).make(row["family"], row["split"], row["payload"]) == (row, label),
            "independent replay mismatch")


def token_count(tokenizer, row, label):
    return len(tokenizer.encode(v1.record_text(row, label), add_special_tokens=False).ids)


def blank_stats():
    return {"records": 0, "tokens": 0, "max_record_tokens": 0, "length_histogram": Counter(),
            "answer_keys": set(), "base_records": 0, "extension_records": 0}


def update(stats, label, count, origin=None):
    stats["records"] += 1
    stats["tokens"] += count
    stats["max_record_tokens"] = max(stats["max_record_tokens"], count)
    bucket = next((str(n) for n in (128, 256, 512, 1024, 2048) if count <= n), ">2048")
    stats["length_histogram"][bucket] += 1
    stats["answer_keys"].add(key(label["answer"]))
    if origin:
        stats[origin+"_records"] += 1


def finish(stats):
    return {**{k: v for k, v in stats.items() if k != "answer_keys"},
            "distinct_answer_values": len(stats["answer_keys"])}


def hashes(folder):
    result = {}
    for name in ("public.jsonl", "gold.jsonl"):
        path = folder/name
        h = hashlib.sha256()
        with path.open("rb") as f:
            for data in iter(lambda: f.read(1024*1024), b""):
                h.update(data)
        result[name] = {"sha256": h.hexdigest(), "bytes": path.stat().st_size}
    return result


class Writer:
    def __init__(self, folder):
        self.folder = folder
        folder.mkdir()
        self.pub = (folder/"public.jsonl").open("x", encoding="utf-8", newline="\n")
        self.gold = (folder/"gold.jsonl").open("x", encoding="utf-8", newline="\n")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.pub.close()
        self.gold.close()

    def write(self, row, label):
        self.pub.write(v1.canonical(row)+"\n")
        self.gold.write(v1.canonical(label)+"\n")


def build_sources(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    paths = {"v1": root/"v1", "v2": root/"v2"}
    m1 = v1.generate(paths["v1"])
    require(v1.verify(paths["v1"]) == m1, "v1 source replay mismatch")
    m2 = v2.generate(paths["v2"])
    require(v2.verify(paths["v2"])["bundle_sha256"] == key(m2), "v2 source replay mismatch")
    pins = {"v1": key(m1), "v2": key(m2)}
    require(pins == SOURCE_PINS, f"verified source bundle mismatch: {pins}")
    return paths


def assemble(sources, out, tokenizer, *, quotas=QUOTAS, max_rows=MAX_ROWS_PER_FAMILY,
             max_misses=MAX_MISSES, source_pins=SOURCE_PINS):
    require(set(quotas) == set(FAMILIES) and all(type(x) is int and x > 0 for x in quotas.values()),
            "bad family quotas")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    seen = Seen()
    report = {"schema": "dg.lsa_candidate_release.v1", "source_bundle_sha256": source_pins,
              "source_measured_train_tokens": SOURCE_TOKENS,
              "tokenizer_sha256": v1.TOKENIZER_SHA256, "vocab": v1.TOKENIZER_VOCAB,
              "scope": "prompt + explanation + canonical answer; no special tokens or packing",
              "equivalence_policy": EQUIVALENCE_VERSION, "quotas": quotas,
              "goal": sum(quotas.values()), "splits": {}, "rejections": {}, **CUSTODY}
    # Reserve evaluation examples first. Preserve originals outside this release;
    # any equivalent dev example is skipped in favor of an earlier OOD example.
    for split in ("ood", "dev"):
        stats = {f: blank_stats() for f in FAMILIES}
        rejected = Counter()
        with Writer(out/split) as writer:
            for folder in sources.values():
                for row, label in pairs(folder, split):
                    reason = seen.reason(row)
                    if reason:
                        rejected[reason] += 1
                        continue
                    count = token_count(tokenizer, row, label)
                    require(0 < count <= MAX_RECORD_TOKENS, "evaluation record exceeds context")
                    writer.write(row, label)
                    seen.add(row)
                    update(stats[row["family"]], label, count, "base")
        report["splits"][split] = {"families": {f: finish(x) for f, x in stats.items()},
                                   "files": hashes(out/split)}
        report["rejections"][split] = dict(rejected)
    stats = {f: blank_stats() for f in FAMILIES}
    rejected = {f: Counter() for f in FAMILIES}
    stops = {}
    with Writer(out/"train") as writer:
        def accept(row, label, origin):
            family = row["family"]
            reason = seen.reason(row)
            if reason:
                rejected[family][origin+":"+reason] += 1
                return False
            count = token_count(tokenizer, row, label)
            if count <= 0 or count > MAX_RECORD_TOKENS:
                rejected[family][origin+":length"] += 1
                return False
            if stats[family]["tokens"]+count > quotas[family]:
                rejected[family][origin+":quota"] += 1
                return False
            if stats[family]["records"] >= max_rows:
                rejected[family][origin+":row_cap"] += 1
                return False
            writer.write(row, label)
            seen.add(row)
            update(stats[family], label, count, origin)
            return True

        for folder in sources.values():
            for row, label in pairs(folder, "train"):
                accept(row, label, "base")
        for family in FAMILIES:
            module = source_for(family)
            rng = random.Random(int(key(["lsa20m", family, 320101])[:16], 16))
            misses = 0
            attempts = 0
            while (stats[family]["tokens"] < quotas[family] and stats[family]["records"] < max_rows
                   and misses < max_misses and attempts < max_rows*20):
                attempts += 1
                row, label = module.make(family, "train", module.draw(family, "train", rng))
                misses = 0 if accept(row, label, "extension") else misses+1
            stops[family] = {
                "attempts": attempts, "remaining": quotas[family]-stats[family]["tokens"],
                "reason": "quota_met" if stats[family]["tokens"] == quotas[family] else (
                    "row_cap" if stats[family]["records"] >= max_rows else (
                        "no_fit_or_novelty" if misses >= max_misses else "attempt_cap")),
            }
    report["splits"]["train"] = {"families": {f: finish(x) for f, x in stats.items()},
                                 "files": hashes(out/"train")}
    report["rejections"]["train"] = {f: dict(x) for f, x in rejected.items()}
    report["stops"] = stops
    report["train_tokens"] = sum(x["tokens"] for x in stats.values())
    report["remaining"] = report["goal"]-report["train_tokens"]
    report["unique_roots"] = len(seen.roots)
    report["known_equivalence_classes"] = len(seen.equivalents)
    (out/"manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    return report


def verify(out, tokenizer):
    out = Path(out)
    report = json.loads((out/"manifest.json").read_text(encoding="utf-8"))
    require(report["equivalence_policy"] == EQUIVALENCE_VERSION, "equivalence version")
    require(report["teacher_data_included"] is False and
            report["training_admission"] == "pending_independent_review", "custody")
    seen = Seen()
    for split in ("ood", "dev", "train"):
        entry = report["splits"][split]
        require(hashes(out/split) == entry["files"], "release hash mismatch")
        stats = {f: blank_stats() for f in FAMILIES}
        for row, label in pairs(out, split):
            validate_pair(row, label)
            require(seen.reason(row) is None, "cross-split or within-split duplicate")
            seen.add(row)
            count = token_count(tokenizer, row, label)
            require(0 < count <= MAX_RECORD_TOKENS, "record length mismatch")
            update(stats[row["family"]], label, count)
        for f, s in stats.items():
            measured = finish(s)
            actual = entry["families"][f]
            for name in ("records", "tokens", "max_record_tokens", "length_histogram", "distinct_answer_values"):
                require(measured[name] == actual[name], f"stat mismatch: {split}/{f}/{name}")
            require(actual["records"] == actual["base_records"]+actual["extension_records"], "origin count")
            if split == "train":
                require(actual["tokens"] <= report["quotas"][f], "family quota exceeded")
            else:
                require(actual["extension_records"] == 0, "evaluation extension forbidden")
    require(len(seen.roots) == len(seen.prompts) == len(seen.equivalents) ==
            report["unique_roots"] == report["known_equivalence_classes"], "uniqueness mismatch")
    total = sum(x["tokens"] for x in report["splits"]["train"]["families"].values())
    require(total == report["train_tokens"] <= report["goal"] == sum(report["quotas"].values()), "token total")
    require(report["remaining"] == report["goal"]-total, "shortfall mismatch")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-root")
    p.add_argument("--out", required=True)
    p.add_argument("--tokenizer-path", required=True)
    p.add_argument("--verify-only", action="store_true")
    a = p.parse_args()
    tokenizer = v1.load_tokenizer(a.tokenizer_path)
    if not a.verify_only:
        if not a.source_root:
            p.error("--source-root required for build")
        assemble(build_sources(a.source_root), a.out, tokenizer)
    result = verify(a.out, tokenizer)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
