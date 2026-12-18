"""TF-08: stage exact token-matched response-only curricula, with no model access."""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from datagoblin.hashing import sha256_file, sha256_json
from datagoblin.serialization import canonical_json

from .tasks import FAMILIES, generate_tasks, public_task, reference_answer, verify
from .tf07_factory import SUITE_SEED as PREVIOUS_SEED

SEED = 880081
SELECT_SEED = 880082
CONTEXT = 2048
MAX_PRESENTATIONS = 4
EPOCHS = 2
FORMAT = "tf08.separate-prefix-target.v1"
HASH = re.compile(r"[0-9a-f]{64}")


class ByteFixture:
    """Deliberately artificial tokenizer for the offline engineering audit."""

    eos = 256
    def __init__(self):
        self.identity = {"kind": "byte_fixture", "vocab": 257, "eos": 256}

    def encode(self, text):
        return list(text.encode("utf-8"))


class LocalTokenizer:
    """Read only an explicitly pinned tokenizer.json; never fetch or load weights."""

    def __init__(self, path, expected, eos):
        if not HASH.fullmatch(expected) or path.is_symlink() or not path.is_file():
            raise ValueError("require a local tokenizer file and exact SHA-256")
        if sha256_file(path) != expected:
            raise ValueError("tokenizer digest mismatch")
        import tokenizers
        from tokenizers import Tokenizer

        self.backend = Tokenizer.from_file(str(path))
        self.backend.no_padding()
        self.backend.no_truncation()
        if type(eos) is not int or self.backend.id_to_token(eos) is None:
            raise ValueError("invalid declared EOS token")
        self.eos = eos
        self.identity = {
            "kind": "local_tokenizers_json", "sha256": expected, "version": tokenizers.__version__,
            "eos": eos, "eos_piece": self.backend.id_to_token(eos),
            "vocab": self.backend.get_vocab_size(with_added_tokens=True),
        }

    def encode(self, text):
        return self.backend.encode(text, add_special_tokens=False).ids


def problem_digest(task):
    return sha256_json({"family": task["family"], "input": task["input"]})


def structural_signature(task):
    """Finite template normalization, not a general graph-isomorphism solver."""
    family, w = task["family"], task["input"]
    if family == "graph_route":
        idx = {n: i for i, n in enumerate(w["nodes"])}
        shape = [len(idx), idx[w["start"]], idx[w["goal"]],
                 sorted((idx[a], idx[b], cost) for a, b, cost in w["edges"])]
    elif family == "constraint_assignment":
        idx = {n: i for i, n in enumerate(w["variables"])}
        shape = [len(idx), w["colors"], sorted((idx[a], idx[b]) for a, b in w["different"]),
                 sorted((idx[a], value) for a, value in w["fixed"].items()),
                 sorted(sorted(idx[a] for a in group) for group in w["all_different"])]
    elif family == "evidence_retrieval":
        q = w["query"]
        # For the development current-fact grammar, aliases and absolute epochs are nuisance variables.
        if q["resolve_alias"]:
            raise ValueError("TF-08 diagnostic supports development grammar only")
        shape = [q["attribute"], sorted(
            (d["subject"] == q["subject"], d["attribute"], d["value"], d["epoch"] - q["epoch"], d["active"])
            for d in w["documents"]
        )]
    elif family == "table_transform":
        idx = {g: i for i, g in enumerate(sorted(w["multipliers"]))}
        shape = [w["minimum_amount"], sorted((idx[g], v) for g, v in w["multipliers"].items()),
                 sorted((idx[r["group"]], r["amount"], r["keep"]) for r in w["records"])]
    else:
        shape = w
    return sha256_json([family, shape])


def structure_report(tasks):
    """Count exposed train/calibration structure collisions separately from exact IDs."""
    result = {}
    for f in FAMILIES:
        tr = [structural_signature(t) for t in tasks if t["family"] == f and t["split"] == "train"]
        dev = [structural_signature(t) for t in tasks if t["family"] == f and t["split"] == "calibration"]
        overlap = set(tr) & set(dev)
        result[f] = {
            "train_distinct": len(set(tr)), "calibration_distinct": len(set(dev)),
            "shared_signatures": len(overlap), "calibration_rows_overlapping": sum(x in overlap for x in dev),
        }
    return result


def read_exclusions(path, expected):
    """Consume only operator-supplied digest exclusions, never reserved task bytes."""
    if not HASH.fullmatch(expected) or path.is_symlink() or sha256_file(path) != expected:
        raise ValueError("exclusion manifest digest mismatch")
    value = json.loads(path.read_text(encoding="utf-8"))
    if set(value) != {"schema", "problem_digests"} or value["schema"] != "tf08.exclusions.v1":
        raise ValueError("invalid exclusion schema")
    digests = value["problem_digests"]
    if not isinstance(digests, list) or not all(isinstance(x, str) and HASH.fullmatch(x) for x in digests):
        raise ValueError("exclusions must be full problem digests")
    if len(set(digests)) != len(digests):
        raise ValueError("duplicate exclusion digest")
    return set(digests)


def render(task, codec):
    if task["split"] not in ("train", "calibration"):
        raise ValueError("only public development data allowed")
    public = public_task(task)
    target = reference_answer(task)
    receipt = verify(task, target)
    if not receipt["passed"]:
        raise ValueError("reference answer failed")
    prefix = canonical_json({"task": public}) + "\nANSWER:\n"
    answer = canonical_json(target)
    prompt_ids = codec.encode(prefix)
    response_ids = [*codec.encode(answer), codec.eos]
    ids = prompt_ids + response_ids
    if not prompt_ids or len(response_ids) < 2:
        raise ValueError("empty prompt or target")
    if len(ids) > CONTEXT:
        return None
    if any(type(x) is not int or x < 0 or x >= codec.identity["vocab"] for x in ids):
        raise ValueError("invalid token ID")
    # A shifted causal LM predicts each response token using the preceding token.
    # No prompt token receives loss, and no target is truncated or padded.
    labels = [*([-100] * len(prompt_ids)), *response_ids]
    return {
        "root": task["lineage_id"], "family": task["family"], "split": task["split"],
        "task_digest": task["task_digest"], "problem_digest": problem_digest(task),
        "generator": task["generator_id"], "rights": task["provenance"]["rights"],
        "input": {"task": public}, "target": target, "verification": receipt,
        "input_ids": ids, "labels": labels, "prompt_tokens": len(prompt_ids),
        "response_tokens": len(response_ids), "nonpadding_tokens": len(ids),
        "training_ready": False, "format": FORMAT,
    }


def key(row):
    return row["family"], row["prompt_tokens"], row["response_tokens"]


def public_tokens(row):
    return frozenset(re.findall(r"[\w.+-]+", canonical_json(row["input"]).lower()))


def dist(a, b):
    return Fraction(len(a ^ b), max(1, len(a | b)))


def pair(rows, seed=SELECT_SEED):
    """Identical family/prompt/response slots; unmatched singleton roots stay excluded."""
    buckets = defaultdict(list)
    if len({r["root"] for r in rows}) != len(rows) or any(r["split"] != "train" for r in rows):
        raise ValueError("unique train roots required")
    for row in rows:
        buckets[key(row)].append(row)
    rng = random.Random(seed)
    uniform, novelty = [], []
    singleton = Counter()
    work = 0
    history = defaultdict(list)
    for (family, _, _), candidates in sorted(buckets.items()):
        candidates = sorted(candidates, key=lambda r: r["root"])
        rng.shuffle(candidates)
        count = len(candidates) // 2
        if count == 0:
            singleton[family] += 1
            continue
        uniform.extend(candidates[:count])
        remaining = candidates[:]
        views = {r["root"]: public_tokens(r) for r in remaining}
        for _ in range(count):
            if history[family]:
                scores = [
                    min(dist(views[r["root"]], h) for h in history[family]) for r in remaining
                ]
                work += len(remaining) * len(history[family])
                j = max(range(len(scores)), key=scores.__getitem__)
            else:
                j = 0
            chosen = remaining.pop(j)
            novelty.append(chosen)
            history[family].append(views[chosen["root"]])
    if [key(r) for r in uniform] != [key(r) for r in novelty]:
        raise AssertionError("token schedule mismatch")
    return uniform, novelty, dict(singleton), work


def schedule(uniform, novelty):
    """Use the same deterministic slot order for each epoch in both alternatives."""
    if len(uniform) != len(novelty) or [key(r) for r in uniform] != [key(r) for r in novelty]:
        raise ValueError("unmatched schedules")
    order = list(range(len(uniform)))
    rng = random.Random(SELECT_SEED + 1)
    orders = []
    for _ in range(EPOCHS):
        rng.shuffle(order)
        orders.append(order[:])
    counts = Counter(r["root"] for rows in (uniform, novelty) for r in rows)
    if counts and max(counts.values()) * EPOCHS > MAX_PRESENTATIONS:
        raise ValueError("shared root exposure cap exceeded")
    return orders


def write_jsonl(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(canonical_json(row) + "\n")


def stage(codec, out, per_family=96, excluded=(), custody_sha=None):
    if out.exists() or type(per_family) is not int or not 4 <= per_family <= 128:
        raise ValueError("fresh output and per_family 4..128 required")
    if codec.identity["kind"] != "byte_fixture" and not custody_sha:
        raise ValueError("local tokenizer requires operator digest exclusion manifest")
    old = generate_tasks(seed=PREVIOUS_SEED, per_family=12, development_only=True)
    denied = set(excluded) | {problem_digest(t) for t in old}
    tasks = generate_tasks(seed=SEED, per_family=per_family, excluded_worlds=denied, development_only=True)
    if any(problem_digest(t) in denied for t in tasks):
        raise AssertionError("exclusion violation")
    if len({problem_digest(t) for t in tasks}) != len(tasks):
        raise AssertionError("duplicate world")
    rows, overlength = [], Counter()
    for task in tasks:
        row = render(task, codec)
        if row is None:
            overlength[f"{task['split']}/{task['family']}"] += 1
        else:
            rows.append(row)
    train = [r for r in rows if r["split"] == "train"]
    dev = [r for r in rows if r["split"] == "calibration"]
    uniform, novelty, singleton, work = pair(train)
    orders = schedule(uniform, novelty)
    u, n = {r["root"] for r in uniform}, {r["root"] for r in novelty}
    family = {}
    for f in FAMILIES:
        uf = [r for r in uniform if r["family"] == f]
        nf = [r for r in novelty if r["family"] == f]
        family[f] = {
            "eligible_train": sum(r["family"] == f for r in train),
            "selected_per_arm": len(uf), "different_roots": len({r["root"] for r in uf} - {r["root"] for r in nf}),
            "nonpadding_per_epoch": sum(r["nonpadding_tokens"] for r in uf),
            "response_per_epoch": sum(r["response_tokens"] for r in uf),
            "singleton_roots": singleton.get(f, 0),
            "calibration": sum(r["family"] == f for r in dev),
        }
    out.mkdir(parents=True)
    for name, data in (("uniform.candidates.jsonl", uniform), ("novelty.candidates.jsonl", novelty)):
        write_jsonl(out / name, data)
    # Never write evaluation targets to the model-facing file.
    write_jsonl(out / "calibration.public.jsonl", (
        {k: r[k] for k in ("root", "family", "task_digest", "input")} for r in dev
    ))
    write_jsonl(out / "calibration.verifier.jsonl", (
        {k: r[k] for k in ("root", "task_digest", "target", "verification")} for r in dev
    ))
    (out / "schedule.json").write_text(canonical_json(orders) + "\n", encoding="utf-8")
    files = {p.name: sha256_file(p) for p in sorted(out.iterdir())}
    total = sum(r["nonpadding_tokens"] for r in uniform) * EPOCHS
    supervised = sum(r["response_tokens"] for r in uniform) * EPOCHS
    # Coverage is an engineering threshold only; no fit/promotion gate.
    ready = all(v["selected_per_arm"] >= 4 and v["calibration"] >= 8 for v in family.values())
    ready = ready and bool(u - n)
    result = {
        "schema": "TF-08/v1", "scope": "public synthetic development candidate staging",
        "training_ready": False, "checkpoint_access": False, "model_calls": 0, "tokenizer": codec.identity,
        "format": FORMAT, "context": CONTEXT, "epochs": EPOCHS, "presentation_cap": MAX_PRESENTATIONS,
        "pool_tasks": len(tasks), "reference_checks": len(tasks), "overlength": dict(overlength),
        "custody_manifest_sha256": custody_sha, "excluded_problem_count": len(denied),
        "suite_digest": sha256_json(tasks), "source_sha256": {
            name: sha256_file(Path(__file__).parent / name)
            for name in ("tf08_budget.py", "tf07_factory.py", "tasks.py")
        },
        "family": family, "structural_diagnostics": structure_report(tasks),
        "matched_slots_per_epoch": len(uniform), "shared_roots": len(u & n),
        "different_roots_per_arm": len(u - n), "nonpadding_per_arm": total,
        "supervised_per_arm": supervised, "selector_distance_comparisons": work,
        "calibration_rows": len(dev), "files": files,
        "decision": "STAGING_COVERAGE_OK" if ready else "INSUFFICIENT_MATCHED_COVERAGE",
        "structurally_disjoint_readout": False, "checkpoint_training_authorized": False,
    }
    (out / "manifest.json").write_text(canonical_json(result) + "\n", encoding="utf-8")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--per-family", type=int, default=96)
    p.add_argument("--fixture", action="store_true")
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--tokenizer-sha256")
    p.add_argument("--eos-id", type=int)
    p.add_argument("--exclusions", type=Path)
    p.add_argument("--exclusions-sha256")
    a = p.parse_args()
    supplied = [a.tokenizer, a.tokenizer_sha256, a.eos_id, a.exclusions, a.exclusions_sha256]
    if a.fixture:
        if any(v is not None for v in supplied):
            p.error("fixture mode cannot use operator inputs")
        codec, excluded = ByteFixture(), set()
    else:
        if any(v is None for v in supplied):
            p.error("local tokenizer, SHA-256, EOS ID and pinned exclusions required")
        codec = LocalTokenizer(a.tokenizer, a.tokenizer_sha256, a.eos_id)
        excluded = read_exclusions(a.exclusions, a.exclusions_sha256)
    result = stage(codec, a.out, a.per_family, excluded, a.exclusions_sha256)
    print("TF08_SUMMARY " + canonical_json(result))


if __name__ == "__main__":
    main()
