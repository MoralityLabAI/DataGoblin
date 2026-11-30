"""Original finite MeTTa programs with Python reference semantics and native Hyperon replay."""
from __future__ import annotations

import argparse
import gzip
import itertools
import json
import random
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np
from harvest_public_code import tokenizer
from replay_games_prior import Screen, need, sha, synthetic_prior

NAMESPACE = "aleph-metta-finite-v1-20261130"
SEED = 202611301748
VERSION = "0.2.10"
TOKENIZER_SHA = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
LANE = "metta_symbolic"
FAMILIES = ("relation_projection", "repeated_variable", "nested_pattern",
            "acyclic_rewrite", "rule_alternatives", "integer_program")


def compact(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"))


def render(x):
    return "("+ " ".join(render(v) for v in x)+")" if isinstance(x, tuple) else str(x)


def signatures(rows):
    return [sorted(map(render, r)) for r in rows]


def relation_world(rng, family):
    n, m = rng.randint(7, 12), rng.randint(4, 8)
    labels = [f"n{i}" for i in range(n)]
    groups = [f"g{i}" for i in range(m)]
    attrs = ["amber", "azure", "gray", "green", "violet"]
    if family == "relation_projection":
        possible = list(itertools.product(labels, groups, attrs))
        rows = rng.sample(possible, rng.randint(18, 38))
        choices = rng.sample(list(itertools.product(groups, attrs)), 5)
        facts = [("Rel", a, b, c) for a, b, c in rows]
        queries = [f"(match &self (Rel $x {b} {c}) $x)" for b, c in choices]
        answers = [[a for a, b0, c0 in rows if b == b0 and c == c0] for b,c in choices]
    elif family == "repeated_variable":
        possible = list(itertools.product(labels, repeat=2))
        rows = rng.sample(possible, rng.randint(18, min(44, len(possible))))
        rows = sorted(set(rows) | {(a, a) for a in rng.sample(labels, rng.randint(1, 4))})
        src = rng.sample(labels, 4)
        facts = [("Edge", a, b) for a, b in rows]
        queries = ["(match &self (Edge $x $x) $x)"] + [
            f"(match &self (Edge {a} $y) (Found {a} $y))" for a in src]
        answers = [[a for a, b in rows if a == b]] + [
            [("Found", a, b) for a0, b in rows if a == a0] for a in src]
    else:
        possible = list(itertools.product(labels, groups, attrs))
        rows = rng.sample(possible, rng.randint(18, 38))
        choices = rng.sample(attrs, 4)
        facts = [("Node", ("Pair", a, b), c) for a,b,c in rows]
        queries = [f"(match &self (Node (Pair $x $y) {c}) (Found $y $x))" for c in choices]
        answers = [[("Found", b, a) for a,b,c0 in rows if c == c0] for c in choices]
        queries.append("(match &self (Node (Pair $x $y) absent) $x)")
        answers.append([])
    if not any(answers) or all(len(a) <= 1 for a in answers):
        return None
    return facts, queries, answers


def rewrite_world(rng, family):
    n = rng.randint(7, 12)
    labels = [f"f{i}" for i in range(n)]
    if family == "acyclic_rewrite":
        # Ground symbols rewrite through a randomized acyclic graph to a leaf.
        nexts = {i: rng.randrange(i+1, n) for i in range(n-2)}
        leaves = {n-2: f"out{rng.randrange(20)}", n-1: f"out{rng.randrange(20,40)}"}
        facts = [("=", (labels[i],), (labels[j],)) for i,j in nexts.items()]
        facts += [("=", (labels[i],), a) for i,a in leaves.items()]
        targets = rng.sample(range(n), 5)
        queries = [render((labels[i],)) for i in targets]
        answers = []
        for i in targets:
            while i in nexts:
                i = nexts[i]
            answers.append([leaves[i]])
    elif family == "rule_alternatives":
        # Disjoint ground alternatives, preserve multiplicity of branches.
        facts, answers = [], []
        targets = rng.sample(range(n), 5)
        table = {i: rng.sample(range(40), rng.randint(1, 5)) for i in range(n)}
        for i, vals in table.items():
            facts.extend(("=", ("Lookup", labels[i]), f"v{x}") for x in vals)
        queries = [render(("Lookup", labels[i])) for i in targets]
        answers = [[f"v{x}" for x in table[i]] for i in targets]
    else:
        # Ground arithmetic definitions on a DAG. Every query is a bounded exact integer.
        constants = [rng.randint(1, 12) for _ in range(3)]
        values = list(constants)
        facts = [("=", (labels[i],), x) for i,x in enumerate(constants)]
        for i in range(3, n):
            a, b = rng.sample(range(i), 2)
            op = rng.choice(("+", "-", "*"))
            value = values[a]+values[b] if op == "+" else values[a]-values[b] \
                if op == "-" else values[a]*values[b]
            if abs(value) > 100000:
                return None
            facts.append(("=", (labels[i],), (op, (labels[a],), (labels[b],))))
            values.append(value)
        targets = rng.sample(range(3, n), 4)
        queries = [render((labels[i],)) for i in targets]
        answers = [[values[i]] for i in targets]
    return facts, queries, answers


def instance(family, seed):
    rng = random.Random(seed)
    item = relation_world(rng, family) if family in FAMILIES[:3] else rewrite_world(rng, family)
    if item is None:
        return None
    facts, queries, answers = item
    rng.shuffle(facts)
    expected = signatures(answers)
    source = "\n".join(render(fact) for fact in facts)
    program = source+"\n"+"\n".join("!"+q for q in queries)
    root = "metta-finite-v1:"+family+":"+sha(compact({"facts": sorted(map(render, facts)), "queries": queries}))
    text = ("Evaluate the following finite MeTTa program. Give the result multiset for "
            "each evaluation in order; preserve duplicate branches and empty results.\n"
            +program+"\nResults: "+compact(expected))
    proof = sha(compact({"program": program, "expected": expected, "runtime": VERSION}))
    return root, text, proof, program, expected


def native_check(program, expected):
    from hyperon import MeTTa

    runner = MeTTa()
    actual = [sorted(str(atom) for atom in group) for group in runner.run(program)]
    return actual == expected, actual


def self_test():
    need(version("hyperon") == VERSION, "Hyperon version mismatch")
    for f in FAMILIES:
        count = Counter()
        for i in range(24):
            a = instance(f, SEED+i)
            need(a == instance(f, SEED+i), "nondeterministic source")
            if a is None:
                count["source_hold"] += 1
                continue
            agree, actual = native_check(a[3], a[4])
            count["agree" if agree else "mismatch"] += 1
            if not agree and count["mismatch"] == 1:
                print(compact({"family": f, "first_mismatch": {"expected": a[4], "actual": actual}}),
                      flush=True)
        # The scale worker holds an entire family if smoke agreement is imperfect.
        print(compact({"family": f, "smoke": dict(count)}), flush=True)


def generate(indexes, out, budget, max_attempts, only_family=None):
    need(version("hyperon") == VERSION, "Hyperon version mismatch")
    out.mkdir(parents=True, exist_ok=False)
    tok = tokenizer()
    prior = synthetic_prior(indexes, tok)
    screen = Screen(prior)
    source_sha = sha(Path(__file__).read_bytes())
    # Bind the earlier real MeTTa source manifest; exact normalized program identities
    # and private token-window screening still run on the authorized corpus host.
    prior_metta = indexes/"aleph-first-tranche-metta-index"/"selected-files.jsonl"
    need(sha(prior_metta.read_bytes()) ==
         "3bbe00d13aa45cde47bd5247ee5dca15cfe3d1a71c28cf12985bcaee424bb13e",
         "prior MeTTa index mismatch")
    old_program_hashes = {json.loads(line)["source_sha256"] for line in
                          prior_metta.read_text(encoding="utf-8").splitlines()}
    total, reports = Counter(), []
    for j, family in enumerate(FAMILIES):
        if only_family is not None and family != only_family:
            continue
        counts, lengths = Counter(), Counter()
        dest = out/family
        dest.mkdir()
        # Qualification is per family. Unknown runtime behavior is a hold, not a label.
        for i in range(32):
            a = instance(family, SEED+i)
            if a is None:
                continue
            agree, _ = native_check(a[3], a[4])
            counts["smoke_agree" if agree else "smoke_mismatch"] += 1
        if counts["smoke_mismatch"] or counts["smoke_agree"] < 8:
            r = {"family": family, "status": "native_semantics_hold", "counts": dict(counts)}
            reports.append(r)
            print(compact(r), flush=True)
            continue
        path = dest/"rows.jsonl.gz"
        with path.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as f:
            for i in range(max_attempts):
                if counts["selected_positions"] >= budget-512:
                    break
                counts["attempts"] += 1
                if i % 500 == 0:
                    print(compact({"family": family, "progress": dict(counts)}), flush=True)
                seed = SEED+j*10_000_000+i
                a = instance(family, seed)
                if a is None:
                    counts["source_hold"] += 1
                    continue
                root, text, proof, program, expected = a
                if sha(program) in old_program_hashes:
                    counts["prior_source_hold"] += 1
                    continue
                ids = np.asarray(tok.encode(text, add_special_tokens=False).ids, dtype=np.uint32)
                n = len(ids)
                if not 96 <= n <= min(8192, budget-counts["selected_positions"]):
                    counts["length_hold"] += 1
                    continue
                agree, actual = native_check(program, expected)
                if not agree:
                    counts["native_mismatch"] += 1
                    continue
                reason = screen.evaluate(root, ids)
                counts[reason+"_rows"] += 1
                counts[reason+"_positions"] += n
                if reason != "selected":
                    continue
                lengths[str(sum(map(len, actual)))] += 1
                row = {"root": root, "canonical_root": root, "doc_id": root, "family": family,
                       "lane": LANE, "parent_lane": LANE, "objective": "next_token",
                       "view": "checked_metta_program", "verification": "native_hyperon_python_oracle",
                       "source_repo": "MoralityLabAI/DataGoblin", "source_uri": "generated:"+NAMESPACE,
                       "source_revision": source_sha, "source_path": f"{family}/{i}",
                       "source_sha256": sha(text), "verification_receipt_sha256": proof,
                       "native_result_sha256": sha(compact(actual)), "runtime": "hyperon=="+VERSION,
                       "generator_seed": seed, "generator_namespace": NAMESPACE,
                       "rights": "original_generated_synthetic", "rights_status": "pending_intake_review",
                       "custody": "candidate", "train_designated": True, "text": text,
                       "frozen_tokenizer_positions": n}
                f.write((compact(row)+"\n").encode())
        # Full replay of persisted rows, with the native runtime checked again.
        checked = Counter()
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                a = instance(family, row["generator_seed"])
                need(a is not None and a[:3] == (row["root"], row["text"],
                     row["verification_receipt_sha256"]), "source regeneration mismatch")
                agree, actual = native_check(a[3], a[4])
                need(agree and sha(compact(actual)) == row["native_result_sha256"], "runtime replay mismatch")
                n = len(tok.encode(row["text"], add_special_tokens=False).ids)
                need(n == row["frozen_tokenizer_positions"], "token mismatch")
                checked["positions"] += n
                checked["rows"] += 1
        need(checked["positions"] == counts["selected_positions"]
             and checked["rows"] == counts["selected_rows"], "persisted count mismatch")
        need(path.stat().st_size < 20*1024*1024, "oversized payload")
        r = {"family": family, "status": "candidate_only", "counts": dict(counts),
             "result_count_distribution": dict(lengths), "compressed_sha256": sha(path.read_bytes()),
             "compressed_bytes": path.stat().st_size, "full_native_replay_verified": True}
        reports.append(r)
        total.update(checked)
        (dest/"receipt.json").write_text(json.dumps(r, indent=2, sort_keys=True)+"\n")
        print(compact(r), flush=True)
    result = {"schema": "aleph.metta-finite-native.v1", "namespace": NAMESPACE,
              "runtime": "hyperon=="+VERSION, "generator_sha256": source_sha,
              "tokenizer_sha256": TOKENIZER_SHA, "prior_synthetic": prior[3],
              "budget_per_family": budget, "max_attempts_per_family": max_attempts,
              "families": reports, "counts": dict(total), "admitted_positions": 0,
              "training_ready": False, "boundary": "Scoped finite semantics, exact result multisets, "
              "no general interpreter correctness or novel private-corpus claim."}
    (out/"SUMMARY.json").write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")
    print(compact(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--indexes", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--positions", type=int, default=2_000_000)
    p.add_argument("--max-attempts", type=int, default=20000)
    p.add_argument("--family", choices=FAMILIES)
    a = p.parse_args()
    if a.self_test:
        self_test()
    else:
        need(a.indexes is not None and a.out is not None and 10000 <= a.positions <= 2000000,
             "invalid workload")
        generate(a.indexes, a.out, a.positions, a.max_attempts, a.family)
