"""Select a topical arXiv subset and extend historical Coq notice evidence.

All inputs are existing verified repo-resident source indexes. The arXiv
subset is a partition of an existing reserve, not an additional corpus.
Coq evidence is limited to previously unattempted groups and exact historical
Git blob identities. Neither result establishes legal or training clearance.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from audit_arxiv_reserve import SOURCE as ARXIV
from audit_arxiv_reserve import canonical_id
from audit_wholesale_sources import digest, fetch, lines, sha
from harvest_public_code import tokenizer
from resolve_coq_rights import error_kind, resolve_group

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE / "theory-coq-plan.json").read_text())
TOPICS = {
    "learning_theory": (
        r"\b(?:PAC[- ]Bayes|PAC learning|statistical learning theory|VC dimension|"
        r"Rademacher complexity|sample complexity|generalization bound|generalisation bound|"
        r"regret bound|online learning|uniform convergence|minimax rate|excess risk|"
        r"neural tangent kernel|implicit bias|learning dynamics|distribution shift|"
        r"inductive bias|representation learning|algorithmic stability)\b"
    ),
    "optimization": (
        r"\b(?:stochastic gradient|gradient descent|gradient flow|convex optimization|"
        r"nonconvex optimization|proximal gradient|convergence rate|adaptive gradient|"
        r"mirror descent|operator splitting|accelerated gradient|saddle point|"
        r"variance reduction|optimization landscape|natural gradient|bilevel optimization|"
        r"coordinate descent|trust region|first.order method|optimization algorithm)\b"
    ),
    "algorithms_complexity": (
        r"\b(?:parameterized complexity|computational complexity|approximation algorithm|"
        r"randomized algorithm|polynomial.time algorithm|communication complexity|"
        r"algorithmic game theory|dynamic programming|fine.grained complexity|"
        r"proof complexity|circuit complexity|sublinear algorithm|streaming algorithm|"
        r"formal verification|model checking|automata theory|combinatorial optimization)\b"
    ),
    "model_architecture": (
        r"\b(?:transformer architecture|attention mechanism|self.attention|"
        r"mixture of experts|recurrent neural network|state.space model|"
        r"deep neural network|neural architecture|large language model|"
        r"mechanistic interpretability|representation geometry|activation patching|"
        r"in.context learning|model compression|knowledge distillation|"
        r"quantization|sparse neural|neural scaling law|recursive reasoning)\b"
    ),
    "experimental_methods": (
        r"\b(?:ablation study|ablation studies|controlled experiment|"
        r"causal inference|counterfactual|randomized controlled|"
        r"calibration error|reproducibility|statistical significance|"
        r"out.of.distribution|robustness evaluation|uncertainty quantification|"
        r"confidence interval|multiple testing|experimental design|"
        r"evaluation methodology|measurement error|replication study)\b"
    ),
}
PATTERNS = {name: re.compile(pattern, re.I) for name, pattern in TOPICS.items()}
METHOD = re.compile(
    r"\b(?:theorem|prove|proof|bound|algorithm|convergence|derive|estimator|"
    r"experiment|evaluate|measurement|analysis|assumption|counterexample|"
    r"complexity|empirical|causal|statistical|objective|training|gradient)\w*\b",
    re.I,
)
EXCLUDE = re.compile(r"\b(?:leaked test set|benchmark answer key|private credential)\b", re.I)
EVAL_PATH = re.compile(r"(?i)(?:^|[/_.-])(?:coqgym|proofnet|minif2f|heldout|sealed|benchmark[-_]data)(?:$|[/_.-])")


def write(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")


def jsonline(f, value):
    f.write(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n")


def topical(text):
    if EXCLUDE.search(text):
        return None
    terms = {m.group(0).casefold() for m in METHOD.finditer(text)}
    if len(terms) < 2:
        return None
    matches = {name: sorted({m.group(0).casefold() for m in p.finditer(text)}) for name, p in PATTERNS.items()}
    # Prefer specific learning/optimization theory over broad architecture
    # or generic statistics. Single topical phrase plus two method terms
    # qualifies for a heuristic candidate; retain the matched terms for review.
    for name in TOPICS:
        if matches[name]:
            return name, matches[name], len(terms)
    return None


def arxiv_scan(member_no, indexes, out):
    out.mkdir(parents=True, exist_ok=False)
    idx = indexes / "arxiv-reserve-combined-index" / "selected-rows.jsonl.gz"
    if digest(idx) != PLAN["arxiv"]["existing_index_sha256"]:
        raise ValueError("arXiv prior reserve mismatch")
    member = ARXIV["files"][member_no]
    path = fetch(ARXIV, member)
    if path.stat().st_size != member["bytes"]:
        raise ValueError("pinned member size mismatch")
    tok = tokenizer()
    counts, topics = Counter(), Counter()
    # Read the prior index in source order, rather than holding 2.5M rows in RAM.
    with (gzip.open(idx, "rt", encoding="utf-8") as f,
          lines(path, ARXIV["format"]) as source,
          gzip.open(out / "rows.jsonl.gz", "wt", encoding="utf-8") as dest):
        def selected():
            for line in f:
                row = json.loads(line)
                if row["member_no"] == member_no:
                    yield row

        records = selected()
        rec = next(records, None)
        for ordinal, line in enumerate(source):
            if rec is None:
                break
            if ordinal != rec["row"]:
                continue
            row = json.loads(line)
            text = row["text"]
            if canonical_id(row) != rec["arxiv_id"] or sha(text) != rec["text_sha256"]:
                raise ValueError("original abstract pointer mismatch")
            counts["screened_rows"] += 1
            counts["screened_positions"] += rec["positions"]
            label = topical(text)
            if label:
                topic, evidence, method_count = label
                n = len(tok.encode(text, add_special_tokens=False).ids)
                if n != rec["positions"]:
                    raise ValueError("abstract token count mismatch")
                jsonline(dest, {**rec, "topic": topic, "matched_terms": evidence,
                                "method_term_count": method_count, "topic_review": "pending"})
                counts["candidate_rows"] += 1
                counts["candidate_positions"] += n
                topics[topic] += n
            rec = next(records, None)
        if rec is not None:
            raise ValueError("incomplete abstract pointer scan")
    result = {
        "schema": "aleph.theory.subset.worker.v1", "member_no": member_no,
        "counts": dict(counts), "topic_positions": dict(topics),
        "index_sha256": digest(out / "rows.jsonl.gz"),
        "prior_index_sha256": PLAN["arxiv"]["existing_index_sha256"],
        "tokenizer_sha256": PLAN["tokenizer_sha256"], "admitted_positions": 0,
    }
    write(out / "receipt.json", result)
    print(json.dumps(result), flush=True)


def arxiv_combine(root, out):
    out.mkdir(parents=True, exist_ok=False)
    records, roots = [], set()
    counts = Counter()
    for member in (0, 1):
        base = root / f"theory-{member}"
        rec = json.loads((base / "receipt.json").read_text())
        path = base / "rows.jsonl.gz"
        if (rec["member_no"] != member or rec["index_sha256"] != digest(path)
                or rec["prior_index_sha256"] != PLAN["arxiv"]["existing_index_sha256"]
                or rec["tokenizer_sha256"] != PLAN["tokenizer_sha256"]):
            raise ValueError("topic worker receipt mismatch")
        actual = Counter()
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if row["root"] in roots:
                    raise ValueError("duplicate original abstract root")
                roots.add(row["root"])
                records.append(row)
                actual["candidate_rows"] += 1
                actual["candidate_positions"] += row["positions"]
        if any(rec["counts"].get(k, 0) != v for k, v in actual.items()):
            raise ValueError("topic candidate totals mismatch")
        counts.update(rec["counts"])
    quotas = PLAN["arxiv"]["topic_quotas"]
    by_topic = Counter()
    selected = []
    for row in sorted(records, key=lambda x: sha("learning-theory-v1:" + x["root"])):
        n, topic = row["positions"], row["topic"]
        if by_topic[topic] + n > quotas[topic]:
            continue
        selected.append(row)
        by_topic[topic] += n
    selected.sort(key=lambda x: (x["member_no"], x["row"]))
    path = out / "selected-rows.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for row in selected:
            jsonline(f, row)
    result = {
        "schema": "aleph.theory.subset.v1", "counts": dict(counts),
        "selected_rows": len(selected), "selected_positions": sum(by_topic.values()),
        "topic_positions": dict(by_topic), "index_sha256": digest(path),
        "existing_reserve_sha256": PLAN["arxiv"]["existing_index_sha256"],
        "new_candidate_positions": 0, "admitted_positions": 0, "training_ready": False,
        "boundary": "Lexical topical shortlist inside the existing arXiv reserve; subject review required.",
    }
    write(out / "receipt.json", result)
    print(json.dumps(result), flush=True)


def coq_groups(indexes):
    base = indexes / "wholesale-coq-repaired-row-index"
    old = indexes / "wholesale-coq-repaired-rights-evidence" / "rights-evidence.jsonl"
    src = base / "rows.jsonl"
    if (digest(src) != PLAN["coq"]["source_row_index_sha256"]
            or digest(old) != PLAN["coq"]["prior_rights_index_sha256"]):
        raise ValueError("Coq prior evidence mismatch")
    groups = defaultdict(list)
    with src.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            origin = row.get("coq_origin")
            if row["decision"] != "rights_hold" or not origin:
                continue
            ref = "HEAD" if origin["sha_matches_blob"] else origin["source_sha1"]
            groups[(origin["repo"], ref)].append(row)
    order = sorted(groups, key=lambda key: (-sum(row["positions"] for row in groups[key]), key))
    old_positions = Counter()
    with old.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["decision"] == "permissive_notice_candidate":
                old_positions[row["evidence_type"]] += row["positions"]
    start = PLAN["coq"]["prior_group_budget"]
    tail = order[start:start + PLAN["coq"]["new_group_budget"]]
    return groups, tail, old_positions


def coq_scan(partition, indexes, out):
    out.mkdir(parents=True, exist_ok=False)
    groups, tail, prior = coq_groups(indexes)
    tasks = tail[partition::PLAN["coq"]["partitions"]]
    counts = Counter()
    cache = {}
    reports = []
    roots, hashes = set(), set()
    path = out / "rows.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for repo, ref in tasks:
            rows = groups[repo, ref]
            n = sum(x["positions"] for x in rows)
            counts["attempted_positions"] += n
            if ref == "HEAD":
                counts["blob_only_hold_positions"] += n
                continue
            if EVAL_PATH.search(repo):
                counts["eval_path_hold_positions"] += n
                continue
            try:
                evidence = resolve_group(repo, ref, rows, cache)
            except (ValueError, OSError, KeyError) as exc:
                counts["unresolved_positions"] += n
                reports.append({"repo": repo, "ref": ref, "error": error_kind(exc), "positions": n})
                continue
            local = Counter()
            for row in evidence:
                n = row["positions"]
                if EVAL_PATH.search(row["path"]):
                    local["eval_path_hold_positions"] += n
                    continue
                if row["decision"] != "permissive_notice_candidate":
                    local[row["decision"] + "_positions"] += n
                    continue
                if row["evidence_type"] != "historical_commit" or row["evidence_commit"] != ref:
                    raise ValueError("nonhistorical candidate escaped filter")
                root = "git:" + row["repo"].casefold() + ":" + row["path"]
                if root in roots or row["text_sha256"] in hashes:
                    local["duplicate_positions"] += n
                    continue
                roots.add(root)
                hashes.add(row["text_sha256"])
                jsonline(f, {**row, "root": root, "rights_status": "review_required"})
                local["candidate_rows"] += 1
                local["candidate_positions"] += n
            counts.update(local)
            reports.append({"repo": repo, "ref": ref, "counts": dict(local)})
            print(json.dumps(reports[-1]), flush=True)
    disposition = sum(v for k, v in counts.items() if k.endswith("_positions") and k != "attempted_positions")
    if disposition != counts["attempted_positions"]:
        raise ValueError("Coq dispositions do not reconcile")
    result = {
        "schema": "aleph.coq.extension.worker.v1", "partition": partition, "groups": len(tasks),
        "counts": dict(counts), "prior_permissive_positions": dict(prior),
        "index_sha256": digest(path), "prior_evidence_sha256": PLAN["coq"]["prior_rights_index_sha256"],
        "admitted_positions": 0, "training_ready": False,
    }
    write(out / "receipt.json", result)
    write(out / "reports.json", reports)
    print(json.dumps(result), flush=True)


def coq_combine(root, indexes, out):
    out.mkdir(parents=True, exist_ok=False)
    _, _, prior = coq_groups(indexes)
    old = indexes / "wholesale-coq-repaired-rights-evidence" / "rights-evidence.jsonl"
    roots, hashes = set(), set()
    with old.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["decision"] == "permissive_notice_candidate":
                roots.add("git:" + row["repo"].casefold() + ":" + row["path"])
                hashes.add(row["text_sha256"])
    counts = Counter()
    path = out / "selected-rows.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for partition in range(PLAN["coq"]["partitions"]):
            base = root / f"coq-extension-{partition}"
            rec = json.loads((base / "receipt.json").read_text())
            src = base / "rows.jsonl.gz"
            if (rec["partition"] != partition or rec["index_sha256"] != digest(src)
                    or rec["prior_evidence_sha256"] != PLAN["coq"]["prior_rights_index_sha256"]):
                raise ValueError("Coq evidence worker mismatch")
            actual = Counter()
            with gzip.open(src, "rt", encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    actual["candidate_rows"] += 1
                    actual["candidate_positions"] += row["positions"]
                    if row["root"] in roots or row["text_sha256"] in hashes:
                        counts["global_duplicate_positions"] += row["positions"]
                        continue
                    roots.add(row["root"])
                    hashes.add(row["text_sha256"])
                    jsonline(f, row)
                    counts["selected_positions"] += row["positions"]
                    counts["selected_rows"] += 1
            if any(rec["counts"].get(k, 0) != v for k, v in actual.items()):
                raise ValueError("Coq worker counts disagree")
            counts["worker_candidate_positions"] += actual["candidate_positions"]
            counts["groups_attempted"] += rec["groups"]
    result = {
        "schema": "aleph.coq.extension.v1", "counts": dict(counts),
        "prior_permissive_positions": dict(prior), "index_sha256": digest(path),
        "original_rows_sha256": PLAN["coq"]["source_row_index_sha256"],
        "prior_evidence_sha256": PLAN["coq"]["prior_rights_index_sha256"],
        "admitted_positions": 0, "training_ready": False,
        "boundary": "Additional historical exact-blob and nearest permissive-notice candidates; "
                    "rights review pending.",
    }
    write(out / "receipt.json", result)
    print(json.dumps(result), flush=True)


def self_test():
    assert topical("We prove a sample complexity bound under a realizability assumption.")[0] == "learning_theory"
    text = "We derive a convergence rate for stochastic gradient descent and analyze variance."
    assert topical(text)[0] == "optimization"
    assert topical("We study flowers.") is None
    assert EVAL_PATH.search("src/coqgym/file.v")
    assert not EVAL_PATH.search("src/algebra/file.v")
    print("PASS: topical shortlist and evaluation-path checks")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("self-test", "arxiv-scan", "arxiv-combine", "coq-scan", "coq-combine"))
    p.add_argument("--member", type=int)
    p.add_argument("--partition", type=int)
    p.add_argument("--indexes", type=Path)
    p.add_argument("--input", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.action == "self-test":
        self_test()
    elif a.action == "arxiv-scan":
        arxiv_scan(a.member, a.indexes, a.out)
    elif a.action == "arxiv-combine":
        arxiv_combine(a.input, a.out)
    elif a.action == "coq-scan":
        coq_scan(a.partition, a.indexes, a.out)
    else:
        coq_combine(a.input, a.indexes, a.out)
