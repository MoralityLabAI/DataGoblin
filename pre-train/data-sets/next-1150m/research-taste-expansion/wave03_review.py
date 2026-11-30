"""Review routing for measured wave 03; no rights or admission authorization."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ARTIFACT_SHA = "60df9e2089bed1f5f2cf6de07280e54137576555cefcfd3ae976d7b665289c45"
EVAL = re.compile(
    r"(?:^|/)(?:system-prompts|audit-grader|evaluation-tasks|add-evaluation|add-eval|"
    r"served_lm_eval|ifbench|reviewer-prompt)(?:[._/-]|$)", re.I,
)
METHOD_PROJECT = re.compile(
    r"^\.agents/projects/(?:linear_ce_loss|fused_cross_entropy_gpu|dpo_levanter|grugformer|"
    r"2026-09-09_tasktrove_clean)(?:[._/-]|$)", re.I,
)
METHOD_DOC = re.compile(
    r"(?:^|/)(?:docs/(?:reproducibility/|model-cards/|references/(?:perplexity-gap-analysis|"
    r"snowball-family-tree|low-value-scoring|gdn2-kernels|hbm-optimization)|"
    r"recipes/(?:rl-experiments|add_scaling_heuristic|offline-dspark)|"
    r"dev-guide/research-engineering|design/(?:actor-lro|grug-backward-flow-logging)|"
    r"LoRA\.md|Fine-Tuning\.md|Training-On-Your-Data\.md|Training-Data-Guide\.md|"
    r"Hardware-Agnostic-Training\.md|Levanter-1\.0-Release\.md))", re.I,
)
OPS = re.compile(
    r"(?:^|/)(?:infra|scripts/ops|scripts/cost_manager|\.agents/ops|docs/ops|docs/tutorials|"
    r"docs/dev-guide/writing-style|docs/debug-log|\.playbooks)(?:[._/-]|$)|"
    r"(?:Getting-Started|Performance-Guide|resource-config|guidelines-internal|release|"
    r"coding-standards|forking-policy|building-docs)", re.I,
)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def route(r, duplicate_holds):
    p, repo = r["source"]["path"], r["source"]["repo"]
    if not r.get("scrubbed_tokens"):
        return "scrub_hold"
    if r["git_blob_sha1"] in duplicate_holds:
        return "normalized_lineage_hold"
    if r.get("prior_comparison_matches"):
        return "prior_overlap_hold"
    if EVAL.search(p):
        return "eval_instruction_hold"
    if p == "utils/shard_hashes.txt":
        return "hash_inventory_exclude"
    if p.startswith((".agents/skills/", ".agents/docs/")):
        return "agent_protocol_review"
    if p.startswith((".agents/logbooks/", "docs/reports/")):
        return "research_history_review"
    if METHOD_PROJECT.search(p) or METHOD_DOC.search(p):
        return "method_priority_review"
    if p.startswith(".agents/projects/"):
        return "engineering_design_review"
    if repo in {"EleutherAI/pythia", "EleutherAI/elk", "ApolloResearch/e2e_sae",
                "TransluceAI/introspective-interp", "timaeus-research/elicitation"}:
        return "method_priority_review"
    if OPS.search(p):
        return "operational_review"
    return "manual_review"


def build(artifact, out):
    if sha(artifact.read_bytes()) != ARTIFACT_SHA:
        raise ValueError("artifact checksum mismatch")
    with ZipFile(artifact) as z:
        sr = z.read("SUMMARY.json")
        s = json.loads(sr)
        for name, digest in s["members"].items():
            if sha(z.read(name)) != digest:
                raise ValueError("member checksum mismatch")
        rows = [json.loads(line) for line in z.read("content-index.jsonl").splitlines()]
        dup = json.loads(z.read("duplicate-review.json"))
    if len(rows) != len({r["git_blob_sha1"] for r in rows}):
        raise ValueError("row identity mismatch")
    if len(rows) != s["scan_counts"]["documents_fetched"] or s["admitted_positions"] != 0:
        raise ValueError("population or custody mismatch")
    by_id = {r["git_blob_sha1"]: r for r in rows}
    duplicate_holds = {h for group in dup["normalized_exact_groups"] for h in group}
    if not duplicate_holds <= by_id.keys():
        raise ValueError("missing duplicate member")
    groups = defaultdict(list)
    counts = defaultdict(Counter)
    for r in rows:
        label = route(r, duplicate_holds)
        row = dict(r, review_route=label, review_status="path_heuristic_development_only", admitted=False)
        groups[label].append(row)
        counts[label].update(documents=1, raw_tokens=r.get("raw_tokens", 0), tokens=r.get("scrubbed_tokens", 0))
    expected = Counter(documents=len(rows), raw_tokens=s["scan_counts"]["raw_tokens"],
                       tokens=s["scan_counts"]["scrubbed_tokens"])
    if sum(counts.values(), Counter()) != expected:
        raise ValueError("token conservation")
    parts = {}
    for label, entries in sorted(groups.items()):
        for i in range(0, len(entries), 100):
            part = entries[i:i+100]
            parts[f"{label}-{i//100:03}.jsonl"] = "".join(json.dumps(r, sort_keys=True)+"\n" for r in part).encode()
    parts["duplicate-review.json"] = (json.dumps(dup, sort_keys=True, indent=2)+"\n").encode()
    summary = {
        "schema": "dg.taste01.wave03-review.v1", "source_artifact_sha256": ARTIFACT_SHA,
        "source_summary_sha256": sha(sr), "counts_by_route": {k: dict(v) for k,v in sorted(counts.items())},
        "normalized_lineage_groups": len(dup["normalized_exact_groups"]),
        "semantic_review_edges": len(dup["review_edges"]), "rights_cleared": False,
        "admitted_positions": 0, "members": {k: sha(v) for k,v in sorted(parts.items())},
    }
    parts["SUMMARY.json"] = (json.dumps(summary, sort_keys=True, indent=2)+"\n").encode()
    with ZipFile(out, "x", compression=ZIP_DEFLATED) as z:
        for name, raw in sorted(parts.items()):
            z.writestr(name, raw)
    seen = []
    with ZipFile(out) as z:
        for name, raw in parts.items():
            if z.read(name) != raw:
                raise ValueError("readback mismatch")
            if name.endswith(".jsonl"):
                seen.extend(json.loads(line)["git_blob_sha1"] for line in z.read(name).splitlines())
    if len(seen) != len(set(seen)) or set(seen) != by_id.keys():
        raise ValueError("partition identity mismatch")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifact", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    print(json.dumps(build(a.artifact, a.out), indent=2, sort_keys=True))
