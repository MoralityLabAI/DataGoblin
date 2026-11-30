"""EvalMath-inspired intake authorization boundary; metadata checks, not rights oracles."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from math import comb
from pathlib import Path

PRIORITY = {"p0_general_method", "p1_method"}
HEX40 = re.compile(r"^[a-f0-9]{40}$")
HEX64 = re.compile(r"^[a-f0-9]{64}$")
EVAL = re.compile(
    r"(?:^|/)(?:tests?|evals?|benchmarks?|held.?out|sealed|fixtures?|answers?|"
    r"solutions?|datasets?|testdata|golden|snapshots?)(?:[._/-]|$)", re.I,
)
TRACE = re.compile(
    r"(?:^|/)(?:fewshot_examples|prompts?|templates?|agents?|commands?|rules|system_prompts?|"
    r"data|results?|runs?|outputs?|experiments?|logs?|reports?|papers?|artifacts?|drafts?|reviews?)(?:[._/-]|$)", re.I,
)
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
DIRECTIVE = re.compile(
    r"(?i)^\s*(?:allowed-tools|argument-hint|system-prompt|tool-permissions|model-routing|mcp__\w+)\s*:"
)
RST_BLOCK = re.compile(r"(?m)^\s*\.\.\s+[\w-]+::|::\s*$|^ {4,}\S")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def miss_fraction(N, K, n):
    require(0 <= K <= N and 0 <= n <= N, "invalid finite population")
    return (0, 1) if n > N-K else (comb(N-K, n), comb(N, n))


def minimum_sample(N, K, denominator=40):
    for n in range(N+1):
        a, b = miss_fraction(N, K, n)
        if denominator*a <= b:
            return n
    raise ValueError("impossible audit threshold")


def load_routing(directory: Path):
    receipt_raw = (directory / "RECEIPT.json").read_bytes()
    receipt = json.loads(receipt_raw)
    require(receipt["schema"] == "dg.taste01.evalmath-audit.v2", "wrong receipt")
    pins = {x["repo"]: x["revision"] for x in receipt["pins"]}
    counts = {}
    seen = set()
    eligible = {}
    root_blobs = {}
    root_tiers = {}
    exposed_roots = set()
    members = []
    for path in sorted(directory.glob("*.jsonl")):
        if path.name == "root-hints.jsonl":
            continue
        raw = path.read_bytes()
        members.append((path.name, sha(raw)))
        for line in raw.splitlines():
            row = json.loads(line)
            h = row["git_blob_sha1"]
            require(HEX40.fullmatch(h) and h not in seen, "duplicate or malformed blob")
            seen.add(h)
            tier = row["tier"]
            require(path.name.startswith(tier+"-"), "wrong shard tier")
            aliases = row["aliases"]
            rep = row["representative"]
            require(
                rep in aliases and all(
                    a["bytes"] == row["bytes"] and pins.get(a["repo"]) == a["revision"] for a in aliases
                ), "bad alias binding",
            )
            require(len({(a["repo"], a["path"]) for a in aliases}) == len(aliases), "duplicate alias")
            require(row["admitted"] is False and row["rights_status"] == "unreviewed",
                    "metadata promoted without review")
            p = [a for a in aliases if Path(a["path"]).suffix.lower() in {".md", ".rst", ".txt"}
                 and a["bytes"] <= 500000]
            require(rep in p and len(p) == row["prose_alias_count"], "prose count")
            c = counts.setdefault(tier, Counter())
            c.update(unique_blobs=1, prose_paths=len(p), unique_bytes=row["bytes"], raw_path_bytes=len(p)*row["bytes"])
            if tier not in PRIORITY:
                continue
            require(row["bytes"] >= 128 and len(row["root_hints"]) == 1, "invalid priority root")
            require(all(not EVAL.search(a["path"]) and not TRACE.search(a["path"])
                        and a["repo"] != "SakanaAI/AI-Scientist" for a in aliases), "priority alias crosses hold")
            require(len({a["repo"] for a in aliases}) == 1, "priority cross-source alias")
            root = row["root_hints"][0]
            root_blobs.setdefault(root, set()).add(h)
            root_tiers.setdefault(root, set()).add(tier)
            if row['development_exposed']:
                exposed_roots.add(root)
            key = (rep["repo"], rep["revision"], rep["path"], h)
            eligible[key] = root
    require({k: dict(v) for k, v in counts.items()} == receipt["counts"], "tier accounting mismatch")
    require(len(seen) == receipt["prose_distinct_blobs"], "blob total")
    require(sum(c["prose_paths"] for c in counts.values()) == receipt["prose_paths"], "path total")
    require(sum(c["unique_bytes"] for c in counts.values()) == receipt["distinct_prose_blob_bytes"], "byte total")
    root_raw = (directory / "root-hints.jsonl").read_bytes()
    members.append(("root-hints.jsonl", sha(root_raw)))
    roots = [json.loads(line) for line in root_raw.splitlines()]
    require(len(roots) == len(root_blobs) and len({r["root_hint"] for r in roots}) == len(roots), "root count")
    require(all(root_blobs.get(r["root_hint"]) == set(r["blobs"])
                and r["independence_verified"] is False for r in roots), "root partition")
    for r in roots:
        root = r['root_hint']
        require(r['stratum'] == ('P0' if 'p0_general_method' in root_tiers[root] else 'P1'), 'root stratum mismatch')
        require(r['development_exposed'] == (root in exposed_roots), 'root exposure mismatch')
    for tier, p in receipt["audit_plan"].items():
        N = sum(r["stratum"] == tier and not r["development_exposed"] for r in roots)
        K = (N+19)//20
        require(p["unexposed_root_hints"] == N and p["defective_threshold_roots"] == K, "audit population mismatch")
        require(minimum_sample(N, K) == p["sample_roots"], "audit sample mismatch")
    binding = sha(json.dumps([sha(receipt_raw), members], separators=(",", ":")).encode())
    return eligible, binding


def load_custody(path: Path, routing_binding: str):
    raw = path.read_bytes()
    o = json.loads(raw)
    require(o.get("schema") == "dg.taste01.private-root-custody.v1", "missing private root custody")
    require(o.get("routing_sha256") == routing_binding, "custody belongs to another routing snapshot")
    require(o.get("status") == "frozen_after_lineage_reconciliation", "root custody not frozen")
    require(bool(HEX64.fullmatch(str(o.get("reconciliation_receipt_sha256", "")))),
            "missing root reconciliation evidence")
    hints = o.get("excluded_root_hints")
    canonical = o.get("excluded_canonical_roots")
    require(isinstance(hints, list) and bool(hints) and all(isinstance(x, str) and x for x in hints),
            "missing excluded hints")
    require(isinstance(canonical, list) and bool(canonical)
            and all(isinstance(x, str) and x for x in canonical), "missing excluded canonical roots")
    return set(hints), set(canonical), sha(raw)


def authorize_spec(spec, eligible, held_hints, held_roots):
    require(spec.get("kind") == "git", "use dedicated source-specific review adapter for HF")
    require(spec.get("rights_status") == "cleared" and spec.get("custody") == "train", "unreviewed source")
    rows = spec.get("approved_files", [])
    require(bool(rows), "empty approval")
    for x in rows:
        key = (spec["repo"], spec["revision"], x["path"], x["blob_sha1"])
        root_hint = eligible.get(key)
        require(root_hint is not None, "file outside canonical priority queue")
        require(x.get("rights_cleared") is True and x.get("eval_related") is False
                and x.get("content_reviewed") is True and x.get("root_reviewed") is True,
                "missing independent file/root review attestations")
        require(bool(HEX64.fullmatch(str(x.get("sha256", "")))), "missing source digest")
        canonical = x.get("canonical_root")
        require(isinstance(canonical, str) and bool(canonical.strip()), "missing canonical root")
        require(root_hint not in held_hints and canonical not in held_roots, "sealed or excluded root")


def strip_structure(text, suffix):
    """Conservative syntax scrub. Content review remains mandatory."""
    lines = text.splitlines()
    if lines and lines[0].lstrip("\ufeff").strip() == "---":
        end = next((i for i in range(1, len(lines)) if lines[i].strip() in {"---", "..."}), None)
        if end is None:
            return None, "unterminated_front_matter"
        lines = lines[end+1:]
    out = []
    fence = None
    for line in lines:
        match = FENCE.match(line)
        if fence:
            if match and match[1][0] == fence[0] and len(match[1]) >= len(fence) and not match[2].strip():
                fence = None
            continue
        if match:
            fence = match[1]
            continue
        if DIRECTIVE.search(line):
            return None, "agent_directive"
        out.append(line)
    if fence:
        return None, "unterminated_fence"
    text = "\n".join(out)
    if suffix.lower() == ".rst" and RST_BLOCK.search(text):
        return None, "rst_directive_or_literal_review"
    return text, None
