"""Lean Foundry: immutable repository inventory and independently checked proof packs.

Raw Lean source is an inventory/reference lane, never proof supervision by default.
Only explicit, reviewed manifests are admitted; all historical holdouts are reserved.
No research-only Fable outputs, generated teacher proofs, or private labels are used.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SCHEMA = "dg.lean_foundry01.v1"
AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
RESERVED = re.compile(r"(?:^|[/_.-])(test|tests|eval|evaluation|heldout|held_out|sealed|confirmation|val|validation|dev|c4|gold)(?:[/_.-]|$)", re.I)
RESEARCH_ONLY = re.compile(r"dg[_-](?:rpg|cotp|srs)|fable|anthropic|mythos|teacher", re.I)


def canonical(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(obj: Any) -> str:
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n")


def rows(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(root), *args])


def scan_repositories(catalog: dict, checkouts: dict, out: Path, *, copy_sources=False,
                      approved_source_paths: set[tuple[str, str, str]] | None = None) -> dict:
    """Scan all supplied repos and the known source roster. No implicit network.
    
    Optional copying is limited to exact explicitly approved (repo, commit, path)
    tuples; raw source remains reference-only. No checked-out untracked data.
    """
    out.mkdir(parents=True, exist_ok=False)
    inventory = []
    unavailable = []
    repos = sorted(set(catalog["source_repositories"]) | set(checkouts))
    blobs = {}
    copied = set()
    for repo in repos:
        if repo not in checkouts:
            unavailable.append({"repo": repo, "reason": "checkout_not_supplied"})
            continue
        root = Path(checkouts[repo]).resolve()
        try:
            commit = git(root, "rev-parse", "HEAD").decode().strip()
            tree = git(root, "ls-tree", "-r", "-l", "-z", commit).split(b"\0")
        except (OSError, subprocess.CalledProcessError):
            unavailable.append({"repo": repo, "reason": "checkout_unavailable"})
            continue
        n = 0
        for entry in tree:
            if not entry:
                continue
            meta, path = entry.decode("utf-8").split("\t", 1)
            mode, kind, blob, size = meta.split()
            if kind != "blob" or mode not in {"100644", "100755"} or not path.endswith(".lean"):
                continue
            size = int(size)
            n += 1
            lane = ("research_only_quarantine" if RESEARCH_ONLY.search(path) else
                    "reserved_candidate" if RESERVED.search(path) else
                    "large_certificate" if size > 1_000_000 else "reference_candidate")
            row = {"repo": repo, "commit": commit, "path": path, "git_blob": blob,
                   "bytes": size, "lane": lane, "training_eligible": False}
            inventory.append(row)
            blobs.setdefault(blob, row)
            if (copy_sources and lane == "reference_candidate"
                    and (repo, commit, path) in (approved_source_paths or set()) and blob not in copied):
                raw = git(root, "show", f"{commit}:{path}")
                if hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest() != blob:
                    raise ValueError("git blob mismatch")
                if len(raw) != size:
                    raise ValueError("git size mismatch")
                target = out / "reference_blobs" / (blob + ".lean")
                target.parent.mkdir(exist_ok=True)
                target.write_bytes(raw)
                copied.add(blob)
        print(json.dumps({"repo": repo, "commit": commit, "lean_paths": n}), flush=True)
    with (out / "source_inventory.jsonl").open("x", encoding="utf-8") as h:
        for row in inventory:
            h.write(canonical(row) + "\n")
    result = {"schema": SCHEMA, "repositories_requested": len(repos),
              "unavailable": unavailable, "lean_paths": len(inventory),
              "unique_git_blobs": len(blobs), "unique_bytes": sum(x["bytes"] for x in blobs.values()),
              "lanes": dict(Counter(x["lane"] for x in inventory)),
              "copied_reference_blobs": len(copied),
              "inventory_sha256": sha_file(out / "source_inventory.jsonl"),
              "training_ready": False, "scope": "supplied Git checkouts at HEAD; untracked data excluded"}
    write(out / "manifest.json", result)
    return result


def split_name(s: str) -> str:
    if s == "train":
        return "train"
    if s in {"val", "dev", "calibration"}:
        return "development"
    if s.startswith("test") or s in {"ordinary_test", "ood", "ood_test", "heldout", "evaluation"}:
        return s
    raise ValueError(f"unrecognized or private split {s}")


def normalized_statement(s: str) -> str:
    # Exact conservative normalization, not alpha-equivalence.
    return " ".join(s.split())


def check_file(root: Path, name: str, expected: str) -> Path:
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file() or sha_file(path) != expected:
        raise ValueError(f"missing or changed artifact: {name}")
    return path


def source_entry(entry: dict) -> tuple[Path, dict]:
    if (entry.get("approved_for_training") is not True or entry.get("research_only") is not False
            or entry.get("teacher_derived") is not False or not entry.get("reviewer")
            or not entry.get("rights_basis") or not entry.get("lineage_review")):
        raise PermissionError("explicit independent data-rights and lineage admission required")
    manifest = Path(entry["manifest"]).resolve()
    if sha_file(manifest) != entry["manifest_sha256"]:
        raise ValueError("manifest changed")
    return manifest.parent, read(manifest)


def lcgrt_roots(entry: dict):
    root, m = source_entry(entry)
    if m.get("format") != "lcgrt-shards-v1":
        raise ValueError("unexpected LCGrt format")
    for shard in m["shards"]:
        original_split = shard["split"]
        if "sealed" in original_split or "confirmation" in original_split:
            continue
        split = split_name(original_split)
        if entry.get("evaluation_only") and split == "train":
            split = "evaluation"
        path = check_file(root, f"{original_split}/{shard['shard']}", shard["sha256"])
        count = 0
        for row in rows(path):
            count += 1
            if row.get("split") != original_split:
                raise ValueError("shard row split mismatch")
            if row.get("certificate", {}).get("status") != "passed":
                continue
            proof = row["proof"]
            kernel = proof.get("repl_kernel", {})
            if kernel.get("ok") is not True or set(kernel.get("axioms", ["unknown"])) - AXIOMS:
                continue
            if not row.get("canonical_hash") or not row.get("statement") or not row.get("table"):
                raise ValueError("full source shard needed, not excerpt or untraced theorem")
            if not row["certificate"].get("source_sha256"):
                raise ValueError("missing standalone proof identity")
            yield {"source": entry["id"], "source_kind": "lcgrt_shards",
                   "split": split, "source_split": original_split,
                   "lineage": "lcgrt:" + row["canonical_hash"],
                   "statement": row["statement"], "root": row["root"],
                   "family": row["family"], "depth": row["depth"], "source_row": row,
                   "artifact_sha256": shard["sha256"],
                   "manifest_sha256": entry["manifest_sha256"]}
        if count != shard["theorems"]:
            raise ValueError("shard count mismatch")


def checked_pool_roots(entry: dict):
    root, m = source_entry(entry)
    if m.get("schema") != "datagoblin.checked-candidate-pack.v1":
        raise ValueError("unexpected candidate pack")
    for original_split, shard in m["splits"].items():
        if "sealed" in original_split or "confirmation" in original_split:
            continue
        split = split_name(original_split)
        if entry.get("evaluation_only") and split == "train":
            split = "evaluation"
        p = check_file(root, shard["public"], shard["public_sha256"])
        g = check_file(root, shard["receipts"], shard["receipts_sha256"])
        gold_rows = list(rows(g))
        gold = {x["id"]: x for x in gold_rows}
        public_rows = list(rows(p))
        if len(gold) != len(gold_rows) or len(public_rows) != shard["goals"] or len(gold) != shard["goals"]:
            raise ValueError("public/gold count mismatch")
        seen = set()
        for x in public_rows:
            y = gold[x["id"]]
            if x["id"] in seen or x["epoch"] != y["epoch"]:
                raise ValueError("candidate pack join mismatch")
            seen.add(x["id"])
            yield {"source": entry["id"], "source_kind": "checked_candidate_pack_v1",
                   "split": split, "source_split": original_split,
                   "lineage": entry["lineage_namespace"] + ":" + x["lineage"],
                   "statement": x["statement"], "root": x["context"], "family": x["family"],
                   "depth": None, "source_row": {"public": x, "receipts": y},
                   "artifact_sha256": shard["public_sha256"], "gold_sha256": shard["receipts_sha256"],
                   "manifest_sha256": entry["manifest_sha256"]}


def rank_examples(root: dict):
    """Derive multi-positive targets without leaking proof sizes or receipts into inputs."""
    row = root["source_row"]
    base = {k: root[k] for k in ("source", "source_kind", "split", "source_split", "lineage",
                                "statement", "family", "depth", "artifact_sha256", "manifest_sha256")}
    if root["source_kind"] == "lcgrt_shards":
        size = row["size"]
        for goal, table in row["table"].items():
            if not table or size.get(goal) is None:
                continue
            candidates = sorted(table)
            costs = [1 + sum(size[g] for g in table[t]) if all(size.get(g) is not None for g in table[t])
                     else None for t in candidates]
            known = [i for i, c in enumerate(costs) if c is not None]
            if not known:
                continue
            best = min(costs[i] for i in known)
            if best != size[goal]:
                raise ValueError("LCGrt minimal proof size disagrees with transition table")
            labels = [int(c == best) for c in costs]
            yield {**base, "goal": goal, "candidates": candidates, "targets": labels,
                   "remaining_costs": costs, "objective": "minimum_known_proof_step",
                   "evidence": "archived_kernel_extracted_transition_table"}
    else:
        public, receipt = row["public"], row["receipts"]
        candidates, labels = [], []
        for c in public["candidates"]:
            r = receipt["outcomes"][c["id"]]
            verified = (r.get("closed") is True and r.get("kernel_ok") is True
                        and r.get("kernel_calls") == 1 and set(r.get("axioms", ["unknown"])) <= AXIOMS)
            if r["label"] not in (0, 1, None) or (r["label"] == 1) != verified:
                raise ValueError("inconsistent candidate certificate")
            if r["label"] is None:
                continue
            candidates.append(c["tactic"])
            labels.append(int(verified))
        if candidates:
            yield {**base, "goal": public["context"], "candidates": candidates, "targets": labels,
                   "remaining_costs": [None] * len(candidates), "objective": "certified_closing_candidate",
                   "evidence": "archived_kernel_checked_candidate_pack", "gold_sha256": root["gold_sha256"]}


def collate(admission: dict, out: Path) -> dict:
    """Collate existing reviewed archives, hold out duplicates by lineage and statement."""
    out.mkdir(parents=True, exist_ok=False)
    def iterate_roots():
        for entry in admission["sources"]:
            adapter = {"lcgrt_shards": lcgrt_roots,
                       "checked_candidate_pack_v1": checked_pool_roots}.get(entry["adapter"])
            if adapter is None:
                raise ValueError("unimplemented adapter; retain raw inventory rather than inventing labels")
            yield from adapter(entry)
    group_splits = defaultdict(set)
    statement_splits = defaultdict(set)
    root_count = 0
    # First pass keeps only identity/split indexes. Second pass streams payload.
    for r in iterate_roots():
        root_count += 1
        group_splits[r["lineage"]].add(r["split"])
        statement_splits[digest(normalized_statement(r["statement"]))].add(r["split"])
    seen = set()
    counts = Counter()
    sources = Counter()
    excluded = Counter()
    files = {}
    graph_files = {}
    graphs_seen = set()
    try:
        for r in iterate_roots():
            if len(group_splits[r["lineage"]]) > 1 or len(statement_splits[digest(normalized_statement(r["statement"]))]) > 1:
                excluded["cross_split_root"] += 1
                continue
            for x in rank_examples(r):
                # Cross-repository mirrors with identical model-visible problem and
                # candidate menu collapse; lineage remains separately available.
                key = digest([normalized_statement(x["statement"]), x["goal"], x["candidates"], x["objective"]])
                if key in seen:
                    excluded["duplicate_example"] += 1
                    continue
                seen.add(key)
                x["example_id"] = key
                split = x["split"]
                if split not in files:
                    files[split] = (out / f"{split}.jsonl").open("x", encoding="utf-8")
                files[split].write(canonical(x) + "\n")
                counts[split] += 1
                sources[x["source"]] += 1
            if r["source_kind"] == "lcgrt_shards" and r["split"] == "development":
                # Separate evaluator-only graph for bounded policy replay.
                rr = r["source_row"]
                graph_id = digest([r["lineage"], normalized_statement(r["statement"])])
                if graph_id not in graphs_seen:
                    graphs_seen.add(graph_id)
                    s = r["split"]
                    if s not in graph_files:
                        graph_files[s] = (out / f"{s}.graphs.jsonl").open("x", encoding="utf-8")
                    graph = {"graph_id": graph_id, "lineage": r["lineage"],
                             "source": r["source"], "statement": r["statement"],
                             "root": r["root"], "family": r["family"],
                             "table": rr["table"], "size": rr["size"],
                             "source_artifact_sha256": r["artifact_sha256"],
                             "certificate": rr["certificate"]}
                    graph_files[s].write(canonical(graph) + "\n")
    finally:
        for h in [*files.values(), *graph_files.values()]:
            h.close()
    if not counts["train"]:
        raise ValueError("no independently admitted training examples")
    manifest = {"schema": SCHEMA, "record_kind": "checked_lean_action_ranking",
                "roots_loaded": root_count, "rows_by_split": dict(counts),
                "rows_by_source": dict(sources), "excluded": dict(excluded),
                "admission_sha256": digest(admission), "teacher_data_included": False,
                "split_scope": "original splits plus exact statement/lineage quarantine; near-duplicate audit still required",
                "files": {s: {"path": s + ".jsonl", "sha256": sha_file(out / (s + ".jsonl"))}
                          for s in files},
                "evaluator_graphs": {s: {"path": s + ".graphs.jsonl",
                                         "sha256": sha_file(out / (s + ".graphs.jsonl"))}
                                     for s in graph_files},
                "training_ready": True, "scope": "local bounded research pilot only"}
    write(out / "manifest.json", manifest)
    return manifest
