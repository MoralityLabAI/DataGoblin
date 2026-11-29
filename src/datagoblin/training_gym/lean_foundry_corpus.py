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


def git(root: Path, *args: str, timeout: int = 30) -> bytes:
    return subprocess.check_output(["git", "-C", str(root), *args], timeout=timeout, stderr=subprocess.DEVNULL)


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
        except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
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
    # Exact conservative whitespace normalization.
    return " ".join(s.split())


_ALPHA_ATOM = re.compile(r"\b([Phr])[0-9]{1,5}\b")


def structural_statement_signature(s: str) -> str:
    """Alpha-normalized structural signature collapsing sequential binder numbering (P_i, h_i, r_i)."""
    mapping: dict[tuple[str, str], str] = {}
    counts: dict[str, int] = defaultdict(int)

    def repl(m: re.Match[str]) -> str:
        prefix = m.group(1)
        tok = m.group(0)
        key = (prefix, tok)
        if key not in mapping:
            mapping[key] = f"{prefix}{counts[prefix]}"
            counts[prefix] += 1
        return mapping[key]

    return _ALPHA_ATOM.sub(repl, normalized_statement(s))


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


def mathlib_trace_roots(entry: dict):
    """Stream kernel-checked Mathlib4 tactic-state candidate trials (`lcgrt-mathlib-trace-v1/v2`)."""
    root, m = source_entry(entry)
    if m.get("format") not in {"lcgrt-mathlib-trace-v1", "lcgrt-mathlib-trace-v2"}:
        raise ValueError("unexpected Mathlib trace format")
    split_shas = m.get("split_sha256") or {}
    for original_split, expected_sha in sorted(split_shas.items()):
        if "sealed" in original_split or "confirmation" in original_split:
            continue
        split = split_name(original_split)
        if entry.get("evaluation_only") and split == "train":
            split = "evaluation"
        fname = f"{original_split}.jsonl.gz"
        path = check_file(root, fname, expected_sha)
        for row in rows(path):
            if row.get("split") != original_split:
                raise ValueError("mathlib trace split mismatch")
            axioms = row.get("axioms")
            if axioms is None or set(axioms) - AXIOMS:
                continue
            cands = row.get("candidates") or []
            goals_before = row.get("goals_before") or []
            if not cands or not goals_before:
                continue
            if any(not isinstance(c.get("ok"), bool) or not c.get("tactic") for c in cands):
                continue
            decl = str(row.get("decl") or "")
            file_rel = str(row.get("file") or "")
            if not decl or not file_rel:
                continue
            yield {
                "source": entry["id"],
                "source_kind": "lcgrt_mathlib_trace",
                "split": split,
                "source_split": original_split,
                "lineage": f"mathlib:{file_rel}:{decl}",
                "statement": f"{file_rel}::{decl}",
                "root": goals_before[0],
                "family": str(row.get("family") or "Mathlib"),
                "depth": None,
                "source_row": row,
                "artifact_sha256": expected_sha,
                "manifest_sha256": entry["manifest_sha256"],
            }


def mathlib_trace_v2_roots(entry: dict):
    """Ingest kernel-traced Mathlib v4.19.0 tactic states with checked candidate trials."""
    root, m = source_entry(entry)
    if m.get("format") not in {"lcgrt-mathlib-trace-v1", "lcgrt-mathlib-trace-v2"}:
        raise ValueError("unexpected Mathlib trace format")
    split_sha = m.get("split_sha256") or {}
    max_per_split = entry.get("max_rows_per_split")
    for original_split, expected_sha in sorted(split_sha.items()):
        if "sealed" in original_split or "confirmation" in original_split:
            continue
        split = split_name(original_split)
        if entry.get("evaluation_only") and split == "train":
            split = "evaluation"
        path = check_file(root, f"{original_split}.jsonl.gz", expected_sha)
        emitted = 0
        for row in rows(path):
            if row.get("split") != original_split:
                raise ValueError("mathlib shard row split mismatch")
            if set(row.get("axioms") or []) - AXIOMS:
                continue
            cands = row.get("candidates") or []
            if not cands:
                continue
            goals_before = row.get("goals_before") or []
            if not goals_before:
                continue
            decl = str(row.get("decl") or row.get("state_id") or "")
            file_rel = str(row.get("file") or "")
            stmt = f"-- {file_rel} :: {decl}\n{goals_before[0]}"
            yield {
                "source": entry["id"],
                "source_kind": "lcgrt_mathlib_trace_v2",
                "split": split,
                "source_split": original_split,
                "lineage": f"mathlib:{file_rel}:{decl}",
                "statement": stmt,
                "root": goals_before[0],
                "family": str(row.get("family") or "Mathlib"),
                "depth": None,
                "source_row": row,
                "artifact_sha256": expected_sha,
                "manifest_sha256": entry["manifest_sha256"],
            }
            emitted += 1
            if max_per_split and emitted >= int(max_per_split):
                break


def bpd_lg02_roots(entry: dict):
    """Ingest kernel-audited BPD-LG-02 positive proofs and negative finite-model refutations."""
    root, m = source_entry(entry)
    if m.get("schema") != "BPD-LG-02-v1":
        raise ValueError("unexpected BPD-LG-02 manifest schema")
    hashes = m.get("sha256") or {}
    for original_split in ("train", "dev", "test"):
        pub_name = f"{original_split}_public.jsonl"
        host_name = f"{original_split}_host.jsonl"
        if pub_name not in hashes or host_name not in hashes:
            continue
        split = split_name(original_split)
        if entry.get("evaluation_only") and split == "train":
            split = "evaluation"
        pub_path = check_file(root, pub_name, hashes[pub_name])
        host_path = check_file(root, host_name, hashes[host_name])
        host_map = {r["case_id"]: r for r in rows(host_path)}
        for pub in rows(pub_path):
            cid = pub["case_id"]
            h = host_map[cid]
            stmt = pub["lean_statement"]
            fam = str(h.get("family") or h.get("tactic_family") or "bpd_lg02")
            depth = h.get("depth")
            group = str(h.get("structural_group") or h.get("group_id") or cid)
            yield {
                "source": entry["id"],
                "source_kind": "bpd_lg02_v1",
                "split": split,
                "source_split": original_split,
                "lineage": f"bpd_lg02:{group}",
                "statement": stmt,
                "root": stmt,
                "family": fam,
                "depth": depth,
                "source_row": {"public": pub, "host": h},
                "artifact_sha256": hashes[pub_name],
                "gold_sha256": hashes[host_name],
                "manifest_sha256": entry["manifest_sha256"],
            }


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
    elif root["source_kind"] == "lcgrt_mathlib_trace":
        cands = row["candidates"]
        candidates = [str(c["tactic"]) for c in cands]
        labels = [int(bool(c["ok"])) for c in cands]
        if candidates:
            yield {**base, "goal": root["root"], "candidates": candidates, "targets": labels,
                   "remaining_costs": [None] * len(candidates), "objective": "mathlib_kernel_checked_tactic_trial",
                   "evidence": "archived_mathlib4_kernel_candidate_trial"}
    elif root["source_kind"] == "lcgrt_mathlib_trace_v2":
        cands = row.get("candidates") or []
        candidates, labels, errors = [], [], []
        for c in cands:
            tac = str(c.get("tactic") or "").strip()
            if not tac:
                continue
            ok = bool(c.get("ok") is True and int(c.get("goals_after", 1)) == 0)
            candidates.append(tac)
            labels.append(int(ok))
            errors.append(str(c.get("error") or "")[:200] if not ok else "")
        if candidates:
            yield {**base, "goal": root["root"], "candidates": candidates, "targets": labels,
                   "remaining_costs": [1 if y == 1 else None for y in labels],
                   "failed_tactic_errors": [e for e, y in zip(errors, labels) if y == 0 and e][:4],
                   "objective": "mathlib_checked_closing_tactic",
                   "evidence": "archived_lean419_mathlib_candidate_trace"}
    elif root["source_kind"] == "bpd_lg02_v1":
        h = row["host"]
        label = int(bool(h.get("provable") if "provable" in h else h.get("label")))
        fam = str(h.get("family") or h.get("tactic_family") or "exact")
        # Two-action provability/refutation decision menu with family witness
        candidates = [f"prove_{fam}", "refute_finite_model"]
        labels = [1, 0] if label == 1 else [0, 1]
        yield {**base, "goal": root["root"], "candidates": candidates, "targets": labels,
               "remaining_costs": [h.get("depth") if label == 1 else None, 1 if label == 0 else None],
               "objective": "kernel_provability_vs_refutation",
               "evidence": "kernel_audited_bpd_lg02_positive_and_negative",
               "gold_sha256": root["gold_sha256"]}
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
    """Collate existing reviewed archives, hold out duplicates by lineage, statement, and alpha-structure."""
    out.mkdir(parents=True, exist_ok=False)
    def iterate_roots():
        for entry in admission["sources"]:
            adapter = {
                "lcgrt_shards": lcgrt_roots,
                "lcgrt_mathlib_trace": mathlib_trace_roots,
                "lcgrt_mathlib_trace_v2": mathlib_trace_v2_roots,
                "bpd_lg02_v1": bpd_lg02_roots,
                "checked_candidate_pack_v1": checked_pool_roots,
            }.get(entry["adapter"])
            if adapter is None:
                raise ValueError("unimplemented adapter; retain raw inventory rather than inventing labels")
            yield from adapter(entry)
    group_splits = defaultdict(set)
    statement_splits = defaultdict(set)
    struct_splits = defaultdict(set)
    root_count = 0
    # First pass keeps only identity/split indexes. Second pass streams payload.
    for r in iterate_roots():
        root_count += 1
        group_splits[r["lineage"]].add(r["split"])
        statement_splits[digest(normalized_statement(r["statement"]))].add(r["split"])
        struct_splits[digest(structural_statement_signature(r["statement"]))].add(r["split"])
    seen = set()
    counts = Counter()
    sources = Counter()
    excluded = Counter()
    alpha_cross_split_audit = 0
    strict_alpha = bool(admission.get("strict_alpha_quarantine", False))
    files = {}
    graph_files = {}
    graphs_seen = set()
    try:
        for r in iterate_roots():
            if (len(group_splits[r["lineage"]]) > 1
                    or len(statement_splits[digest(normalized_statement(r["statement"]))]) > 1):
                excluded["cross_split_root"] += 1
                continue
            if len(struct_splits[digest(structural_statement_signature(r["statement"]))]) > 1 and r["split"] == "train":
                alpha_cross_split_audit += 1
                if strict_alpha:
                    excluded["cross_split_alpha_train_root"] += 1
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
            if r["source_kind"] == "lcgrt_shards" and r["split"] in {"development", "test_depth", "test_family", "test_dep", "test_id", "test_mirror_id", "test_mirror_deep"}:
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
                             "root": r["root"], "family": r["family"], "depth": r["depth"],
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
                "alpha_structural_cross_split_train_roots": alpha_cross_split_audit,
                "strict_alpha_quarantine": strict_alpha,
                "admission_sha256": digest(admission), "teacher_data_included": False,
                "split_scope": "original splits plus exact statement/lineage quarantine and alpha-structural audit; holdouts preserved untouched",
                "files": {s: {"path": s + ".jsonl", "sha256": sha_file(out / (s + ".jsonl"))}
                          for s in files},
                "evaluator_graphs": {s: {"path": s + ".graphs.jsonl",
                                         "sha256": sha_file(out / (s + ".graphs.jsonl"))}
                                     for s in graph_files},
                "training_ready": True, "scope": "local bounded research pilot only"}
    write(out / "manifest.json", manifest)
    return manifest
