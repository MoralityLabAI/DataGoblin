"""Fail-closed leakage, custody, temporal, and non-attribution checks."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from .gates import DECONTAM_RX, LOCAL_PATH_SCRUB_RE, SEALED_EVAL_DOMAIN_RE, SECRET_TOKEN_RE
from .schema import FORBIDDEN_ROW_KEYS, MetaExampleRecord, PackManifest

_FUTURE_SHARD_RE = re.compile(r"\bshard_(\d+)\b", re.IGNORECASE)


def run_leakage_checks(
    *,
    meta_examples: list[MetaExampleRecord],
    pack_manifests: list[PackManifest],
    public_output_files: list[Path],
    private_row_sample_for_key_audit: list[dict[str, Any]],
    pack_row_dup_sets: dict[str, set[str]],
    pack_blocked_counts: dict[str, int],
    pack_meta_splits: dict[str, set[str]],
) -> dict[str, Any]:
    """Run all 8 fail-closed checks and return structured audit report."""
    checks: dict[str, dict[str, Any]] = {}

    # 1. No row-level whole-shard gain attribution or raw private text
    row_violations = 0
    for r in private_row_sample_for_key_audit:
        if r.get("shard_gain_attribution") != "not_attributable_to_row":
            row_violations += 1
        if FORBIDDEN_ROW_KEYS.intersection(r.keys()):
            row_violations += 1
    checks["no_row_level_shard_gain_attribution"] = {
        "passed": row_violations == 0,
        "rows_checked": len(private_row_sample_for_key_audit),
        "violations": row_violations,
    }

    # 2. Temporal leakage guard in meta-example prompt_context
    temporal_violations: list[str] = []
    for ex in meta_examples:
        if ex.decision_cutoff_shard is None:
            continue
        blob = json.dumps(ex.prompt_context)
        for m in _FUTURE_SHARD_RE.finditer(blob):
            s_num = int(m.group(1))
            if s_num > ex.decision_cutoff_shard:
                temporal_violations.append(f"{ex.example_id}:ref_shard_{s_num}>cutoff_{ex.decision_cutoff_shard}")
    checks["no_temporal_leakage_in_meta_prompts"] = {
        "passed": len(temporal_violations) == 0,
        "examples_checked": len(meta_examples),
        "violations": temporal_violations,
    }

    # 3. Project ID disjointness across train / dev / sealed_eval
    proj_splits: dict[str, set[str]] = defaultdict(set)
    lin_splits: dict[str, set[str]] = defaultdict(set)
    root_splits: dict[str, set[str]] = defaultdict(set)
    for ex in meta_examples:
        proj_splits[ex.project_id].add(ex.split)
        lin_splits[ex.source_lineage_id].add(ex.split)
        root_splits[ex.root_id_hash].add(ex.split)

    proj_overlap = sorted(k for k, v in proj_splits.items() if len(v) > 1)
    lin_overlap = sorted(k for k, v in lin_splits.items() if len(v) > 1)
    root_overlap = sorted(k for k, v in root_splits.items() if len(v) > 1)
    checks["disjoint_project_ids_across_meta_splits"] = {
        "passed": len(proj_overlap) == 0,
        "overlapping_projects": proj_overlap,
    }
    checks["disjoint_source_lineages_across_meta_splits"] = {
        "passed": len(lin_overlap) == 0 and len(root_overlap) == 0,
        "overlapping_lineages": lin_overlap,
        "overlapping_roots": root_overlap,
    }

    # 4. Zero sealed-eval roots / domains in meta prompt_context train split & packs
    sealed_meta_hits: list[str] = []
    for ex in meta_examples:
        if ex.split == "train":
            blob = json.dumps(ex.prompt_context)
            if DECONTAM_RX.search(blob) or SEALED_EVAL_DOMAIN_RE.search(blob):
                sealed_meta_hits.append(ex.example_id)
    bad_pack_meta_splits = {
        arm: sorted(sp - {"train"}) for arm, sp in pack_meta_splits.items() if sp - {"train"}
    }
    checks["zero_sealed_eval_roots_in_packs_and_train"] = {
        "passed": len(sealed_meta_hits) == 0 and len(bad_pack_meta_splits) == 0,
        "train_meta_sealed_hits": sealed_meta_hits,
        "pack_non_train_meta_splits": bad_pack_meta_splits,
    }

    # 5. Exact & near-duplicate cross-split isolation (Pack B/C vs meta_eval roots)
    meta_eval_roots = {ex.root_id_hash for ex in meta_examples if ex.split in ("dev", "sealed_eval")}
    cross_dup_hits: dict[str, int] = {}
    for arm, rset in pack_row_dup_sets.items():
        cross_dup_hits[arm] = len(rset.intersection(meta_eval_roots))
    checks["zero_cross_split_exact_or_near_dups"] = {
        "passed": all(v == 0 for v in cross_dup_hits.values()),
        "overlap_by_pack_arm": cross_dup_hits,
    }

    # 6. Rights/privacy gate unchanged: zero blocked rows admitted into ANY pack
    checks["rights_privacy_gate_unchanged_zero_blocked_in_packs"] = {
        "passed": all(v == 0 for v in pack_blocked_counts.values()),
        "blocked_rows_in_packs": pack_blocked_counts,
    }

    # 7. Matched parent, anchor, and supervised token budget across A/B/C
    parents = {pm.parent_checkpoint.get("name") for pm in pack_manifests}
    anchors = {pm.old_data_anchor.get("manifest_sha256") for pm in pack_manifests}
    budgets = {pm.supervised_token_budget for pm in pack_manifests}
    actuals = {pm.actual_supervised_tokens for pm in pack_manifests}
    checks["matched_pack_parent_anchor_and_budget"] = {
        "passed": len(parents) == 1 and len(anchors) == 1 and len(budgets) == 1 and len(actuals) == 1,
        "unique_parents": sorted(str(x) for x in parents),
        "unique_anchors": sorted(str(x) for x in anchors),
        "unique_budgets": sorted(budgets),
        "unique_actual_supervised_tokens": sorted(actuals),
    }

    # 8. Zero private local paths, secrets, or raw user text in Git-committed public files
    secret_hits: list[str] = []
    path_hits: list[str] = []
    for fp in public_output_files:
        if not fp.is_file():
            continue
        txt = fp.read_text(encoding="utf-8", errors="replace")
        if SECRET_TOKEN_RE.search(txt):
            secret_hits.append(fp.name)
        if LOCAL_PATH_SCRUB_RE.search(txt):
            path_hits.append(fp.name)
    checks["zero_private_text_or_secrets_in_git_outputs"] = {
        "passed": len(secret_hits) == 0 and len(path_hits) == 0,
        "files_scanned": len(public_output_files),
        "secret_hits": secret_hits,
        "local_path_hits": path_hits,
    }

    all_passed = all(bool(c["passed"]) for c in checks.values())
    return {
        "schema": "datagoblin.annotation_layer.leakage_report.v1",
        "all_passed": all_passed,
        "n_checks": len(checks),
        "n_passed": sum(1 for c in checks.values() if c["passed"]),
        "checks": checks,
    }
