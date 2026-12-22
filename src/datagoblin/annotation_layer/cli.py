"""CLI builder and verifier for DataGoblin Annotation Layer v1.

Zero GPU compute, zero API calls, read-only against completed Distillfall extracts.
Private row-level annotations are written strictly OUTSIDE Git (``--private-out-dir``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .annotator import (
    ANNOTATOR_VERSION,
    annotate_corpus_shards,
    build_aleph_packed_shards_and_transitions,
)
from .audit import draw_stratified_sample, run_audit_pass
from .gates import FastAlephTokenizer
from .leakage import run_leakage_checks
from .meta_examples import build_meta_examples
from .packs import build_three_pack_manifests
from .schema import (
    PINNED_BASELINE_SHARD_INDEX_COMMIT,
    PINNED_BASELINE_SHARD_INDEX_JSON_SHA256,
    PINNED_BASELINE_SHARD_INDEX_MD_SHA256,
    PINNED_DISTILLFALL_COMMIT,
    SCHEMA_VERSION,
    TrajectoryAnnotation,
    export_json_schemas,
)

DEFAULT_PUBLIC_OUT = Path("papers/pretraining/annotation_layer")
DEFAULT_SHARD_INDEX = Path("papers/pretraining/data/shard_gain_index.json")
DEFAULT_PRIVATE_OUT = Path(
    r"C:\Users\patri\.gemini\antigravity\scratch\distillfall_private_staging\annotation_layer_v1"
)
DEFAULT_TOKENIZER_JSON = Path(r"D:\aleph-11b-eval\aleph_a_1b_s104_llama24_hf\tokenizer.json")
DEFAULT_ANCHOR_MANIFEST = Path(
    r"D:\aleph-11b-eval\phase1_100m\packs\stage1_v4_s3_replay20_math25_100m\manifest.json"
)
DEFAULT_PARENT_CKPT = Path(r"D:\aleph-11b-eval\aleph_a_1b_s104_native_bf16.safetensors")
DEFAULT_RECEIPTS_DIR = Path(
    r"C:\Users\patri\.gemini\antigravity\brain\7113fef8-e472-49b0-ac76-3a9252e9fead\scratch\receipts_s32_s104"
)
DEFAULT_PHASE5_RECEIPTS = (
    Path(
        r"C:\Users\patri\.gemini\antigravity\scratch\aleph-10m-tpu-vs-distillfall\runs"
        r"\distillfall_10m_inkymini_api\distillfall_10m_inkymini_api_train_receipt.json"
    ),
    Path(
        r"C:\Users\patri\.gemini\antigravity\scratch\aleph-10m-tpu-vs-distillfall\runs"
        r"\distillfall_10m_nanbeige43_npu\distillfall_10m_nanbeige43_npu_train_receipt.json"
    ),
)
COMPLETED_CORPORA = (
    (
        "distillfall_prime_r1",
        Path(r"C:\Users\patri\.gemini\antigravity\scratch\distillfall_prime_extract_01\shards"),
        "AlephFunk/distillfall-intellect4-100m",
        PINNED_DISTILLFALL_COMMIT,
    ),
    (
        "distillfall_inky_r2",
        Path(r"C:\Users\patri\.gemini\antigravity\scratch\distillfall_inky_extract_01\shards"),
        "AlephFunk/distillfall-inky-r2-free",
        PINNED_DISTILLFALL_COMMIT,
    ),
)


def _compute_lane_yield(annotations: list[TrajectoryAnnotation]) -> dict[str, Any]:
    by_lane: dict[str, dict[str, Any]] = {}
    buckets: dict[str, list[TrajectoryAnnotation]] = defaultdict(list)
    for a in annotations:
        buckets[a.lane].append(a)

    for lane in sorted(buckets):
        rows = buckets[lane]
        served = sum(r.served_tokens for r in rows)
        unique = sum(r.unique_tokens for r in rows)
        clean = sum(r.clean_tokens for r in rows)
        retok = sum(r.retokenized_tokens for r in rows)
        loss = sum(r.loss_bearing_tokens for r in rows)
        elig = Counter(r.eligibility for r in rows)
        rights = Counter(r.rights_status for r in rows)
        diag_fp = sum(1 for r in rows if r.diagnosis_false_positive_flag)
        trunc = sum(1 for r in rows if r.truncation_or_infra_failure == "truncated_length")
        outcome = Counter(r.task_outcome for r in rows)
        ev = Counter(r.evidence_citation_validity for r in rows)
        by_lane[lane] = {
            "corpus_id": rows[0].corpus_id,
            "rows": len(rows),
            "served_tokens": served,
            "unique_tokens": unique,
            "clean_tokens": clean,
            "retokenized_tokens": retok,
            "loss_bearing_tokens": loss,
            "survival_clean_vs_served_pct": round(100.0 * clean / max(1, served), 2),
            "survival_loss_vs_retok_pct": round(100.0 * loss / max(1, retok), 2),
            "truncated_length_rows": trunc,
            "diagnosis_fp_flag_rows": diag_fp,
            "eligibility_counts": dict(sorted(elig.items())),
            "rights_counts": dict(sorted(rights.items())),
            "outcome_counts": dict(sorted(outcome.items())),
            "evidence_counts": dict(sorted(ev.items())),
        }

    totals = {
        "rows": len(annotations),
        "served_tokens": sum(r.served_tokens for r in annotations),
        "unique_tokens": sum(r.unique_tokens for r in annotations),
        "clean_tokens": sum(r.clean_tokens for r in annotations),
        "retokenized_tokens": sum(r.retokenized_tokens for r in annotations),
        "loss_bearing_tokens": sum(r.loss_bearing_tokens for r in annotations),
        "diagnosis_fp_flag_rows": sum(1 for r in annotations if r.diagnosis_false_positive_flag),
    }
    return {
        "schema": "datagoblin.annotation_layer.lane_yield.v1",
        "annotator_version": ANNOTATOR_VERSION,
        "totals": totals,
        "by_lane": by_lane,
    }


def _render_lane_yield_md(ly: dict[str, Any]) -> str:
    lines = [
        "# Lane-Yield Table (Five-Stage Token Accounting)",
        "",
        f"- **Schema:** `{ly['schema']}` (`{ly['annotator_version']}`)",
        f"- **Distillfall pinned commit:** [`{PINNED_DISTILLFALL_COMMIT[:10]}`](https://github.com/patrickdugan/Distillfall/commit/{PINNED_DISTILLFALL_COMMIT})",
        (
            f"- **Baseline shard index commit:** [`{PINNED_BASELINE_SHARD_INDEX_COMMIT[:10]}`]"
            f"(https://github.com/MoralityLabAI/DataGoblin/blob/{PINNED_BASELINE_SHARD_INDEX_COMMIT}"
            "/papers/pretraining/SHARD_GAIN_INDEX.md)"
        ),
        (
            "- **Rights/privacy gate:** Unchanged Distillfall `safety.py` + `DECONTAM_RX` "
            "(`diagnosis_fp_flag` reported strictly as diagnostic)."
        ),
        "",
        "| Corpus | Lane | Rows | Served Tok | Unique Tok | Clean Tok | Retok (Aleph) "
        "| Loss-Bearing | Pos | Repair | Audit | Excl Saf | Excl Dup | Excl Leak | Trunc | Diag FP |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for lane, s in sorted(ly["by_lane"].items(), key=lambda kv: (kv[1]["corpus_id"], kv[0])):
        ec = s["eligibility_counts"]
        lines.append(
            f"| `{s['corpus_id']}` | `{lane}` | {s['rows']:,} | {s['served_tokens']:,} | "
            f"{s['unique_tokens']:,} | {s['clean_tokens']:,} | {s['retokenized_tokens']:,} | "
            f"**{s['loss_bearing_tokens']:,}** | {ec.get('positive_target', 0):,} | "
            f"{ec.get('repair_example', 0):,} | {ec.get('audit_only', 0):,} | "
            f"{ec.get('excluded_safety', 0):,} | {ec.get('excluded_duplicate', 0):,} | "
            f"{ec.get('excluded_leakage', 0):,} | {s['truncated_length_rows']:,} | "
            f"{s['diagnosis_fp_flag_rows']:,} |"
        )
    t = ly["totals"]
    lines.extend([
        "",
        f"**Totals:** `{t['rows']:,}` rows | served `{t['served_tokens']:,}` | unique `{t['unique_tokens']:,}` | "
        f"clean `{t['clean_tokens']:,}` | retokenized `{t['retokenized_tokens']:,}` | "
        f"loss-bearing **`{t['loss_bearing_tokens']:,}`** | `diagnosis` FP flags `{t['diagnosis_fp_flag_rows']:,}`.",
        "",
        "> Note: `distillfall_prime_r1` `dg_gym`, `dyads`, and `goose_fillout` carry no row-level outcome "
        "verifier receipt; `task_outcome` and `evidence_citation_validity` are marked `unknown`. "
        "Whole-shard eval gains are NEVER assigned to rows.",
    ])
    return "\n".join(lines) + "\n"


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _verify_pack_only(public_out: Path, arm: str) -> int:
    fname = {
        "A_current": "pack_a_current.json",
        "B_receipt_aware": "pack_b_receipt_aware.json",
        "C_receipt_plus_index": "pack_c_receipt_plus_index.json",
    }[arm]
    p = public_out / "pack_manifests" / fname
    d = json.loads(p.read_text(encoding="utf-8"))
    from .schema import compute_canonical_pack_id

    recomputed = compute_canonical_pack_id(d)
    ok = recomputed == d["pack_id"]
    print(json.dumps({
        "arm": arm,
        "pack_id": d["pack_id"],
        "recomputed_pack_id": recomputed,
        "digest_match": ok,
        "supervised_token_budget": d["supervised_token_budget"],
        "actual_supervised_tokens": d["actual_supervised_tokens"],
        "dry_run_only": True,
    }, indent=2))
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Build DataGoblin Annotation Layer v1 (zero GPU/API)")
    ap.add_argument("--public-out", type=Path, default=DEFAULT_PUBLIC_OUT)
    ap.add_argument("--private-out", type=Path, default=DEFAULT_PRIVATE_OUT)
    ap.add_argument("--shard-index", type=Path, default=DEFAULT_SHARD_INDEX)
    ap.add_argument("--tokenizer-json", type=Path, default=DEFAULT_TOKENIZER_JSON)
    ap.add_argument("--anchor-manifest", type=Path, default=DEFAULT_ANCHOR_MANIFEST)
    ap.add_argument("--parent-ckpt", type=Path, default=DEFAULT_PARENT_CKPT)
    ap.add_argument("--receipts-dir", type=Path, default=DEFAULT_RECEIPTS_DIR)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--verify-pack", choices=("A_current", "B_receipt_aware", "C_receipt_plus_index"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.verify_pack:
        return _verify_pack_only(args.public_out, args.verify_pack)

    pub: Path = args.public_out
    priv: Path = args.private_out
    pub.mkdir(parents=True, exist_ok=True)
    priv.mkdir(parents=True, exist_ok=True)

    # 1. Export strict Draft-2020-12 JSON Schemas
    schemas = export_json_schemas()
    for fname, sdoc in schemas.items():
        _write_json(pub / "schemas" / fname, sdoc)

    # 2. Stratified sample & independent checker audit BEFORE full tagging
    print("[1/6] Drawing stratified audit sample & running independent checker (pre-fix v1.0 vs post-fix v1.1)...")
    sampled = draw_stratified_sample(list(COMPLETED_CORPORA), per_stratum=8, seed=args.seed)
    audit_pre = run_audit_pass(sampled, apply_v1_1_fixes=False)
    audit_post = run_audit_pass(sampled, apply_v1_1_fixes=True)
    audit_report = {
        "schema": "datagoblin.annotation_layer.stratified_audit.v1",
        "seed": args.seed,
        "pre_fix_v1_0": audit_pre,
        "post_fix_v1_1": audit_post,
    }
    _write_json(pub / "stratified_audit_report.json", audit_report)
    print(
        f"      sample_size={len(sampled)} | pre-fix eligibility "
        f"kappa={audit_pre['metrics']['eligibility']['cohens_kappa']} "
        f"| post-fix eligibility kappa={audit_post['metrics']['eligibility']['cohens_kappa']}"
    )

    # 3. Full Level-1 annotation with exact Aleph-A-1B Rust retokenization
    print("[2/6] Retokenizing and annotating completed Distillfall corpora (read-only)...")
    tokenizer = FastAlephTokenizer(args.tokenizer_json)
    all_annotations: list[TrajectoryAnnotation] = []
    all_df_shards = []
    for corpus_id, sdir, repo, commit in COMPLETED_CORPORA:
        anns, pshards, meta = annotate_corpus_shards(
            corpus_id=corpus_id,
            shards_dir=sdir,
            dataset_repo=repo,
            manifest_commit=commit,
            tokenizer=tokenizer,
        )
        all_annotations.extend(anns)
        all_df_shards.extend(pshards)
        print(f"      {corpus_id}: rows={meta['raw_items_count']:,} shards={len(pshards)}")

    # Write Level-1 private annotations strictly OUTSIDE Git
    priv_traj_path = priv / "trajectories.jsonl"
    h_priv = hashlib.sha256()
    with priv_traj_path.open("w", encoding="utf-8") as fh:
        for ann in all_annotations:
            ln = json.dumps(ann.to_dict(), sort_keys=True, separators=(",", ":")) + "\n"
            b = ln.encode("utf-8")
            h_priv.update(b)
            fh.write(ln)
    private_rows_sha = h_priv.hexdigest()

    # 4. Level-2 & Level-3 joins (Aleph shards, anchor pack, transitions)
    print("[3/6] Building Level-2 packed shards & Level-3 checkpoint transitions...")
    aleph_shards, transitions = build_aleph_packed_shards_and_transitions(
        shard_gain_index_path=args.shard_index,
        receipts_dir=args.receipts_dir,
        stage1_anchor_manifest_path=args.anchor_manifest,
        phase5_receipt_paths=list(DEFAULT_PHASE5_RECEIPTS),
    )
    all_shards = all_df_shards + aleph_shards
    _write_json(
        pub / "packed_shards.json",
        {
            "schema": "datagoblin.annotation_layer.packed_shards.v1",
            "count": len(all_shards),
            "shards": [s.to_dict() for s in all_shards],
        },
    )
    _write_json(
        pub / "checkpoint_transitions.json",
        {
            "schema": "datagoblin.annotation_layer.checkpoint_transitions.v1",
            "count": len(transitions),
            "transitions": [t.to_dict() for t in transitions],
        },
    )

    # 5. Lane-yield table
    lane_yield = _compute_lane_yield(all_annotations)
    _write_json(pub / "lane_yield_table.json", lane_yield)
    (pub / "LANE_YIELD_TABLE.md").write_text(_render_lane_yield_md(lane_yield), encoding="utf-8")

    # 6. Receipt-backed meta examples + counterfactual twins
    print("[4/6] Building receipt-backed meta examples & counterfactual twins...")
    meta_examples = build_meta_examples(
        shard_gain_index_path=args.shard_index,
        lane_yield_summary=lane_yield,
    )
    meta_path = pub / "meta_examples_dg.jsonl"
    with meta_path.open("w", encoding="utf-8") as fh:
        for ex in meta_examples:
            fh.write(json.dumps(ex.to_dict(), sort_keys=True, separators=(",", ":")) + "\n")

    # 7. Three matched reproducible pack manifests (A, B, C)
    print("[5/6] Building matched pack manifests A, B, and C (no training launch)...")
    parent_bytes = args.parent_ckpt.stat().st_size if args.parent_ckpt.is_file() else 1998716768
    packs, aux = build_three_pack_manifests(
        annotations=all_annotations,
        meta_examples=meta_examples,
        anchor_manifest_path=args.anchor_manifest,
        parent_checkpoint_bytes=parent_bytes,
        parent_checkpoint_name=args.parent_ckpt.name,
        tokenizer_sha256=tokenizer.sha256,
        private_rows_sha256=private_rows_sha,
        seed=args.seed,
    )
    for arm, uid_list in aux["pack_selected_uid_lists"].items():
        (priv / f"pack_{arm}_row_uids.json").write_text(json.dumps(uid_list, indent=0), encoding="utf-8")

    pm_dir = pub / "pack_manifests"
    pm_dir.mkdir(parents=True, exist_ok=True)
    name_map = {
        "A_current": "pack_a_current.json",
        "B_receipt_aware": "pack_b_receipt_aware.json",
        "C_receipt_plus_index": "pack_c_receipt_plus_index.json",
    }
    for pm in packs:
        _write_json(pm_dir / name_map[pm.arm], pm.to_dict())

    comparison = {
        "schema": "datagoblin.annotation_layer.pack_comparison.v1",
        "pack_b_contains_c": aux["pack_b_contains_c"],
        "available_pools": aux["available_pools"],
        "packs": [
            {
                "arm": pm.arm,
                "pack_id": pm.pack_id,
                "supervised_token_budget": pm.supervised_token_budget,
                "actual_supervised_tokens": pm.actual_supervised_tokens,
                "anchor_supervised_tokens": pm.anchor_supervised_tokens,
                "distillfall_supervised_tokens": pm.distillfall_supervised_tokens,
                "meta_index_supervised_tokens": pm.meta_index_supervised_tokens,
                "distillfall_rows_selected": pm.distillfall_rows_selected,
                "meta_index_examples_selected": pm.meta_index_examples_selected,
                "eligibility_counts": pm.eligibility_counts,
                "runnable_command": pm.runnable_command,
            }
            for pm in packs
        ],
    }
    _write_json(pm_dir / "pack_comparison_summary.json", comparison)

    # 8. Fail-closed leakage & privacy checks across ALL public outputs
    print("[6/6] Running 8 fail-closed leakage & privacy checks...")
    public_files = [
        pub / "packed_shards.json",
        pub / "checkpoint_transitions.json",
        pub / "lane_yield_table.json",
        pub / "LANE_YIELD_TABLE.md",
        pub / "stratified_audit_report.json",
        meta_path,
        pm_dir / "pack_a_current.json",
        pm_dir / "pack_b_receipt_aware.json",
        pm_dir / "pack_c_receipt_plus_index.json",
        pm_dir / "pack_comparison_summary.json",
    ]
    sample_dicts = [a.to_dict() for a in all_annotations[:2000]]
    leakage = run_leakage_checks(
        meta_examples=meta_examples,
        pack_manifests=packs,
        public_output_files=public_files,
        private_row_sample_for_key_audit=sample_dicts,
        pack_row_dup_sets=aux["pack_row_dup_sets"],
        pack_blocked_counts=aux["pack_blocked_counts"],
        pack_meta_splits=aux["pack_meta_splits"],
    )
    _write_json(pub / "leakage_check_report.json", leakage)

    # Record immutable provenance manifest
    _write_json(
        pub / "layer_manifest.json",
        {
            "schema": SCHEMA_VERSION,
            "annotator_version": ANNOTATOR_VERSION,
            "pinned_baseline_shard_index_commit": PINNED_BASELINE_SHARD_INDEX_COMMIT,
            "pinned_baseline_shard_index_md_sha256": PINNED_BASELINE_SHARD_INDEX_MD_SHA256,
            "pinned_baseline_shard_index_json_sha256": PINNED_BASELINE_SHARD_INDEX_JSON_SHA256,
            "pinned_distillfall_commit": PINNED_DISTILLFALL_COMMIT,
            "tokenizer": tokenizer.metadata(),
            "private_trajectories_sha256": private_rows_sha,
            "private_trajectories_rows": len(all_annotations),
            "private_storage_note": (
                "Private row-level annotations stored outside Git; only SHA-256 and counts committed."
            ),
            "packed_shards_count": len(all_shards),
            "checkpoint_transitions_count": len(transitions),
            "meta_examples_count": len(meta_examples),
            "pack_ids": {pm.arm: pm.pack_id for pm in packs},
            "leakage_all_passed": leakage["all_passed"],
        },
    )
    print(f"DONE: rows={len(all_annotations):,} | shards={len(all_shards)} | transitions={len(transitions)} "
          f"| meta={len(meta_examples)} | leakage={leakage['n_passed']}/{leakage['n_checks']}")
    return 0 if leakage["all_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
