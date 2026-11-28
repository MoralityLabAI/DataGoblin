"""DG-ResearchTaste-100M CPU-only staged collector, custody auditor, and shard exporter.

Zero GPU VRAM. Zero paid inference credits. No synthetic augmentation.
Produces required receipts, sharded training/dev exports for admission review,
and local-only restricted test splits without touching aleph_10b_mix.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# Ensure local src/ is importable when invoked as a standalone script
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import pyarrow as pa
import pyarrow.parquet as pq

from datagoblin.research_taste.extractors import (
    ACQUIRED_DATE,
    ExtractionOutcome,
    extract_ai_researcher_from_dir,
    extract_elife_from_tarball,
    extract_review_rebuttal_from_dir,
    extract_stackmathqa_stream,
)
from datagoblin.research_taste.gates import (
    FrozenSmolLM2Tokenizer,
    NearDuplicateIndex,
    assign_connected_component_splits,
    build_reference_corpus_index,
)
from datagoblin.research_taste.schema import (
    FAMILY_CEILINGS,
    FAMILY_PARENT_LANES,
    MAX_PRESENTATIONS_PER_ROOT,
    SPLIT_SEED,
    NormalizedResearchEpisode,
)

DEFAULT_TOKENIZER_PATH = Path(
    os.environ.get(
        "DG_SMOLLM2_TOKENIZER_PATH",
        str(
            Path.home()
            / ".cache"
            / "huggingface"
            / "hub"
            / "models--HuggingFaceTB--SmolLM2-135M"
            / "snapshots"
            / "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
            / "tokenizer.json"
        ),
    )
)
DEFAULT_RAW_ROOT = Path(os.environ.get("DG_RT100M_RAW_ROOT", "runs/dg_research_taste_100m/raw"))
DEFAULT_OUT_ROOT = Path(os.environ.get("DG_RT100M_OUT_ROOT", "runs/dg_research_taste_100m/staged"))
DEFAULT_REFERENCE_PARQUET_DIRS: list[Path] = [
    Path(p)
    for p in os.environ.get("DG_RT100M_REFERENCE_DIRS", "").split(os.pathsep)
    if p.strip()
]

# Proportional stage targets across the 4 priority families (honest ceilings; never force-filled)
STAGE_FAMILY_CAPS: dict[str, dict[str, int]] = {
    "1m": {
        "peer_review_revision": 450_000,
        "research_math": 300_000,
        "scientific_evidence": 200_000,
        "expert_idea_judgment": 100_000,
    },
    "10m": {
        "peer_review_revision": 4_500_000,
        "research_math": 3_000_000,
        "scientific_evidence": 2_250_000,
        "expert_idea_judgment": 2_000_000,
    },
    "100m": {
        "peer_review_revision": FAMILY_CEILINGS["peer_review_revision"],
        "research_math": FAMILY_CEILINGS["research_math"],
        "scientific_evidence": FAMILY_CEILINGS["scientific_evidence"],
        "expert_idea_judgment": FAMILY_CEILINGS["expert_idea_judgment"],
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return sha256_file(path)


def write_sharded_parquet(
    out_dir: Path,
    split_name: str,
    episodes: list[NormalizedResearchEpisode],
    *,
    max_rows_per_shard: int = 4000,
) -> list[dict[str, Any]]:
    """Export sharded Parquet files for admission review (scrubbed of any local paths)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if not episodes:
        return []
    n_shards = max(1, math.ceil(len(episodes) / max_rows_per_shard))
    shard_receipts: list[dict[str, Any]] = []
    for idx in range(n_shards):
        chunk = episodes[idx * max_rows_per_shard : (idx + 1) * max_rows_per_shard]
        fname = f"{split_name}-{idx:05d}-of-{n_shards:05d}.parquet"
        fpath = out_dir / fname
        records = [
            {
                "episode_id": ep.episode_id,
                "schema_version": ep.schema_version,
                "family": ep.family,
                "parent_lane": ep.parent_lane,
                "source_name": ep.source_name,
                "canonical_root": str(ep.identity.get("canonical_root") or ""),
                "component_id": str(ep.identity.get("component_id") or ""),
                "assigned_split": str(ep.identity.get("assigned_split") or ""),
                "source_uri": str(ep.identity.get("source_uri") or ""),
                "source_revision": str(ep.identity.get("source_revision") or ""),
                "content_sha256": str(ep.identity.get("content_sha256") or ""),
                "rights_status": str(ep.authority.get("rights_status") or ""),
                "primary_authority": str(ep.authority.get("primary_authority") or ""),
                "verification_status": str(ep.authority.get("verification_status") or ""),
                "presentation_index": int(ep.presentation_index),
                "token_count": int(ep.token_count),
                "loss_bearing_tokens": int(ep.loss_bearing_tokens),
                "pre_decision_char_end": int(ep.objectives.get("pre_decision_char_end") or 0),
                "quality_score": float(ep.quality_score),
                "text": ep.text,
                "identity_json": json.dumps(ep.identity, ensure_ascii=False, sort_keys=True),
                "context_json": json.dumps(ep.context, ensure_ascii=False, sort_keys=True),
                "action_json": json.dumps(ep.action, ensure_ascii=False, sort_keys=True),
                "authority_json": json.dumps(ep.authority, ensure_ascii=False, sort_keys=True),
                "labels_json": json.dumps(ep.labels, ensure_ascii=False, sort_keys=True),
                "objectives_json": json.dumps(ep.objectives, ensure_ascii=False, sort_keys=True),
            }
            for ep in chunk
        ]
        table = pa.Table.from_pylist(records)
        pq.write_table(table, fpath, compression="zstd")
        shard_receipts.append(
            {
                "file": f"shards/{fname}",
                "split": split_name,
                "rows": len(chunk),
                "unique_tokens": sum(ep.token_count for ep in chunk),
                "loss_bearing_tokens": sum(ep.loss_bearing_tokens for ep in chunk),
                "bytes": fpath.stat().st_size,
                "sha256": sha256_file(fpath),
            }
        )
    return shard_receipts


def percentile(values: list[int], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(s[int(k)])
    return s[f] * (c - k) + s[c] * (k - f)


def run_dedup_and_tokenize(
    outcomes: list[ExtractionOutcome],
    tokenizer: FrozenSmolLM2Tokenizer,
    ref_index: NearDuplicateIndex | None,
) -> tuple[list[NormalizedResearchEpisode], dict[str, Any]]:
    """Run cross-corpus + intra-corpus exact/near dedup, connected-component custody, and exact tokenization."""
    all_raw: list[NormalizedResearchEpisode] = []
    official_holdouts: set[str] = set()
    for oc in outcomes:
        all_raw.extend(oc.episodes)
        official_holdouts.update(oc.official_holdout_roots)

    # Sort highest research-taste quality first so the highest-value representative wins near-dup collisions
    all_raw.sort(
        key=lambda e: (-e.quality_score, e.source_name, e.episode_id)
    )

    intra_idx = NearDuplicateIndex(jaccard_threshold=0.80)
    kept: list[NormalizedResearchEpisode] = []
    dup_stats: dict[str, Counter[str]] = defaultdict(Counter)
    near_dup_edges: list[tuple[str, str]] = []
    id_to_root: dict[str, str] = {}

    for ep in all_raw:
        root = str(ep.identity["canonical_root"])
        # 1. Cross-corpus dedup against existing AlephFunk / DataGoblin shards
        if ref_index is not None:
            dkind, matched_id, _ = ref_index.check_and_add(
                ep.episode_id, ep.text, add_if_unique=False
            )
            if dkind is not None:
                dup_stats[ep.source_name][f"cross_corpus_{dkind}_duplicate"] += 1
                continue

        # 2. Intra-corpus exact + near-duplicate dedup
        dkind, matched_id, _ = intra_idx.check_and_add(
            ep.episode_id, ep.text, add_if_unique=True
        )
        if dkind == "exact":
            dup_stats[ep.source_name]["intra_corpus_exact_duplicate"] += 1
            if matched_id and matched_id in id_to_root:
                near_dup_edges.append((root, id_to_root[matched_id]))
            continue
        if dkind == "near":
            dup_stats[ep.source_name]["intra_corpus_near_duplicate"] += 1
            if matched_id and matched_id in id_to_root:
                near_dup_edges.append((root, id_to_root[matched_id]))
            continue

        id_to_root[ep.episode_id] = root
        kept.append(ep)

    # Connected-component split custody
    assign_connected_component_splits(
        kept,
        official_holdout_roots=official_holdouts,
        extra_edges=near_dup_edges,
        seed=SPLIT_SEED,
    )

    # Exact frozen SmolLM2 tokenization (unique tokens + post-pre_decision loss-bearing tokens)
    texts = [ep.text for ep in kept]
    full_counts = tokenizer.count_batch(texts)
    post_texts = [
        ep.text[int(ep.objectives.get("pre_decision_char_end") or 0) :] for ep in kept
    ]
    post_counts = tokenizer.count_batch(post_texts)

    for ep, tc, pc in zip(kept, full_counts, post_counts):
        ep.token_count = tc
        # For NTP, full episode tokens are loss-bearing; decision_target_tokens tracks post-context span separately
        ep.loss_bearing_tokens = tc
        ep.objectives["decision_target_tokens"] = pc
        ep.validate()

    return kept, {src: dict(cnt) for src, cnt in dup_stats.items()}


def select_stage_episodes(
    episodes: list[NormalizedResearchEpisode],
    stage_name: str,
) -> list[NormalizedResearchEpisode]:
    """Select episodes for pilot (100 random roots/source) or staged token targets (1m / 10m / 100m)."""
    if stage_name == "pilot":
        rng = random.Random(SPLIT_SEED)
        by_family: dict[str, list[NormalizedResearchEpisode]] = defaultdict(list)
        for ep in episodes:
            if ep.identity.get("assigned_split") == "quarantine":
                continue
            by_family[ep.family].append(ep)
        selected: list[NormalizedResearchEpisode] = []
        for fam in sorted(by_family.keys()):
            pool = sorted(by_family[fam], key=lambda e: e.episode_id)
            if len(pool) <= 100:
                selected.extend(pool)
            else:
                selected.extend(rng.sample(pool, 100))
        return selected

    caps = STAGE_FAMILY_CAPS[stage_name]
    selected = []
    by_family = defaultdict(list)
    for ep in episodes:
        if ep.identity.get("assigned_split") in {"quarantine", "official_test"}:
            continue
        by_family[ep.family].append(ep)

    for fam, cap_tokens in caps.items():
        # Highest research-taste quality first (deterministic tie-breaker by episode_id)
        pool = sorted(
            by_family.get(fam, []),
            key=lambda e: (-e.quality_score, e.episode_id),
        )
        train_acc = 0
        dev_acc = 0
        test_acc = 0
        dev_cap = max(int(cap_tokens * 0.125), 50_000)
        test_cap = max(int(cap_tokens * 0.125), 50_000)
        for ep in pool:
            sp = ep.identity["assigned_split"]
            if sp == "train":
                if train_acc >= cap_tokens:
                    continue
                train_acc += ep.token_count
                selected.append(ep)
            elif sp == "dev":
                if dev_acc >= dev_cap:
                    continue
                dev_acc += ep.token_count
                selected.append(ep)
            elif sp == "test":
                if test_acc >= test_cap:
                    continue
                test_acc += ep.token_count
                selected.append(ep)
    return selected


def build_evaluation_plan_md() -> str:
    return """# DG-ResearchTaste-100M Evaluation Plan

Status: `staging_pending_admission` | Split seed: `dg-research-taste-v1` | Tokenizer: `HuggingFaceTB/SmolLM2-135M` (`9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`)

## 1. Custody & Partition Discipline
- **Connected-component holdouts**: All views, revisions, review rounds, and near-duplicate clusters (`Jaccard >= 0.80`) stay within one partition (80/10/10 train/dev/test).
- **Official benchmark exclusion**: Union of `Daoze/ReviewRebuttal` `reviews_test` (1,000) and `rebuttals_test` (500) (`1,460` unique `paper_id`s) is excluded from train/dev. External evaluation benchmarks (`Into the Unknown` 15 roots / 135 runs, `PaperBench`, `ScienceAgentBench`, `BLADE`, `ResearchBench`, `ResearchClawBench`, `SciMuse`) remain strictly held out.
- **Whole-topic holdout (`Stanford AI-Researcher`)**: Entire research topics are partitioned together so dev and test measure cross-topic generalization rather than within-topic memorization.
- **Public vs. fresh roots**: Public held-out dev/test scores are contamination-sensitive and must be reported separately from independently stewarded fresh roots.

## 2. Core Evaluation Axes
1. **Novelty & Feasibility Calibration (Prospective vs. Realized)**:
   - Measure Spearman/Kendall rank correlation and Brier/ECE calibration on held-out `Stanford AI-Researcher` topics.
   - Explicitly test whether the model anticipates the **ideation-execution gap** (`realized_overall - prospective_overall`) rather than conflating apparent novelty with realized value.
2. **Pairwise & Listwise Research Preference Ranking**:
   - Matched-context pairwise ranking over competing MathOverflow/Cross Validated answers and conflicting peer-review critiques (`ReviewRebuttal`), conditioned strictly on pre-decision evidence (`text[:pre_decision_char_end]`).
   - Where computational/experimental costs are unobserved (`cost = null`), evaluate ranking separately without imputing zero cost.
3. **Evidence Strength vs. Importance Attribution (`eLife`)**:
   - Evaluate joint accuracy and confusion matrices for `strength_of_evidence` (`exceptional`..`inadequate`) strictly decoupled from `importance` (`landmark`..`useful`) on held-out eLife reviewed preprints.
4. **Revision & Rebuttal Update Accuracy (`ReviewRebuttal` + `eLife`)**:
   - Conditioned only on pre-rebuttal reviews and author responses, predict whether reviewer objections are resolved and direction of score revision (`initial -> final`), while preserving unresolved dissent.
5. **Independent Prospective Outcome Metrics**:
   - Evaluate frozen checkpoints against external held-out benchmarks (`Into the Unknown`, `SciMuse`, fresh post-cutoff eLife/OpenReview roots) with zero training exposure.
"""


def write_stratified_pilot_samples(path: Path, pilot_eps: list[NormalizedResearchEpisode]) -> None:
    """Write a redacted stratified manual-inspection sample (3 episodes per family)."""
    by_fam: dict[str, list[NormalizedResearchEpisode]] = defaultdict(list)
    for ep in pilot_eps:
        by_fam[ep.family].append(ep)
    lines = [
        "# DG-ResearchTaste-100M Stratified Pilot Manual-Inspection Samples",
        "",
        "Each family shows 3 stratified samples (high, median, and lower quality quartile) from the 100-root CPU pilot.",
        "",
    ]
    for fam in sorted(by_fam.keys()):
        eps = sorted(by_fam[fam], key=lambda e: e.quality_score)
        if not eps:
            continue
        picks = [eps[-1], eps[len(eps) // 2], eps[0]] if len(eps) >= 3 else eps
        lines.append(f"## Family: `{fam}` (pilot roots: {len(eps)})")
        lines.append("")
        for label, ep in zip(("High-signal", "Median-signal", "Lower-quartile"), picks):
            lines.append(
                f"### {label}: `{ep.episode_id}` | split=`{ep.identity['assigned_split']}` | "
                f"tokens=`{ep.token_count}` | rights=`{ep.authority['rights_status']}` | "
                f"quality=`{ep.quality_score:.2f}`"
            )
            lines.append(f"- Source URI: {ep.identity['source_uri']}")
            lines.append(
                f"- Labels available: {sorted(k for k, v in ep.labels.items() if v.get('available'))}"
            )
            snippet = ep.text[:900].replace("\n", "\n> ")
            lines.append("")
            lines.append(f"> {snippet}")
            if len(ep.text) > 900:
                lines.append("> ... [truncated for manual inspection preview]")
            lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def export_stage(
    stage_name: str,
    stage_eps: list[NormalizedResearchEpisode],
    all_outcomes: list[ExtractionOutcome],
    dup_stats: dict[str, Any],
    ref_stats: dict[str, Any],
    tokenizer: FrozenSmolLM2Tokenizer,
    pinned_sources: list[dict[str, Any]],
    out_dir: Path,
    *,
    write_payload_files: bool = True,
) -> dict[str, Any]:
    """Write complete receipts, manifests, and sharded exports for one stage."""
    out_dir.mkdir(parents=True, exist_ok=True)
    train_eps = [e for e in stage_eps if e.identity["assigned_split"] == "train"]
    dev_eps = [e for e in stage_eps if e.identity["assigned_split"] == "dev"]
    test_eps = [e for e in stage_eps if e.identity["assigned_split"] == "test"]
    official_test_eps = [e for e in stage_eps if e.identity["assigned_split"] == "official_test"]

    # Required receipts (metadata-only; zero raw content, zero local filesystem paths!)
    (out_dir / "pinned_sources.json").write_text(
        json.dumps(pinned_sources, indent=2, sort_keys=True), encoding="utf-8"
    )
    rights_rows = [oc.rights_summary for oc in all_outcomes]
    rights_sha = write_jsonl(out_dir / "rights_review.jsonl", rights_rows)

    custody_rows = [
        {
            "episode_id": ep.episode_id,
            "canonical_root": ep.identity["canonical_root"],
            "component_id": ep.identity.get("component_id"),
            "split_group": ep.identity.get("split_group"),
            "original_split": ep.identity.get("original_split"),
            "assigned_split": ep.identity.get("assigned_split"),
            "presentation_index": ep.presentation_index,
            "content_sha256": ep.identity.get("content_sha256"),
        }
        for ep in stage_eps
    ]
    custody_sha = write_jsonl(out_dir / "root_custody.jsonl", custody_rows)

    inv_rows = [ep.to_public_metadata_row() for ep in stage_eps]
    inv_sha = write_jsonl(out_dir / "candidate_inventory.jsonl", inv_rows)

    (out_dir / "evaluation_plan.md").write_text(build_evaluation_plan_md(), encoding="utf-8")
    if stage_name == "pilot":
        write_stratified_pilot_samples(out_dir / "stratified_pilot_samples.md", stage_eps)

    # Sharded Parquet + JSONL payloads (local staging ONLY; restricted test never uploaded/committed!)
    shard_receipts: list[dict[str, Any]] = []
    jsonl_receipts: dict[str, dict[str, Any]] = {}
    if write_payload_files:
        shards_dir = out_dir / "shards"
        shard_receipts.extend(write_sharded_parquet(shards_dir, "train", train_eps))
        shard_receipts.extend(write_sharded_parquet(shards_dir, "dev", dev_eps))
        # Also write train.jsonl, dev.jsonl, and local-only restricted_test.jsonl per spec
        for sname, s_eps in (
            ("train.jsonl", train_eps),
            ("dev.jsonl", dev_eps),
            ("restricted_test.jsonl", test_eps + official_test_eps),
        ):
            spath = out_dir / sname
            ssha = write_jsonl(spath, [e.to_dict() for e in s_eps])
            jsonl_receipts[sname] = {
                "rows": len(s_eps),
                "bytes": spath.stat().st_size,
                "sha256": ssha,
                "restricted_local_only": sname == "restricted_test.jsonl",
            }

    # Aggregate statistics per family & per source
    family_stats: dict[str, dict[str, Any]] = {}
    parent_lane_debits: Counter[str] = Counter()
    rights_tier_tokens: Counter[str] = Counter()
    authority_counts: Counter[str] = Counter()
    label_coverage: Counter[str] = Counter()
    ts_covered = 0

    for fam, ceiling in FAMILY_CEILINGS.items():
        f_all = [e for e in stage_eps if e.family == fam]
        f_train = [e for e in train_eps if e.family == fam]
        f_dev = [e for e in dev_eps if e.family == fam]
        f_test = [e for e in test_eps if e.family == fam]
        f_toks = [e.token_count for e in f_all]
        train_unique = sum(e.token_count for e in f_train)
        train_decision = sum(int(e.objectives.get("decision_target_tokens") or 0) for e in f_train)
        dev_unique = sum(e.token_count for e in f_dev)
        test_unique = sum(e.token_count for e in f_test)
        stage_target = (
            STAGE_FAMILY_CAPS[stage_name].get(fam, 0)
            if stage_name in STAGE_FAMILY_CAPS
            else ceiling
        )
        parent_lane = FAMILY_PARENT_LANES[fam]
        parent_lane_debits[parent_lane] += train_unique
        family_stats[fam] = {
            "parent_lane": parent_lane,
            "plan_ceiling_tokens": ceiling,
            "stage_target_tokens": stage_target,
            "accepted_train_unique_tokens": train_unique,
            "accepted_train_processed_positions": train_unique,
            "accepted_train_ntp_loss_bearing_tokens": train_unique,
            "accepted_train_decision_target_tokens": train_decision,
            "accepted_dev_unique_tokens": dev_unique,
            "accepted_test_unique_tokens": test_unique,
            "total_stage_unique_tokens": train_unique + dev_unique + test_unique,
            "shortfall_vs_plan_ceiling": max(0, ceiling - train_unique),
            "shortfall_vs_stage_target": max(0, stage_target - train_unique),
            "roots_total": len(f_all),
            "roots_train": len(f_train),
            "roots_dev": len(f_dev),
            "roots_test": len(f_test),
            "mean_context_tokens": round(sum(f_toks) / len(f_toks), 1) if f_toks else 0.0,
            "p95_context_tokens": round(percentile(f_toks, 95), 1) if f_toks else 0.0,
            "deferred_discovery_only": fam not in {"peer_review_revision", "research_math", "scientific_evidence", "expert_idea_judgment"},
        }

    for ep in train_eps:
        rights_tier_tokens[str(ep.authority["rights_status"])] += ep.token_count
    for ep in stage_eps:
        authority_counts[str(ep.authority["primary_authority"])] += 1
        if ep.context.get("timestamps"):
            ts_covered += 1
        for k, slot in ep.labels.items():
            if slot.get("available"):
                label_coverage[k] += 1

    total_train_unique = sum(e.token_count for e in train_eps)
    total_dev_unique = sum(e.token_count for e in dev_eps)
    total_test_unique = sum(e.token_count for e in test_eps)
    total_train_decision = sum(int(e.objectives.get("decision_target_tokens") or 0) for e in train_eps)
    all_lens = [e.token_count for e in stage_eps]

    yield_report = {
        "schema": "dg-research-taste-yield-report-v1",
        "stage": stage_name,
        "date": ACQUIRED_DATE,
        "status": "staged_pending_admission_review",
        "training_ready": False,
        "gpu_vram_used_bytes": 0,
        "paid_inference_credits_used": 0,
        "synthetic_augmentation": False,
        "tokenizer": tokenizer.receipt(),
        "split_policy": {
            "seed": SPLIT_SEED,
            "target_ratio": {"train": 0.8, "dev": 0.1, "test": 0.1},
            "max_presentations_per_root": MAX_PRESENTATIONS_PER_ROOT,
        },
        "totals": {
            "plan_target_unique_tokens": 100_000_000,
            "priority_4_family_ceiling_tokens": 67_000_000,
            "deferred_4_family_shortfall_tokens": 33_000_000,
            "accepted_train_unique_tokens": total_train_unique,
            "accepted_train_processed_positions": total_train_unique,
            "accepted_train_ntp_loss_bearing_tokens": total_train_unique,
            "accepted_train_decision_target_tokens": total_train_decision,
            "accepted_dev_unique_tokens": total_dev_unique,
            "accepted_test_unique_tokens": total_test_unique,
            "accepted_all_splits_unique_tokens": total_train_unique + total_dev_unique + total_test_unique,
            "shortfall_vs_100m_plan": max(0, 100_000_000 - total_train_unique),
            "roots_total": len(stage_eps),
            "roots_train": len(train_eps),
            "roots_dev": len(dev_eps),
            "roots_test": len(test_eps),
            "mean_context_tokens": round(sum(all_lens) / len(all_lens), 1) if all_lens else 0.0,
            "p95_context_tokens": round(percentile(all_lens, 95), 1) if all_lens else 0.0,
            "timestamp_coverage_fraction": round(ts_covered / len(stage_eps), 4) if stage_eps else 0.0,
            "train_unique_tokens_by_rights_tier": dict(rights_tier_tokens),
            "authority_mix_counts": dict(authority_counts),
            "label_availability_counts": dict(label_coverage),
        },
        "parent_lane_debits_if_admitted": dict(parent_lane_debits),
        "families": family_stats,
        "source_intake_and_exclusions": [
            {
                "source_name": oc.source_name,
                "family": oc.family,
                "fetched_bytes": oc.fetched_bytes,
                "candidate_rows_scanned": oc.candidate_rows,
                "extracted_pre_dedup_roots": len(oc.episodes),
                "official_holdout_roots_registered": len(oc.official_holdout_roots),
                "exclusions": dict(oc.exclusions),
                "rights_status": oc.rights_summary.get("rights_status"),
            }
            for oc in all_outcomes
        ],
        "dedup_and_overlap_audit": {
            "reference_corpus_index": ref_stats,
            "dedup_exclusions_by_source": dup_stats,
            "benchmark_exclusions_enforced": [
                "Daoze/ReviewRebuttal official test union (reviews_test ∪ rebuttals_test = 1,460 paper_ids)",
                "Into the Unknown (15 roots / 135 runs)",
                "PaperBench",
                "ScienceAgentBench",
                "BLADE",
                "ResearchBench",
                "ResearchClawBench",
                "SciMuse",
            ],
        },
    }
    yield_path = out_dir / "yield_report.json"
    yield_path.write_text(json.dumps(yield_report, indent=2, sort_keys=True), encoding="utf-8")

    accepted_manifest = {
        "schema": "dg-research-taste-accepted-manifest-v1",
        "stage": stage_name,
        "date": ACQUIRED_DATE,
        "status": "staged_pending_admission_review",
        "training_ready": False,
        "raw_payload_commit": False,
        "tokenizer": tokenizer.receipt(),
        "objective_masks": {
            "ntp_full": "All tokens loss-bearing over approved chronological prose",
            "post_pre_decision_mask": "Loss applied only to text[pre_decision_char_end:] (post-decision outcomes, answers, assessments, or post-execution reviews)",
        },
        "parent_lane_debits_if_admitted": dict(parent_lane_debits),
        "accepted_train_unique_tokens": total_train_unique,
        "accepted_train_processed_positions": total_train_unique,
        "accepted_train_decision_target_tokens": total_train_decision,
        "accepted_dev_unique_tokens": total_dev_unique,
        "accepted_test_unique_tokens": total_test_unique,
        "receipts": {
            "pinned_sources.json": {"sha256": sha256_file(out_dir / "pinned_sources.json")},
            "rights_review.jsonl": {"sha256": rights_sha},
            "root_custody.jsonl": {"sha256": custody_sha},
            "candidate_inventory.jsonl": {"sha256": inv_sha},
            "yield_report.json": {"sha256": sha256_file(yield_path)},
            "evaluation_plan.md": {"sha256": sha256_file(out_dir / "evaluation_plan.md")},
        },
        "shards": shard_receipts,
        "jsonl_exports": jsonl_receipts,
    }
    (out_dir / "accepted_manifest.json").write_text(
        json.dumps(accepted_manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return yield_report


def collect_all_sources(
    raw_root: Path,
    *,
    max_elife_xml: int | None = None,
    max_stackmathqa_roots: int | None = None,
) -> tuple[list[ExtractionOutcome], list[dict[str, Any]]]:
    t0 = time.time()
    print("[1/4] Extracting Daoze/ReviewRebuttal...", flush=True)
    rr_dir = raw_root / "review_rebuttal"
    rr_oc = extract_review_rebuttal_from_dir(rr_dir)
    print(
        f"  -> ReviewRebuttal: {len(rr_oc.episodes)} pre-dedup roots "
        f"(exclusions={dict(rr_oc.exclusions)}) in {time.time()-t0:.1f}s",
        flush=True,
    )

    t1 = time.time()
    print("[2/4] Extracting math-ai/StackMathQA (MathOverflow + Stats + Physics)...", flush=True)
    sm_dir = raw_root / "stackmathqa"
    sm_oc = extract_stackmathqa_stream(
        [
            ("mathoverflow", sm_dir / "mathoverflow.net.jsonl"),
            ("stats", sm_dir / "stats.stackexchange.com.jsonl"),
            ("physics", sm_dir / "physics.stackexchange.com.jsonl"),
        ],
        max_roots=max_stackmathqa_roots,
    )
    print(
        f"  -> StackMathQA: {len(sm_oc.episodes)} pre-dedup roots "
        f"(exclusions={dict(sm_oc.exclusions)}) in {time.time()-t1:.1f}s",
        flush=True,
    )

    t2 = time.time()
    print("[3/4] Extracting elifesciences/elife-article-xml (safe JATS XML stream)...", flush=True)
    elife_tar = raw_root / "elife-article-xml-ec6df58e.tar.gz"
    elife_oc = extract_elife_from_tarball(elife_tar, max_xml_files=max_elife_xml)
    print(
        f"  -> eLife JATS XML: {len(elife_oc.episodes)} pre-dedup roots "
        f"(exclusions={dict(elife_oc.exclusions)}) in {time.time()-t2:.1f}s",
        flush=True,
    )

    t3 = time.time()
    print("[4/4] Extracting NoviScl/AI-Researcher (ideation + execution)...", flush=True)
    ar_dir = raw_root / "ai_researcher"
    ar_oc = extract_ai_researcher_from_dir(ar_dir)
    print(
        f"  -> AI-Researcher: {len(ar_oc.episodes)} pre-dedup roots "
        f"(exclusions={dict(ar_oc.exclusions)}) in {time.time()-t3:.1f}s",
        flush=True,
    )

    pinned_sources = [
        {
            "source_name": "review_rebuttal",
            "family": "peer_review_revision",
            "source_uri": "https://huggingface.co/datasets/Daoze/ReviewRebuttal",
            "revision": "0171bacee24a9d405792a32231dabcdb3788b365",
            "files": [
                "reviews_train.parquet",
                "reviews_test.parquet",
                "rebuttals_train.parquet",
                "rebuttals_test.parquet",
            ],
            "fetched_bytes": rr_oc.fetched_bytes,
            "acquired_date": ACQUIRED_DATE,
        },
        {
            "source_name": "stackmathqa_research_math",
            "family": "research_math",
            "source_uri": "https://huggingface.co/datasets/math-ai/StackMathQA",
            "revision": "5a3e18f6fa122652e1959c3cc3e714758778fdad",
            "files": [
                "mathoverflow.net.jsonl",
                "stats.stackexchange.com.jsonl",
                "physics.stackexchange.com.jsonl",
            ],
            "fetched_bytes": sm_oc.fetched_bytes,
            "acquired_date": ACQUIRED_DATE,
        },
        {
            "source_name": "elife_jats_xml",
            "family": "scientific_evidence",
            "source_uri": "https://github.com/elifesciences/elife-article-xml",
            "revision": "ec6df58ee67da664ca6383d2ae02b69eb3e2f051",
            "files": ["elife-article-xml-ec6df58e.tar.gz"],
            "fetched_bytes": elife_oc.fetched_bytes,
            "acquired_date": ACQUIRED_DATE,
        },
        {
            "source_name": "stanford_ai_researcher",
            "family": "expert_idea_judgment",
            "source_uri": "https://github.com/NoviScl/AI-Researcher",
            "revision": "e5dd05a90bcadb436c07283c2f429367c6e525d3",
            "files": [
                "reviews_ideation/data_points_all_anonymized.json",
                "reviews_ideation/id_title_mapping.csv",
                "reviews_execution/data_points_all_execution.json",
            ],
            "fetched_bytes": ar_oc.fetched_bytes,
            "acquired_date": ACQUIRED_DATE,
        },
    ]
    return [rr_oc, sm_oc, elife_oc, ar_oc], pinned_sources


def main() -> None:
    parser = argparse.ArgumentParser(description="DG-ResearchTaste-100M CPU-only staged collector")
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER_PATH)
    parser.add_argument(
        "--stage",
        choices=("pilot", "1m", "10m", "100m", "all"),
        default="all",
    )
    parser.add_argument("--skip-reference-dedup", action="store_true")
    parser.add_argument("--max-elife-xml", type=int, default=None)
    parser.add_argument("--max-stackmathqa-roots", type=int, default=None)
    args = parser.parse_args()

    t_start = time.time()
    tokenizer = FrozenSmolLM2Tokenizer(args.tokenizer)
    print(f"Verified frozen tokenizer: {tokenizer.name} sha256={tokenizer.sha256[:16]}... vocab={tokenizer.vocab_size}", flush=True)

    ref_index: NearDuplicateIndex | None = None
    ref_stats: dict[str, Any] = {"reference_files_scanned": 0, "reference_rows_indexed": 0}
    if not args.skip_reference_dedup:
        ref_files = [
            p
            for d in DEFAULT_REFERENCE_PARQUET_DIRS
            if d.is_dir()
            for p in sorted(d.glob("*.parquet"))
        ]
        if ref_files:
            t_ref = time.time()
            print(f"Indexing {len(ref_files)} existing corpus Parquet shards for cross-corpus dedup...", flush=True)
            ref_index, ref_stats = build_reference_corpus_index(ref_files)
            print(
                f"  -> Indexed {ref_stats['reference_rows_indexed']} reference rows in {time.time()-t_ref:.1f}s",
                flush=True,
            )

    outcomes, pinned_sources = collect_all_sources(
        args.raw_root,
        max_elife_xml=args.max_elife_xml,
        max_stackmathqa_roots=args.max_stackmathqa_roots,
    )

    t_dt = time.time()
    print("Running cross-corpus + intra-corpus dedup, connected-component custody, and SmolLM2 tokenization...", flush=True)
    accepted_pool, dup_stats = run_dedup_and_tokenize(outcomes, tokenizer, ref_index)
    print(
        f"  -> {len(accepted_pool)} unique deduplicated roots tokenized in {time.time()-t_dt:.1f}s "
        f"(total pool tokens={sum(e.token_count for e in accepted_pool):,})",
        flush=True,
    )

    stages = ["pilot", "1m", "10m", "100m"] if args.stage == "all" else [args.stage]
    for st in stages:
        st_eps = select_stage_episodes(accepted_pool, st)
        rep = export_stage(
            st,
            st_eps,
            outcomes,
            dup_stats,
            ref_stats,
            tokenizer,
            pinned_sources,
            args.out_root / f"stage_{st}",
        )
        t = rep["totals"]
        print(
            f"[STAGE {st}] train_unique={t['accepted_train_unique_tokens']:,} "
            f"dev_unique={t['accepted_dev_unique_tokens']:,} "
            f"test_unique={t['accepted_test_unique_tokens']:,} "
            f"roots={t['roots_total']:,} "
            f"rights={t['train_unique_tokens_by_rights_tier']}",
            flush=True,
        )

    print(f"Done in {time.time() - t_start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
