"""Deterministic reproducible pack manifest builder for Arms A, B, and C.

All three packs share:
  - Identical ``parent_checkpoint`` (``aleph_a_1b_s104_native_bf16.safetensors``)
  - Identical ``old_data_anchor`` (``stage1_v4_s3_replay20_math25_100m`` cooldown replay + seed)
  - Identical ``supervised_token_budget`` (exact integer match across A, B, and C!)

Arms:
  - ``A_current``: Current baseline packing (unchanged Distillfall safety gate only; NO
    verifier, truncation, exact/near-dup, or repair filtering).
  - ``B_receipt_aware``: Receipt-aware packing (safety-cleared, non-duplicate, non-truncated,
    verified ``positive_target`` + capped ``repair_example`` slice; zero ``audit_only``/excluded).
  - ``C_receipt_plus_index``: Exact same Pack B with a small fixed tail slice replaced by
    ``train``-split DG meta-index examples (zero ``dev`` / ``sealed_eval`` examples).

Zero training launch. Outputs scrubbed JSON manifests + SHA-256 pack IDs + runnable command.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .schema import (
    PINNED_BASELINE_SHARD_INDEX_COMMIT,
    PINNED_DISTILLFALL_COMMIT,
    MetaExampleRecord,
    PackArm,
    PackManifest,
    TrajectoryAnnotation,
    compute_canonical_pack_id,
)

PACK_SCHEMA = "datagoblin.annotation_layer.pack_manifest.v1"
PACK_BUILDER_VERSION = "dg_packs.v1"
DEFAULT_SEED = 20261222
DEFAULT_NON_ANCHOR_TARGET_SUP_TOKENS = 21_070_023  # Matches stage1_v4_s3_replay20_math25_100m new_sft
MAX_REPAIR_SHARE_OF_B = 0.15  # Bounded repair_example slice inside Pack B/C
META_SLICE_TARGET_SHARE = 0.01  # ~1.0% fixed slice replaced by train-split index examples in Pack C


def _digest_ids(ids: list[str]) -> str:
    h = hashlib.sha256()
    for x in sorted(ids):
        h.update(x.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _load_anchor_spec(anchor_manifest_path: Path) -> dict[str, Any]:
    raw = anchor_manifest_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    am = json.loads(raw.decode("utf-8"))
    by_pg = am.get("by_pool_group") or {}
    old_replay_sup = int((by_pg.get("old_cooldown_replay") or {}).get("supervised_tokens", 0))
    seed_sup = int((by_pg.get("anchor_real_seed") or {}).get("supervised_tokens", 0))
    arts = am.get("artifacts") or {}
    return {
        "arm_name": str(am.get("arm_name") or "stage1_v4_s3_replay20_math25_100m"),
        "schema": str(am.get("schema") or "dg.stage1_v4.shard_manifest.v1"),
        "manifest_sha256": sha,
        "input_ids_sha256": str(arts.get("input_ids_sha256") or "unknown"),
        "loss_mask_sha256": str(arts.get("loss_mask_sha256") or "unknown"),
        "pack_index_sha256": str(arts.get("pack_index_sha256") or "unknown"),
        "old_cooldown_replay_supervised_tokens": old_replay_sup,
        "anchor_real_seed_supervised_tokens": seed_sup,
        "anchor_supervised_tokens": old_replay_sup + seed_sup,
        "source_new_sft_supervised_tokens": int((by_pg.get("new_sft") or {}).get("supervised_tokens", 0)),
    }


def _select_proportional_to_budget(
    rows: list[TrajectoryAnnotation],
    token_fn: Any,
    budget: int,
    seed: int,
) -> tuple[list[tuple[TrajectoryAnnotation, int]], dict[str, dict[str, int]]]:
    """Select rows strictly without exceeding ``budget``, hitting ``budget`` exactly via last-row trim."""
    rng = random.Random(seed)
    # Deterministic order per lane then interleaved round-robin by lane
    by_lane: dict[str, list[TrajectoryAnnotation]] = defaultdict(list)
    for r in rows:
        if token_fn(r) > 0:
            by_lane[r.lane].append(r)
    for lane in by_lane:
        by_lane[lane].sort(key=lambda x: x.row_uid)
        rng.shuffle(by_lane[lane])

    # Compute available tokens per lane
    lane_avail = {k: sum(token_fn(x) for x in v) for k, v in by_lane.items()}
    total_avail = sum(lane_avail.values())
    if total_avail < budget:
        raise ValueError(f"Insufficient eligible tokens ({total_avail}) for requested budget ({budget}).")

    # Allocate proportional targets with exact rounding
    lane_targets: dict[str, int] = {}
    frac_parts: list[tuple[float, str]] = []
    assigned = 0
    for lane in sorted(by_lane):
        exact = budget * (lane_avail[lane] / total_avail)
        base = min(lane_avail[lane], int(exact))
        lane_targets[lane] = base
        assigned += base
        frac_parts.append((exact - int(exact), lane))
    frac_parts.sort(reverse=True)
    rem = budget - assigned
    for _, lane in frac_parts:
        if rem <= 0:
            break
        headroom = lane_avail[lane] - lane_targets[lane]
        take = min(headroom, rem)
        lane_targets[lane] += take
        rem -= take

    selected: list[tuple[TrajectoryAnnotation, int]] = []
    overflow_excl: dict[str, dict[str, int]] = {}
    for lane in sorted(by_lane):
        target = lane_targets[lane]
        used = 0
        dropped_n = 0
        dropped_tok = 0
        for r in by_lane[lane]:
            t = int(token_fn(r))
            if used < target:
                take = min(t, target - used)
                if take > 0:
                    selected.append((r, take))
                    used += take
                    if take < t:
                        dropped_tok += t - take
            else:
                dropped_n += 1
                dropped_tok += t
        if dropped_n > 0 or dropped_tok > 0:
            overflow_excl[f"budget_cap:{lane}"] = {"rows": dropped_n, "tokens": dropped_tok}
    return selected, overflow_excl


def _summarize_selection(
    selected: list[tuple[TrajectoryAnnotation, int]],
) -> tuple[dict[str, dict[str, int]], dict[str, int], int]:
    lane_alloc: dict[str, dict[str, int]] = defaultdict(lambda: {"rows": 0, "supervised_tokens": 0})
    elig_counts: Counter[str] = Counter()
    total_tok = 0
    for r, take in selected:
        lane_alloc[r.lane]["rows"] += 1
        lane_alloc[r.lane]["supervised_tokens"] += take
        elig_counts[r.eligibility] += 1
        total_tok += take
    return {k: dict(v) for k, v in sorted(lane_alloc.items())}, dict(sorted(elig_counts.items())), total_tok


def _build_manifest_obj(
    *,
    arm: PackArm,
    description: str,
    parent_checkpoint: dict[str, Any],
    anchor_spec: dict[str, Any],
    total_budget: int,
    distill_selected: list[tuple[TrajectoryAnnotation, int]],
    meta_tokens: int,
    meta_count: int,
    meta_ids: list[str],
    meta_extra: dict[str, Any],
    exclusions: dict[str, dict[str, int]],
    tokenizer_sha256: str,
    private_rows_sha256: str,
    seed: int,
) -> PackManifest:
    lane_alloc, elig_counts, distill_tok = _summarize_selection(distill_selected)
    anchor_tok = int(anchor_spec["anchor_supervised_tokens"])
    actual_total = anchor_tok + distill_tok + meta_tokens
    if actual_total != total_budget:
        raise ValueError(f"[{arm}] budget mismatch: actual={actual_total} vs target={total_budget}")

    sel_uids = [r.row_uid for r, _ in distill_selected]
    sel_digests = {
        "distillfall_row_uids_sha256": _digest_ids(sel_uids),
        "meta_example_ids_sha256": _digest_ids(meta_ids),
        "anchor_pack_index_sha256": str(anchor_spec["pack_index_sha256"]),
    }
    repro: dict[str, Any] = {
        "builder_version": PACK_BUILDER_VERSION,
        "seed": seed,
        "tokenizer_sha256": tokenizer_sha256,
        "private_trajectories_sha256": private_rows_sha256,
        "pinned_baseline_shard_index_commit": PINNED_BASELINE_SHARD_INDEX_COMMIT,
        "pinned_distillfall_commit": PINNED_DISTILLFALL_COMMIT,
        **meta_extra,
    }
    runnable = (
        f"python -m datagoblin.annotation_layer.cli --verify-pack {arm} "
        f"--seed {seed} --dry-run"
    )
    payload: dict[str, Any] = {
        "schema": PACK_SCHEMA,
        "arm": arm,
        "description": description,
        "parent_checkpoint": parent_checkpoint,
        "old_data_anchor": anchor_spec,
        "supervised_token_budget": total_budget,
        "actual_supervised_tokens": actual_total,
        "anchor_supervised_tokens": anchor_tok,
        "distillfall_supervised_tokens": distill_tok,
        "meta_index_supervised_tokens": meta_tokens,
        "distillfall_rows_selected": len(distill_selected),
        "meta_index_examples_selected": meta_count,
        "lane_allocations": lane_alloc,
        "eligibility_counts": elig_counts,
        "exclusions_by_reason": dict(sorted(exclusions.items())),
        "selection_digests": sel_digests,
        "reproducibility": repro,
        "runnable_command": runnable,
    }
    pack_id = compute_canonical_pack_id(payload)
    return PackManifest(pack_id=pack_id, **payload)


def build_three_pack_manifests(
    *,
    annotations: list[TrajectoryAnnotation],
    meta_examples: list[MetaExampleRecord],
    anchor_manifest_path: Path,
    parent_checkpoint_bytes: int,
    parent_checkpoint_name: str,
    tokenizer_sha256: str,
    private_rows_sha256: str,
    seed: int = DEFAULT_SEED,
    non_anchor_target_tokens: int = DEFAULT_NON_ANCHOR_TARGET_SUP_TOKENS,
) -> tuple[list[PackManifest], dict[str, Any]]:
    """Build matched Pack A, Pack B, and Pack C manifests (zero training launch)."""
    anchor_spec = _load_anchor_spec(anchor_manifest_path)
    parent_ckpt = {
        "name": parent_checkpoint_name,
        "bytes": parent_checkpoint_bytes,
        "arch": "Aleph-A-1B (999,352,320 params, R=2 S=1 tied 14->24 BF16)",
        "sha256_policy": "reference_verified_at_train_time_not_rehashed_to_avoid_2gb_io",
    }

    # Pack A naive token proxy: retokenized completion/supervised tokens for ANY safety-cleared row
    # (including exact/near dups, truncated, invalid_json, failed verifier rows — NO receipt filtering!)
    def _naive_tok_a(r: TrajectoryAnnotation) -> int:
        if r.rights_status != "cleared":
            return 0
        # For pack A, include retokenized supervised-equivalent share even on bad/truncated rows
        # approximated as min(retokenized_tokens, max(1, retokenized_tokens // 2)) when loss_bearing==0
        return r.loss_bearing_tokens if r.loss_bearing_tokens > 0 else max(0, r.retokenized_tokens // 2)

    pool_a = [r for r in annotations if r.rights_status == "cleared" and _naive_tok_a(r) > 0]
    excl_a: dict[str, dict[str, int]] = defaultdict(lambda: {"rows": 0, "tokens": 0})
    for r in annotations:
        if r.rights_status != "cleared":
            excl_a[f"safety:{r.rights_status}"]["rows"] += 1
            excl_a[f"safety:{r.rights_status}"]["tokens"] += r.served_tokens
        elif _naive_tok_a(r) == 0:
            excl_a["zero_tokens"]["rows"] += 1

    # Pack B pool: strictly positive_target + bounded repair_example (safety-cleared, non-dup, verified/clean)
    pos_b = [r for r in annotations if r.eligibility == "positive_target" and r.loss_bearing_tokens > 0]
    rep_b = [r for r in annotations if r.eligibility == "repair_example" and r.loss_bearing_tokens > 0]

    excl_b: dict[str, dict[str, int]] = defaultdict(lambda: {"rows": 0, "tokens": 0})
    for r in annotations:
        if r.eligibility not in ("positive_target", "repair_example"):
            key = f"{r.eligibility}:{'|'.join(r.eligibility_reasons[:2])}"
            excl_b[key]["rows"] += 1
            excl_b[key]["tokens"] += r.served_tokens
        elif r.loss_bearing_tokens == 0:
            excl_b["zero_loss_bearing_tokens"]["rows"] += 1
            excl_b["zero_loss_bearing_tokens"]["tokens"] += r.served_tokens

    avail_pos_b = sum(r.loss_bearing_tokens for r in pos_b)
    avail_rep_b = sum(r.loss_bearing_tokens for r in rep_b)
    avail_a = sum(_naive_tok_a(r) for r in pool_a)

    # Size exact matched budget honestly to available Pack B capacity (no silent upsampling!)
    max_rep_allowed = int(min(avail_rep_b, non_anchor_target_tokens * MAX_REPAIR_SHARE_OF_B))
    distill_budget = min(non_anchor_target_tokens, avail_a, avail_pos_b + max_rep_allowed)
    rep_budget = min(max_rep_allowed, int(distill_budget * MAX_REPAIR_SHARE_OF_B))
    pos_budget = distill_budget - rep_budget
    if avail_pos_b < pos_budget:
        pos_budget = avail_pos_b
        rep_budget = distill_budget - pos_budget

    total_budget = int(anchor_spec["anchor_supervised_tokens"]) + distill_budget

    # Select Pack A
    sel_a, ov_a = _select_proportional_to_budget(pool_a, _naive_tok_a, distill_budget, seed)
    excl_a.update(ov_a)

    # Select Pack B (positive_target + bounded repair_example)
    sel_b_pos, ov_b_pos = _select_proportional_to_budget(pos_b, lambda r: r.loss_bearing_tokens, pos_budget, seed)
    sel_b_rep, ov_b_rep = (
        _select_proportional_to_budget(rep_b, lambda r: r.loss_bearing_tokens, rep_budget, seed + 1)
        if rep_budget > 0
        else ([], {})
    )
    sel_b = sel_b_pos + sel_b_rep
    for k, v in {**ov_b_pos, **ov_b_rep}.items():
        excl_b[k]["rows"] += v["rows"]
        excl_b[k]["tokens"] += v["tokens"]

    # Select Pack C: EXACT Pack B with a fixed tail slice replaced by TRAIN-ONLY meta examples
    train_meta = [m for m in meta_examples if m.split == "train"]
    if not train_meta:
        raise ValueError("No train-split meta examples available for Pack C.")
    unique_meta_tok = sum(m.supervised_tokens_approx for m in train_meta)
    target_meta_slice = max(unique_meta_tok, int(distill_budget * META_SLICE_TARGET_SHARE))
    repeat_factor = max(1, target_meta_slice // unique_meta_tok)
    meta_tokens_c = unique_meta_tok * repeat_factor
    if meta_tokens_c >= distill_budget // 10:
        repeat_factor = 1
        meta_tokens_c = unique_meta_tok

    # Trim exactly meta_tokens_c from the end of Pack B deterministically so sel_c ⊆ sel_b
    sel_c: list[tuple[TrajectoryAnnotation, int]] = []
    target_df_c = distill_budget - meta_tokens_c
    used_c = 0
    replaced_rows = 0
    replaced_tok = 0
    for r, take in sel_b:
        if used_c < target_df_c:
            keep = min(take, target_df_c - used_c)
            sel_c.append((r, keep))
            used_c += keep
            if keep < take:
                replaced_tok += take - keep
        else:
            replaced_rows += 1
            replaced_tok += take

    excl_c: dict[str, dict[str, int]] = {k: dict(v) for k, v in excl_b.items()}
    excl_c["replaced_by_meta_index_slice"] = {"rows": replaced_rows, "tokens": replaced_tok}

    pack_a = _build_manifest_obj(
        arm="A_current",
        description=(
            "Current baseline packing: unchanged Distillfall safety gate only, no verifier/"
            "truncation/duplicate/repair receipt filtering."
        ),
        parent_checkpoint=parent_ckpt,
        anchor_spec=anchor_spec,
        total_budget=total_budget,
        distill_selected=sel_a,
        meta_tokens=0,
        meta_count=0,
        meta_ids=[],
        meta_extra={"meta_slice_share_pct": 0.0},
        exclusions=dict(excl_a),
        tokenizer_sha256=tokenizer_sha256,
        private_rows_sha256=private_rows_sha256,
        seed=seed,
    )
    pack_b = _build_manifest_obj(
        arm="B_receipt_aware",
        description=(
            "Receipt-aware packing: excludes safety-blocked, exact/near-dups, length-truncated, "
            "empty, parse-failed, and verifier-failed rows; retains positive_target + bounded "
            "repair_example slice."
        ),
        parent_checkpoint=parent_ckpt,
        anchor_spec=anchor_spec,
        total_budget=total_budget,
        distill_selected=sel_b,
        meta_tokens=0,
        meta_count=0,
        meta_ids=[],
        meta_extra={"meta_slice_share_pct": 0.0, "repair_cap_share": MAX_REPAIR_SHARE_OF_B},
        exclusions=dict(excl_b),
        tokenizer_sha256=tokenizer_sha256,
        private_rows_sha256=private_rows_sha256,
        seed=seed,
    )
    pack_c = _build_manifest_obj(
        arm="C_receipt_plus_index",
        description=(
            "Exact Pack B with a small fixed tail slice replaced by train-split receipt-backed "
            "DG meta-index examples (zero dev/sealed_eval examples)."
        ),
        parent_checkpoint=parent_ckpt,
        anchor_spec=anchor_spec,
        total_budget=total_budget,
        distill_selected=sel_c,
        meta_tokens=meta_tokens_c,
        meta_count=len(train_meta) * repeat_factor,
        meta_ids=[m.example_id for m in train_meta],
        meta_extra={
            "unique_meta_train_examples": len(train_meta),
            "unique_meta_train_tokens": unique_meta_tok,
            "meta_repeat_factor": repeat_factor,
            "meta_slice_share_pct": round(100.0 * meta_tokens_c / distill_budget, 4),
            "repair_cap_share": MAX_REPAIR_SHARE_OF_B,
            "subset_of_pack_b": True,
        },
        exclusions=excl_c,
        tokenizer_sha256=tokenizer_sha256,
        private_rows_sha256=private_rows_sha256,
        seed=seed,
    )

    aux = {
        "pack_row_dup_sets": {
            "A_current": {r.root_id_hash for r, _ in sel_a},
            "B_receipt_aware": {r.root_id_hash for r, _ in sel_b},
            "C_receipt_plus_index": {r.root_id_hash for r, _ in sel_c},
        },
        "pack_blocked_counts": {
            "A_current": sum(1 for r, _ in sel_a if r.rights_status != "cleared"),
            "B_receipt_aware": sum(1 for r, _ in sel_b if r.rights_status != "cleared"),
            "C_receipt_plus_index": sum(1 for r, _ in sel_c if r.rights_status != "cleared"),
        },
        "pack_meta_splits": {
            "A_current": set(),
            "B_receipt_aware": set(),
            "C_receipt_plus_index": {m.split for m in train_meta},
        },
        "pack_selected_uid_lists": {
            "A_current": [r.row_uid for r, _ in sel_a],
            "B_receipt_aware": [r.row_uid for r, _ in sel_b],
            "C_receipt_plus_index": [r.row_uid for r, _ in sel_c],
        },
        "pack_b_contains_c": set(r.row_uid for r, _ in sel_c).issubset(
            set(r.row_uid for r, _ in sel_b)
        ),
        "available_pools": {
            "pack_a_naive_tokens": avail_a,
            "pack_b_positive_tokens": avail_pos_b,
            "pack_b_repair_tokens": avail_rep_b,
            "distill_budget_matched": distill_budget,
        },
    }
    return [pack_a, pack_b, pack_c], aux
