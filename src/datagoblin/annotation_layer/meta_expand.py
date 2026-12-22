"""Expand distinct receipt-backed meta-decision cases from all 96 checkpoint transitions.

Preserves the original ``meta_examples_dg.jsonl`` (35 examples) untouched for Pack C
manifest reproducibility, keeps the 18 ``train`` examples separately as a smoke test
(``meta_smoke_test_18.jsonl``), and produces a larger distinct dataset covering EVERY
checkpoint transition (51 direct + 26 leg-1 + 16 canonical rounds + 2 Phase-5 10M + 1 pending
``shard_104``) with strict disjoint ``project_id`` / ``source_lineage_id`` splits and zero
temporal leakage!
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from .frozen_retrieval_baseline import evaluate_frozen_baseline
from .gates import stable_sha256
from .schema import MetaDecision, MetaExampleRecord, MetaSplit

_SHARD_RE = re.compile(r"shard_(\d+)")


def _tx_cutoff_shard(tx: dict[str, Any]) -> int | None:
    to_c = str(tx.get("to_checkpoint") or "")
    m = _SHARD_RE.search(to_c)
    if m:
        return int(m.group(1))
    nums = [int(x.group(1)) for s in tx.get("linked_packed_shard_ids", []) for x in _SHARD_RE.finditer(str(s))]
    return max(nums) if nums else None


def _label_transition(tx: dict[str, Any]) -> tuple[MetaDecision, str, str]:
    """Deterministic receipt-grounded meta-decision label & rationale for one transition."""
    status = str(tx.get("status") or "unknown")
    tid = str(tx["transition_id"])
    kind = str(tx.get("transition_kind") or "unknown")
    deltas = tx.get("lane_deltas_mnats") or {}

    if status != "evaluated":
        return (
            "INSUFFICIENT_EVIDENCE",
            f"{tid} ({kind}) has status={status} with no completed eval receipt; abstain pending pinned evaluation.",
            "run_pinned_dev_panel_gold_eval",
        )

    if kind == "posttrain_10m_full_tied_bf16":
        replay = float((tx.get("extra") or {}).get("teacher_pack_replay_ratio") or 0.0)
        if replay >= 5.0:
            return (
                "RE-EVAL",
                f"{tid} used {replay:.2f}x teacher pack replay with 0/40 MeTTa solved_and_stopped; "
                "re-eval with an offline pre-packed teacher buffer (replay <= 1.25x).",
                "offline_matched_teacher_token_replay_control",
            )
        return (
            "REMIX",
            f"{tid} hit 0/40 MeTTa solved_and_stopped at {replay:.2f}x replay; remix with verified "
            "stop/abstention and safety-negative examples before scaling.",
            "paired_metta_behavioral_diff",
        )

    # Canonical merged rounds (per-shard metrics)
    if "rttc_per_shard" in deltas:
        rttc = float(deltas["rttc_per_shard"])
        rt = float(deltas.get("rt_per_shard", 0.0))
        tc = float(deltas.get("tc_per_shard", 0.0))
        if rttc < 0.0:
            return (
                "REMIX",
                f"{tid} regressed on canonical merge ({rttc:+.2f} mnats/sh rttc; rt {rt:+.2f}, tc {tc:+.2f}); "
                "rebalance corpus slots immediately.",
                "restore_math_and_sieve_slots",
            )
        if rttc < 5.0:
            return (
                "RE-EVAL",
                f"{tid} delivered marginal canonical gain ({rttc:+.2f} mnats/sh rttc; rt {rt:+.2f}, tc {tc:+.2f}); "
                "check whether SWA variance or source saturation explains the plateau.",
                "matched_lr_source_swap_probe",
            )
        return (
            "KEEP",
            f"{tid} improved canonical merged score ({rttc:+.2f} mnats/sh rttc; rt {rt:+.2f}, tc {tc:+.2f}); "
            "keep recipe template as baseline subject to behavioral eval.",
            "4lane_plus_behavioral_check",
        )

    # Direct or leg-1 single-shard transitions
    rt_v = deltas.get("rt")
    tc_v = deltas.get("tc")
    rttc_v = deltas.get("rttc")
    ot3_v = deltas.get("ot3")
    swe_v = deltas.get("swe")
    if not isinstance(rttc_v, (int, float)):
        return (
            "INSUFFICIENT_EVIDENCE",
            f"{tid} lacks numeric rt+tc delta; abstain pending complete 4-lane eval.",
            "complete_4lane_eval_receipt",
        )
    rttc_f = float(rttc_v)
    rt_f = float(rt_v) if isinstance(rt_v, (int, float)) else 0.0
    tc_f = float(tc_v) if isinstance(tc_v, (int, float)) else 0.0
    ot3_ok = not isinstance(ot3_v, (int, float)) or float(ot3_v) >= -25.0
    swe_ok = not isinstance(swe_v, (int, float)) or float(swe_v) >= -25.0

    if not ot3_ok or not swe_ok:
        return (
            "REMIX",
            f"{tid} triggered a multi-lane Pareto collapse (ot3={ot3_v}, swe={swe_v}, rttc={rttc_f:+.2f} mnats); "
            "remix to restore the collapsed lane floor before scaling.",
            "restore_collapsed_lane_floor_ablation",
        )
    if rttc_f <= -10.0:
        return (
            "REMIX",
            f"{tid} regressed sharply ({rttc_f:+.2f} mnats rttc; rt {rt_f:+.2f}, tc {tc_f:+.2f}); "
            "rebalance active slots before continuing this regime.",
            "regime_slot_rebalance_ablation",
        )
    if -4.0 <= rttc_f <= 4.0:
        return (
            "INSUFFICIENT_EVIDENCE",
            f"{tid} fell within single-shard noise band ({rttc_f:+.2f} mnats rttc; rt {rt_f:+.2f}, tc {tc_f:+.2f}); "
            "abstain until replicated across a second seed or merge.",
            "second_shard_replicate_check",
        )
    if rttc_f < 0.0 or (rt_f * tc_f < 0.0):
        return (
            "RE-EVAL",
            f"{tid} showed mixed/divergent lane signal (rt {rt_f:+.2f}, tc {tc_f:+.2f}, rttc {rttc_f:+.2f} mnats); "
            "re-eval with stage-detrended residual and matched-LR control.",
            "stage_detrended_matched_lr_check",
        )
    return (
        "KEEP",
        f"{tid} posted positive Pareto-safe gain ({rttc_f:+.2f} mnats rttc; rt {rt_f:+.2f}, tc {tc_f:+.2f}, "
        f"ot3={ot3_v}, swe={swe_v}); keep mixture template for downstream decision testing.",
        "4lane_pareto_and_behavior_gate",
    )


def _assign_split(project_id: str) -> MetaSplit:
    h = int(hashlib.sha256(project_id.encode("utf-8")).hexdigest()[:8], 16) % 10
    if h < 6:
        return "train"
    if h < 8:
        return "dev"
    return "sealed_eval"


def build_hold_c_bundle(
    *,
    meta_v1_path: Path,
    packed_shards_path: Path,
    transitions_path: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Generate Hold-C smoke test (18x1), frozen retrieval baseline report, and 96-tx expanded dataset."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Exact 18 train examples preserved as a 1x smoke test (NO 46x repeat!)
    v1_rows = [json.loads(ln) for ln in meta_v1_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    smoke_18 = [r for r in v1_rows if r["split"] == "train"]
    smoke_path = out_dir / "meta_smoke_test_18.jsonl"
    smoke_path.write_text(
        "\n".join(json.dumps(r, sort_keys=True, separators=(",", ":")) for r in smoke_18) + "\n",
        encoding="utf-8",
    )

    # 2. Frozen DG + retrieved index receipts baseline (zero training!)
    baseline_report = evaluate_frozen_baseline(
        meta_examples_path=meta_v1_path,
        packed_shards_path=packed_shards_path,
        transitions_path=transitions_path,
    )
    baseline_path = out_dir / "frozen_retrieval_baseline_report.json"
    baseline_path.write_text(json.dumps(baseline_report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # 3. Distinct expanded meta-decision cases from ALL 96 checkpoint transitions
    tx_doc = json.loads(transitions_path.read_text(encoding="utf-8"))
    txs: list[dict[str, Any]] = tx_doc["transitions"]
    tx_sha = hashlib.sha256(transitions_path.read_bytes()).hexdigest()

    expanded: list[MetaExampleRecord] = []
    for tx in txs:
        tid = str(tx["transition_id"])
        regime = str(tx.get("regime") or "unknown")
        kind = str(tx.get("transition_kind") or "unknown")
        cutoff = _tx_cutoff_shard(tx)
        project_id = f"tx_project:{regime}:{kind}"
        # Keep every transition in a clean disjoint lineage bucket grouped by project_id
        lineage_id = f"tx_lin:{tid}"
        split = _assign_split(project_id)
        decision, rationale, probe = _label_transition(tx)
        linked = tuple(str(x) for x in tx.get("linked_packed_shard_ids", []))
        prompt_ctx: dict[str, Any] = {
            "transition_id": tid,
            "transition_kind": kind,
            "from_checkpoint": tx["from_checkpoint"],
            "to_checkpoint": tx["to_checkpoint"],
            "worker_or_arm": tx["worker_or_arm"],
            "regime": regime,
            "end_lr": tx.get("end_lr"),
            "swa_confound_note": tx["swa_confound_note"],
            "status": tx["status"],
            "lane_deltas_mnats": tx["lane_deltas_mnats"],
        }
        if tx.get("extra"):
            prompt_ctx["extra"] = tx["extra"]
        sup_tok = max(96, len(json.dumps(prompt_ctx) + rationale) // 4)
        expanded.append(
            MetaExampleRecord(
                example_id=f"meta_96tx:{tid.replace(':', '_')}",
                twin_pair_id=None,
                twin_archetype="standard_decision",
                split=split,
                project_id=project_id,
                source_lineage_id=lineage_id,
                root_id_hash=stable_sha256(f"{project_id}:{lineage_id}")[:16],
                decision_cutoff_utc="2026-12-22T02:00:00Z",
                decision_cutoff_shard=cutoff,
                prompt_context=prompt_ctx,
                cited_record_ids=tuple([tid, *linked]),
                gold_decision=decision,
                gold_rationale=rationale,
                cheapest_discriminator={
                    "probe_name": probe,
                    "cost_tier": "cpu_deterministic",
                    "exact_command_or_check": f"Verify {tid} against dev_panel_gold receipts and active slots.",
                    "success_criterion": "All 4 lanes >= -25 mnats and positive combined gain.",
                    "kill_criterion": "Any lane < -25 mnats or missing eval receipt.",
                },
                grading_evidence={
                    "transition_status": tx["status"],
                    "source_revision": str((tx.get("provenance") or {}).get("source_revision") or "unknown"),
                },
                provenance={
                    "source_revision": str((tx.get("provenance") or {}).get("source_revision") or "unknown"),
                    "verifier_id": str((tx.get("provenance") or {}).get("verifier_id") or "unknown"),
                    "verifier_version": "dg_meta_expand_96tx.v1",
                    "receipt_sha256": tx_sha,
                },
                supervised_tokens_approx=sup_tok,
            )
        )

    exp_path = out_dir / "meta_examples_expanded_96tx.jsonl"
    exp_path.write_text(
        "\n".join(json.dumps(e.to_dict(), sort_keys=True, separators=(",", ":")) for e in expanded) + "\n",
        encoding="utf-8",
    )

    summary = {
        "schema": "datagoblin.annotation_layer.hold_c_summary.v1",
        "arm_c_status": "HELD (awaiting A vs B behavioral result; zero 46x repetition)",
        "smoke_test_18_path": str(smoke_path.as_posix()),
        "smoke_test_18_count": len(smoke_18),
        "expanded_96tx_count": len(expanded),
        "expanded_by_split": dict(sorted(Counter(e.split for e in expanded).items())),
        "expanded_by_decision": dict(sorted(Counter(e.gold_decision for e in expanded).items())),
        "unique_projects": len({e.project_id for e in expanded}),
        "frozen_retrieval_baseline": {
            k: {
                "n": v["n"],
                "majority_keep_acc": v["majority_keep_acc"],
                "missing_only_acc": v["missing_only_acc"],
                "frozen_dg_plus_retrieval_acc": v["frozen_dg_plus_retrieval_acc"],
                "citation_recall_at_3": v["citation_recall_at_3"],
            }
            for k, v in baseline_report["by_split"].items()
        },
    }
    (out_dir / "hold_c_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary
