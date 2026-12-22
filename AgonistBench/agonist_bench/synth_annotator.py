"""Strict DG Post-Training Annotator for Harvested Novel Synth Records & Beat-Fixed-Ticket Decisions.

Annotates raw GPU + NPU synth streams into strictly separated, receipt-backed buckets:
  1. `positive_verified_action`: model output passed exact deterministic verification.
  2. `verified_correction`: model output failed verification, paired with an exact deterministic
     oracle correction. The failed proposal is quarantined in `failed_proposal_receipt` and NEVER
     mixed into `positive_target`.
  3. `failed_proposal_quarantined`: failed proposal with NO verified correction (e.g., invalid
     causal counterfactual). Strictly `train_positive_allowed = False`.
  4. `beat_fixed_ticket_decision`: paired 2x2 portfolio decisions where the Agonist controller
     strictly beat the competent Fixed-Ticket control on the same portfolio & worker.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any


def annotate_synth_record(rec: dict[str, Any], *, index: int) -> dict[str, Any]:
    """Classify a single raw GPU/NPU synth record into its exact DG post-training bucket."""
    stream = str(rec.get("stream", "unknown"))
    rec_id = str(rec.get("id") or rec.get("task_id") or f"rec-{index:04d}")

    if stream == "npu_basil_portfolio_plan":
        ver = rec.get("verifier") or {}
        score = float(ver.get("score", 0.0))
        valid_json = bool(ver.get("valid_json", False))
        corr = rec.get("verified_correction")
        if valid_json and score >= 0.999:
            return {
                "record_id": rec_id,
                "stream": stream,
                "bucket": "positive_verified_action",
                "train_positive_allowed": True,
                "hardware": rec.get("hardware", "AMD_XDNA2_NPU_0MiB_GPU"),
                "npu_model_tag": rec.get("npu_model_tag", "basil_base_npu"),
                "positive_target": corr or json.dumps(rec.get("npu_parsed"), separators=(",", ":")),
                "failed_proposal_receipt": None,
                "verifier_receipt": ver,
                "prompt_ref": {
                    "system_prompt": rec.get("system_prompt", ""),
                    "user_prompt": rec.get("user_prompt", ""),
                },
            }
        if corr:
            return {
                "record_id": rec_id,
                "stream": stream,
                "bucket": "verified_correction",
                "train_positive_allowed": True,
                "hardware": rec.get("hardware", "AMD_XDNA2_NPU_0MiB_GPU"),
                "npu_model_tag": rec.get("npu_model_tag", "basil_base_npu"),
                "positive_target": corr,
                "failed_proposal_receipt": {
                    "raw_output": rec.get("npu_raw_output", ""),
                    "parsed": rec.get("npu_parsed"),
                    "verifier": ver,
                },
                "verifier_receipt": {"correction_source": "deterministic_oracle_plan", "verified": True},
                "prompt_ref": {
                    "system_prompt": rec.get("system_prompt", ""),
                    "user_prompt": rec.get("user_prompt", ""),
                },
            }
        return {
            "record_id": rec_id,
            "stream": stream,
            "bucket": "failed_proposal_quarantined",
            "train_positive_allowed": False,
            "hardware": rec.get("hardware", "AMD_XDNA2_NPU_0MiB_GPU"),
            "positive_target": None,
            "failed_proposal_receipt": {"raw_output": rec.get("npu_raw_output", ""), "verifier": ver},
            "verifier_receipt": ver,
        }

    if stream == "npu_basil_causal_counterfactual":
        ok = bool(rec.get("valid_causal_flip", False))
        if ok and isinstance(rec.get("npu_parsed"), dict):
            return {
                "record_id": rec_id,
                "stream": stream,
                "bucket": "positive_verified_action",
                "train_positive_allowed": True,
                "hardware": rec.get("hardware", "AMD_XDNA2_NPU_0MiB_GPU"),
                "positive_target": json.dumps(rec["npu_parsed"], separators=(",", ":"), sort_keys=True),
                "failed_proposal_receipt": None,
                "verifier_receipt": {
                    "valid_causal_flip": True,
                    "causal_signature": rec.get("causal_signature"),
                },
            }
        return {
            "record_id": rec_id,
            "stream": stream,
            "bucket": "failed_proposal_quarantined",
            "train_positive_allowed": False,
            "hardware": rec.get("hardware", "AMD_XDNA2_NPU_0MiB_GPU"),
            "positive_target": None,
            "failed_proposal_receipt": {
                "topic": rec.get("topic"),
                "raw_output": rec.get("npu_raw_output", ""),
                "parsed": rec.get("npu_parsed"),
            },
            "verifier_receipt": {"valid_causal_flip": False},
        }

    if stream == "gpu_dataogre_procedural":
        ok = bool(rec.get("attempt_ok", False))
        gold = rec.get("gold_json")
        if ok:
            return {
                "record_id": rec_id,
                "stream": stream,
                "source_family": rec.get("source_family"),
                "bucket": "positive_verified_action",
                "train_positive_allowed": True,
                "hardware": "RTX_5080_GPU",
                "positive_target": gold,
                "failed_proposal_receipt": None,
                "verifier_receipt": {
                    "attempt_ok": True,
                    "attempt_score": rec.get("attempt_score", 1.0),
                    "attempt_error": rec.get("attempt_error", "ok"),
                },
                "bpd_observer_receipt_only": {
                    "features": rec.get("bpd_observer_features_receipt_only", {}),
                    "training_target_allowed": False,
                },
            }
        return {
            "record_id": rec_id,
            "stream": stream,
            "source_family": rec.get("source_family"),
            "bucket": "verified_correction",
            "train_positive_allowed": bool(gold),
            "hardware": "RTX_5080_GPU",
            "positive_target": gold,
            "failed_proposal_receipt": {
                "attempt_raw_preview": rec.get("attempt_raw_preview", ""),
                "attempt_score": rec.get("attempt_score", 0.0),
                "attempt_error": rec.get("attempt_error", "unknown"),
            },
            "verifier_receipt": {"correction_source": "deterministic_pr378_gold", "verified": bool(gold)},
            "bpd_observer_receipt_only": {
                "features": rec.get("bpd_observer_features_receipt_only", {}),
                "training_target_allowed": False,
            },
        }

    return {
        "record_id": rec_id,
        "stream": stream,
        "bucket": "failed_proposal_quarantined",
        "train_positive_allowed": False,
        "positive_target": None,
        "failed_proposal_receipt": {"raw": rec},
        "verifier_receipt": {"verified": False},
    }


def annotate_corpus_and_beat_fixed_decisions(
    raw_records: list[dict[str, Any]],
    beat_fixed_decisions: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Annotate all raw synth records plus beat-fixed-ticket decisions into a strict manifest."""
    annotated = [annotate_synth_record(r, index=i) for i, r in enumerate(raw_records)]
    bucket_counts = Counter(a["bucket"] for a in annotated)
    stream_bucket = Counter(f"{a['stream']}::{a['bucket']}" for a in annotated)

    beat_rows: list[dict[str, Any]] = []
    for idx, d in enumerate(beat_fixed_decisions or []):
        beat_rows.append(
            {
                "record_id": f"beat-fixed-{d.get('worker', 'w')}-{d.get('portfolio_id', idx)}",
                "stream": "paired_2x2_beat_fixed_ticket",
                "bucket": "beat_fixed_ticket_decision",
                "train_positive_allowed": True,
                "distillation_priority": "high_beats_fixed_ticket_control",
                "worker": d.get("worker"),
                "portfolio_id": d.get("portfolio_id"),
                "project": d.get("project"),
                "shock_type": d.get("shock_type"),
                "lift_over_fixed": d.get("lift_over_fixed"),
                "positive_target": json.dumps(d.get("basil_plan"), separators=(",", ":"), sort_keys=True),
                "portfolio_payload": d.get("portfolio_payload"),
                "failed_proposal_receipt": None,
                "verifier_receipt": {
                    "basil_fraction_banked": d.get("basil_fraction_banked"),
                    "fixed_fraction_banked": d.get("fixed_fraction_banked"),
                    "npu_tokens": d.get("npu_tokens"),
                    "npu_wall_ms": d.get("npu_wall_ms"),
                },
            }
        )

    all_rows = annotated + beat_rows
    manifest = {
        "schema": "agonist_bench.annotated_dg_posttrain_manifest.v1",
        "source_synth_records": len(raw_records),
        "beat_fixed_ticket_decisions": len(beat_rows),
        "total_annotated_records": len(all_rows),
        "bucket_counts": dict(sorted(bucket_counts.items())),
        "stream_x_bucket_counts": dict(sorted(stream_bucket.items())),
        "positive_trainable_count": sum(1 for a in all_rows if a["train_positive_allowed"]),
        "quarantined_failed_count": sum(1 for a in all_rows if not a["train_positive_allowed"]),
        "strict_separation_guarantees": {
            "failed_proposals_separated_from_positive_targets": True,
            "quarantined_records_excluded_from_positive_targets": True,
            "bpd_observer_features_excluded_from_training_targets": True,
            "distillation_policy": (
                "Distill verified positive actions, verified corrections, and "
                "beat-fixed-ticket decisions; never whole unverified transcripts."
            ),
        },
    }
    return all_rows, manifest


def write_annotated_outputs(
    *,
    raw_jsonl_path: Path,
    out_jsonl_path: Path,
    out_manifest_path: Path,
    beat_fixed_decisions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    raw = [json.loads(ln) for ln in raw_jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows, manifest = annotate_corpus_and_beat_fixed_decisions(raw, beat_fixed_decisions=beat_fixed_decisions)
    with out_jsonl_path.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")
    out_manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest
