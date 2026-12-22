"""Schemas and JSON Schema exporters for DataGoblin Annotation Layer v1.

Joins records across three distinct levels with explicit provenance and strict
non-attribution invariants:
  1. Level 1 — ``TrajectoryAnnotation`` (private local row-level JSONL; NEVER in Git)
  2. Level 2 — ``PackedShardRecord`` (Distillfall JSONL shards, Aleph pretraining shards,
               and Stage-1 anchor packs)
  3. Level 3 — ``CheckpointTransitionRecord`` (single-shard direct, leg-1 anchor-normalized,
               canonical merged rounds, and post-train 10M transitions)

Hard epistemic invariant:
  Whole-shard eval gains are NEVER assigned to individual trajectory rows.
  Every ``TrajectoryAnnotation`` carries ``shard_gain_attribution = "not_attributable_to_row"``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

SCHEMA_VERSION = "datagoblin.annotation_layer.v1"
PINNED_BASELINE_SHARD_INDEX_COMMIT = "156066e34861d3498c70b85f87aa24d976885073"
PINNED_BASELINE_SHARD_INDEX_MD_SHA256 = (
    "6eb2267a2ae0ac69b26f57b60418722c7c57c93e60ea9f47a517cf0437cf7dd8"
)
PINNED_BASELINE_SHARD_INDEX_JSON_SHA256 = (
    "abda01df10dbc61aef477a45c6b9b6fc5ee8da40006f8714735bfe41e4af3ccb"
)
PINNED_DISTILLFALL_COMMIT = "63164a0b6a52b8b42aafccc9efae543eb3318b5b"
PINNED_DEV_PANEL_GOLD_SHA256 = (
    "727c93abc865f5e53194654253763479c4bb6179eb8e2c9e29017384c9f10da7"
)

EvidenceValidity = Literal["valid", "invalid", "missing_citation", "unknown"]
SchemaValidity = Literal[
    "valid_json",
    "valid_python_block",
    "valid_text",
    "invalid_json",
    "parse_failure",
    "empty",
    "unknown",
]
TaskOutcome = Literal["pass", "fail", "partial_recovered", "unknown"]
StopAbstention = Literal[
    "correct_stop",
    "correct_abstain",
    "bad_stop",
    "bad_guess",
    "unknown",
]
TruncationInfra = Literal[
    "none",
    "truncated_length",
    "empty_completion",
    "repl_error_unrecovered",
    "repl_error_recovered",
    "safety_blocked",
    "unknown",
]
RetryFallback = Literal[
    "none",
    "repl_retry_recovered",
    "repl_retry_failed",
    "cache_hit_exact",
    "unknown",
]
RightsStatus = Literal[
    "cleared",
    "blocked_cred",
    "blocked_pii",
    "blocked_exploit",
    "blocked_cryptanalysis",
    "blocked_decontam",
]
RowEligibility = Literal[
    "positive_target",
    "repair_example",
    "audit_only",
    "excluded_safety",
    "excluded_duplicate",
    "excluded_leakage",
]
MetaDecision = Literal["KEEP", "REMIX", "RE-EVAL", "INSUFFICIENT_EVIDENCE"]
TwinArchetype = Literal[
    "lower_nll_worse_behavior",
    "wrong_evidence_valid_json",
    "token_cap_vs_genuine_failure",
    "gains_vanish_on_new_projects",
    "standard_decision",
]
MetaSplit = Literal["train", "dev", "sealed_eval"]
PackArm = Literal["A_current", "B_receipt_aware", "C_receipt_plus_index"]


FORBIDDEN_ROW_KEYS: frozenset[str] = frozenset({
    "gain_rt_mnats",
    "gain_tc_mnats",
    "gain_rttc_mnats",
    "gain_swe_mnats",
    "gain_ot3_mnats",
    "gain_overall_mnats",
    "excess_gain_rt_mnats",
    "excess_gain_tc_mnats",
    "excess_gain_rttc_mnats",
    "delta_rt",
    "delta_tc",
    "delta_swe",
    "delta_ot3",
    "delta_overall",
    "merged_overall_nll",
    "prompt",
    "content",
    "reasoning",
    "system",
})


@dataclass(frozen=True)
class ProvenanceRecord:
    """Per-claim provenance linking an annotation or metric to an immutable receipt."""

    source_revision: str
    verifier_id: str
    verifier_version: str
    origin: str
    receipt_uri: str
    receipt_sha256: str
    observed_utc: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TrajectoryAnnotation:
    """Level 1 record: one audited trajectory row (stored privately, NEVER committed)."""

    row_uid: str
    corpus_id: str
    lane: str
    root_id_hash: str
    project_lineage_id: str
    packed_shard_id: str
    task_family: str
    raw_family: str
    source_model_id: str
    source_model_uri: str
    source_dataset_repo: str
    source_manifest_commit: str
    exact_content_sha256: str
    exact_dup_group_id: str
    is_exact_dup: bool
    near_dup_cluster_id: str
    is_near_dup: bool
    cache_reuse_status: str
    source_manifest_split: str
    evidence_citation_validity: EvidenceValidity
    schema_validity: SchemaValidity
    task_outcome: TaskOutcome
    correct_stop_abstention: StopAbstention
    truncation_or_infra_failure: TruncationInfra
    retry_fallback: RetryFallback
    n_turns: int | None
    n_exec: int | None
    n_repl_errors: int | None
    recovered_from_error: bool | None
    rights_status: RightsStatus
    diagnosis_false_positive_flag: bool
    rights_policy_revision: str
    eligibility: RowEligibility
    eligibility_reasons: tuple[str, ...]
    served_tokens: int
    unique_tokens: int
    clean_tokens: int
    retokenized_tokens: int
    loss_bearing_tokens: int
    provenance: dict[str, dict[str, str]]
    shard_gain_attribution: Literal["not_attributable_to_row"] = "not_attributable_to_row"

    def __post_init__(self) -> None:
        if self.shard_gain_attribution != "not_attributable_to_row":
            raise ValueError("Whole-shard eval gains may never be assigned to individual rows.")
        for k in ("served_tokens", "unique_tokens", "clean_tokens", "retokenized_tokens", "loss_bearing_tokens"):
            val = getattr(self, k)
            if val < 0:
                raise ValueError(f"{k} must be non-negative, got {val}")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["eligibility_reasons"] = list(self.eligibility_reasons)
        return d


@dataclass(frozen=True)
class PackedShardRecord:
    """Level 2 record: packed Distillfall shard, Aleph pretraining shard, or anchor pack."""

    packed_shard_id: str
    shard_kind: Literal["distillfall_jsonl_shard", "aleph_pretrain_shard", "sft_anchor_pack"]
    corpus_id: str
    regime_or_lane: str
    row_count: int | None
    served_tokens: int | str
    unique_tokens: int | str
    clean_tokens: int | str
    retokenized_tokens: int | str
    loss_bearing_tokens: int | str
    rejections: dict[str, int]
    lane_or_source_tokens: dict[str, int | float]
    linked_transition_ids: tuple[str, ...]
    provenance: dict[str, str]
    row_attribution_policy: str = "FORBIDDEN: whole-shard eval gains are never assigned to individual rows"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["linked_transition_ids"] = list(self.linked_transition_ids)
        return d


@dataclass(frozen=True)
class CheckpointTransitionRecord:
    """Level 3 record: checkpoint-to-checkpoint eval transition with deconfounding tags."""

    transition_id: str
    transition_kind: str
    from_checkpoint: str
    to_checkpoint: str
    linked_packed_shard_ids: tuple[str, ...]
    worker_or_arm: str
    regime: str
    eval_pin_sha256: str
    end_lr: float | None
    swa_confound_note: str
    status: Literal["evaluated", "unknown_pending_eval"]
    lane_deltas_mnats: dict[str, float | str]
    provenance: dict[str, str]
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["linked_packed_shard_ids"] = list(self.linked_packed_shard_ids)
        return d


@dataclass(frozen=True)
class CheapestDiscriminator:
    """Structured cheapest falsifiable probe accompanying each meta-decision example."""

    probe_name: str
    cost_tier: Literal["zero_compute_audit", "cpu_deterministic", "npu_micro", "gpu_micro_10m", "paired_fork"]
    exact_command_or_check: str
    success_criterion: str
    kill_criterion: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MetaExampleRecord:
    """Receipt-backed meta-curation decision example (decision-time-only prompt)."""

    example_id: str
    twin_pair_id: str | None
    twin_archetype: TwinArchetype
    split: MetaSplit
    project_id: str
    source_lineage_id: str
    root_id_hash: str
    decision_cutoff_utc: str
    decision_cutoff_shard: int | None
    prompt_context: dict[str, Any]
    cited_record_ids: tuple[str, ...]
    gold_decision: MetaDecision
    gold_rationale: str
    cheapest_discriminator: dict[str, str]
    grading_evidence: dict[str, Any]
    provenance: dict[str, str]
    supervised_tokens_approx: int

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["cited_record_ids"] = list(self.cited_record_ids)
        return d


@dataclass(frozen=True)
class PackManifest:
    """Content-addressed reproducible pack manifest for Arm A, B, or C."""

    pack_id: str
    schema: str
    arm: PackArm
    description: str
    parent_checkpoint: dict[str, Any]
    old_data_anchor: dict[str, Any]
    supervised_token_budget: int
    actual_supervised_tokens: int
    anchor_supervised_tokens: int
    distillfall_supervised_tokens: int
    meta_index_supervised_tokens: int
    distillfall_rows_selected: int
    meta_index_examples_selected: int
    lane_allocations: dict[str, dict[str, int]]
    eligibility_counts: dict[str, int]
    exclusions_by_reason: dict[str, dict[str, int]]
    selection_digests: dict[str, str]
    reproducibility: dict[str, Any]
    runnable_command: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_canonical_pack_id(payload: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 pack ID from manifest payload (excluding pack_id)."""
    clean = {k: v for k, v in payload.items() if k != "pack_id"}
    raw = json.dumps(clean, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return "dgpack-" + hashlib.sha256(raw).hexdigest()[:16]


def export_json_schemas() -> dict[str, dict[str, Any]]:
    """Return strict Draft-2020-12 JSON Schemas for all 5 annotation-layer artifacts."""
    prov_schema: dict[str, Any] = {
        "type": "object",
        "required": [
            "source_revision",
            "verifier_id",
            "verifier_version",
            "origin",
            "receipt_uri",
            "receipt_sha256",
            "observed_utc",
        ],
        "properties": {
            "source_revision": {"type": "string", "minLength": 1},
            "verifier_id": {"type": "string", "minLength": 1},
            "verifier_version": {"type": "string", "minLength": 1},
            "origin": {"type": "string", "minLength": 1},
            "receipt_uri": {"type": "string", "minLength": 1},
            "receipt_sha256": {"type": "string", "minLength": 1},
            "observed_utc": {"type": "string", "minLength": 1},
        },
        "additionalProperties": False,
    }

    trajectory_schema: dict[str, Any] = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "DataGoblin Annotation Layer v1 — TrajectoryAnnotation (Private Level 1)",
        "type": "object",
        "required": [
            "row_uid",
            "corpus_id",
            "lane",
            "root_id_hash",
            "project_lineage_id",
            "packed_shard_id",
            "task_family",
            "raw_family",
            "source_model_id",
            "source_model_uri",
            "source_dataset_repo",
            "source_manifest_commit",
            "exact_content_sha256",
            "exact_dup_group_id",
            "is_exact_dup",
            "near_dup_cluster_id",
            "is_near_dup",
            "cache_reuse_status",
            "source_manifest_split",
            "evidence_citation_validity",
            "schema_validity",
            "task_outcome",
            "correct_stop_abstention",
            "truncation_or_infra_failure",
            "retry_fallback",
            "rights_status",
            "diagnosis_false_positive_flag",
            "rights_policy_revision",
            "eligibility",
            "eligibility_reasons",
            "served_tokens",
            "unique_tokens",
            "clean_tokens",
            "retokenized_tokens",
            "loss_bearing_tokens",
            "provenance",
            "shard_gain_attribution",
        ],
        "properties": {
            "row_uid": {"type": "string"},
            "corpus_id": {"type": "string"},
            "lane": {"type": "string"},
            "root_id_hash": {"type": "string"},
            "project_lineage_id": {"type": "string"},
            "packed_shard_id": {"type": "string"},
            "task_family": {"type": "string"},
            "raw_family": {"type": "string"},
            "source_model_id": {"type": "string"},
            "source_model_uri": {"type": "string"},
            "source_dataset_repo": {"type": "string"},
            "source_manifest_commit": {"type": "string"},
            "exact_content_sha256": {"type": "string"},
            "exact_dup_group_id": {"type": "string"},
            "is_exact_dup": {"type": "boolean"},
            "near_dup_cluster_id": {"type": "string"},
            "is_near_dup": {"type": "boolean"},
            "cache_reuse_status": {"type": "string"},
            "source_manifest_split": {"type": "string"},
            "evidence_citation_validity": {
                "enum": ["valid", "invalid", "missing_citation", "unknown"]
            },
            "schema_validity": {
                "enum": [
                    "valid_json",
                    "valid_python_block",
                    "valid_text",
                    "invalid_json",
                    "parse_failure",
                    "empty",
                    "unknown",
                ]
            },
            "task_outcome": {"enum": ["pass", "fail", "partial_recovered", "unknown"]},
            "correct_stop_abstention": {
                "enum": ["correct_stop", "correct_abstain", "bad_stop", "bad_guess", "unknown"]
            },
            "truncation_or_infra_failure": {
                "enum": [
                    "none",
                    "truncated_length",
                    "empty_completion",
                    "repl_error_unrecovered",
                    "repl_error_recovered",
                    "safety_blocked",
                    "unknown",
                ]
            },
            "retry_fallback": {
                "enum": [
                    "none",
                    "repl_retry_recovered",
                    "repl_retry_failed",
                    "cache_hit_exact",
                    "unknown",
                ]
            },
            "n_turns": {"type": ["integer", "null"], "minimum": 0},
            "n_exec": {"type": ["integer", "null"], "minimum": 0},
            "n_repl_errors": {"type": ["integer", "null"], "minimum": 0},
            "recovered_from_error": {"type": ["boolean", "null"]},
            "rights_status": {
                "enum": [
                    "cleared",
                    "blocked_cred",
                    "blocked_pii",
                    "blocked_exploit",
                    "blocked_cryptanalysis",
                    "blocked_decontam",
                ]
            },
            "diagnosis_false_positive_flag": {"type": "boolean"},
            "rights_policy_revision": {"type": "string"},
            "eligibility": {
                "enum": [
                    "positive_target",
                    "repair_example",
                    "audit_only",
                    "excluded_safety",
                    "excluded_duplicate",
                    "excluded_leakage",
                ]
            },
            "eligibility_reasons": {"type": "array", "items": {"type": "string"}},
            "served_tokens": {"type": "integer", "minimum": 0},
            "unique_tokens": {"type": "integer", "minimum": 0},
            "clean_tokens": {"type": "integer", "minimum": 0},
            "retokenized_tokens": {"type": "integer", "minimum": 0},
            "loss_bearing_tokens": {"type": "integer", "minimum": 0},
            "provenance": {"type": "object", "additionalProperties": prov_schema},
            "shard_gain_attribution": {"const": "not_attributable_to_row"},
        },
        "additionalProperties": False,
    }

    packed_shard_schema: dict[str, Any] = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "DataGoblin Annotation Layer v1 — PackedShardRecord (Level 2)",
        "type": "object",
        "required": [
            "packed_shard_id",
            "shard_kind",
            "corpus_id",
            "regime_or_lane",
            "served_tokens",
            "unique_tokens",
            "clean_tokens",
            "retokenized_tokens",
            "loss_bearing_tokens",
            "rejections",
            "lane_or_source_tokens",
            "linked_transition_ids",
            "provenance",
            "row_attribution_policy",
        ],
        "properties": {
            "packed_shard_id": {"type": "string"},
            "shard_kind": {
                "enum": ["distillfall_jsonl_shard", "aleph_pretrain_shard", "sft_anchor_pack"]
            },
            "corpus_id": {"type": "string"},
            "regime_or_lane": {"type": "string"},
            "row_count": {"type": ["integer", "null"], "minimum": 0},
            "served_tokens": {"type": ["integer", "string"]},
            "unique_tokens": {"type": ["integer", "string"]},
            "clean_tokens": {"type": ["integer", "string"]},
            "retokenized_tokens": {"type": ["integer", "string"]},
            "loss_bearing_tokens": {"type": ["integer", "string"]},
            "rejections": {"type": "object", "additionalProperties": {"type": "integer"}},
            "lane_or_source_tokens": {"type": "object", "additionalProperties": {"type": "number"}},
            "linked_transition_ids": {"type": "array", "items": {"type": "string"}},
            "provenance": {"type": "object", "additionalProperties": {"type": "string"}},
            "row_attribution_policy": {"type": "string"},
        },
        "additionalProperties": False,
    }

    transition_schema: dict[str, Any] = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "DataGoblin Annotation Layer v1 — CheckpointTransitionRecord (Level 3)",
        "type": "object",
        "required": [
            "transition_id",
            "transition_kind",
            "from_checkpoint",
            "to_checkpoint",
            "linked_packed_shard_ids",
            "worker_or_arm",
            "regime",
            "eval_pin_sha256",
            "swa_confound_note",
            "status",
            "lane_deltas_mnats",
            "provenance",
        ],
        "properties": {
            "transition_id": {"type": "string"},
            "transition_kind": {"type": "string"},
            "from_checkpoint": {"type": "string"},
            "to_checkpoint": {"type": "string"},
            "linked_packed_shard_ids": {"type": "array", "items": {"type": "string"}},
            "worker_or_arm": {"type": "string"},
            "regime": {"type": "string"},
            "eval_pin_sha256": {"type": "string"},
            "end_lr": {"type": ["number", "null"]},
            "swa_confound_note": {"type": "string"},
            "status": {"enum": ["evaluated", "unknown_pending_eval"]},
            "lane_deltas_mnats": {
                "type": "object",
                "additionalProperties": {"type": ["number", "string"]},
            },
            "provenance": {"type": "object", "additionalProperties": {"type": "string"}},
            "extra": {"type": "object"},
        },
        "additionalProperties": False,
    }

    meta_schema: dict[str, Any] = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "DataGoblin Annotation Layer v1 — MetaExampleRecord",
        "type": "object",
        "required": [
            "example_id",
            "twin_archetype",
            "split",
            "project_id",
            "source_lineage_id",
            "root_id_hash",
            "decision_cutoff_utc",
            "prompt_context",
            "cited_record_ids",
            "gold_decision",
            "gold_rationale",
            "cheapest_discriminator",
            "grading_evidence",
            "provenance",
            "supervised_tokens_approx",
        ],
        "properties": {
            "example_id": {"type": "string"},
            "twin_pair_id": {"type": ["string", "null"]},
            "twin_archetype": {
                "enum": [
                    "lower_nll_worse_behavior",
                    "wrong_evidence_valid_json",
                    "token_cap_vs_genuine_failure",
                    "gains_vanish_on_new_projects",
                    "standard_decision",
                ]
            },
            "split": {"enum": ["train", "dev", "sealed_eval"]},
            "project_id": {"type": "string"},
            "source_lineage_id": {"type": "string"},
            "root_id_hash": {"type": "string"},
            "decision_cutoff_utc": {"type": "string"},
            "decision_cutoff_shard": {"type": ["integer", "null"]},
            "prompt_context": {"type": "object"},
            "cited_record_ids": {"type": "array", "items": {"type": "string"}},
            "gold_decision": {
                "enum": ["KEEP", "REMIX", "RE-EVAL", "INSUFFICIENT_EVIDENCE"]
            },
            "gold_rationale": {"type": "string", "minLength": 10},
            "cheapest_discriminator": {
                "type": "object",
                "required": [
                    "probe_name",
                    "cost_tier",
                    "exact_command_or_check",
                    "success_criterion",
                    "kill_criterion",
                ],
                "properties": {
                    "probe_name": {"type": "string"},
                    "cost_tier": {
                        "enum": [
                            "zero_compute_audit",
                            "cpu_deterministic",
                            "npu_micro",
                            "gpu_micro_10m",
                            "paired_fork",
                        ]
                    },
                    "exact_command_or_check": {"type": "string"},
                    "success_criterion": {"type": "string"},
                    "kill_criterion": {"type": "string"},
                },
                "additionalProperties": False,
            },
            "grading_evidence": {"type": "object"},
            "provenance": {"type": "object", "additionalProperties": {"type": "string"}},
            "supervised_tokens_approx": {"type": "integer", "minimum": 1},
        },
        "additionalProperties": False,
    }

    pack_schema: dict[str, Any] = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "DataGoblin Annotation Layer v1 — PackManifest",
        "type": "object",
        "required": [
            "pack_id",
            "schema",
            "arm",
            "description",
            "parent_checkpoint",
            "old_data_anchor",
            "supervised_token_budget",
            "actual_supervised_tokens",
            "anchor_supervised_tokens",
            "distillfall_supervised_tokens",
            "meta_index_supervised_tokens",
            "distillfall_rows_selected",
            "meta_index_examples_selected",
            "lane_allocations",
            "eligibility_counts",
            "exclusions_by_reason",
            "selection_digests",
            "reproducibility",
            "runnable_command",
        ],
        "properties": {
            "pack_id": {"type": "string", "pattern": "^dgpack-[0-9a-f]{16}$"},
            "schema": {"type": "string"},
            "arm": {"enum": ["A_current", "B_receipt_aware", "C_receipt_plus_index"]},
            "description": {"type": "string"},
            "parent_checkpoint": {"type": "object"},
            "old_data_anchor": {"type": "object"},
            "supervised_token_budget": {"type": "integer", "minimum": 1},
            "actual_supervised_tokens": {"type": "integer", "minimum": 1},
            "anchor_supervised_tokens": {"type": "integer", "minimum": 0},
            "distillfall_supervised_tokens": {"type": "integer", "minimum": 0},
            "meta_index_supervised_tokens": {"type": "integer", "minimum": 0},
            "distillfall_rows_selected": {"type": "integer", "minimum": 0},
            "meta_index_examples_selected": {"type": "integer", "minimum": 0},
            "lane_allocations": {"type": "object"},
            "eligibility_counts": {"type": "object", "additionalProperties": {"type": "integer"}},
            "exclusions_by_reason": {"type": "object"},
            "selection_digests": {"type": "object", "additionalProperties": {"type": "string"}},
            "reproducibility": {"type": "object"},
            "runnable_command": {"type": "string"},
        },
        "additionalProperties": False,
    }

    return {
        "trajectory_annotation.schema.json": trajectory_schema,
        "packed_shard.schema.json": packed_shard_schema,
        "checkpoint_transition.schema.json": transition_schema,
        "meta_example.schema.json": meta_schema,
        "pack_manifest.schema.json": pack_schema,
    }
