"""Normalized Research Episode schema and constants for DG-ResearchTaste-100M."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA_VERSION = "dg-research-taste-episode-v1"
EXPECTED_TOKENIZER_NAME = "HuggingFaceTB/SmolLM2-135M"
EXPECTED_TOKENIZER_REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
EXPECTED_TOKENIZER_SHA256 = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
EXPECTED_TOKENIZER_VOCAB = 49152
SPLIT_SEED = "dg-research-taste-v1"
MAX_PRESENTATIONS_PER_ROOT = 4

FAMILY_CEILINGS: dict[str, int] = {
    "peer_review_revision": 30_000_000,
    "research_math": 20_000_000,
    "scientific_evidence": 15_000_000,
    "research_essays": 10_000_000,
    "collaborative_discovery": 10_000_000,
    "research_trajectories": 8_000_000,
    "replication_failures": 5_000_000,
    "expert_idea_judgment": 2_000_000,
}

FAMILY_PARENT_LANES: dict[str, str] = {
    "peer_review_revision": "scientific_papers",
    "research_math": "informal_math",
    "scientific_evidence": "scientific_papers",
    "research_essays": "educational_reference",
    "collaborative_discovery": "informal_math",
    "research_trajectories": "open_reasoning",
    "replication_failures": "scientific_papers",
    "expert_idea_judgment": "scientific_papers",
}

VALID_AUTHORITIES = frozenset(
    {
        "human_judgment",
        "attributed_author_claim",
        "model_proposal",
        "tool_observation",
        "independently_verified_result",
        "unknown",
    }
)

VALID_RIGHTS_STATUSES = frozenset(
    {
        "cleared_open_license",
        "card_permissive_upstream_review",
        "quarantined_missing_rights",
        "rejected_restricted",
    }
)

VALID_SPLITS = frozenset({"train", "dev", "test", "official_test", "quarantine"})


def make_label(
    value: Any = None,
    *,
    scale: str | None = None,
    source: str | None = None,
) -> dict[str, Any]:
    """Build a typed label slot; unknown values are always None (never 0)."""
    available = value is not None
    return {
        "value": value,
        "scale": scale if available else None,
        "source": source if available else None,
        "available": available,
    }


def empty_labels() -> dict[str, dict[str, Any]]:
    """Return canonical empty label map with all unknown fields set to None."""
    return {
        "novelty": make_label(None),
        "interest": make_label(None),
        "feasibility": make_label(None),
        "strength_of_evidence": make_label(None),
        "importance": make_label(None),
        "soundness": make_label(None),
        "effectiveness": make_label(None),
        "outcome": make_label(None),
        "cost": make_label(None),
        "reviewer_disagreement": make_label(None),
        "ideation_execution_delta": make_label(None),
    }


@dataclass
class NormalizedResearchEpisode:
    """Normalized research decision episode separating text, supervision, evidence, and rights."""

    episode_id: str
    family: str
    parent_lane: str
    source_name: str
    identity: dict[str, Any]
    context: dict[str, Any]
    action: dict[str, Any]
    authority: dict[str, Any]
    labels: dict[str, dict[str, Any]]
    objectives: dict[str, Any]
    text: str
    quality_score: float = 0.0
    token_count: int = 0
    loss_bearing_tokens: int = 0
    presentation_index: int = 1
    schema_version: str = SCHEMA_VERSION
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.family not in FAMILY_CEILINGS:
            raise ValueError(f"Unknown family: {self.family}")
        if self.parent_lane != FAMILY_PARENT_LANES[self.family]:
            raise ValueError(
                f"Parent lane mismatch for {self.family}: {self.parent_lane}"
            )
        if not self.text or not self.text.strip():
            raise ValueError("Episode text must be non-empty")
        if self.presentation_index < 1 or self.presentation_index > MAX_PRESENTATIONS_PER_ROOT:
            raise ValueError(
                f"presentation_index {self.presentation_index} exceeds cap {MAX_PRESENTATIONS_PER_ROOT}"
            )
        primary_auth = self.authority.get("primary_authority")
        if primary_auth not in VALID_AUTHORITIES:
            raise ValueError(f"Invalid primary_authority: {primary_auth}")
        rights_status = self.authority.get("rights_status")
        if rights_status not in VALID_RIGHTS_STATUSES:
            raise ValueError(f"Invalid rights_status: {rights_status}")
        assigned_split = self.identity.get("assigned_split")
        if assigned_split is not None and assigned_split not in VALID_SPLITS:
            raise ValueError(f"Invalid assigned_split: {assigned_split}")
        # Budget unknown must be None, never silently coerced to 0 when unavailable.
        if self.context.get("budget_observed") is False and self.context.get("budget") is not None:
            raise ValueError("Unobserved budget must be None, never 0")
        for key, slot in self.labels.items():
            if not isinstance(slot, dict) or "value" not in slot or "available" not in slot:
                raise ValueError(f"Malformed label slot {key}")
            if not slot["available"] and slot["value"] is not None:
                raise ValueError(f"Unavailable label {key} must have value=None")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_public_metadata_row(self) -> dict[str, Any]:
        """Metadata-only receipt row with ZERO raw content and ZERO local paths."""
        return {
            "episode_id": self.episode_id,
            "schema_version": self.schema_version,
            "family": self.family,
            "parent_lane": self.parent_lane,
            "source_name": self.source_name,
            "canonical_root": self.identity.get("canonical_root"),
            "split_group": self.identity.get("split_group"),
            "original_ids": self.identity.get("original_ids"),
            "original_split": self.identity.get("original_split"),
            "assigned_split": self.identity.get("assigned_split"),
            "source_uri": self.identity.get("source_uri"),
            "source_revision": self.identity.get("source_revision"),
            "content_sha256": self.identity.get("content_sha256"),
            "rights_status": self.authority.get("rights_status"),
            "primary_authority": self.authority.get("primary_authority"),
            "verification_status": self.authority.get("verification_status"),
            "token_count": self.token_count,
            "loss_bearing_tokens": self.loss_bearing_tokens,
            "presentation_index": self.presentation_index,
            "quality_score": round(self.quality_score, 4),
            "available_labels": sorted(
                k for k, v in self.labels.items() if v.get("available")
            ),
            "has_timestamps": bool(self.context.get("timestamps")),
        }
