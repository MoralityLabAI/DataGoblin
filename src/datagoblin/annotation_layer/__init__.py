"""DataGoblin Annotation Layer v1: auditable 3-level joins, meta-examples, and pack manifests."""

from .annotator import ANNOTATOR_VERSION, annotate_raw_row
from .audit import CHECKER_VERSION, independent_check_row, run_audit_pass
from .gates import RIGHTS_POLICY_REVISION, check_rights_and_privacy
from .leakage import run_leakage_checks
from .meta_examples import build_meta_examples
from .packs import build_three_pack_manifests
from .schema import (
    PINNED_BASELINE_SHARD_INDEX_COMMIT,
    PINNED_DISTILLFALL_COMMIT,
    SCHEMA_VERSION,
    CheckpointTransitionRecord,
    MetaExampleRecord,
    PackedShardRecord,
    PackManifest,
    TrajectoryAnnotation,
    compute_canonical_pack_id,
    export_json_schemas,
)

__all__ = [
    "ANNOTATOR_VERSION",
    "CHECKER_VERSION",
    "PINNED_BASELINE_SHARD_INDEX_COMMIT",
    "PINNED_DISTILLFALL_COMMIT",
    "RIGHTS_POLICY_REVISION",
    "SCHEMA_VERSION",
    "CheckpointTransitionRecord",
    "MetaExampleRecord",
    "PackManifest",
    "PackedShardRecord",
    "TrajectoryAnnotation",
    "annotate_raw_row",
    "build_meta_examples",
    "build_three_pack_manifests",
    "check_rights_and_privacy",
    "compute_canonical_pack_id",
    "export_json_schemas",
    "independent_check_row",
    "run_audit_pass",
    "run_leakage_checks",
]
