"""GoblinBench v4.03 (GB-V4-03): Capability Interference, Spectral Skill Composition & BPD Compactification."""

from __future__ import annotations

SCHEMA_VERSION = "goblinbench-v4.03"

HF_ARCHIVE_REPO = "AlephFunk/Inky-Checkpoint-Archive"

AUTHENTIC_STAR_REVISION = "45ac8bc65ec5a46e6e458f2c6618f509e6d28150"
AUTHENTIC_STAR_MANIFEST = "data_ogre/2026-12-10/goblinbench-v3-authentic-star.json"
AUTHENTIC_STAR_PREFIX = "training_exports/data_ogre/2026-12-10/goblinbench-v3-authentic-star"

V4_SFT_REVISION = "be34a6f7eb060854393200e6c0d59e1ba3b5071e"
V4_SFT_MANIFEST = "data_ogre/2026-12-10/goblinbench-v4-adaptive-controller.json"
V4_SFT_PREFIX = "training_exports/data_ogre/2026-12-10/goblinbench-v4-adaptive-controller"

V4_02_RLVR_REVISION = "bf6a654a66c3f703f034e68085153ddfa3e48803"
V4_02_RLVR_MANIFEST = "data_ogre/2026-12-10/goblinbench-v4-02-recursive-recovery.json"
V4_02_RLVR_PREFIX = "training_exports/data_ogre/2026-12-10/goblinbench-v4-02-recursive-recovery"

INTERFERENCE_CONDITIONS: tuple[str, ...] = (
    "internal_only",
    "optional_tool",
    "mandatory_tool",
    "tool_failure_after_partial",
    "tool_availability_mid_change",
    "prohibitive_tool_cost",
)

MIXED_MODE_SUBTYPES: tuple[str, ...] = (
    "corrupt_then_internal_math",
    "unavailable_then_internal_math",
    "conflict_probe_then_internal_math",
)
