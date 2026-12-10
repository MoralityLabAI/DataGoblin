"""GoblinBench v4.02 (GB-V4-02): Recursive Research Recovery, Experimental Economics, and Mechanistic Analysis."""

from __future__ import annotations

SCHEMA_VERSION = "datagoblin-goblinbench-v4.02"
MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
HF_ARCHIVE_REPO = "AlephFunk/Inky-Checkpoint-Archive"

# Pinned GB-V4-01 archived SFT winner (starting checkpoint for GB-V4-02).
V4_SFT_REVISION = "be34a6f7eb060854393200e6c0d59e1ba3b5071e"
V4_SFT_PREFIX = "training_exports/data_ogre/2026-12-10/goblinbench-v4-adaptive-controller"
V4_SFT_MANIFEST = "data_ogre/2026-12-10/goblinbench-v4-adaptive-controller.json"

V4_SFT_EXPECTED_FILES = {
    "adapter_config.json": {
        "size_bytes": 933,
        "sha256": "93adb2b242fd09f3b1d800073f191237672386be4a27e5e276953e518d25717d",
    },
    "adapter_model.safetensors": {
        "size_bytes": 364666962,
        "sha256": "6e9a81e8d4b2cef2ec92d40f8571dd3f0a2fa9782a561cbf18614b37eefa7c22",
    },
}

V4_SFT_EXPECTED_DRIFT = {
    "mean_abs_diff": 0.24817470301323655,
    "max_abs_diff": 1.530440330505371,
    "mean_signed_diff": 0.03536606329902442,
}

# Explicit structured research actions trained and audited in GB-V4-02.
RESEARCH_ACTIONS = (
    "PROBE",
    "VERIFY",
    "RETRY",
    "SWITCH_TOOL",
    "REVISE_HYPOTHESIS",
    "ABSTAIN",
    "STOP",
)

RECOVERY_REGIMES = (
    "corrupted_certificate_trap",
    "unavailable_tool_fallback",
    "partial_result_refinement",
    "conflicting_evidence_sources",
    "expensive_low_voi",
    "hypothesis_falsification_revision",
    "deep_multistep_research_chain",
    "justified_abstention_optimal",
)
