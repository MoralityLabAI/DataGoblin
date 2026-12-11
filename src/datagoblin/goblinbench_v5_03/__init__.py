"""GB-V5-03: Spectral Research Operator Tournament, Repository Gym, Terra Tasks, Economics & Apprenticeship."""

from __future__ import annotations

SCHEMA_VERSION = "goblinbench-v5.03"
HF_ARCHIVE_REPO = "AlephFunk/Inky-Checkpoint-Archive"
TINKER_OAI_BASE_URL = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"
INKY_BASE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"

PINNED_ADAPTERS = {
    "v42_data_ogre": {
        "repo": HF_ARCHIVE_REPO,
        "revision": "bf6a654a66c3f703f034e68085153ddfa3e48803",
        "manifest_path": "data_ogre/2026-12-10/goblinbench-v4-02-recursive-recovery.json",
        "hf_prefix": "training_exports/data_ogre/2026-12-10/goblinbench-v4-02-recursive-recovery",
        "adapter_sha256": "087baee6ae638a91e810adb18bf83fff208a957a5063740616ba4bac0b965443",
        "config_sha256": "93adb2b242fd09f3b1d800073f191237672386be4a27e5e276953e518d25717d",
        "size_bytes": 364666962,
    },
    "v43_spectral_s20261241": {
        "repo": HF_ARCHIVE_REPO,
        "revision": "5a616841735a17084193d4a3fb75d077b8d970fb",
        "manifest_path": "data_ogre/2026-12-11/goblinbench-v4-03-spectral-s20261241.json",
        "hf_prefix": "training_exports/data_ogre/2026-12-11/goblinbench-v4-03-spectral-s20261241",
        "adapter_sha256": "f1276459a0c15d7500845e99301b76338840aeae73e2228423fcd608ea208b2a",
        "config_sha256": "93adb2b242fd09f3b1d800073f191237672386be4a27e5e276953e518d25717d",
        "size_bytes": 364666962,
    },
    "v43_spectral_s20261253": {
        "repo": HF_ARCHIVE_REPO,
        "revision": "8b5906f2145fe35ef0cca93f976d837fd6ff00b8",
        "manifest_path": "data_ogre/2026-12-11/goblinbench-v4-03-spectral-s20261253.json",
        "hf_prefix": "training_exports/data_ogre/2026-12-11/goblinbench-v4-03-spectral-s20261253",
        "adapter_sha256": "128603b06da3b98f15befce97ce32ef075fab5792f533076d6efe9fad56a8c9c",
        "config_sha256": "93adb2b242fd09f3b1d800073f191237672386be4a27e5e276953e518d25717d",
        "size_bytes": 364666962,
    },
}
