# NANCLOUD-01 Reproducible Handoff (`DataGoblin` / `research/nancloud-01-rei-foundry`)

## 1. Handoff Status & Pinned Foundations

- **Governance Lock SHA-256:** `020b1faa1dc5dd56857618baeb9d43efa00fe0d41bff6741ed8a5d5f91d09fa4`
- **Unified Registry Manifest SHA-256:** `b4fae13dcae855fb9184b6d9593e194f21de576ee51f4f9f53b6149c63ee042a` (`354` unique roots, `8` dupes dropped before splitting, `0` overlaps, `0` sealed reads)
- **Security Hygiene Audit:** `passed = True`, `legacy_gb5_cli_inherited = False`
- **Frozen Base:** `Nanbeige/Nanbeige4.3-3B@1839e48bbb22c1991b1b7ff53122a26d981fc82d` (`base_weights_bit_identical = True`, `final_rollback_max_logit_diff = 0.0`)
- **Human Promotion Gate:** `QUALIFIED_AWAITING_HUMAN_PROMOTION` (`human_approved = False`, `autonomous_deployment_blocked = True`)

### Technical Gate Checklist

| Gate Check | Passed |
|---|---|
| `base_weights_bit_identical` | `True` |
| `beats_frozen_base` | `True` |
| `c1_no_catastrophic_forgetting` | `True` |
| `no_autonomous_deployment` | `True` |
| `no_cloud_spend` | `True` |
| `no_legacy_gb5_cli_security_inheritance` | `True` |
| `no_live_base_weight_updates` | `True` |
| `no_sealed_reads` | `True` |
| `retention_canary_floor` | `True` |
| `rollback_base_exact_zero` | `True` |
| `rollback_c2_to_c1_exact_zero` | `True` |
| `zero_root_overlap` | `True` |

### Banked Specialist & Consolidated Adapter Digests (`adapter_provenance_manifest.json` (published at `https://huggingface.co/AlephFunk/nancloud-01-nb43-adapters/tree/216d71145943fd1f45d896895b1b870e253b2651`))

| Adapter | Dtype | Size (MiB) | Tensor SHA-256 (prefix) | File SHA-256 (prefix) |
|---|---|---:|---|---|
| `rei_research` | `float16` | 4.8750 | `d7e0739c885a193f` | `a6245e24d3b4790d` |
| `rei_tool_execution` | `float16` | 4.8750 | `4c9e4c83ecd4b02c` | `9b9c9daeb75ab777` |
| `rei_retrieval` | `float16` | 4.8750 | `d7919b5a2b5f4f7d` | `9cee8c624b318b77` |
| `rei_curation` | `float16` | 4.8750 | `0add31a5fa71fab5` | `ef9492d40290a2ff` |
| `rei_navigation` | `float16` | 4.8750 | `4740ea95fae03c5a` | `46ec8d478f6c4aae` |
| `rei_verification` | `float16` | 4.8750 | `1bd397b9eba9e96c` | `f0b871514601b52e` |
| `rei_sft_consolidated_c1` | `float16` | 4.8750 | `4d8afa8b5b249ecc` | `753a41e488fc9c05` |
| `rei_c2_from_base` | `float16` | 4.8750 | `84a5451109c2a999` | `462b1be8cecb59cc` |
| `rei_c2_on_c1_sft` | `float16` | 4.8750 | `7c86eb1df5a492d3` | `812951432f9445ea` |

### CentiBeige & NanBeholder Telemetry Status

- **CentiBeige (`CENTIPEDE-BLC-BAE-01 @ 222f55b7`):** `AVAILABLE_INGESTED` (6-coda sites locked; live Nanbeige4.3 exit scale jump `7.227x`, rotation `38.643 deg`).
- **NanBeholder:** `PARTIAL_BEHOLDER_HIVE_02_ONLY__50M_OBSERVER_DEFERRED` (`waiting_for_50m_observer = False`; native verifiers strictly govern qualification).

## 2. Exact Reproduction Commands

1. **Offline CPU unit tests, security hygiene audit, dry-run & lint (0 GPU VRAM):**
   ```bash
   PYTHONPATH=src:. pytest tests/test_nancloud_01.py -v
   ruff check research/nancloud_01 tests/test_nancloud_01.py
   ```
2. **Full local Nanbeige4.3-3B BF16 campaign via VRAMorama:**
   ```bash
   vramorama run --vram 12500M --owner nancloud-01-nb43 --strict-fifo --settle 2 \
     --max-commit 92 --min-avail-commit-gib 6 --guard-power 60 --restart 3 -- \
     python -u research/nancloud_01/run_nancloud_01.py --mode gpu_full \
       --model-dir <LOCAL_VERIFIED_NANBEIGE43_DIR> \
       --cache-dir <LOCAL_EXTERNAL_ADAPTER_CACHE> \
       --cb-examples-dir <LINT_CLEAN_CB_EXAMPLES_V1_DIR> --lease-id auto
   python research/nancloud_01/build_handoff_report.py
   ```
