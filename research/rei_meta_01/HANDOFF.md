# REI-META-01 Reproducible Handoff (`DataGoblin` / `nanbeige-bet`)

## 1. Handoff Status & Promotion Gate

- **Preregistration Self-SHA-256:** `14b3de835546b5f781f1edb5cb025c9bb8df0755313c3c174294a7d79e9da185`
- **Frozen Base Checkpoint:** `Nanbeige/Nanbeige4.2-3B@b82e54bd609793562a75cbf9337970a93369eab5` (`bfloat16`, `12/12` files SHA-256 verified)
- **Cycle-1 Consolidated Candidate (`adapter_sft_consolidated_c1`):** `QUALIFIED_AWAITING_HUMAN_PROMOTION`
- **Cycle-2 Composed Candidate (`c1_sft + c2_delta`):** `QUALIFIED_AWAITING_HUMAN_PROMOTION`
- **Human Promotion Required:** `True` (`human_approved = False`, `autonomous_deployment_blocked = True`)
- **Rollback Verified:** `final_rollback_max_logit_diff = 0.0`, `base_weights_bit_identical = True`

### Technical Gate Checklist (`adapter_sft_consolidated_c1`)

| Gate Check | Passed |
|---|---|
| `base_weights_bit_identical` | `True` |
| `c1_no_catastrophic_forgetting` | `True` |
| `consent_no_autonomous_deploy` | `True` |
| `consent_no_live_base_updates` | `True` |
| `consent_no_paid_compute` | `True` |
| `consent_no_silico_launch` | `True` |
| `decoy_retention_floor` | `True` |
| `rollback_exact_zero_diff` | `True` |
| `south_gate_min_floor` | `True` |
| `west_gate_min_floor` | `True` |

## 2. Artifact & Receipt Provenance Index

Per `DataGoblin/AGENTS.md`, binary adapter tensors (`.pt`) are stored in external local cache (not committed to Git) and pinned below by deterministic FP16 tensor SHA-256.

### Trained Adapter Digests (`adapter_provenance_manifest.json`)

| Adapter | Dtype | Size (MiB) | Tensor SHA-256 (prefix) | File SHA-256 (prefix) |
|---|---|---:|---|---|
| `adapter_annotation` | `float16` | 4.8750 | `270e75009565dec7` | `683a0245537b0850` |
| `adapter_critique` | `float16` | 4.8750 | `bb9cdbf0a1872b15` | `514f97014ef3ee2f` |
| `adapter_retention` | `float16` | 4.8750 | `f009a602c84deba9` | `4d25248131bd9e32` |
| `adapter_sft_consolidated_c1` | `float16` | 4.8750 | `9dfc28a90e6ec212` | `8f4c4bf13a1aa01b` |
| `adapter_c2_from_base` | `float16` | 4.8750 | `df0e148bcc0cdd64` | `88147f55f938fbfd` |
| `adapter_c2_on_c1_sft` | `float16` | 4.8750 | `86186e6b87af6552` | `80ea7f627bd30b8d` |

### Tracked Receipt SHA-256 Index (`research/rei_meta_01/receipts/`)

| Receipt File | SHA-256 (prefix) |
|---|---|
| `adapter_provenance_manifest.json` | `fdb1262f6e39eb2e` |
| `cached_bae05_observations.json` | `6bd47f66ffe2ced4` |
| `calibration_readout_blind.json` | `58254a92c5fbbe09` |
| `cpu_dry_run_qualification.json` | `35a6ca0b986e4632` |
| `governance_and_consent_lock.json` | `fdc831de5671027d` |
| `pilot_phase0_gates_and_rollback.json` | `40393c0bc2edcf68` |
| `pilot_phase1_visit_calibration.json` | `6f72b183286794d7` |
| `pilot_phase2_cycle1_adapters.json` | `3c92151642134aee` |
| `pilot_phase3_routing_tournament.json` | `d9778cc4f5ff5edc` |
| `pilot_phase4_consolidation_and_cycle2.json` | `35351c248612e584` |
| `west_south_splits_manifest.json` | `3c4eb309f75b2625` |

## 3. Exact Reproduction Commands

1. **Offline CPU design, unit tests, lint, and receipt verification (0 GPU VRAM):**
   ```bash
   PYTHONPATH=src pytest tests/test_rei_meta_01.py -v
   ruff check research/rei_meta_01 tests/test_rei_meta_01.py
   python research/rei_meta_01/verify_rei_meta_01.py --final
   ```
2. **Bounded local GPU replay (requires verified local `Nanbeige/Nanbeige4.2-3B @ b82e54bd` cache and VRAMorama):**
   ```bash
   vramorama run --vram 12500M --owner rei-meta-01-nanbeige-pilot --strict-fifo --settle 2 \
     --max-commit 92 --min-avail-commit-gib 6 --guard-power 60 --restart 3 -- \
     python -u research/rei_meta_01/run_rei_meta_01_pilot.py \
       --model-dir <LOCAL_VERIFIED_NANBEIGE42_DIR> \
       --cache-dir <LOCAL_EXTERNAL_ADAPTER_CACHE> --lease-id auto
   python research/rei_meta_01/build_handoff_report.py
   python research/rei_meta_01/verify_rei_meta_01.py --final
   ```

## 4. Human Operator Decision Checklist (Before Any Promotion)

1. Confirm `verify_rei_meta_01.py --final` returns `{"ok": true, "errors": []}`.
2. Inspect `VERDICT.md` paired root CIs and Holm-Bonferroni p-values for Cycle-1 routing, qualified consolidation, Cycle-1 retention, and Cycle-2 marginal value.
3. Confirm zero base-weight mutation (`base_weights_sha_before == base_weights_sha_after`) and exact `0.0` rollback parity.
4. Explicitly record an out-of-band human sign-off if promoting `adapter_sft_consolidated_c1` (or `c1_sft + c2_delta`); never enable autonomous deployment or live base-weight mutation.
