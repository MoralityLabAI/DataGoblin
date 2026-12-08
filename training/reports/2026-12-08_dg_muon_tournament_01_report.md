# DG-MUON-TOURNAMENT-01 Report (2026-12-08)

- **Verdict:** **`HOLD`** (`HOLD_ALLOCATION_TIMEOUT` — Colab `V5E1` TPU pool unavailable / `180.0 s` timeout; `0.00 CU` billed; zero retries)
- **Repository / Branch / PR:** `MoralityLabAI/DataGoblin` — `research/aleph-2b-muon-tpu-plan-20261207` (PR #310)
- **Pinned Protocol:** `training/aleph_next/muon01/DG_MUON_TOURNAMENT_01.md` (`6a9bca99a6f930ebe26ad4adc86fcdb71679eab3`)
- **Colab CUs Billed:** `0.00 CU` (`151.96 CU` before -> `151.96 CU` after)
- **Production Pointer Promoted:** `false`

---

## 1. Zero-CU Preparation & Verification (`PASS`)

### Pinned Production Inputs (Immutable HF Revisions)
- **Parent `v1` Checkpoint:** `AlephFunk/aleph-10b-stage-100m-checkpoints@38f5d6228c84eca4c6c533ad239ac5478b71a42c` -> `runs/stage_neon3110m_tpu_v5e1/shard_18/group_10159_47197f52e40d` (`step = 10159`, `absolute_positions = 2,662,564,864`, `manifest_sha256 = 223ae9b5936016a1b62e2fdba13409598f59e18d52917601ec27d6ac0e68250d`)
- **Next Admitted Corpus Release (`shard_19`, Registered Stage Transition):** `AlephFunk/aleph-neon-3110m-v1@143f7ed6b9bbdbb3d4040c170c3f02487a478110` (`index_sha256 = 672ccbbee5ed06abc55092cbd2e23ef3c67f1557b6876415d55dfd4611725fcc`, `replay_sha256 = aaa21705f3485880555a41ea6228f7d2a24155a19c98fd5673b78af8c650f3a1`, `stage_start = 2,662,564,864`)
- **Frozen Gold Dev Retention Panel:** `AlephFunk/aleph-10b-stage-400m-gold-v1@615c72f4dc72bd1c8f9fc8247ae31b45461fc6f2` -> `dev_panel_gold` (`dev_index_sha256 = 727c93abc865f5e53194654253763479c4bb6179eb8e2c9e29017384c9f10da7`)

### Zero-CU Verification Suite
- `ruff check .`: **PASS** (`0` errors)
- `pytest -q training/aleph_next/muon01/test_muon_variants.py test_tpu_hybrid.py test_tpu_adapter_reference.py test_continuation_checkpoint.py test_optimizer_placement.py test_dg_cuda_04.py`: **51/51 PASS**
- `python -m pytest -q tests/unit/test_aleph_continuation10b.py`: **6/6 PASS**

---

## 2. Colab TPU `v5e-1` Allocation Attempt (`HOLD`)

- **Pre/Post Audit (`2026-12-08T13:27:49Z -> 13:30:52Z`):**
  - Current balance: **`151.96 CU` -> `151.96 CU`** (`0.00 CU` billed)
  - Usage rate: `0.00 CU/hr`, `Active assignments: 0`
  - Armed cumulative budget: `5.0 CU` hard cap (`2.0 CU` Stage 1 smoke cap + `3.0 CU` Stage 2 matched 4-group tournament cap, `120 s` disconnect reserve)
- **Outcome:** `colab new --tpu V5E1 -s dg-muon-tournament-01` timed out after `180.0 s` (Colab `V5E1` backend continuing to return `503 Service Unavailable`). Post-timeout cleanup confirmed `Session 'dg-muon-tournament-01' not found.` Zero automatic retries.

---

## 3. Staged Plan Ready Upon `V5E1` Capacity Recovery

1. **Stage 1 (`<= 2.0 CU`):** 2-group vanilla hybrid Muon smoke (`--allow-stage-transition --arm muon --muon-variant vanilla --migration-policy zero --groups 2 --checkpoint-every 1`) + fresh-process `v2` restore + `compare_tpu_v2.py`.
2. **Stage 2 (within `5.0 CU` cumulative):** Fresh-process matched 4-group (`1,048,576` pos) tournament from immutable `group_10159_47197f52e40d`:
   - Arm A: `--arm adamw --muon-variant vanilla`
   - Arm B: `--arm muon --muon-variant vanilla --migration-policy zero`
   - Arm C: `--arm muon --muon-variant prime_v012 --migration-policy zero`
   - Arm D (optional if `>= 1.0 CU` remaining): `--arm muon --muon-variant prime_fp32norm_bf16 --migration-policy zero`
3. Post-training tracks (SAE, Floodgates, RLT-BPD, VPD, steering) remain strictly separated from pretraining.
