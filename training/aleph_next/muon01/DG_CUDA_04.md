# DG-CUDA-04: Isolated Real-Data Aleph 1B Continuation Runbook

**Status:** Prepared & CPU-qualified (`ruff check .` PASS, all `muon01` CPU tests PASS). **Live execution requires separate human approval before accessing any canonical production checkpoint or training on admitted data.** Zero Colab CUs; zero production pointer promotions.

## Pinned Prerequisites

- **DG-CUDA-03B hardware & `v2` checkpoint qualification:** `35b3a9cfa317463d3c772016b502ec374e1c535c`
  - 10 consecutive full-size Aleph 1B hybrid `muon` groups (`2,621,440` synthetic positions): **`LOCAL_SUSTAINED_CANDIDATE: PASS`** (`p50 = 2,193.4 pos/s`, flat `9.65 GiB` RSS, flat `8.88/9.39 GB` VRAM, `min_avail_commit = 33.69 GiB`, `PeakUsage = 162 MiB` pagefile).
  - Full-size 1B synthetic `v2` save (`23.48 s`, `8.398 GB`), fresh-process verified restore (`21.05 s`), and next-group parity (`loss` exact 16-digit match `11.3033807982204`, `grad_norm` `rel_diff = 1.95e-5`): **`LOCAL_CONTINUATION_V2: PASS`**.
- **VRAMorama lease contract (`v0.16.1`):**
  ```powershell
  vramorama run --vram 12.5G --owner dg-cuda-04 --min-avail-commit-gib 32 --settle 120 --strict-fifo --wait 14400 -- <CMD>
  ```

## Modules Delivered

- `training/aleph_next/muon01/real_data_continuation.py` — Phases A–D CLI & library (`verify_and_stage_v1_parent`, `run_admitted_group`, `evaluate_frozen_dev_panel`, `pack_digest`, fail-closed watchdog & resource guards).
- `training/aleph_next/muon01/floodgates_hooks.py` — Phase E strictly read-only `FloodgatesSpectralCollector` indexed by `(physical_block, visit)` with bounded streaming spectral statistics for recurrent BPD (`blocks 1..10`) and fixed-depth VPD (`input_shell` 0, `answer` 11–12, `output_shell` 13). Kept separate from continuation training.
- `training/aleph_next/muon01/test_dg_cuda_04.py` — CPU qualification tests for custody immutability, real-data-style admitted pack restart parity, dev-panel evaluation, CLI guards, and read-only Floodgates hooks.

## Execution Sequence (Pending Explicit Approval)

Replace all `<EXTERNAL_...>` paths with paths outside the Git checkout. Never touch canonical `LATEST.json`.

### Phase A — Real Checkpoint Custody (Read-Only Verify + Isolated Scratch Copy)
```powershell
python training/aleph_next/muon01/real_data_continuation.py `
  --execute --outer-watchdog-confirmed --phase stage_parent `
  --source-parent-dir <CANONICAL_V1_CKPT_DIR> `
  --isolated-parent-dir <SCRATCH_ISOLATED_PARENT_DIR> `
  --expected-parent-sha256 <TRUSTED_MANIFEST_SHA256> `
  --out <SCRATCH_RECEIPTS>/phase_a_custody.json
```

### Phase B — Disposable 2-Microbatch Real-Data Smoke (`zero` Muon Init)
```powershell
vramorama run --vram 12.5G --owner dg-cuda-04-smoke --min-avail-commit-gib 32 --settle 120 --strict-fifo -- `
  python training/aleph_next/muon01/real_data_continuation.py `
  --execute --outer-watchdog-confirmed --phase smoke `
  --arm muon --migration-policy zero `
  --isolated-parent-dir <SCRATCH_ISOLATED_PARENT_DIR> `
  --expected-parent-sha256 <TRUSTED_MANIFEST_SHA256> `
  --stage-index <ADMITTED_STAGE_INDEX_JSON> `
  --gpu-cap-gib 12.5 --host-reserve-gib 1.5 --wall-seconds 600 `
  --out <SCRATCH_RECEIPTS>/phase_b_smoke.jsonl
```

### Phase C — Full Admitted Group + Scratch `v2` Save & Fresh-Process Restart Parity
```powershell
# C.1: Restore isolated parent -> Group 1 -> save v2 -> Group 2 uninterrupted
vramorama run --vram 12.5G --owner dg-cuda-04-c1 --min-avail-commit-gib 32 --settle 120 --strict-fifo -- `
  python training/aleph_next/muon01/real_data_continuation.py `
  --execute --outer-watchdog-confirmed --phase restart_save `
  --arm muon --migration-policy zero `
  --isolated-parent-dir <SCRATCH_ISOLATED_PARENT_DIR> `
  --expected-parent-sha256 <TRUSTED_MANIFEST_SHA256> `
  --stage-index <ADMITTED_STAGE_INDEX_JSON> `
  --scratch-ckpt-root <SCRATCH_V2_ROOT> `
  --gpu-cap-gib 12.5 --host-reserve-gib 1.5 --wall-seconds 1200 `
  --out <SCRATCH_RECEIPTS>/phase_c1_save.jsonl

# C.2: Fresh process restore v2 -> Group 2 restored parity
vramorama run --vram 12.5G --owner dg-cuda-04-c2 --min-avail-commit-gib 32 --settle 120 --strict-fifo -- `
  python training/aleph_next/muon01/real_data_continuation.py `
  --execute --outer-watchdog-confirmed --phase restart_restore `
  --arm muon --isolated-parent-dir <SCRATCH_ISOLATED_PARENT_DIR> `
  --stage-index <ADMITTED_STAGE_INDEX_JSON> `
  --scratch-ckpt-root <SCRATCH_V2_ROOT> `
  --gpu-cap-gib 12.5 --host-reserve-gib 1.5 --wall-seconds 900 `
  --out <SCRATCH_RECEIPTS>/phase_c2_restore.jsonl
```

### Phase D — Bounded 1M-Position Pilot (`4` Groups = `1,048,576` Positions) + Frozen Dev Panel
Run only after Phase C review (`--phase pilot_1m --groups 4 --dev-panel <FROZEN_DEV_PANEL_JSON>`). Matched controls use the exact same `--stage-index`, `--isolated-parent-dir`, and `--dev-panel` with:
- `--arm adamw` (matched AdamW control; requires verified host commit fit or separately qualified hardware)
- `--arm muon --migration-policy zero` (primary hybrid Muon candidate)
- `--arm muon --migration-policy adamw_first_moment` (mapped-momentum challenger)

### Phase E — Separate Read-Only Floodgates / BPD / VPD Extraction
Attach `FloodgatesSpectralCollector` (`floodgates_hooks.py`) only in a separate read-only evaluation pass after Phase C/D parity is verified. Never register extraction hooks or steering interventions during the initial continuation run.
