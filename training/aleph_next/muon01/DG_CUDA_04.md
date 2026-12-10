# DG-CUDA-04: Isolated Real-Data Aleph 1B Continuation Runbook (Native-Stream Repaired)

**Status:** DG-CUDA-04A native-stream integration repair COMPLETE and CPU-qualified (`ruff check .` PASS, all native-stream `PackedStream` / `StageMixedStream` / `Aleph` / `Floodgates` integration tests PASS). **Live execution requires separate human approval before accessing any canonical production checkpoint or training on admitted data.** Zero Colab CUs; zero production pointer promotions.

## Pinned Prerequisites

- **DG-CUDA-03B hardware & synthetic 1B `v2` qualification:** `35b3a9cfa317463d3c772016b502ec374e1c535c` (`LOCAL_SUSTAINED_CANDIDATE: PASS`, `LOCAL_CONTINUATION_V2: PASS`).
- **DG-CUDA-04A integration audit:** `c4ea866d2b4ad19baac60522a3f7edbe7ed59b08` (`CUDA04A_INTEGRATION_REVIEW.md`).
- **VRAMorama lease contract (`v0.16.1`):**
  ```powershell
  vramorama run --vram 12.5G --owner dg-cuda-04 --min-avail-commit-gib 32 --settle 120 --strict-fifo --wait 14400 -- <CMD>
  ```

## Native-Stream Integration Repairs Completed (DG-CUDA-04A)

- **Native corpus & replay (`real_data_continuation.py`):**
  - Uses actual `StageMixedStream(base, index_path, expected_index_sha256, stack, cursor=...)` inside `ExitStack`, `stream.cursor()`, `collect_stage_group(..., expected_digest, expected_labels)`, and native `tensors(pack, device, context)`.
  - Requires SHA-256-pinned detached `REPLAY.json`, `index.json`, `RECIPE.json`, `tokenizer`, and parent `manifest.json`.
  - Evaluates `compute_absolute_lr(cfg, meta["absolute_stop"])` at end-of-group (`absolute_stop`).
  - Explicitly distinguishes same-stage resume (`cursor.payload.index_sha256 == expected_index_sha256`) from verified stage transition (`--allow-stage-transition` requiring `stream.stage_start == parent_absolute_positions`).
  - Evaluates frozen dev panels via native `PackedStream(split="dev")` + `verify_lane_manifest(..., split="dev")` reporting per-lane and overall NLL; refuses `pilot_1m` without a frozen dev panel and bounds `--groups` to `1..4`.
- **Custody & RNG hardening (`real_data_continuation.py`):**
  - Restores full native Python/NumPy/Torch RNG payload via `restart.restore_rng(payload["host"])` and logs explicit CUDA seed migration when `payload["cuda"]` is absent.
  - Preserves complete historical `records` across checkpoints, rejects path aliasing/escapes/symlinks/duplicate filenames, and enforces RTX 5080 `sm_120`, BF16, VRAM cap, and host commit headroom before allocation.
- **Native read-only Floodgates observer (`floodgates_hooks.py`):**
  - `make_observed_native_loss_fn(net, collector)` observes every executed functional `_tpu_block_op` visit output across `schedule(2, 1)` (all 24 visits verified bit-exact vs uninstrumented native forward).
  - Replaces coordinate truncation with deterministic seeded Gaussian random projections (`centered_covariance = True`), adds `projection_fidelity(...)`, and separates `core_paired_token_cross_visit_cosine` from `core_mean_direction_cross_visit_cosine`.

## Execution Sequence (Pending Explicit Approval)

Replace all `<...>` placeholders with external paths outside the Git checkout. Never touch canonical `LATEST.json`.

### Phase A — Real Checkpoint Custody (Read-Only Verify + Isolated Scratch Copy)
```powershell
python training/aleph_next/muon01/real_data_continuation.py `
  --execute --outer-watchdog-confirmed --phase stage_parent `
  --source-parent-dir <CANONICAL_V1_CKPT_DIR> `
  --isolated-parent-dir <SCRATCH_ISOLATED_PARENT_DIR> `
  --expected-parent-sha256 <TRUSTED_PARENT_MANIFEST_SHA256> `
  --expected-recipe-sha256 <TRUSTED_RECIPE_SHA256> `
  --out <SCRATCH_RECEIPTS>/phase_a_custody.json
```

### Phase B — Disposable 2-Microbatch Prefix Smoke (`zero` Muon Init)
```powershell
vramorama run --vram 12.5G --owner dg-cuda-04-smoke --min-avail-commit-gib 32 --settle 120 --strict-fifo -- `
  python training/aleph_next/muon01/real_data_continuation.py `
  --execute --outer-watchdog-confirmed --phase smoke `
  --arm muon --migration-policy zero --allow-stage-transition `
  --isolated-parent-dir <SCRATCH_ISOLATED_PARENT_DIR> `
  --expected-parent-sha256 <TRUSTED_PARENT_MANIFEST_SHA256> `
  --expected-recipe-sha256 <TRUSTED_RECIPE_SHA256> `
  --stage-base <STAGE_BASE_DIR> --stage-index <STAGE_INDEX_JSON> --expected-index-sha256 <INDEX_SHA256> `
  --stage-replay <STAGE_REPLAY_JSON> --expected-replay-sha256 <REPLAY_SHA256> `
  --gpu-cap-gib 12.5 --host-reserve-gib 1.5 --wall-seconds 600 `
  --out <SCRATCH_RECEIPTS>/phase_b_smoke.jsonl
```

### Phase C — Full Admitted Group + Scratch `v2` Save & Fresh-Process Restart Parity
Run `--phase restart_save` (with `--scratch-ckpt-root <SCRATCH_V2_ROOT>`) followed by `--phase restart_restore` in a fresh process under the same VRAMorama lease, comparing `group2_uninterrupted` vs `group_restored` (`group_sha256`, `cursor_sha256`, `clocks`, `loss`, `grad_norm`).

### Phase D — Bounded 1M-Position Pilot (`--phase pilot_1m --groups 4`)
Requires frozen `--dev-base`, `--dev-index`, and `--expected-dev-index-sha256`. Matched controls (`--arm adamw`, `--arm muon --migration-policy zero`, `--arm muon --migration-policy adamw_first_moment`) share the exact same pinned stage index, replay, isolated parent, and dev panel.

### Phase E — Separate Read-Only Floodgates / BPD / VPD Extraction
Run `make_observed_native_loss_fn(net, collector)` only in an isolated evaluation pass after Phase C/D parity passes; never attach during continuation training.
