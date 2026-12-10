# DG-CUDA-03B Qualification Report: Windows Commit, 10-Group Sustained 1B Soak, and Full-Size 1B v2 Restart Parity (2026-12-08)

- **Phase A (Host Diagnostics & Approved Pagefile Expansion):** **PASS** (`C:\pagefile.sys` expanded to `40,960 MiB`, raising total commit from `67.71 -> 87.12 GiB` and available commit to `67.22 GiB`; `PeakUsage = 162 MiB`, virtually zero swap).
- **Phase B (VRAMorama `--min-avail-commit-gib` Gate):** **PASS** (`138/138` Rust unit tests PASS; live CLI reject at `29.66 < 32.00 GiB` and admit at `>= 32.00 GiB` verified; existing workloads unaffected when omitted).
- **Phase C (10 Consecutive Full-Size Aleph 1B Hybrid Muon Groups = `2,621,440` Synthetic Positions):** **`LOCAL_SUSTAINED_CANDIDATE: PASS`** (10/10 finite, flat `9.65 GiB` RSS, flat `8.88/9.39 GB` VRAM, `p50 = 2,193.4 pos/s`, `min_avail_commit = 33.69 GiB`).
- **Phase D (Full-Size 1B Synthetic `v2` Save, Fresh-Process Restore & Next-Group Parity):** **`LOCAL_CONTINUATION_V2: PASS`** (save `23.48s` / `8.398 GB`, restore `21.05s`, exact 16-digit next-group loss match `11.3033807982204`, `grad_norm` `rel_diff = 1.95e-5`).
- **Colab CU Spent:** `0.00 CU`. **Production Checkpoints / Token Ledger Modified:** `None`. **Floodgates / BPD / VPD:** Deferred to separate follow-up.

## Source & Environment Pins

- **Repository / Branch:** `MoralityLabAI/DataGoblin` — `research/aleph-2b-muon-tpu-plan-20261207` (PR [#310](https://github.com/MoralityLabAI/DataGoblin/pull/310))
- **Pinned baseline commit:** `f5e3fc5d7f1089daa1eda86ce93898c814851a1a`
- **Hardware / Runtime:** `NVIDIA GeForce RTX 5080 Laptop GPU` (`sm_120`, `17.09 GB` VRAM), `PyTorch 2.11.0+cu128`, `47.12 GiB` physical RAM, `87.12 GiB` total commit (`40 GiB` `C:\pagefile.sys`).
- **VRAMorama Lease (`v0.16.1`):** `--vram 12.5G --owner dg-cuda-03b --min-avail-commit-gib 32 --settle 120 --strict-fifo` (exclusive GPU admission, Windows Job Object process-tree watchdog).

## Phase A — Host Commit, WDDM, and Cooling Findings

- **Before expansion:** `47.12 GiB` RAM + `20.59 GiB` auto pagefile = `67.71 GiB` commit limit (`29.66 GiB` available, `2.34 GiB` below the `32 GiB` launch gate).
- **Incremental commit of Aleph 1B hybrid `muon`:** `~20.50 GiB` (`9.65 GiB` host RSS + `~10.85 GiB` Windows WDDM CUDA reservation/runtime backing).
- **After approved expansion (`C:\pagefile.sys` `40,960–49,152 MiB` + reboot):** `87.12 GiB` commit limit, `67.22 GiB` available commit, `28.88 GiB` free physical RAM. During the entire 27-minute Phase C + D run, `C:\pagefile.sys` peaked at only `162 MiB` (`0.4%`), confirming zero swap thrashing.
- **Cooling / Power Profile:** Windows plan `Balanced` (only scheme); RTX 5080 enforced limit `150.00 W` (`80.00 W` default), `T.Limit 87°C`.

## Phase B — VRAMorama `--min-avail-commit-gib` Implementation

- Added `avail_commit_gate(used_mib, limit_mib, min_avail_mib)` in `src/doctor.rs`, `blockers_with_min_commit(...)` in `src/admit.rs`, `min_avail_commit_mib: u64` (default `0`) in `src/run.rs`, and `--min-avail-commit-gib <GIB>` CLI flag in `src/main.rs`.
- Verified `cargo test`: **138/138 PASS** (including `min_available_commit_threshold_admits_and_rejects_alongside_pct_gate`).
- Verified release binary live: `--min-avail-commit-gib 32` cleanly blocked at `29.66 GiB < 32.00 GiB` (`exit 2`), `--min-avail-commit-gib 1` admitted (`exit 0`), and `dg-cuda-03b` admitted cleanly after post-reboot expansion + `120 s` settle.

## Phase C — 10-Group Sustained Aleph 1B Hybrid Muon Soak (`2,621,440` Synthetic Positions)

Verified placement digest: `8ddc948d6788f2e8f0c4653c38c01497f885dff3575f1fdc5bf95557b3f3ed2b` (`999,352,320` params, `optimizer_bytes = 4,400,300,032`, `max_single_gradient_copy_bytes = 73,400,320`).

| Group | Loss | Grad Norm | Fwd+Bwd (s) | Opt (s) | D2H / NS / Sync (s) | Group (s) | `pos/s` | VRAM Peak (GB) | Host RSS (GiB) | Avail Phys (GiB) | Avail Commit (GiB) |
|---:|---:|---:|---:|---:|---|---:|---:|---|---:|---:|---:|
| 1 | `11.300536` | `0.682451` | `112.73` | `6.299` | `0.519 / 1.795 / 0.382` | `119.05` | `2,202.0` | `8.88 / 9.39` | `9.65` | `12.90` | `36.27` |
| 2 | `10.802319` | `0.549079` | `112.80` | `7.010` | `0.558 / 1.857 / 0.466` | `119.81` | `2,188.0` | `8.88 / 9.39` | `9.65` | `11.02` | `35.15` |
| 3 | `10.410976` | `0.487121` | `114.75` | `8.119` | `0.588 / 1.927 / 0.475` | `122.88` | `2,133.4` | `8.88 / 9.39` | `9.65` | `10.88` | `35.10` |
| 4 | `10.075818` | `0.468296` | `239.47` | `11.149` | `1.147 / 3.471 / 0.496` | `250.62` | `1,046.0` | `8.88 / 9.39` | `9.65` | `10.54` | `34.81` |
| 5 | `9.766173` | `0.452986` | `111.53` | `7.690` | `0.541 / 2.714 / 0.501` | `119.22` | `2,198.8` | `8.88 / 9.39` | `9.65` | `12.72` | `34.62` |
| 6 | `9.471510` | `0.435749` | `112.69` | `8.026` | `0.558 / 2.727 / 0.440` | `120.72` | `2,171.5` | `8.88 / 9.39` | `9.65` | `11.80` | `33.69` |
| 7 | `9.187333` | `0.419280` | `291.48` | `9.872` | `1.264 / 3.220 / 0.422` | `301.36` | `869.9` | `8.88 / 9.39` | `9.65` | `12.71` | `33.95` |
| 8 | `8.910344` | `0.407237` | `107.47` | `6.877` | `0.505 / 2.477 / 0.476` | `114.34` | `2,292.6` | `8.88 / 9.39` | `9.65` | `14.02` | `34.71` |
| 9 | `8.637855` | `0.410436` | `108.94` | `7.160` | `0.517 / 2.664 / 0.398` | `116.11` | `2,257.7` | `8.88 / 9.39` | `9.65` | `14.22` | `34.97` |
| 10 | `8.370026` | `0.521632` | `107.45` | `7.078` | `0.519 / 2.555 / 0.394` | `114.53` | `2,288.8` | `8.88 / 9.39` | `9.65` | `18.72` | `39.63` |

- **Sustained Summary:** `2,621,440` synthetic positions, **`p50 = 2,193.4 pos/s`**, `mean = 1,964.9 pos/s`, `p50_opt = 7.425 s`, `min_avail_commit = 33.69 GiB`, `min_avail_phys = 10.54 GiB`, zero RSS growth (`9.65 GiB` flat across all 10 groups).
- **Thermal & Power Telemetry (321 samples over `1,627 s`):**
  - GPU Temp: `59.0–86.0°C` (`p50 = 79.0°C`) — stabilized cleanly below `87°C` T.Limit.
  - Board Power: `15.9–109.1 W` (`p50 = 88.9 W`); GPU Util: `p50 = 98%`, `max = 100%`; Mem Clock: `p50 = 9,001 MHz` (`max = 11,001 MHz`); VRAM Used: `p50 = 9,200 MiB` (`max = 9,423 MiB`).
  - Transient OEM power-limit dips occurred on G04 (`1,046 pos/s`) and G07 (`870 pos/s`), recovering immediately to `2,258–2,293 pos/s` on G08–G10 with zero GPU errors or resets.

## Phase D — Full-Size 1B Synthetic `v2` Checkpoint Save, Restore & Parity

Executed via `training/aleph_next/muon01/qualify_v2_1b_restart.py` (`width=2048`, `999,352,320` params, `arm=muon`, inherited `global_step=383, adamw_step=383, muon_step=0, absolute_positions=100,000,000`):

| Metric | Phase D.1 (Save + Uninterrupted G2) | Phase D.2 (Fresh Restore + Restored G2) | Agreement |
|---|---|---|---|
| Save / Restore wall (s) | `23.484 s` (save) | `21.047 s` (two-pass verified restore) | — |
| Disk payload (`v2` 128 shards + manifest) | `8,397,986,540 B` (`8.398 GB`) | Verified SHA-256 `0835e9e0...` | Exact |
| Peak host RSS (GiB) | `9.65` (`+2.2 MiB` save overhead) | `11.50` (`+1.85 GiB` peak restore scratch) | Bounded |
| Avail commit after step (GiB) | `37.37` (save) / `36.96` (G2) | `40.78` (restore) / `35.89` (G2) | `>> 1.5 GiB` |
| Restored clocks | `384 / 384 / 1 / 100,008,192` | `384 / 384 / 1 / 100,008,192` | Exact |
| Group 2 loss | `11.3033807982204` | `11.3033807982204` | **Exact (16 digits)** |
| Group 2 grad norm | `3.6882717609405518` | `3.6883435249328613` | `1.95e-5` rel diff |

## Review of `REAL_DATA_HANDOFF.md` & Remaining Blockers

Both local hardware and `v2` checkpoint gates now **PASS**. Remaining items before launching the isolated real-data continuation pilot (no real checkpoint or admitted data accessed yet):
1. **Explicit human approval** to perform read-only inspection and local scratch copy of the latest immutable `v1` production checkpoint (`~11.99 GB`) + admitted shard release.
2. **Disk space verification:** Ensure `>= 32 GB` free on the target scratch drive (`C:` currently has `~68 GB` free, `D:` has `~85 GB` free — sufficient for 1 immutable `v1` parent `11.99 GB` + 2 `v2` generations `16.80 GB` + staging).
3. **Driver hygiene (recommended, non-blocking):** `vramorama doctor` notes NVIDIA driver `577.05` is 492 days old; updating before a multi-hour real-data run reduces TDR reset risk.

## Test & Lint Verification

- `ruff check .`: **PASS** (0 errors)
- `pytest -q training/aleph_next/muon01/test_continuation_checkpoint.py training/aleph_next/muon01/test_optimizer_placement.py`: **23 passed**
- `python training/aleph_next/muon01/streamed_cuda.py`: **PASS**
- `cargo test` (VRAMorama): **138 passed, 0 failed**
- Note: full Windows `pytest` suite retains 1 pre-existing unrelated Windows CRLF failure in `tests/unit/test_rlt_gym_pretrained_exit_ingest.py::test_cross_split_leakage_rejected`.
