# DG-CUDA-03 Execution Report (2026-12-08)

- **Workstream A (10-Group Sustained 1B Hybrid Muon Soak on RTX 5080):** **`LOCAL_SUSTAINED: HOLD`** (2 consecutive full 1B groups = `524,288` synthetic positions completed with flat `9.65 GiB` RSS and `8.88/9.39 GB` VRAM; stopped cleanly by the `1.5 GiB` host commit reserve guard at the start of Group 3 due to concurrent desktop Windows commit pressure — zero memory leak, zero GPU errors, zero reserve/pagefile changes, zero blind retries).
- **Workstream B (CPU Checkpoint Engineering — `v2` Hybrid Schema & `v1` Migration):** **`PASS`** (`23/23` muon01 CPU tests PASS, `ruff check .` 0 errors, `streamed_cuda.py` PASS).
- **Workstream C (Isolated Real-Data Continuation Handoff):** **`STAGED / HOLD`** (documented in `training/aleph_next/muon01/REAL_DATA_HANDOFF.md`; gated on a clean 10-group soak and separate human approval before touching any real checkpoint or admitted data).
- **Colab CU Spent:** `0.00 CU`. **Production Runner / Checkpoints Modified:** `None`.

## Source & Environment Pins

- **Repository / Branch:** `MoralityLabAI/DataGoblin` — `research/aleph-2b-muon-tpu-plan-20261207` (PR [#310](https://github.com/MoralityLabAI/DataGoblin/pull/310))
- **Pinned readiness review:** `b5a3503c4bf5f1034be9cda392d231231e349f7d` (`training/aleph_next/muon01/CUDA03_READINESS.md`)
- **Hardware / Runtime:** `NVIDIA GeForce RTX 5080 Laptop GPU` (`sm_120`, `17.09 GB` VRAM, `15.69 GB` free), `PyTorch 2.11.0+cu128`, `20` host CPU threads.
- **Resource Controls:** VRAMorama lease (`--vram 12.5G --settle 15 --max-commit 92`), `--gpu-cap-gib 12.5`, `--host-reserve-gib 1.5`, `--wall-seconds 2400`.

## Workstream A — Sustained RTX 5080 1B Hybrid Muon Soak (`width=2048`, `999,352,320` params)

Verified placement digest: `8ddc948d6788f2e8f0c4653c38c01497f885dff3575f1fdc5bf95557b3f3ed2b` (`optimizer_bytes = 4,400,300,032`, `host_payload = 8,397,709,312`, `max_single_gradient_copy_bytes = 73,400,320`).

| Group | Positions | Labels | Loss | Grad Norm | Fwd+Bwd (s) | Opt (s) | D2H / NS / Sync (s) | Group (s) | Throughput (`pos/s`) | Peak VRAM Alloc/Res (GB) | Host RSS (GiB) | Avail Commit (GiB) |
|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---:|---:|
| 1 | 262,144 | 261,632 | `11.300536` | `0.682454` | `86.51` | `7.998` | `0.691 / 1.806 / 0.448` | `94.50` | `2,774.0` | `8.88 / 9.39` | `9.65` | `3.96` |
| 2 | 262,144 | 261,632 | `10.802310` | `0.549086` | `97.19` | `9.183` | `0.749 / 1.975 / 0.916` | `106.38` | `2,464.3` | `8.88 / 9.39` | `9.65` | `1.59` |
| 3 | — | — | **HOLD** | — | — | — | — | — | — | `8.88 / 9.39` | `9.65` | `1.10` (`< 1.50` guard) |

### Thermal & Power Telemetry (42 samples, `0.2..215.5 s`, 5 s interval)

| Metric | Min | Median | Max |
|---|---:|---:|---:|
| GPU Temperature (`°C`) | `49.0` | `84.0` | `87.0` |
| Board Power (`W`) | `14.07` | `142.63` | `170.65` |
| VRAM Used (`MiB`) | `0.0` | `9,200.0` | `9,200.0` |
| GPU Utilization (`%`) | `0.0` | `98.0` | `99.0` |

**Diagnosis:** Process host RSS was flat across Groups 1–2 (`10,119,264 -> 10,120,080 KiB`, `+816 KiB` — zero leak) and VRAM was flat (`8.88 / 9.39 GB`, `6.24 GB` free). Because Windows WDDM backs the `9.39 GB` CUDA reservation with host commit (`~20.5 GiB` total commit for the 1B Muon process), running the 10-group soak requires `>= 26 GiB` free host commit at launch (no concurrent heavy desktop/browser/WSL commit pressure) to stay cleanly above the `1.5 GiB` reserve across all 10 groups. Group 2 showed an `11.2%` thermal slowdown (`2,774 -> 2,464 pos/s` at `84–87°C` / `142–171 W`) with zero GPU errors or resets.

## Workstream B — CPU Checkpoint Engineering (`v2` Hybrid Schema & `v1` Migration)

Implemented in `training/aleph_next/muon01/continuation_checkpoint.py` and verified by `training/aleph_next/muon01/test_continuation_checkpoint.py`:
- **`ContinuationHybridOptimizer`:** Preserves `streamed_cuda.py` synthetic probe untouched while adding explicit `global_step`, inherited `adamw_step` (used for AdamW bias correction), separate `muon_step`, `absolute_positions` token clock, non-unit `muon_lr_multiplier`, and explicit all-masked (`valid_labels == 0`) guard. Clocks advance only after complete update and weight sync; failed updates poison the instance.
- **Two-pass memory-bounded `v1` reader (`migrate_v1_to_hybrid_optimizer`):** Pass 1 validates parent manifest SHA-256, `v1` schema, identity, clocks, cursor, and every shard/state SHA-256 without mutating state. Pass 2 streams one shard at a time, re-verifying SHA-256 on the exact bytes loaded (TOCTOU-safe) with `weights_only=True`, validating FP32 dtypes, shapes, finite values, and nonnegative variance. Supports both `"zero"` and `"adamw_first_moment"` Muon initialization policies while preserving inherited AdamW `(m, v, adamw_step)` and keeping the parent directory + `LATEST.json` strictly immutable.
- **Atomic `v2` writer & verified reader (`save_v2_checkpoint`, `load_v2_checkpoint`):** Uses exact `optimizer_placement.py` site vocabulary (`core`, `input_shell`, `answer`, `output_shell`, `embedding_norm`) and `assignment_sha256`. Omits `v` from Muon shards, writes `.partial` + `fsync` + atomic rename + `LATEST_V2.json` retaining `>= 2` durable generations, and fails closed on wrong arm/digest, wrong site/algorithm, extra/missing/negative variance, bad parent hash, corrupted late shard, stale cursor, duplicate shard filename, path escape, and interrupted writes.

### Test & Lint Status
- `ruff check .`: **PASS** (0 errors)
- `pytest -q training/aleph_next/muon01/test_continuation_checkpoint.py training/aleph_next/muon01/test_optimizer_placement.py`: **23 passed** (`10` checkpoint/migration/corruption tests + `13` placement tests)
- `python training/aleph_next/muon01/streamed_cuda.py`: **PASS**
- `pytest -q tests/unit/test_aleph_continuation10b.py`: **6 passed** (note: prior full-repo Windows suite had 1 unrelated pre-existing Windows CRLF failure in `tests/unit/test_rlt_gym_pretrained_exit_ingest.py::test_cross_split_leakage_rejected`).

## Workstream C — Handoff

Staged in `training/aleph_next/muon01/REAL_DATA_HANDOFF.md`. No real production checkpoint was opened and no admitted data was consumed. Floodgates and BPD/VPD extraction remain separate follow-up workstreams.
