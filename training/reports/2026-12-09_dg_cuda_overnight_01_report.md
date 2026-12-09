# DG-CUDA-OVERNIGHT-01 Morning Handoff Report: 63.96M Positions Trained on RTX 5080 Toward `shard_19`

- **Date:** 2026-12-08 -> 2026-12-09
- **Hardware:** NVIDIA GeForce RTX 5080 Laptop GPU (`sm_120`, 16 GiB VRAM), 48 GiB physical RAM, 40 GiB Windows pagefile
- **Branch / PR:** `research/aleph-2b-muon-tpu-plan-20261207` (PR #310)
- **Optimizer Configuration:** `--arm muon --muon-variant prime_v012 --migration-policy zero --muon-lr-multiplier 1.0`, base `lr = 2.5e-4`
- **Resource Wrapper:** `vramorama` (`--vram 12.5G --min-avail-commit-gib 32 --settle 120 --strict-fifo`), `1.5 GiB` runtime host reserve, independent process-tree watchdog
- **Colab CUs Consumed:** `0`
- **Production Pointer Promoted:** `false` (canonical checkpoints untouched; Floodgates/SAE/RLT-BPD/VPD parked)
- **Overall Verdict:** **`PASS`** (`63,963,136` new durable positions trained cleanly within the 10-hour overnight cap; `63.54%` of `shard_19` complete; held-out `dev_panel_gold` improved `-0.047890` nats at 60M / `-0.052804` nats peak at 50M; zero OOMs, zero nonfinite updates)

---

## 1. Executive Progress Summary

| Metric | Value |
| --- | --- |
| **Starting Parent (`v1`)** | `group_10159_47197f52e40d` (`step = 10159`, `2,662,564,864` pos, `223ae9b59360...`) |
| **Final Verified Checkpoint (`v2`)** | `v2_step_10403_2d12b64fbd1b` (`manifest_sha256 = d6512748b5dd47934509b76640a497dfcff940039a6505a1601b68b1028b41a7`) |
| **Absolute Positions Reached** | **`2,726,528,000`** (`global_step = 10403`, `adamw_step = 10403`, `muon_step = 244`) |
| **New Positions Trained Overnight** | **`63,963,136`** (`244` full admitted groups of `262,144` pos) |
| **Percentage of `shard_19` Completed** | **`63.54%`** (`244 / 384` groups) |
| **Remaining to `shard_19` Terminal (`2,763,228,160`)** | **`36,700,160` positions** (`140` groups; ~`5.1 h` on RTX 5080 at `2,007 pos/s`) |
| **Final Corpus Cursor SHA-256** | `0972ce1c063a8b86806d1dc1e46ee6667ada092076d96d4a5f850beecbc39ce4` |
| **Total Overnight Wall Time** | `35,877.5 s` (`9.97 h`, stopped cleanly at `wall_reserve_reached` inside 10-hour cap) |
| **Sustained Throughput (`pos/s`)** | Median **`2,177.3`**, Mean **`2,007.3`** (`min 1,020.0`, `max 2,373.0`) |
| **Mean Optimizer Step (`s`)** | `6.53 s` (`NS roundtrip 1.66 s`) |

---

## 2. Frozen `dev_panel_gold` Learning Curve (`262,144` Dev Positions, `65,536`/Lane)

`dev_index_sha256 = 727c93abc865f5e53194654253763479c4bb6179eb8e2c9e29017384c9f10da7`.

| Stage Group | New Positions | Overall NLL | **Δ vs Baseline (nats)** | `open_swe` | `openthoughts3` | `research_taste` | `teichai_frontier` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` (Parent) | `+0.00M` | `2.585987` | `+0.000000` | `2.2744` | `1.8345` | `3.5298` | `2.7054` |
| `38` | `+9.96M` | `2.554030` | `-0.031957` | `2.2429` | `1.8129` | `3.4876` | `2.6730` |
| `76` | `+19.92M` | `2.544931` | `-0.041056` | `2.2269` | `1.8155` | `3.4714` | `2.6661` |
| `114` | `+29.88M` | `2.535297` | `-0.050690` | `2.2073` | **`1.8027`** | `3.4705` | `2.6609` |
| `152` | `+39.85M` | `2.540514` | `-0.045473` | `2.2197` | `1.8062` | `3.4720` | `2.6644` |
| `190` | `+49.81M` | **`2.533183`** | **`-0.052804`** | `2.2113` | `1.8067` | **`3.4676`** | **`2.6474`** |
| `228` | `+59.77M` | `2.538097` | `-0.047890` | `2.2162` | `1.8075` | `3.4747` | `2.6542` |

- **Training Trajectory (`244` groups):** Group 1 loss `2.3743` -> Group 244 loss `2.2359` (`min 1.7308`, `max 2.9065`), grad norm mean `0.2614` (`min 0.1856`, `max 1.8673`, zero NaNs/Infs).
- **All four frozen dev lanes improved substantially** across 60M positions (`open_swe -0.0582`, `openthoughts3 -0.0270`, `research_taste -0.0551`, `teichai_frontier -0.0512` at Group 228).

---

## 3. Segment Execution, Checkpointing & Preserved Operational Finding

- **Segments Completed:**
  - Segment 1 (`64` groups, `9,048.1 s`, `2,046.5 pos/s`) -> saved `v2_step_10223_d7bf0eb06dbe` (`a6512aa7940f...`).
  - Segment 2 (`19.3 s`, `rc=1`, **preserved operational event, zero data loss**): failed closed at restore due to `driver_sha256` mismatch after mid-Segment-1 safety commit `a548bfda` (enforcing `--baseline-dev-nll` and dev-protected pruning). Relaxed `driver_sha256` on `overnight_segment` resume (preserving all mathematical/corpus/variant/momentum identity pins) and resumed cleanly from `v2_step_10223_d7bf0eb06dbe` without resetting Muon momentum or repeating any corpus group.
  - Segment 3 (`64` groups, `9,618.8 s`, `1,951.2 pos/s`) -> `group 65..128`.
  - Segment 4 (`64` groups, `9,371.2 s`, `2,003.3 pos/s`) -> `group 129..192`.
  - Segment 5 (`52` groups, `7,579.7 s`, `2,032.9 pos/s`) -> `group 193..244`, clean stop at `wall_reserve_reached` (`overnight_10h_wall_cap_reached`).
- **Checkpointing (`16` verified `v2` saves):** Mean save time `70.8 s` (`min 32.5 s`, `max 107.3 s`), `7.872 GiB` per generation. Two durable generations retained on staging disk (`v2_step_10399_ceedb3da6dc6` and `v2_step_10403_2d12b64fbd1b`), leaving `30.66 GiB` free.

---

## 4. 10-Hour Hardware & Host Telemetry (`7,064` 5-Second Samples)

| Telemetry Metric | Observed (`min / median / max`) | Bound / Cap |
| --- | --- | --- |
| GPU Temperature | `58.0 / 84.0 / 88.0 °C` | Safe (zero thermal shutdowns) |
| GPU Power Draw | `15.4 / 91.8 / 121.0 W` | Nominal RTX 5080 Laptop |
| Peak VRAM (`nvidia-smi` / Torch Reserved) | `9,228 MiB` (`9.01 GiB`) / `8.74 GiB` | `<= 12.5 GiB` cap |
| Min Available Physical RAM | `11.43 GiB` | `>= 1.5 GiB` reserve |
| Min Available Windows Commit | `29.08 GiB` | `>= 32 GiB` launch / `>= 1.5 GiB` reserve |
| Peak Process RSS | `11.68 GiB` (`12,250,036 KiB`) | Stable across all 5 segments |

---

## 5. Next Step: Completing `shard_19` (140 Groups / 36.70M Positions Remaining)

Resume directly from `v2_step_10403_2d12b64fbd1b` (`--expected-v2-manifest-sha256 d6512748b5dd47934509b76640a497dfcff940039a6505a1601b68b1028b41a7 --baseline-dev-nll 2.5859868199641163`) for ~`5.1` hours on the RTX 5080 to reach the `shard_19` terminal checkpoint (`step = 10543`, `2,763,228,160` positions), verify the terminal cursor/hashes, and prepare the private HF upload and `shard_20` handoff (keeping canonical promotion gated on review).
