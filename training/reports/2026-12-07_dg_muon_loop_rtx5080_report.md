# DG-MUON-LOOP & CUDA02 RTX 5080 Execution Report (2026-12-07)

**CUDA02 Full-Size Qualification (`width=2048`, `arm=muon`):** **`FULL_UPDATE_PASS`**
**DG-MUON-LOOP Width-1024 4-Arm Screening:** **PASS (all 4 arms x 3 full 128-microbatch groups, finite, exact ledger & digest match)**
**Full-Size 1B Placement Comparison:** `muon` **FULL_UPDATE_PASS**; `muon_core` **SMOKE PASS / 128-mb HOLD** (hit `1.5 GiB` host commit reserve); `muon_shell` & `adamw` **HOLD** (host commit reserve guard, preserved without lowering caps).
**Colab CU Spent:** `0.00 CU`. **Production Checkpoints Modified:** `None`.

## Source & Execution Pins

- **Repository:** `MoralityLabAI/DataGoblin`
- **Branch:** `research/aleph-2b-muon-tpu-plan-20261207` (PR [#310](https://github.com/MoralityLabAI/DataGoblin/pull/310))
- **Pinned runbook baseline:** `da2b908e12ddaf5f96c0ab0a5ffdd271dee181ca` (`training/aleph_next/muon01/LOOP_PLACEMENT.md`, `CUDA02.md`)
- **Hardware / Runtime:** `NVIDIA GeForce RTX 5080 Laptop GPU` (`sm_120`, `17.09 GB` VRAM, `15.69 GB` free), `PyTorch 2.11.0+cu128`, `20` host CPU threads.
- **Resource & Watchdog Controls:** Queued behind active GPU jobs via VRAMorama (`--vram 12.5G --after-quiet 60 --settle 15 --max-commit 92`), running inside a Windows Job Object with per-process wall watchdog, `--gpu-cap-gib 12.5`, `--host-reserve-gib 1.5`.
- **Lint & CPU Gates:** Fixed 5 Ruff findings (`I001`, `E501`, `RUF005`) across `run_cuda02.py`, `streamed_cuda.py`, and `test_optimizer_placement.py`. Verified `ruff check .` PASS (0 errors), `streamed_cuda.py` PASS, and `pytest -q training/aleph_next/muon01/test_optimizer_placement.py` 13/13 PASS.

## 1. CUDA02 Full-Size 1B Qualification (`width=2048`, `999,352,320` params)

| Run | Arm | MB | Outcome | Loss | Grad Norm | Fwd+Bwd (s) | Opt (s) | D2H / NS / Sync (s) | Group (s) | Throughput (`pos/s`) | Peak VRAM Alloc / Res (GB) | Peak RSS / Avail Commit (GiB) | Max Grad Copy (B) |
|---|---|---:|---|---:|---:|---:|---:|---|---:|---:|---|---|---:|
| `cuda02_muon_2048_smoke` | `muon` | 2 | **PASS** | `11.294130` | `5.385527` | `1.34` | `6.045` | `0.536 / 1.574 / 0.370` | `7.39` | `554.2` | `8.88 / 9.39` | `9.65 / 8.22` | `73,400,320` |
| `cuda02_muon_2048_1g` | `muon` | 128 | **FULL_UPDATE_PASS** | `11.300536` | `0.682452` | `89.23` | `5.563` | `0.508 / 1.545 / 0.378` | `94.80` | `2,765.3` | `8.88 / 9.39` | `9.65 / 8.64` | `73,400,320` |
| `w2048_muon_core_smoke` | `muon_core` | 2 | **PASS** | `11.294130` | `5.385354` | `1.48` | `6.747` | `0.721 / 1.339 / 0.377` | `8.23` | `497.4` | `8.88 / 9.39` | `10.55 / 2.58` | `73,400,320` |
| `w2048_muon_core_1g` | `muon_core` | 128 | **HOLD** (host commit) | — | — | — | — | — | — | — | — | `10.55 / 1.50` | — |
| `w2048_muon_shell_1g` | `muon_shell` | 128 | **HOLD** (host commit) | — | — | — | — | — | — | — | — | `11.68 / 0.36` | — |
| `w2048_adamw_1g` | `adamw` | 128 | **HOLD** (host commit) | — | — | — | — | — | — | — | — | `11.88 / 1.32` | — |

Verified 1B placement digests and exact FP32 optimizer state bytes (matched `optimizer_placement.py` meta ledger before allocation):
- `muon`: `8ddc948d6788f2e8f0c4653c38c01497f885dff3575f1fdc5bf95557b3f3ed2b`, `optimizer_bytes = 4,400,300,032`, `host_payload = 8,397,709,312`
- `muon_core`: `fa57e999152a3c8d210ee91cb3a7770703b57b472022be75a78599d6a6cc3f41`, `optimizer_bytes = 5,373,378,560`, `host_payload = 9,370,787,840`
- `muon_shell`: `a441b1903f2c01a63d2d2b531751a6cdacef66a1aaff4911c794a2d1f9637f33`, `optimizer_bytes = 7,021,740,032`, `host_payload = 11,019,149,312`
- `adamw`: `a43baed38c531cdf3dd4d44a2f118b50b73922fa8766b49498fed40d28c36139`, `optimizer_bytes = 7,994,818,560`, `host_payload = 11,992,227,840`

## 2. Width-1024 4-Arm Matched Comparison (`275,018,752` params, 3 x 128-mb groups = 786,432 positions/arm)

All four arms ran in separate fresh processes with identical seed (`137`), synthetic packed 2K inputs (`262,144` positions / `261,632` labels per group), LR (`2.5e-4`), Direct-A `R=2, S=1` schedule, and `12.5 GiB` VRAM / `1.5 GiB` host reserve caps. All arms matched step-1 pre-update loss (`11.300661`) and grad norm (`0.482213–0.482217`) and stayed finite across all 3 steps with identical peak VRAM (`3.73 GB` allocated / `4.05 GB` reserved).

| Arm | Assignment SHA-256 (prefix) | Verified Opt Bytes | Host Payload (B) | Peak RSS (GiB) | Step 1 -> 2 -> 3 Loss (synthetic) | Step 1 -> 2 -> 3 Grad Norm | Median Opt (s) | Median D2H / NS / Sync (s) | Median Group (s) | Median `pos/s` | Max Grad Copy (B) |
|---|---|---:|---:|---:|---|---|---:|---|---:|---:|---:|
| `adamw` | `1efcb7c67d92` | `2,200,150,016` | `3,300,225,024` | `4.60` | `11.3007 -> 10.8235 -> 10.5607` | `0.482 -> 0.423 -> 0.427` | `1.712` | `0.245 / 0.000 / 0.114` | `45.52` | `5,759.5` | `4,194,304` |
| `muon` | `ad9734767937` | `1,301,520,384` | `2,401,595,392` | `3.81` | `11.3007 -> 11.0739 -> 10.8758` | `0.482 -> 0.434 -> 0.383` | `9.202` | `0.742 / 1.505 / 0.638` | `70.06` | `3,741.6` | `18,350,080` |
| `muon_core` | `279c1017191f` | `1,544,790,016` | `2,644,865,024` | `4.03` | `11.3007 -> 10.9615 -> 10.7340` | `0.482 -> 0.377 -> 0.356` | `7.728` | `0.586 / 0.859 / 0.501` | `58.91` | `4,450.2` | `18,350,080` |
| `muon_shell` | `7b54169aa06a` | `1,956,880,384` | `3,056,955,392` | `4.42` | `11.3007 -> 10.8349 -> 10.5576` | `0.482 -> 0.411 -> 0.385` | `7.731` | `0.703 / 0.339 / 0.555` | `49.42` | `5,304.2` | `16,777,216` |

*Notes:*
- Laptop thermal/power throttling introduced run-to-run variance in both `fb_s` (`41.3–96.8 s`) and host CPU optimizer wall (`1.61–10.08 s`).
- `ns_roundtrip_seconds` scaled strictly monotonically with Muon matrix count (`0.000 s` for `adamw`, `0.339 s` for `muon_shell` [28 matrices], `0.859 s` for `muon_core` [70 matrices], `1.505 s` for `muon` [98 matrices]).
- Host RSS scaled strictly monotonically with verified `host_payload_bytes` (`3.81 < 4.03 < 4.42 < 4.60 GiB`).
- Synthetic random-token loss trajectories are **screening/stability checks only** and do not establish real-data convergence or select a production optimizer.

## 3. Matched Checkpoint Continuation Preparation

Prepared in `training/aleph_next/muon01/CONTINUATION_SPEC.md`:
- Defines `aleph.direct-a.hybrid-muon.v2` schema with explicit parent checkpoint hash, verified `optimizer_placement.py` digest, preserved `absolute_positions` token clock, separate `adamw_step` / `muon_step` counters, and explicit `zero` vs `adamw_first_moment` Muon momentum initialization lineage.
- Floodgates and BPD/VPD extraction remain deferred to a separate follow-up after checkpoint restart parity is qualified.
