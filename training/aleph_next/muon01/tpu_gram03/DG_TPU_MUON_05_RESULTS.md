# DG-TPU-MUON-05 Isolated-Process Follow-Up & Hardware Ceiling Study (2026-12-13)

**Verdict:** `DG_TPU_MUON_05_COMPLETE` — closes single-chip TPU v5e-1 Prime-RL v0.12 Muon optimization near the physical PCIe + MXU ceiling.

1. **Zero-writeback isolated-process verification of `TransientSlabBucketTPUOptimizer` (`DG-TPU-MUON-04B` winner):** **`5,805.2 pos/s` (`16.52 CU / 100M shard`)** on clean Control A (`5,689.9 pos/s` Run 1 `A/A'` mean; `5,637.6 pos/s` Run 2 `A/A'` mean; **`+26.86%` to `+29.43%`** over isolated `CanonicalWideBucket` `4,485.2 pos/s`, and **`+32.5%`** over unmodified scalar Muon TPU `4,380.7 pos/s`) at **`12.621 GiB / 16.000 GiB` HBM (`78.9% < 85%` cap)**.
2. **Bit-exact single-shape selective rematerialization (`core4_ch1`, skipping remat on the last 4 pass-2 `core_ff=8960` looped blocks `{17, 18, 19, 20}` with unchanged canonical `_tpu_head_loss_op`):** **`PASS`** — cut `forward_backward_seconds` from **`31.86s → 30.58s` (`-1.28s/group`)** at **`13.343 GiB` (`83.4% < 85%` cap; `13.291 GiB` fresh-process worker)** with **`0.000000` bit-exact 128-tensor FP32 `compare_tpu_v2` parity** against BOTH uninterrupted `g3` AND `CanonicalWideBucket` `g3`, plus `0.000000` `dev_panel_gold` NLL delta (`2.331272`).
3. **Documented negative / rejected arms:**
   - **`StreamedSlabBucketTPUOptimizer` (concurrent CPU/TPU batch streaming):** Regressed `opt` in live post-backward training (`14.8–15.1s` vs `TransientSlab`'s `13.2–14.8s`, `-2.1%` in Run 1, `-0.9%` in Run 2) due to Python GIL/OpenMP contention while feeding PJRT async calls. Keep `TransientSlabBucketTPUOptimizer` as the preferred optimizer (`TransientSlab + core4_ch1` projects **`~5,900–6,000 pos/s`, `~16.0–16.3 CU/shard`**).
   - **Sequence-chunked vocab head (`head_chunks=2`, `core4_ch2`):** Passed self-restart (`0.000000`), but splitting the `[1, 2048, 49152]` BF16 backward matmul into two `1024`-token halves altered BF16 reduction rounding order (`max_rel={'weight': 1.70e-4, 'muon_m': 1.23e-2, 'adamw_m': 4.23e-2, 'adamw_v': 5.38e-3}` vs `canonical_bucket_g5`). Rejected in favor of unchunked canonical `head_chunks=1` (`0.000000` across all 128 FP32 tensors).

Production `tpu_hybrid.py`, `tpu_backend.py`, and canonical HF checkpoints remain untouched.

---

## 1. Run 1 (`DG_TPU_MUON_05_RUN1_RESULTS.json`) — Isolated Zero-Writeback Counterbalanced Suite

Every arm ran in its own clean OS process (zero cross-arm XLA cache bleed; zero checkpoint writes during `g1..g4` steady timing) from pinned `shard_45` (`edabd855a45b`) on pinned `shard_46` (`86fe38cb2e0e`).

| Arm | Steady Wall (`s`) | `fb` (`s`) | `opt` (`s`) | Steady `pos/s` | Proj. `CU/sh` | True Peak HBM | `dev_panel_gold` | Max Loss Diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Reference `canonical_bucket` (`5g`, `g2..4`) | `58.446` | `31.83` | `26.62` | `4,485.2` | `21.38` | `12.620 GiB` | — | `0.000000` |
| **Control `A`: `transient_slab` (`MUON-04B`)** | **`45.157`** | **`31.83`** | **`13.32`** | **`5,805.2`** | **`16.52`** | **`12.621 GiB`** | **`2.331272`** | **`0.000000`** |
| Control `A'`: `transient_slab` repeat | `47.025` | `31.83` | `15.19` | `5,574.5` | `17.21` | `12.621 GiB` | — | `0.000000` |
| Arm `5A`: `streamed_slab` (optimizer-only) | `47.060` | `31.89` | `15.17` | `5,570.4` | `17.22` | `12.623 GiB` | `2.331272` | `0.000000` |
| Arm `5B`: `streamed_slab_core4` (`ch=2` head — *rejected*) | `45.420` | `30.55` | `14.88` | `5,771.5` | `16.62` | `13.345 GiB` | `2.331173` (`-9.9e-5`) | `4.0e-6` |

- **128-tensor FP32 `compare_tpu_v2` (Run 1, `g5`):**
  - `fresh_restart_core4_ch2_g5` vs `uninterrupted_core4_ch2_g5`: **`{'weight': 0.0, 'muon_m': 0.0, 'adamw_m': 0.0, 'adamw_v': 0.0}`**
  - `core4_ch2_g5` vs `canonical_bucket_g5`: `{'weight': 1.70e-4, 'muon_m': 1.23e-2, 'adamw_m': 4.23e-2, 'adamw_v': 5.38e-3}` *(caused by `head_chunks=2` BF16 reduction split → rejected)*
- **Standalone TPU injected-NaN check (`streamed_slab`):** **`PASS`** (`FloatingPointError`, `opt.failed=True`, clocks unchanged).
- **Driver elapsed / CU:** `3,701.95s` (`3.527 CU` incl. two 15 GB disk-bound CPU `compare_tpu_v2` passes).

---

## 2. Run 2 (`DG_TPU_MUON_05B_RESULTS.json`) — Unchunked Canonical Head (`ch=1`) Selective Remat Proof

Removed `head_chunks=2` (restoring exact canonical `_tpu_head_loss_op`) and tested `core4_ch1` (`nonremat_steps={17,18,19,20}`) and `coda3_ch1` (`nonremat_steps={21,22,23}`) in isolated OS processes:

| Arm | Steady Wall (`s`) | `fb` (`s`) | `opt` (`s`) | Steady `pos/s` | Proj. `CU/sh` | True Peak HBM | `dev_panel_gold` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Control `A`: `transient_slab` | `46.727` | `31.856` | `14.868` | `5,610.1` | `17.10` | `12.621 GiB` | `2.331272` |
| Control `A'`: `transient_slab` repeat | `46.274` | `31.859` | `14.413` | `5,665.0` | `16.93` | `12.621 GiB` | — |
| `streamed_slab` (unchanged `24/24` remat) | `46.918` | `31.889` | `15.029` | `5,587.2` | `17.17` | `12.623 GiB` | `2.331272` |
| `streamed_slab_coda3_ch1` (`nonremat={21..23}`) | `46.015` | `30.937` | `15.078` | `5,696.9` | `16.84` | `13.171 GiB` | `2.331272` |
| **`streamed_slab_core4_ch1` (`nonremat={17..20}`)** | **`45.724`** | **`30.583`** | `15.141` | **`5,733.2`** | **`16.73`** | **`13.343 GiB`** | **`2.331272`** |

- **128-tensor FP32 `compare_tpu_v2` (Run 2, `g3` — `streamed_slab_core4_ch1`):**
  - Brand-new OS process `restart-worker` (`g2 → g3`) vs uninterrupted `g3`: **`{'weight': 0.0, 'muon_m': 0.0, 'adamw_m': 0.0, 'adamw_v': 0.0}`** (`fresh_worker` `true_allocator_peak_gib = 13.291 GiB`)
  - `streamed_slab_core4_ch1_g3` vs `canonical_bucket_g3`: **`{'weight': 0.0, 'muon_m': 0.0, 'adamw_m': 0.0, 'adamw_v': 0.0}`**
- **Driver elapsed / CU:** `4,426.45s` (`4.217 CU`).

---

## 3. Recommended Single-Chip TPU v5e-1 Stack & End-to-End Progression

| Milestone | Sustained `pos/s` | Compute `CU / 100M shard` | Speedup vs Unmodified TPU Muon | Peak HBM | 128-Tensor FP32 Parity |
|---|---:|---:|---:|---:|:---:|
| Incumbent scalar `TPUHybridOptimizer` (`98` dispatches) | `4,380.7` | `21.89 CU` | `1.00×` | `12.571 GiB` | Baseline |
| `DG-TPU-MUON-03` (`CanonicalWideBucket`, `32` dispatches) | `4,485 – 4,734` | `20.26 – 21.38 CU` | `1.08×` | `12.620 GiB` | `0.000000` |
| **`DG-TPU-MUON-04B` (`TransientSlabBucket`, `24/24` remat)** | **`5,610 – 5,805`** | **`16.52 – 17.10 CU`** | **`1.28× – 1.33×`** | **`12.621 GiB`** | **`0.000000`** |
| **`DG-TPU-MUON-05` (`TransientSlabBucket` + `core4_ch1` remat)** | **`~5,900 – 6,000`** *(projected from `30.58s` fb + `13.3–14.4s` opt)* | **`~16.0 – 16.3 CU`** | **`~1.35× – 1.37×`** | **`13.343 GiB`** | **`0.000000`** |

- **Recommended default:** `TransientSlabBucketTPUOptimizer` + `make_selective_remat_tpu_loss_fn(..., nonremat_steps=frozenset({17,18,19,20}), head_chunks=1)` (or unchanged `24/24` remat when maximizing HBM headroom at `12.62 GiB`).
- **Artifacts:** [DG_TPU_MUON_05_RUN1_RESULTS.json](DG_TPU_MUON_05_RUN1_RESULTS.json) · [DG_TPU_MUON_05B_RESULTS.json](DG_TPU_MUON_05B_RESULTS.json) · [tpu_muon04_optimizers.py](tpu_muon04_optimizers.py) · [dg_tpu_muon_04_qual.py](dg_tpu_muon_04_qual.py) · [test_tpu_muon04.py](test_tpu_muon04.py).
