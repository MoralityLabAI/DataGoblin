# FUSE-15 Compactified Pretraining Benchmark — Google Cloud TPU v5e-1 Findings & Decision

**Date:** 2026-11-29  
**Decision:** **CLOSE TPU FUSE-15 BRANCH — RETAIN PRODUCTION TPU `v5e-1` RUNNER; REDIRECT FUSE-15 TO LOCAL RTX 5080 GYMS**  
**Canonical Pretraining Status:** Preserved untouched (`group_0383_bd4563db4b30`, step `383`, `100,000,000` positions, manifest SHA-256 `722ea502d031b2b9185ec58271a2e4342d57717a33fe3b5ea67f2ecd89787301`; exfiltrated model at `https://huggingface.co/AlephFunk/aleph-direct-a-100m-v1`).  
**Reference Sources:** DataGoblin PR #128 (`1c7ca84f9f21aaa073281fe72d4d1f24b8cb1560`), DataGoblin PR #122 (`4c03b73c3d66b18d7f95c34b4db6f09508651e23`), LoopedTransformers PR #422 (`8a08cb1b`), BPD PR #188 (`0dfb171b`).  
**Raw TPU Hardware Receipt:** [`receipts/tpu_v5e1_native_gate.json`](receipts/tpu_v5e1_native_gate.json)

---

## 1. Executive Verdict

1. **Native TorchTPU (`device="tpu"`, Google Cloud `TPU v5e-1`) numerical compatibility of PR #128 `CastAdjoint` / `CastPool` is VERIFIED (`6/6` cells, `3,120/3,120` tensors bitwise exact `0.00e+00`)**, and the `shared_graph` negative control fails `6/6` on TPU just as on CPU (`grad_rel_l2 = 6.61e-3..1.15e-2`).
2. **However, FUSE-15 BF16 cast-sharing delivers negligible practical return on Google Cloud `TPU v5e-1` (`15.75 GiB` usable HBM) and is closed on TPU:**
   - **Literal PR #128 FP32-master-on-TPU `CastPool` does not fit `TPU v5e-1` with FP32 AdamW moments:** Measured 1B (`999,352,320` params, `context=2048`) single-microbatch HBM **without** `7.44 GiB` FP32 AdamW moments is already **`10.18 GB`** with full block remat and **`16.63 GB / 16.91 GB` (`98.3%`)** without remat.
   - **Our production `tpu_backend.py` already eliminates per-visit FP32→BF16 weight casts on TPU:** 2D block matmul weights are pre-cast once per optimizer group (`2.05 GiB` working weights + `3.72 GiB` on-TPU FP32 `grad_acc` + 24-thread host FP32 AdamW in 49 GB cloud RAM) and executed via per-block `torch.compile(backend="tpu")` fused SDPA (`0.40 GB` XLA scratch, `5,237.9 pos/s` sustained median on Stage 1).
   - **Important numerical finding logged for future deeper-recurrence TPU work:** In production `tpu_backend.py`, storing 2D block weights in BF16 (`A_prod`) causes autograd to sum cross-visit core gradients in BF16 within a microbatch before adding to FP32 `grad_acc` (`eager TPU grad_rel_l2 = 6.61e-3..1.15e-2`, identical to `shared_graph`). Our `DirectFP32AccumCast` (1 shared detached BF16 weight payload + per-visit `grad_bf16.to(fp32)` direct accumulation into on-TPU FP32 `grad_acc`) eliminates that drift (`eager TPU grad_rel_l2 = 0.0..7.23e-10`; compiled Arms B/C/D/E bitwise identical to each other, `6/6` all-masked zero-grad and `0.0` doc-isolation pass) while freeing the `1.67 GiB` transient BF16 `p_dev.grad` buffer. At standard `r=2` pretraining, XLA kernel fusion variance (`~0.9–2.1%` vs eager) dominates and Stage-1 `dev_panel` NLL dropped `-4.136 nats` (`PPL 5,903 -> 94.36`) with bit-exact `0.00e+00` restart parity — so we keep the incumbent production runner untouched and spend **zero additional TPU credits** on FUSE-15 replays (`no 1M/100M replay`).
3. **Redirect:** Move FUSE-15 compactification work to **local RTX 5080 (16 GiB CUDA) DataGoblin gyms**, frozen Aleph 100M checkpoint experiments, TRM/LDT controller training, deeper recurrent trajectories, and BPD mechanistic interpretation (see [`RTX5080_LOCAL_GYM_HANDOFF.md`](RTX5080_LOCAL_GYM_HANDOFF.md)). Focus Colab `TPU v5e-1` credits strictly on advancing canonical fresh-token Aleph pretraining (**Stage 2: `300M` fresh-token Gold Research-Taste tranche, `100M -> 400M`**).

---

## 2. Live Google Cloud TPU `v5e-1` Native Gate Results (`receipts/tpu_v5e1_native_gate.json`)

**Hardware:** 1× Google Cloud `TPU v5e-1` (`memory_limit = 17,179,869,184` bytes / `15.75 GiB` reservable HBM, `torch 2.14.1+cpu` + TorchTPU PrivateUse1 `libtpu 0.0.50`, `3.26 CU/hr`).  
**Fixture:** `Aleph(16, 64, heads=4, kv=1, core_ff=70)`, `2` seeds (`14021, 14022`) × `3` recurrence depths (`core_passes = 2, 4, 8` → `24, 44, 84` executed blocks), `2` full `FP32AdamW` updates, `3` accumulation microbatches (`5, 2, 0` valid labels), variable doc boundaries & padding. Wall time: `358.65 s` (`0.32 CU`).

| Arm / Configuration (Live `device="tpu"`) | `r=2` (`24` blks) `grad_rel_l2` | `r=4` (`44` blks) `grad_rel_l2` | `r=8` (`84` blks) `grad_rel_l2` | Bitwise vs FP32 Native | All-Masked Zero Grad / Doc Isolation |
|---|---:|---:|---:|---|---|
| `fp32_master_native_remat` (explicit per-use cast + remat) | `0.00e+00` | `0.00e+00` | `0.00e+00` | **6/6 PASS (3,120/3,120)** | PASS |
| `fp32_master_independent_castpool` (PR #128 `CastAdjoint`) | **`0.00e+00`** | **`0.00e+00`** | **`0.00e+00`** | **6/6 PASS (3,120/3,120)** | PASS |
| `fp32_master_shared_graph_negctrl` (negative control) | `7.70e-3..8.63e-3` | `6.61e-3..1.15e-2` | `8.86e-3..1.05e-2` | **0/6 FAIL** (`~412/520` diffs) | — |
| `eager_A_prod` (production working-BF16 weight) | `7.70e-3..8.63e-3` | `6.61e-3..1.15e-2` | `8.86e-3..1.05e-2` | Matches `shared_graph` drift | PASS |
| `eager_A_indep / B / C / D / E` (`DirectFP32AccumCast`) | **`0.00e+00..1.19e-10`** | **`9.23e-11..7.23e-10`** | **`6.29e-10..7.03e-10`** | `0.0` loss diff; all 5 arms bitwise identical to each other | PASS |
| `compiled_A_prod` (`torch.compile(backend="tpu")`) | `9.22e-3..1.34e-2` | `1.53e-2..1.77e-2` | `1.21e-2..2.09e-2` | XLA fused BF16 kernel order | PASS |
| `compiled_B / C / D / E` (`DirectFP32AccumCast` + selective remat) | `9.06e-3..1.22e-2` | `2.19e-2..2.49e-2` | `1.02e-2..2.11e-2` | **All 4 arms bitwise identical to each other (`0/520` diffs)** | **6/6 PASS** (`empty=0.0`, `iso=0.0`) |

### 1B Full-Size (`999,352,320` params, `context=2048`) FP32-on-TPU `CastPool` HBM Probe

| Probe (1 microbatch, **without** `7.44 GiB` FP32 AdamW moments) | Status | `active_bytes.all.peak` | `allocated_bytes.all.peak` | `reserved_bytes` (XLA scratch) | Fits 15.75 GiB with FP32 AdamW? |
|---|---|---:|---:|---:|---|
| `fp32_on_tpu_castpool_fullremat` | OK (1 mb) | `10.02 GB` | `10.18 GB` | `0.40 GB` | **NO** (`+7.44 GiB` moments → `~18.2 GB > 16.91 GB`) |
| `fp32_on_tpu_castpool_noremat` | OK (1 mb) | `16.23 GB` | **`16.63 GB`** (`98.3%`) | `0.40 GB` | **NO** (`~24.6 GB >> 16.91 GB`) |
| Production `tpu_backend.py` (pre-cast BF16 working + host FP32 AdamW + full remat) | **PRODUCTION PASS (344 steps)** | — | **`13.50 GB`** (`79.8%`) | `0.40 GB` | **YES** (`3.4 GB` headroom, `0` OOMs) |

### XLA Compilation & Cast-CSE Notes
- **Per-block `torch.compile(backend="tpu")` (`1` FX graph per block):** XLA cannot CSE `FP32 -> BF16` casts across separate Python block invocations, so passing FP32 weights re-casts 24×/microbatch. Pre-casting weights once per optimizer group in `HostOffloadFP32AdamW.sync_weights_to_device()` (`tpu_backend.py`) already removes 100% of per-visit weight casts.
- **Monolithic 24-block `torch.compile`:** Can CSE casts inside a single HLO module, but previously measured `9.05 GB` static XLA scratchpad on `TPU v5e-1` (`tpu_v5e1_benchmark_receipt.json`), making it infeasible for 1B full-precision training on `15.75 GiB` HBM.

---

## 3. Measured Production `TPU v5e-1` Economics (Actual Billing Rate: `3.26 CU/hr`)

All projections below use **actual measured Google Cloud `TPU v5e-1` Stage-1 throughput** (`5,237.9 pos/s` median full group / `5,184.3 pos/s` mean across all `343` full groups; `4.848 hr` pure compute / `6.383 hr` session wall including HF 12 GB checkpoint syncs and `dev_panel` eval for `90,000,000` positions = `20.81 CU`). Historical A100 reference (`4,520 pos/s @ 8.16 CU/hr`) is shown only for contrast.

| Tranche (Fresh Non-Padding Positions) | Compute Hours (`TPU v5e-1` @ `5,184 pos/s` mean) | Compute Credits (`3.26 CU/hr`) | Est. Total Wall Credits (incl. ~20% HF ckpt/eval overhead) | Historical A100 Compute Credits (`4,520 pos/s @ 8.16 CU/hr`) |
|---|---:|---:|---:|---:|
| `100M` | `5.36 hr` | `17.5 CU` | `~21.0 CU` | `50.2 CU` |
| **`300M` (Next Tranche: `100M -> 400M`)** | **`16.07 hr`** | **`52.4 CU`** | **`~62.9 CU`** | `150.5 CU` |
| `1B` | `53.58 hr` | `174.7 CU` | `~209.6 CU` | `501.5 CU` |
| `5B` | `267.90 hr` | `873.3 CU` | `~1,048.0 CU` | `2,507.4 CU` |
| `10B` | `535.80 hr` | `1,746.7 CU` | `~2,096.0 CU` | `5,014.8 CU` |

---

## 4. Recommendation for Next Fresh-Token Tranche (`300M` Gold Research-Taste Pretrain: `100M -> 400M`)

1. **Keep `train/aleph_continuation10b/` production `TPU v5e-1` runner unchanged** (`5,238 pos/s` median, bit-exact `0.00e+00` restart parity, fail-closed qualification-receipt gate enforced).
2. **Resume directly from verified `100M` checkpoint `group_0383_bd4563db4b30`** (`step 383`, `100,000,000` positions, `lr = 1.25e-4 -> 2.50e-4` peak at `200M`, stable through `400M`) using the deduplicated **`329.6M`-token `AlephFunk` Gold Research-Taste portfolio** (`45,892` unique rows, `99.4%` `<think>` reasoning, frozen SmolLM2 tokenizer `9ca9acddb...`):
   - `AlephFunk/research-taste-gold-curated`: `35,467` rows / `109.8M` tokens
   - `AlephFunk/teichai-frontier-research-taste-gold`: `7,390` rows / `72.3M` tokens
   - `AlephFunk/open-swe-traces-resolved-research-taste`: `1,958` rows / `131.1M` tokens (NVIDIA verified `resolved==1`)
   - `AlephFunk/openthoughts3-research-taste-gold`: `1,077` rows / `16.3M` tokens
   - **Stage-2 (`100M -> 400M`, `300,000,000` fresh positions):** `5%` held-out Gold `dev_panel` (`~16M` tokens) + `300,000,000` train-only positions (`1,144` full groups + `1` partial group `107,264` pos = `1,145` updates, `step 383 -> 1,528`), `max_presentations_per_root = 1`, zero wraparound, plus dual evaluation on both the original Stage-1 disjoint `dev_panel` (`1.01M` tokens) and the new held-out Gold Research-Taste `dev_panel`.
3. **Total TPU budget for `300M` fresh tokens:** `~16.1 hr` compute / `~63 CU` wall-to-wall on 1× `TPU v5e-1` (comfortably inside the remaining `855 CU` Colab balance).
