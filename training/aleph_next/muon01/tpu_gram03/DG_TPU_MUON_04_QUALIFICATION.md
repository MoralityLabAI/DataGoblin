# DG-TPU-MUON-04 Native TorchTPU v5e-1 Qualification & Throughput Optimization Report (2026-12-13)

**Verdict:** `DG_TPU_MUON_04_QUAL_PASS`
1. **Phase 1 (`CanonicalWideBucketTPUOptimizer`, `DG-TPU-MUON-03` production qualification): `PASS` (`0.000000` bit-exact fresh-process restart across all 128 FP32 tensors + `PASS` standalone TPU injected-NaN check + fail-closed HBM guard verified).**
2. **Phases 2–3 (Bounded persistent `16/32/64 MiB` transfer coalescing & partial K/V FP32 momentum residency): `DID_NOT_MEET_5PCT_GATE` (`+1.91%`, `+0.25%`, `-2.00%`, `+2.56%`) — documented in full with exact root-cause telemetry.**
3. **Phase 4B (`TransientSlabBucketTPUOptimizer` — zero-bloat transient 1-slab D2H + pipelined async 32-batch NS overlapped with Host AdamW + cache-hot direct `non_blocking` H2D): `PASS` — `5,439.6 pos/s` sustained (`5,691.9` / `5,634.8 pos/s` prior to checkpoint disk writeback), `+19.24%` over Control A (`4,561.8 pos/s`) and `+25.72%` over the counterbalanced `A/A'` control mean (`4,326.7 pos/s`), projecting `17.63 CU / 100M shard` (`12.571 GiB` standalone / `12.820 GiB` shared-process true allocator peak HBM `< 85%` cap, `0.000000` bit-exact 128-tensor FP32 `compare_tpu_v2` on BOTH fresh-process restart AND vs `CanonicalWideBucket` control, `0.000000` `dev_panel_gold` delta, `PASS` standalone TPU injected-NaN check).**

Production `tpu_hybrid.py` and canonical HF checkpoints / pointers remain completely untouched pending explicit operator promotion approval. All experiments preserve exact Prime-RL v0.12.0 optimizer mathematics, FP32 master weights, FP32 momentum, and canonical 128-shard v2 checkpoints (Gram approximation and momentum quantization disabled).

---

## 1. Immutable Provenance Pins & Environment

Every qualification artifact was fetched by explicit Hugging Face commit revision and verified against independent SHA-256 pins before execution:

- **Branch base commit:** `03988dde620debbca8ff0252ed73a33bacf03290` (`research/dg-tpu-muon-03-gram-buckets`)
- **Accelerator & runtime:** Single-chip Google Cloud `TPU v5e` (`16.000 GiB` / `17,179,869,184` bytes HBM, `3.43 CU/hr`), native TorchTPU (`torch 2.14.1+cpu`, `libtpu 0.0.50`, `PJRT API 0.116`, `torch.compile(..., backend="tpu", fullgraph=True, dynamic=False)`)
- **Pinned parent checkpoint:** `AlephFunk/aleph-10b-stage-100m-checkpoints` @ `edabd855a45b5b8d1b2542dd973569f45637b7c3`
  - Rel path: `runs/dg_cuda_overnight_01_prime_v012/shard_45/v2_step_20488_d2ee58c78d07` (`5,370,250,240` absolute positions)
  - Manifest SHA-256: `e50735af5cba26f52ceb20b59445ee065bb13d8a3404af329eaf01a9d79642f0`
  - Prior v1 lineage SHA-256: `223ae9b5936016a1b62e2fdba13409598f59e18d52917601ec27d6ac0e68250d`
- **Pinned corpus shard:** `AlephFunk/aleph-next-6b-v1` @ `86fe38cb2e0e6a8f92c1261fdbb2f3f8cc47d399` (`shard_46`)
  - `index.json` SHA-256: `1f86cb70f73a1aad9e6bdfd22f58fbf832ee5d0900d5758f9625ec2673d1c6d2`
  - `REPLAY.json` SHA-256: `bb43c4d2792410a1c6a15089082ffc74768fe9bcc911ae61581b74bdf198939c`
- **Pinned dev panel:** `AlephFunk/aleph-10b-stage-400m-gold-v1` @ `615c72f4dc72bd1c8f9fc8247ae31b45461fc6f2`
  - `dev_index.json` SHA-256: `727c93abc865f5e53194654253763479c4bb6179eb8e2c9e29017384c9f10da7`
- **Frozen recipe SHA-256:** `58fd8c2805f04ed918b4547d5a177624f839648c6be98dc749426ba39cd32e87`
- **Fail-closed HBM guard (`FailClosedHBMGuard`):** Raises `RuntimeError` if allocator keys (`allocated_bytes.all.{current,peak}`, `reserved_bytes.all.{current,peak}`) are absent, and raises `MemoryError` if `max(current, peak) > 13.600 GiB` (`85%` of runtime `16.000 GiB` limit). Reports both `sampled_current_peak_gib` and `true_allocator_peak_gib` separately.
- **Billed CU accounting (`3.43 CU/hr`):**
  - Phases 1–3 sequential driver (`DG_TPU_MUON_04_PHASES123_RESULTS.json`): `2,075.88s` Phases 2–3 orchestrator (`1.978 CU`), `4,226.18s` total driver incl. Phase 1 checkpointing & CPU streaming FP32 `compare_tpu_v2` (`4.027 CU`).
  - Phase 4B counterbalanced + restart + 2× streaming FP32 `compare_tpu_v2` + nonfinite (`DG_TPU_MUON_04B_SLAB_RESULTS.json`): `1,038.81s` `slab-bench` (`0.990 CU`), `3,375.13s` total driver incl. two 15 GB disk-bound CPU `compare_tpu_v2` passes (`3.216 CU`).

---

## 2. Phase 1: `CanonicalWideBucketTPUOptimizer` Production Qualification

Closes every promotion gap listed in [INDEPENDENT_NATIVE_REVIEW.md](INDEPENDENT_NATIVE_REVIEW.md) using strictly sequential OS processes (single-chip `/dev/vfio/0` safe):

| Verification Check | Result | Details |
|---|---|---|
| Full 128-tensor FP32 `compare_tpu_v2` (`bucket_g2` vs `scalar_g2`) | **PASS (`0.000000`)** | `weight=0.0`, `muon_m=0.0`, `adamw_m=0.0`, `adamw_v=0.0` (step `20490`) |
| Brand-new OS process `restart-worker` (`bucket_g2 → g3`) vs uninterrupted `bucket_g3` | **PASS (`0.000000`)** | `weight=0.0`, `muon_m=0.0`, `adamw_m=0.0`, `adamw_v=0.0` (`same_stage_resume`, step `20491`, `group_sha256=db6a1f8d...`) |
| Brand-new OS process `restart-worker` (`bucket_g2 → g3`) vs uninterrupted `scalar_g3` | **PASS (`0.000000`)** | `weight=0.0`, `muon_m=0.0`, `adamw_m=0.0`, `adamw_v=0.0` |
| Standalone TPU injected-NaN fail-closed check (`canonical_bucket`) | **PASS** | Raised `FloatingPointError`, `opt.failed=True`, clocks unchanged |
| Standalone fresh-process HBM guard (`canonical_bucket`) | **PASS (`12.571 GiB`)** | `sampled_current_peak=6.238 GiB`, `true_allocator_peak=12.571 GiB / 16.000 GiB` (`78.6% < 85%`) |

---

## 3. Phases 2 & 3: Persistent Bounded Transfer Coalescing (`16/32/64 MiB`) & Partial K/V Residency (Negative / Diagnostic Arms)

All five arms ran 4 matched groups (`1,048,576` positions, `GROUP_POSITIONS=262,144`, `lr=2.5e-4`) plus `dev_panel_gold` (`32,768` pos/lane × 4 lanes) under `FailClosedHBMGuard`. Every arm matched `dev_panel_gold = 2.331272` (`0.000000` delta) and `max_group_loss_abs_diff = 0.000000`.

| Arm | Steady Wall (`s`) | `fb` (`s`) | `d2h` (`s`) | `ns` (`s`) | `h2d` (`s`) | `host` (`s`) | Steady `pos/s` | Gain vs Control | Proj. `CU/sh` | True Peak HBM | Meets `+5%` Gate? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `canonical_bucket` (Control) | `61.391` | `31.894` | `6.134` | `9.575` | `8.087` | `5.162` | `4,270.1` | `0.00%` | `22.46` | `12.620 GiB` | Control |
| `coalesced_16mib` (`+28.2 MiB` dev) | `60.242` | `32.172` | `7.297` | `7.910` | `7.399` | `5.041` | `4,351.5` | `+1.91%` | `22.04` | `12.976 GiB` | No |
| `coalesced_32mib` (`+64.2 MiB` dev) | `61.239` | `32.226` | `8.308` | `7.893` | `7.260` | `5.118` | `4,280.7` | `+0.25%` | `22.41` | `13.090 GiB` | No |
| `coalesced_64mib` (`+128.2 MiB` dev) | `62.643` | `33.229` | `8.362` | `7.931` | `7.418` | `5.273` | `4,184.7` | `-2.00%` | `22.92` | `13.574 GiB` | No |
| `kv_resident_16mib` (`+112 MiB` FP32 K/V) | `59.859` | `32.146` | `7.595` | `7.958` | `7.038` | `4.716` | `4,379.4` | `+2.56%` | `21.90` | `13.574 GiB` | No |

### Root-Cause Diagnostics From Phases 2–3
1. **Per-segment `self.sync()` broke PJRT D2H DMA pipelining:** Reusing a small persistent device staging buffer (`16/32/64 MiB`) forced a synchronous `self.sync()` between segments, regressing `grad_copy_seconds` from `6.134s → 7.297–8.362s` (`-1.16s` to `-2.23s` slower).
2. **Persistent staging buffers & K/V FP32 residency pushed HBM to the `85%` cliff:** Holding `128 MiB` persistent staging buffers (`coalesced_64mib`) or `112 MiB` persistent K/V FP32 moments (`kv_resident_16mib`) lifted `true_allocator_peak_gib` to **`13.574 GiB / 13.600 GiB`** (`99.8%` of cap) and degraded `fwd+bwd` on `coalesced_64mib` from `31.894s → 33.229s` (`+1.335s`).
3. **Reshape-view H2D CoW hazard discovered during Phase 4A ablation:** Allocating a contiguous H2D device slab (even `256 MiB` or `384 MiB`) and unpacking into working parameters via `p.detach().reshape(-1).copy_(...)` or `torch._foreach_copy_` triggered a PJRT `+1.696 GiB` copy-on-write spike during subsequent `fwd+bwd` (`12.571 → 14.267–14.515 GiB`, caught immediately by `FailClosedHBMGuard`!), and unrolling 30-matrix NS graphs into a mega-graph (`prime_slab_chunked`) added `+483 MiB` permanent compiled executable HBM.

---

## 4. Phase 4B: `TransientSlabBucketTPUOptimizer` Breakthrough Qualification

Applying the three native TorchTPU allocator findings led directly to `TransientSlabBucketTPUOptimizer` ([tpu_muon04_optimizers.py](tpu_muon04_optimizers.py)):
1. **Zero persistent device buffers and zero parameter reshape views** across `fwd+bwd` (standalone `true_allocator_peak_gib = 12.571 GiB`, `+0.000 GiB` over baseline).
2. **Transient 1-slab D2H during the `~6.2 GiB` idle `update()` window:** Single `torch.cat` (`3.72 GiB` transient → peaks at `~9.9 GiB << 12.57 GiB`) + 1 bulk `.to("cpu")` + zero-copy `split` views (**`2.52–3.34s`** vs `6.15–10.65s` control; `2.26s` isolated).
3. **Pipelined asynchronous 32-batch canonical-wide `prime_bucket` NS overlapped with Host AdamW:** Reuses the exact 5 tiny compiled `prime_bucket` shapes (`+0.000 GiB` executable bloat), issues `non_blocking=True` H2D/compute/D2H with a single end `self.sync()`, and executes exact chunked Host FP32 AdamW (`embed.weight` + 29 norms) concurrently on the 24-core cloud CPU (**`3.37–4.38s`** vs `6.96–9.74s` control; `2.47s` isolated).
4. **Exact non-FMA threaded FP32 Nesterov & cache-hot direct `non_blocking` H2D:** Threaded FP32 master updates (`u.T.contiguous()` for exact AVX rounding parity) cast directly into pre-allocated **host-only** BF16 staging tensors while hot in L3 cache, followed by direct `p.copy_(host_buf, non_blocking=True)` (`+0.002 GiB` HBM, zero reshape-view CoW, **`4.79–6.62s`** under disk writeback / `2.39s` isolated).

### Counterbalanced `A → B → A'` Benchmark (`DG_TPU_MUON_04B_SLAB_RESULTS.json`)

Order: `canonical_bucket` (4g + `dev_panel_gold` + save `g3`) → `transient_slab` (4g + `dev_panel_gold` + save `g2`, `g3`) → `canonical_bucket` repeat `A'` (3g).

| Arm | Steady Wall (`s`) | `fb` (`s`) | `opt` (`s`) | `d2h` (`s`) | `ns` (`s`) | `h2d` (`s`) | `host` (`s`) | Steady `pos/s` | Proj. `CU/sh` | True Peak HBM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Control `A` (`canonical_bucket`, `g2..4`) | `57.465` | `31.904` | `25.515` | `6.149` | `7.180` | `6.958` | `4.821` | `4,561.8` | `21.02` | `12.620 GiB` |
| Control `A'` (`canonical_bucket`, `g2..3`) | `64.068` | `31.858` | `32.169` | `10.615` | `9.430` | `7.144` | `4.627` | `4,091.6` | `23.44` | `12.820 GiB` |
| Counterbalanced Control Mean `(A+A')/2` | `60.767` | `31.881` | `28.842` | `8.382` | `8.305` | `7.051` | `4.724` | `4,326.7` | `22.23` | `12.620 GiB` |
| **`transient_slab` (`g2..4` steady mean)** | **`48.192`** | **`31.845`** | **`16.343`** | **`3.007`** | **`4.137`** | **`5.740`** | **`3.136`** | **`5,439.6`** | **`17.63`** | **`12.820 GiB`** |
| *`transient_slab` pre-writeback (`g1`, `g2`)* | *`46.06 / 46.52`* | *`31.76 / 31.78`* | *`14.29 / 14.74`* | *`2.52 / 2.54`* | *`3.37 / 3.78`* | *`4.87 / 4.79`* | *`3.22 / 3.30`* | *`5,691.9 / 5,634.8`* | *`16.84 / 17.01`* | *`12.571 GiB` (standalone)* |

*Note on host writeback drift:* Saving `7.5 GB` v2 checkpoints after `g2` and `g3` of `transient_slab` triggered background Linux overlayfs page-cache writeback on the Colab VM, slowing `g3`/`g4` and `A'`. Even including that writeback penalty in `g3`/`g4`, `transient_slab` delivered **`+19.24%` over Control A** and **`+25.72%` over the counterbalanced `A/A'` mean** (`+23.5%–24.8%` on clean `g1`/`g2` before writeback), beating Blackwell `G4` (`19.8 CU/shard`) by `11%` and `A100-40GB` (`26.8 CU/shard`) by `34%` on compute-only shard cost. (Actual all-in shard CU cost additionally includes staging, compilation, dev evaluation, and checkpoint uploads.)

### Phase 4B Full Parity, Fresh-Process Restart, & Safety Gates

| Gate | Result | Evidence |
|---|---|---|
| Throughput gate (`>= +5%` & `5,000–5,200+ pos/s`) | **PASS** | **`5,439.6 pos/s`** (`+19.24%` vs `A`, `+25.72%` vs `(A+A')/2`) |
| Exact training losses (`g1..g4`) | **PASS (`0.000000`)** | `max_group_loss_abs_diff = 0.0` (`2.054804`, `1.704790`, `1.619025`, `1.617280`) |
| Exact `dev_panel_gold` NLL (all 4 lanes) | **PASS (`0.000000`)** | `2.331272` (`open_swe 1.606614`, `openthoughts3 1.794540`, `research_taste 3.457851`, `teichai 2.466352`) |
| Clocks & data cursor SHA-256 | **PASS (Exact)** | `global_step=20492`, `muon_step=10333`, `positions=5,371,298,816`, `cursor=907bb6ca85ea...` |
| Brand-new OS process `restart-worker` (`transient_slab_g2 → g3`) vs uninterrupted `transient_slab_g3` | **PASS (`0.000000`)** | Full 128-tensor FP32 `compare_tpu_v2`: `weight=0.0`, `muon_m=0.0`, `adamw_m=0.0`, `adamw_v=0.0` |
| Cross-arm 128-tensor FP32 `compare_tpu_v2` (`transient_slab_g3` vs `canonical_bucket_g3`) | **PASS (`0.000000`)** | `weight=0.0`, `muon_m=0.0`, `adamw_m=0.0`, `adamw_v=0.0` |
| Standalone TPU injected-NaN fail-closed check (`transient_slab`) | **PASS** | Raised `FloatingPointError`, `opt.failed=True`, clocks unchanged |
| Standalone fresh-process HBM ceiling (`<= 13.600 GiB`) | **PASS (`12.571 GiB`)** | `sampled_current_peak=8.024 GiB`, `true_allocator_peak=12.571 GiB` (`78.6%`; `12.820 GiB` / `80.1%` in shared `A/B/A'`) |

---

## 5. Offline Verification & Artifacts

- **Code & tests:**
  - [tpu_muon04_optimizers.py](tpu_muon04_optimizers.py) — `FailClosedHBMGuard`, `CanonicalWideBucketTPUOptimizer`, `CoalescedBucketTPUOptimizer`, `KVResidentCoalescedTPUOptimizer`, `TransientSlabBucketTPUOptimizer`
  - [dg_tpu_muon_04_qual.py](dg_tpu_muon_04_qual.py) — pinned, sequential-process native TorchTPU qualification harness
  - [test_tpu_muon04.py](test_tpu_muon04.py) — offline CPU bitwise `rtol=0, atol=0` parity across all 5 arms, fail-closed HBM guard tests, transfer planner bounds, and nonfinite fail-closed tests
- **Sanitized receipts:**
  - [DG_TPU_MUON_04_PHASES123_RESULTS.json](DG_TPU_MUON_04_PHASES123_RESULTS.json) — Phase 1 (`CanonicalWideBucket` prod qual), Phase 2 (`16/32/64 MiB`), Phase 3 (`kv_resident_16mib`)
  - [DG_TPU_MUON_04B_SLAB_RESULTS.json](DG_TPU_MUON_04B_SLAB_RESULTS.json) — Phase 4B counterbalanced `A → B → A'`, standalone fresh-process restart, dual 128-tensor FP32 `compare_tpu_v2`, and injected-NaN check
- **Offline verification:** `ruff check training/aleph_next/muon01/tpu_gram03/` (`All checks passed!`), `pytest -v training/aleph_next/muon01/tpu_gram03/test_tpu_muon04.py` (`4/4 passed`), `pytest -v training/aleph_next/muon01/prime_bucket_checks.py` (`15/15 passed`).
