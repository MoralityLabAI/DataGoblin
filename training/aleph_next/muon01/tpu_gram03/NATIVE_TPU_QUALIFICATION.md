# DG-TPU-MUON-03 Native TorchTPU v5e-1 Qualification Report (2026-12-13)

**Verdict:** `NATIVE_TPU_QUAL_PASS` (with wide-canonical orientation for tall MLP matrices) · **`+8.06%` sustained end-to-end pretraining speedup (`4,380.7 → 4,733.8 pos/s`)** · **`21.89 → 20.26 CU/shard`** · **`0.000000` exact loss & `dev_panel_gold` NLL parity** · **`1.306 CU` total cumulative expenditure** (strictly within the `2.00 CU` budget).

Production `tpu_hybrid.py` and canonical checkpoints remain untouched pending operator promotion approval.

---

## Hardware & Provenance Pins

- **Accelerator:** Single-chip Google Cloud `TPU v5e` (`16.00 GiB` HBM, `17,179,869,184` bytes, bill rate `3.43 CU/hr`)
- **Runtime:** Native TorchTPU (`torch 2.14.1+cpu` with `torch.compile(..., backend="tpu", fullgraph=True, dynamic=False)`)
- **Pinned branch parent:** `61744388869340bed6a7634d0e8a6b45fd537901` (`research/dg-tpu-muon-03-gram-buckets`)
- **Source hashes:**
  - `prime_buckets.py`: `218ffac1ec7c87dd609a69718d8efa7ebb837849802577964a88d87d9f673bf5`
  - `muon_variants.py`: `70087e94687ecd38182fb1af9467da0beea3202b2f51bf559762a78d9e0065fa`
- **Immutable Stage 3 parent checkpoint:** `shard_45` (`v2_step_20488_d2ee58c78d07`, `5,370,250,240` absolute positions, manifest SHA-256 `e50735af5cba26f52ceb20b59445ee065bb13d8a3404af329eaf01a9d79642f0`)
- **Cumulative CU expenditure:** `1.306 CU` (`0.166 CU` Stage 1–2 discovery + `0.413 CU` Stage 2b wide-canonical & full-98 replay + `0.727 CU` Stage 3 matched 4-group continuation). All TPU sessions cleanly terminated in `finally`.

---

## Stage 1 & Stage 2: All 6 Physical Aleph Shapes (Native TorchTPU v5e)

### Key Discovery #1 — Host ↔ TPU Transfer Dominates (`97.3%` of NS Wall Time)
- Across all **98 Muon matrices** (`898.6M` params), total on-device TPU MXU Newton-Schulz compute is only **`~0.260 s/group`** (`260 ms` combined!).
- The remaining **`7.3–10.7 s/group`** (`>96%`) is Host ↔ TPU PCIe/XLA round-trip and dispatch overhead.

### Key Discovery #2 — XLA Tall-`bmm` Reduction Drift on `(8960, 2048)` & Wide-Canonical Fix
- Five of six physical shapes (`(2048, 2048)`, `(512, 2048)`, `(2048, 8960)`, `(8192, 2048)`, `(2048, 8192)`) achieved **`0.000000` bit-for-bit parity (`cos = 1.000000`)** against compiled scalar `prime_default` for both `B=2` and `B=4`.
- Only tall **`(8960, 2048)`** (non-power-of-2 contracting axis `8960 = 70 × 128`) drifted `0.00522` (`B=2`) / `0.0144` (`B=4`) under direct 3D `torch.bmm(x.T, x)`, slightly exceeding the `0.005` gate.
- Because `prime(X^T)^T == prime(X)` mathematically, canonicalizing tall matrices `(B, r, c)` → wide `(B, c, r)` before `prime_bucket` and transposing back eliminated the drift completely: **`max_rel_l2 = 0.000000`, `min_cos = 1.000000` on BOTH `B=2` and `B=4`**, while sharing a single compiled `(B, 2048, 8960)` XLA graph across all `30` MLP matrices.

### Full 98-Matrix Ledger Replay (3× Alternating Synchronized H2D + Kernel + D2H)

| Mode | Dispatches | Median (`s/group`) | Speedup vs Scalar | Saved / Group | Max Rel L2 |
|---|---:|---:|---:|---:|---:|
| `scalar_b1` (incumbent) | 98 | `7.589 s` | `1.00×` | `0.00 s` | `0.000000` |
| `bucket_b2` | 49 | `8.123 s` | `0.93×` | `-0.53 s` | `0.005223` (raw tall) |
| `bucket_b4` | 25 | `6.044 s` | `1.26×` | `+1.54 s` | `0.014394` (raw tall) |
| **`bucket_hybrid_wide`** (`B=2` on `2048²`, `B=4` on 5 rect shapes, canonical wide) | **32** | **`5.996 s`** | **`1.27×`** | **`+1.59 s`** | **`0.000000` (all 6 shapes)** |
| `bucket_b4_gram1112` (diagnostic short Gram `1+1+1+2`) | 25 | `5.899 s` | `1.29×` | `+1.69 s` | `0.029289` (`2.93%`) |

- **Short Gram `1+1+1+2` diagnostic verdict:** Confirmed `-9.3%` to `-10.6%` on-device MXU compute reduction (matching the `-9.6%` FLOP ledger), **but** because MXU compute is only `~0.26s`, it saves only `~0.10 s/group` in full round-trip while introducing `1.7%–2.9%` L2 error → correctly remains in reserve.

---

## Stage 3: Matched 4-Group Scratch Continuation (`shard_45 → shard_46`, `1,048,576` positions/arm)

Both arms initialized from identical immutable `shard_45` weights, FP32 moments, RNG, and exact `shard_46` groups `1..4` (`GROUP_POSITIONS = 262,144`, `lr = 2.5e-4`). Steady-state averages exclude group 1 (XLA forward+backward compilation).

| Metric | `scalar_control` (`98` dispatches) | `bucket_hybrid_wide` (`32` dispatches) | Delta / Result |
|---|---:|---:|---:|
| **Steady `group_seconds`** | `59.840 s` | **`55.377 s`** | **`-4.463 s/group`** |
| **Steady `positions/s`** | `4,380.7 pos/s` | **`4,733.8 pos/s`** | **`+8.06%`** *(exceeds `+5%` gate)* |
| **Steady `positions/CU`** | `4.60M pos/CU` | **`4.97M pos/CU`** | **`+8.06%`** |
| **Projected `CU / 100M shard`** | `21.89 CU` | **`20.26 CU`** | **`-1.63 CU/shard`** *(24.4% better than A100-40GB's `26.8`)* |
| `forward_backward_seconds` | `31.861 s` | `31.855 s` | `-0.006 s` |
| `optimizer_seconds` | `27.979 s` | **`23.495 s`** | **`-4.484 s`** (`-16.0%`) |
| `ns_roundtrip_seconds` | `10.932 s` | **`5.799 s`** | **`-5.133 s`** (**`-47.0%`**) |
| `grad_copy_seconds` (D2H) | `5.824 s` | `6.934 s` | `+1.110 s` |
| `weight_sync_seconds` (H2D) | `7.038 s` | `5.461 s` | `-1.577 s` |
| `host_arith_seconds` | `3.812 s` | `4.923 s` | `+1.111 s` |
| **Max group loss abs diff (all 4 groups)** | — | — | **`0.000000`** *(exact match)* |
| **`dev_panel_gold` overall NLL** (`32,768` pos/lane) | `2.331272` | **`2.331272`** | **`0.000000`** *(exact across all 4 lanes)* |
| **Clocks & cursor SHA-256 match** | `907bb6ca85ea...` | `907bb6ca85ea...` | **Exact match** |
| **v2 checkpoint save + reload parity** | — | **`PASS`** | Verified |
| **Sampled peak HBM** | `12.629 GiB` | **`12.877 GiB`** | `+0.248 GiB` (`< 85%` / `13.6 GiB` guard) |

---

## HBM Ceiling & Step 3 Architectural Implication

Live training sampled peak HBM on `TPU v5e-1` (`16.00 GiB`) is **`12.88 GiB` (`80.5%`, only `3.12 GiB` spare)**, while **`23.50 s` (`42.4%`)** of every step remains host↔TPU transfer + CPU optimizer work:
- Full on-device **FP32** Muon momentum (`+3.35 GiB`) **exceeds `v5e-1` 16 GiB HBM** (`~16.2 GiB` → OOM).
- Future Step 3 candidates that **do** fit:
  1. **On-device BF16 Muon momentum (`+1.67 GiB`)** on `v5e-1` (requires numerical qualification against FP32 momentum), or
  2. **On-device FP32 Muon momentum (`+3.35 GiB`) on `TPU v6e-1` (`32 GiB` HBM)**, eliminating most of the `5.8s` NS round-trip + `6.9s` Muon grad D2H + host Nesterov loops (`~15–16 CU/shard` potential).

---

## Artifacts & Reproduction

- [native_tpu_qual.py](native_tpu_qual.py) — standalone qualification harness (production trainer untouched)
- [NATIVE_TPU_STAGE12_RESULTS.json](NATIVE_TPU_STAGE12_RESULTS.json) — complete Stage 1, all-6-shape, wide-canonical, and 98-matrix ledger telemetry (`0.413 CU`)
- [NATIVE_TPU_STAGE3_CONTINUATION.json](NATIVE_TPU_STAGE3_CONTINUATION.json) — complete Stage 3 matched 4-group continuation, dev panel, HBM, and v2 restore receipt (`0.727 CU`)

Re-run on a native single-chip TorchTPU v5e runtime:
```bash
python -u training/aleph_next/muon01/tpu_gram03/native_tpu_qual.py \
  --max-wall-seconds 1560 --repeats 5 --continuation-groups 4 \
  --hf-token-path /content/.hf_token --out-json /content/gram03_native_tpu_results.json
```
