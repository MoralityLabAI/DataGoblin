# Within-`allocation_v2` Floodgates BPD LOPO Audit & Basil Agonist v5 Live Gate

> **Incumbent Decision:** **`KEEP_FIXED_COMPETENT_PLUS_DATAORC_V3`** (`Basil v5` scored `0.00%`, `0W/12L/0T` vs `55.47%`) | **Within-`allocation_v2` BPD Verdict:** **Pooled `0.9458` was largely confounded by task-family identity** (Panel A `n=20`: `0.57 -> 0.42`, `FAILED`; Panel B `n=60`: `0.3606 -> 0.5833`, `bpd_trace_only=0.6267`, Brier error `-1.42%`) | **`confirm` (`p6..p9`):** **100% SEALED (`0` reads)**

All prior `DataOrc v3` results ([`DATAORC_V3_BASIL_V4_REPORT.md`](DATAORC_V3_BASIL_V4_REPORT.md)) are preserved untouched.

---

## 1. Strict Within-`allocation_v2` Floodgates BPD Audit (6-Fold Leave-One-Project-Out)

Tests the exact 7 BPD features from `floodgates_nanbeige.py` (`writes_enabled=false`, `in_decision_path=false`, standardized per fold) strictly **within `allocation_v2` only** (zero `world_pair_v2` / `novel_graphs_v2` / `evidence_stale` family-identity confound). Every per-item scalar trace row is persisted in [`bpd_within_allocation_lopo_receipt.json`](bpd_within_allocation_lopo_receipt.json).

| Panel | `n` (`pass / fail`) | `logit_margin_only` AUROC (Brier) | `bpd_trace_only` AUROC (Brier) | `margin + bpd` AUROC (Brier) | Delta vs Margin (95% Boot CI) | Brier Error Change\* | Strict Gate |
|---|---:|---:|---:|---:|---|---:|---|
| **Prior Pooled (all 4 families, 5-fold)** | `72` (`58 / 14`) | `0.8688` (`0.1177`) | `0.9347` (`0.0764`) | `0.9458` (`0.0714`) | `+0.0770` (`[+0.0025, +0.1637]`) | `-39.3%` | *confounded by family* |
| **Panel A (exact `v3` `allocation_v2`, 6-fold LOPO)** | `20` (`10 / 10`) | **`0.5700`** (`0.2591`) | **`0.3100`** (`0.3533`) | **`0.4200`** (`0.3190`) | **`-0.1500`** (`[-0.2747, -0.0220]`) | `+23.12%` (worse) | **FAILED** |
| **Panel B (fresh `allocation_v2`, 10/proj, 6-fold LOPO)** | `60` (`30 / 30`) | `0.3606` (`0.2748`) | **`0.6267`** (`0.2564`) | **`0.5833`** (`0.2709`) | `+0.2227` (`[+0.0742, +0.3850]`) | **`-1.42%`** | *passed vs weak margin* |

*\*Brier score change measures **prediction/calibration error**, **not** a reduction in actual task failures.*

### Mechanistic Verdict on Floodgates BPD
1. **Family-identity confound confirmed:** Once zero-failure families are removed, `bpd_trace_only` drops from `0.9347` (pooled) to **`0.3100`** (`n=20`, Panel A) and **`0.6267`** (`n=60`, Panel B, only `+0.1267` above chance).
2. **Baseline margin collapsed inside `allocation_v2`:** First-token JSON margin (`{"jobs":[...`) scored `0.5700` (Panel A) and `0.3606` (Panel B — below random!). Therefore Panel B's `+0.2227` delta over margin reflects margin failing inside `allocation_v2` plus a weak `0.6267` BPD signal (`-1.42%` Brier error, `0.2748 -> 0.2709`), **not** strong mechanistic failure prediction.
3. **Decision:** Keep Floodgates **read-only (`writes_enabled=false`) and OUT of controller decision paths**; do not enable a `scalar_risk_bin` arm on the strength of pooled AUROC.

---

## 2. Basil Agonist v5 (Dedicated Class-Balanced, Index-Permuted `TypedAction`-Only)

- **Training custody:** Synthetic `procedural_train` (`448` train = `64` each across all `7` ops; `70` val = `10` each), item order randomly permuted and `idx` remapped uniformly across `0..7`; initialized from frozen `agonist_basil_lora_v2.safetensors` (`5` epochs, `peak=2,570.0 MiB`, `wall=1,293.1s`).
- **Training & NPU parity (`0 MiB` GPU VRAM, `weights_q4_1.bin` `sha256=bb4bceacacd9d61e...`):**
  - `val_duo_ce`: **`2.29973 -> 0.06260`**.
  - BF16 probe (`n=70`): `valid=100.0%`, `op_acc=30.0%`, `idx_acc=20.0%`, `exact_acc=5.71%`, `distinct_ops=4` (`bank:45, repair:15, resolve:8, probe:2`, `idx_hist={1:16, 2:3, 3:24, 4:27}`).
  - Live XDNA2 NPU probe (`n=35`): `valid=100.0%`, `op_acc=25.71%`, `idx_acc=17.14%` (**`2.1x`** v4's `8.33%`), `exact_acc=5.71%` (vs v4 `0.0%`), `pred_op_hist={bank:5, probe:3, repair:11, resolve:16}`.

### Live 12-Portfolio Head-to-Head (`p0..p5`, Fresh Seed `"live-v2-gym-v5-20261222"`, `DataOrc v3` Frozen)

| Arm | Mean Banked | Anytime AUC | Combined Tokens (Ctrl + Wrk) | Eff. Wall | Shock Rate | Traps Aband. | Invalid | Worker Calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`fixed_competent x DataOrc v3` (INCUMBENT)** | **`55.47%`** | **`0.2533`** | `2,740.5` (`414.0` + `2,326.5`) | `59.0s` | **`100%`** | **`16/16`** | `0` | `105` |
| **`Basil v5 NPU (TypedAction) x DataOrc v3`** | `0.00%` | `0.0000` | `3,448.5` (`3,410.2` + `38.3`) | `38.5s` | **`100%`** | `0/16` | **`0`** | `3` |

- **Paired difference (`Basil v5` vs `fixed_competent`):** **`-55.47 pp`** (`95% CI [-0.6837, -0.4290]`, **`0W / 12L / 0T`**).
- **Diagnosis:** Balancing and permuting broke v4's `probe/0` collapse (`valid=100%`, `4` ops emitted, `idx_acc` doubled), **but a 1B DUO block-diffusion model decoding raw JSON strings still failed to bind per-item `status`/`probed`/`dep_ready` flags to legal actions** — emitting almost exclusively `probe`/`resolve`/`repair`/`bank` and almost never `delegate` (`3` worker calls across `12` portfolios) or `abandon` (`0/16` traps).
- **Promotion gate executed:** **`KEEP_FIXED_COMPETENT_PLUS_DATAORC_V3`** pending sealed confirmation. Next controller candidate should test a **legal-action-masked discrete policy head** (building on `controller_sieve.py`) rather than unmasked JSON diffusion.

## Receipts

- Within-`allocation_v2` BPD LOPO audit (with persisted per-item scalar rows): [`bpd_within_allocation_lopo_receipt.json`](bpd_within_allocation_lopo_receipt.json)
- `Basil v5` live 12-portfolio H2H receipt: [`basil_v5_live_vs_fixed_receipt.json`](basil_v5_live_vs_fixed_receipt.json)
- `Basil v5` training receipt: [`agonist_basil_lora_v5_receipt.json`](agonist_basil_lora_v5_receipt.json)
