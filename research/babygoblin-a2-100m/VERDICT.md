# BabyGoblin Direct vs. A2 — One-Page Verdict (Single-Seed Screen)

**Verdict: `LOSS-ONLY WIN FOR A2` (no behavioral win yet; single-seed, 10M-warmstarted + 2.1M continuation screen).**

A2 (`P1 A5^2 B5^2 Y2 D1`, visit gap 5) beat Direct (`P1 (A5 B5)^2 Y2 D1`, visit gap 10) monotonically on held-out `dev_panel` (`−0.006061 nats`, `−0.001621 nats/byte`, `−20.6 PPL` at step 47, winning **4/4 lanes**) and on frozen GoblinBench v5 task-document likelihood (**26/40 roots**: `5/8` on `dev8`, `21/32` on `public_test_32`). On exact greedy **`specialist_16` task success**, both arms tied **`0/16`**. **Do not treat this as a behavioral win or a 100M/from-scratch conclusion.**

## 1. Scope & Exposure (Honest Boundary)

- **Original 100M meaning recovered:** `100,000,000` cumulative non-padding positions (`383` updates, `94,616,534` labels) = `10M` on `Aleph-10M-replacement-v2.zip` (`steps 1..39`, A100, `group_039_7fbdb1f91cf8`, `aca6d5c46301...`) + `90M` on `stage_100m` (`steps 40..383`, TPU v5e-1, `index 194a8b0f...`, `replay 41a18f99...`).
- **Missing upstream items disclosed:** (1) Original pre-v2 `Aleph-10M` archive was lost prior to this study (`aleph-direct-a-10m-v2` replacement v2 IS BabyGoblin's actual lineage and is fully recovered). (2) Resumable step-383 optimizer dir `group_0383_bd4563db4b30` is absent from HF (weights-only exports remain on `AlephFunk/aleph-direct-a-100m-v1`).
- **What actually ran here (local RTX 5080 fallback):** Colab `G4`, `A100` (standard & high-mem), and `H100` returned `Service Unavailable`; `V5E1`/`V6E1` returned `precondition failed` (another active TPU session held the slot). Per user instruction, we ran **one matched pair on the local RTX 5080 Laptop GPU** via `vramorama` (`lease 24a054db`, BF16 2D working weights + streaming exact FP32 AdamW, **peak `6.72 GB / 6.71 GB` VRAM**, `<1.5 GB` host RAM) starting from verified **`group_039_7fbdb1f91cf8`** for **8 matched updates (`steps 40..47`, `2,097,152` new positions, `2,092,367` active labels each, `12,097,152` cumulative)**.
- **Full 100M (`383` steps) remains staged on private HF** (`runs/babygoblin_a2_stage100m/prior_10m/group_039_7fbdb1f91cf8`, 11.993 GB verified) with ready-to-run `train_a2_stage100m.py` (see [RUNBOOK.md](RUNBOOK.md)).

## 2. Exact Verification & Schedule Trace

- **Cross-backend parity (Direct vs. published TPU v5e-1 `stage_100m` receipt):** matched across **all 8 steps `40..47`** within **`<=0.000138 nats`** (e.g., step 40: `8.644071` vs `8.643974`, `gnorm 5.1275` vs `5.1244`).
- **CPU unit parity (`test_schedule_parity.py`):** Direct exact vs untouched `c47d40dc:colab10m_xla.py` `|dloss|=0.00e+00`; unrolled `llama24/` export parity for **both** Direct and A2 `|dloss|=0.00e+00`.
- **Instrumented runtime traces** (`receipts/schedule_trace_{direct,a2}.json`):
  - Direct (`sha=4c336a2028d5`): `[0, 1..10, 1..10, 11, 12, 13]` — 24 visits, 20 core visits, distance = `10`, shared tensor `id()` verified.
  - A2 (`sha=3308a1c81c2c`): `[0, 1..5, 1..5, 6..10, 6..10, 11, 12, 13]` — 24 visits, 20 core visits, distance = `5`, shared tensor `id()` verified.

## 3. Held-Out `dev_panel` (`16` packs/lane = `131,072` pos, exact target UTF-8 bytes)

| Step | Cumul. Pos | Direct `nll` (`nats/B`) | A2 `nll` (`nats/B`) | `A2 − Direct` (nats) | Direct PPL | A2 PPL |
|---:|---:|---:|---:|---:|---:|---:|
| 39 (0-shot swap) | 10,000,000 | `8.682072` (`2.322272`) | **`8.678227`** (`2.321244`) | **`−0.003845`** | 5896.3 | **5873.6** |
| 43 | 11,048,576 | `8.372556` (`2.239483`) | **`8.366916`** (`2.237975`) | **`−0.005640`** | 4326.7 | **4302.3** |
| 47 | 12,097,152 | `8.133475` (`2.175534`) | **`8.127414`** (`2.173913`) | **`−0.006061`** | 3406.6 | **3386.0** |

Step-47 per-lane deltas (`A2 − Direct`, nats / `nats/B`): `code_tests` `−0.013078` (`−0.004338`), `educational_reference` `−0.005154` (`−0.001294`), `informal_math` `−0.002943` (`−0.000924`), `scientific_papers` `−0.003086` (`−0.000647`). Training updates: A2 won **7/8** steps (`g=040, 042..047`; Direct edged `g=041` by `0.000674`).

## 4. Frozen GoblinBench v5 (Exact BF16 Unrolled `llama24/`, Greedy `T=0`, Offline)

Manifests frozen prior to scoring ([frozen_goblinbench_manifest.json](frozen_goblinbench_manifest.json)): `dev8` `6d2d2686...`, `public_test_32` `2bf16528...`, `specialist_16` `5387e786...`.

- **`specialist_16` exact greedy success:** Direct **`0/16`** (`0/8` math, `0/8` action) vs A2 **`0/16`** (`0/8` math, `0/8` action) → **`0 A2 / 0 Direct / 16 ties`**. (Expected for raw pretrain: even raw Aleph-A-1B at ~3B tokens scored `1/16`.)
- **Task-document likelihood (`nats/byte`, lower is better; `README.md + candidate.py + public_cases.json`):**
  - `dev8` (`8,755` tokens, `29,555` bytes): **5 A2 / 3 Direct / 0 ties** (`2.532416` vs `2.534525 nats/B`, `−0.002109`).
  - `public_test_32` (`36,018` tokens, `121,093` bytes): **21 A2 / 11 Direct / 0 ties** (`2.523953` vs `2.525881 nats/B`, `−0.001928`).

| Family | `dev8` (A2 / Dir / Tie) | `public_test_32` (A2 / Dir / Tie) | Consistent Winner |
|---|---:|---:|---|
| `budget_allocation` | **1 / 0 / 0** | **4 / 0 / 0** | **A2 (5/5)** |
| `certificate_recovery` | **1 / 0 / 0** | **4 / 0 / 0** | **A2 (5/5)** |
| `checkpoint_identity` | **1 / 0 / 0** | **4 / 0 / 0** | **A2 (5/5)** |
| `retention_guard` | **1 / 0 / 0** | **4 / 0 / 0** | **A2 (5/5)** |
| `split_custody` | **1 / 0 / 0** | **4 / 0 / 0** | **A2 (5/5)** |
| `lora_update` | 0 / **1** / 0 | 1 / **3** / 0 | Direct (4/5) |
| `recurrent_state` | 0 / **1** / 0 | 0 / **4** / 0 | **Direct (5/5)** |
| `root_statistics` | 0 / **1** / 0 | 0 / **4** / 0 | **Direct (5/5)** |

**Family-split observation:** Every single family keeps the exact same winner across `dev8` and `public_test_32`. Notably, **Direct won 5/5 on `recurrent_state` and `root_statistics`**, while **A2 swept 5/5 on five custody/budget/verification families**.

## 5. Contention & Next Step

- **Wall-time disclaimer:** Both arms experienced intermittent co-resident GPU jobs (including a `4,258 MiB` system-RAM spill by an external `longctx` eval during A2 `g=044..045`). Recorded walls (`3131.52s` Direct, `3240.83s` A2) are **not** comparable as an architectural speed ratio.
- **Recommendation:** This single-seed, warmstarted, 2.1M-continuation screen shows a **consistent loss-only edge for A2 (`−0.006 nats`, 26/40 GB-V5 likelihood wins)** with **0/16 behavioral signal on both raw arms**. To test whether A2 translates into task success at 100M, run the staged `train_a2_stage100m.py` through step 383 on a free Colab `G4`/`A100` (or `V5E1` once the active TPU finishes), apply an **identical fixed SFT recipe** to both 100M arms before scoring GB-V5 behavior, and confirm on **fresh paired seeds from step 0** before scaling (per `2026-12-20_aleph_loop_tournament.md`).
