# BabyGoblin Direct vs. A2 at the Same First 100M — One-Page Verdict

**Verdict: `INCONCLUSIVE / TRADE-OFF — KEEP DIRECT AS REFERENCE` (single-seed screen, `100,000,000` cumulative positions).**

At full matched exposure (**383 updates, `100,000,000` processed non-padding positions, `94,616,534` supervised labels**), replacing the direct shared-core schedule `P1(A5B5)^2Y2D1` (visit gap `10`) with grouped A2 `P1A5^2B5^2Y2D1` (visit gap `5`) did **not** produce a behavioral win or a uniform loss win. A2 edged Direct on overall held-out `dev_panel` (`−0.004612 nats`, `−0.001204 nats/B`, `−0.4342 PPL`) via a **sharp lane trade-off** (`code_tests −0.042`, `informal_math −0.021`, `scientific_papers +0.043`), while **Direct edged A2** on the last 20 training steps (`+0.009395`) and on frozen GoblinBench v5 task-document likelihood (`public_test_32`: `1.712614` vs `1.717478 nats/B`, `17 Direct / 15 A2`). True greedy **`specialist_16` task success tied `0/16` vs `0/16`**. This single-seed result is a **screen** and supports keeping Direct as the reference (consistent with `2026-12-20_aleph_loop_tournament.md`).

## 1. Exact Exposure Match & Hardware Ledger

- **Base initialization (`steps 1..39`, `10,000,000` pos, `4,825,552` labels):** `Aleph-10M-replacement-v2.zip` (`a0579b31...`) → verified `group_039_7fbdb1f91cf8` (`manifest aca6d5c4...`, `state ecd2f81e...`). *Disclosed:* original pre-v2 `Aleph-10M` archive was lost prior to this study; replacement v2 IS BabyGoblin's actual 100M lineage.
- **Matched continuation (`steps 40..383`, `344` updates, `90,000,000` new pos, `89,790,982` new labels):** `stage_100m` (`index 194a8b0f...`, `replay 41a18f99...`), SmolLM2 tokenizer (`9ca9acdd...`), exact per-step `positions`, `labels`, and `lr` verified identical across **all 344 updates**.
- **Schedule traces verified (`receipts/schedule_trace_{direct,a2_full100m}.json`):**
  - Direct (`4c336a2028d5`): `[0, 1..10, 1..10, 11, 12, 13]` — 24 visits, 20 core, distance `10`, shared `id()` verified.
  - A2 (`096177709728`): `[0, 1..5, 1..5, 6..10, 6..10, 11, 12, 13]` — 24 visits, 20 core, distance `5`, shared `id()` verified.
- **Hardware & contention disclaimer (do NOT compare wall times):**
  - Direct (`steps 40..383`): 1× Google Cloud TPU v5e-1 (`4.848` compute hrs). Weights-only export on `AlephFunk/aleph-direct-a-100m-v1` (`llama24` `c8d2dc57...`, `3,347,280,432 B`; resumable step-383 optimizer dir absent on HF).
  - A2 (`steps 40..383`): RTX 5080 Laptop (`40..47`, `peak 6.96 GB`) → Hyperstack `A100-80G-PCIe` (`48..97`, `peak 47.74 GB`, step-48 parity `|Δloss|=0.000027`) → RTX 5080 Laptop (`98..383`, `peak 6.72 GB`, intermittent co-resident jobs). Resumable checkpoint backed up on private HF: `runs/babygoblin_a2_stage100m/a2_hbm80/group_0383_1bee3a2213a5` (`a537f7f6...`); execution-order `llama24` `c9f3fc47...` (`3,347,280,400 B`).
- **Warmstart caveat:** A2 started from the verified 10M Direct checkpoint (`group_039_7fbdb1f91cf8`), so steps `1..39` ran Direct and steps `40..383` diverged to A2 vs Direct.

## 2. Training Trajectory (`344` updates, `steps 40..383`)

| Metric | Direct (`P1(A5B5)^2Y2D1`) | A2 (`P1A5^2B5^2Y2D1`) | `A2 − Direct` |
|---|---:|---:|---:|
| Step wins across all 344 updates | `104 / 344` | **`240 / 344`** | mean **`−0.004912`** |
| Last 50 steps (`334..383`) | `18 / 50` | **`32 / 50`** | mean `−0.000857` |
| Last 20 steps (`364..383`) | **`11 / 20`** | `9 / 20` | mean **`+0.009395`** |
| Final full group (`g=382`, 262,144 pos) | `4.486495` | **`4.481673`** | `−0.004822` |
| Final partial group (`g=383`, 84,608 pos) | **`4.967317`** | `4.994751` | `+0.027434` |
| Minimum group loss | `4.056733` | **`4.033188`** | `−0.023545` |

## 3. Held-Out Disjoint `dev_panel` (`1,006,090` pos / `1,003,191` labels / `3,841,735` target bytes)

| Slice | Direct `nll` (`nats/B`, PPL) | A2 `nll` (`nats/B`, PPL) | `A2 − Direct` (`nats`) | Edge |
|---|---:|---:|---:|---|
| **Overall** | `4.547087` (`1.187379`, `94.36`) | **`4.542475`** (`1.186175`, **`93.92`**) | **`−0.004612`** | Tiny A2 |
| `code_tests` (`248,804` lbl) | `2.072855` (`0.688220`, `7.95`) | **`2.030694`** (`0.674221`, **`7.62`**) | **`−0.042161`** | **A2** |
| `informal_math` (`250,128` lbl) | `4.813053` (`1.468461`, `123.11`) | **`4.792384`** (`1.462154`, **`120.59`**) | **`−0.020669`** | **A2** |
| `educational_reference` (`255,196` lbl) | **`5.353811`** (`1.262622`, `211.41`) | `5.354773` (`1.262849`, `211.62`) | `+0.000962` | Tie |
| `scientific_papers` (`249,063` lbl) | **`5.925055`** (`1.239629`, **`374.30`**) | `5.968369` (`1.248692`, `390.87`) | **`+0.043314`** | **Direct** |

*Direct `nats/B` computed from published `stage_100m_tpu_v5e1_dev_eval.json` NLL using the exact same `3,841,735` packed target UTF-8 bytes.*

## 4. Frozen GoblinBench v5 (`llama24/` BF16, Greedy `T=0`, Offline)

Frozen manifests ([frozen_goblinbench_manifest.json](frozen_goblinbench_manifest.json)): `dev8` `6d2d2686...`, `public_test_32` `2bf16528...`, `specialist_16` `5387e786...`.

- **`specialist_16` exact greedy behavior:** **True exact score is `0/16` vs `0/16` (16 ties).** *Audit note:* the automated substring scorer flagged A2 `math_08` (`gold='1'`) as `True` (`1/16 vs 0/16`), but manual inspection revealed a spurious prefix match inside degenerate repetition (`' 10000000000000000...'`; Direct output `'}\n\nThe 9-9-9-9-...'`). Raw pretrain at 100M still fails formatting/stopping identically in both arms.
- **Task-document likelihood (`nats/byte`, lower is better; `README.md + candidate.py + public_cases.json`):**
  - `dev8` (`8,755` tok, `29,555` B): Direct **`5.791527` (`1.715609 nats/B`)** vs A2 `5.802250` (`1.718785 nats/B`), `A2 − Direct = +0.010723 nats` (`+0.003176 nats/B`); paired **`4 A2 / 4 Direct / 0 ties`**.
  - `public_test_32` (`36,018` tok, `121,093` B): Direct **`5.757832` (`1.712614 nats/B`)** vs A2 `5.774186` (`1.717478 nats/B`), `A2 − Direct = +0.016354 nats` (`+0.004864 nats/B`); paired **`15 A2 / 17 Direct / 0 ties`**.

| Family | `dev8` (A2 / Dir / Tie) | `public_test_32` (A2 / Dir / Tie) | 100M Winner |
|---|---:|---:|---|
| `retention_guard` | **1 / 0 / 0** | **4 / 0 / 0** | **A2 (5/5)** |
| `root_statistics` | **1 / 0 / 0** | **4 / 0 / 0** | **A2 (5/5)** *(flipped from 0/5 at 12.1M)* |
| `split_custody` | **1 / 0 / 0** | **4 / 0 / 0** | **A2 (5/5)** |
| `budget_allocation` | **1 / 0 / 0** | **3 / 1 / 0** | **A2 (4/5)** |
| `certificate_recovery` | 0 / **1** / 0 | 0 / **4** / 0 | **Direct (5/5)** *(flipped from 0/5 at 12.1M)* |
| `checkpoint_identity` | 0 / **1** / 0 | 0 / **4** / 0 | **Direct (5/5)** *(flipped from 0/5 at 12.1M)* |
| `lora_update` | 0 / **1** / 0 | 0 / **4** / 0 | **Direct (5/5)** |
| `recurrent_state` | 0 / **1** / 0 | 0 / **4** / 0 | **Direct (5/5)** |

## 5. Early Screen vs. Full 100M (Why Stopping at 12.1M Would Have Misled)

| Checkpoint | `dev_panel` `A2 − Direct` | GB-V5 `dev8` (A2/Dir) | GB-V5 `pub32` (A2/Dir) | GB-V5 `pub32` `A2 − Direct` (`nats/B`) |
|---|---:|---:|---:|---:|
| `12.1M` (`step 47`, 16 packs/lane) | `−0.006061 nats` (`4/4` lanes A2) | `5 / 3` | `21 / 11` | `−0.001928` (A2) |
| **`100.0M` (`step 383`, full panel)** | `−0.004612 nats` (`2/4` lanes A2) | **`4 / 4`** | **`15 / 17`** | **`+0.004864` (Direct)** |

## 6. Recommendation

1. **Keep Direct as the reference architecture** — one seed at 100M shows a clean domain trade-off (`code_tests`/`informal_math` vs `scientific_papers`/GB-V5 likelihood) and **zero true behavioral gain (`0/16` vs `0/16`)**.
2. **Test SFT-unlocked behavior before discarding A2 for code/math:** apply an **identical fixed SFT recipe** to both 100M `llama24` exports (`c8d2dc57...` vs `c9f3fc47...`) and rescore frozen GB-V5 (`dev8`, `public_test_32`, `specialist_16`) to check whether A2's `−0.042 nats` `code_tests` and `−0.021 nats` `informal_math` gains translate into task success.
3. **Require fresh paired seeds from step 0** before making any scaling decision beyond 100M.
