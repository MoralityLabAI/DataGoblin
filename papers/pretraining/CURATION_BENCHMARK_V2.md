# DataGoblin Data Curation Benchmark v2 (`BoleBench x IdeaTaste` on Aleph-A-1B `shard_32`..`shard_101`)

Upgrades DataGoblin's `SHARD_GAIN_INDEX.md` from naive single-source correlation into an audited, multi-track, two-level data-curation benchmark grounded in:
- **BólèBench (ICLR 2027 submission):** five decision tracks (`Pick / Kill / Dare / Trust / Spot`), near-tie removal (`|Delta| >= 5 mnats`), heuristic-silent margin, Brier/ECE calibration, A/B mirror stability, `one-of-k` Copeland selection replay, shared-error excess, and learned surface-cue / confound audits.
- **IdeaTaste (Zhong et al., arXiv:2611.03424v1):** two-level population evaluation separating **Level-1 Source Selection** (`MATCH-SOURCE`, `DIVERSITY-SOURCE = Q*S`) from **Level-2 Concrete Recipe Allocation** (rarity-weighted 5-slot `MATCH-RECIPE`, `DIVERSITY-RECIPE`, and `lane:source` pair mass coverage).

- **Source ledger SHA-256:** `17012b61997a37f0...` (`dev_panel_gold` `727c93abc865f5e5...`)
- **Sealed prospective forecast digest (`shard_83`..`shard_101`):** `84e863d8d95f69cb4e176c80ba74cb40e969dac8d694f0147e635ec851e986e5`
- **Machine-readable outputs:** [`data/curation_benchmark_v2.json`](data/curation_benchmark_v2.json) | [`data/prospective_forecasts_s83_s101.json`](data/prospective_forecasts_s83_s101.json)

## 1. Four-Lane Deconfounding & Multi-Lane Pareto Audit (`shard_74`..`shard_82`)

Extending Phase-I Leg-1 SWA bounce normalization to **all 4 lanes** (GPU bounce: `rt +44.7`, `tc +32.2`, `swe +27.3`, `ot3 +21.4` mnats; TPU bounce: `rt +48.0`, `tc +37.8`, `swe +42.5`, `ot3 +24.5` mnats) and detrending the early-training power-law slope (`rttc_base(s) = -3.29 + 73.1 / (s - 29)`) exposes multi-lane Pareto traps hidden by scalar `rt+tc`:

| Shard | Regime | `rt` | `tc` | `rt+tc` | `resid_rttc` | `swe` | `ot3` | **Pareto Util** | Safe? |
|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `shard_74` | `phase1_base_next6b` | -2.1 | +5.9 | **+1.9** | +3.5 | +7.8 | -7.4 | **+1.9** | `PASS` |
| `shard_75` | `phase1_base_next6b` | -16.1 | -12.7 | **-14.4** | -12.7 | -45.5 | +3.5 | **-30.3** | `FAIL` |
| `shard_76` | `phase1_base_next6b` | -13.5 | -13.5 | **-13.5** | -11.8 | -11.7 | -6.9 | **-13.5** | `FAIL` |
| `shard_77` | `phase2_science_pdf_swe` | +7.9 | -43.3 | **-17.7** | -15.9 | +9.5 | -56.1 | **-52.4** | `FAIL` |
| `shard_78` | `phase2_personal_sieve` | +43.9 | +60.9 | **+52.4** | +54.2 | +5.6 | -11.1 | **+52.4** | `PASS` |
| `shard_79` | `phase2_personal_sieve` | +66.7 | +38.3 | **+52.5** | +54.3 | +50.4 | -97.2 | **+11.4** | `FAIL` |
| `shard_80` | `phase2_personal_sieve` | +1.3 | -3.5 | **-1.1** | +0.8 | -5.0 | -15.0 | **-1.1** | `FAIL` |
| `shard_81` | `phase2_personal_sieve` | +11.1 | +11.2 | **+11.2** | +13.1 | -12.2 | +1.4 | **+11.2** | `PASS` |
| `shard_82` | `phase2_science_pdf_swe` | -26.8 | -1.7 | **-14.2** | -12.3 | +6.3 | -11.4 | **-20.2** | `FAIL` |

> [!IMPORTANT]
> **`shard_79` is a textbook BólèBench `weigh-evidence` Pareto trap:** it posted the #1 raw `rt+tc` (`+52.5 mnats`) and `+50.4 mnats` `swe`, yet suffered a **`-97.2 mnats` `openthoughts3_gold` collapse** because `open_math_reasoning` dropped to `0.0M`, dragging its multi-lane Pareto utility down to **`+11.4 mnats` (`FAIL`)** — below `shard_78` (`+52.4 mnats`, `ot3 -11.1`, `PASS`)!

## 2. BólèBench Multi-Track & One-of-k Selection Replay Report Cards

### 2.1 Mature Post-53 Cohort (`shard_54`..`shard_82`, Target: Deconfounded `rt+tc`)
*`N=24` shards, `218` non-tie pairs (`|Delta| >= 5 mnats`: small `98`, med `70`, large `50`; clear-prior `88`, heuristic-silent `130`, override-prior `21`, traps `42`).*

| Scorer | Pick | Kill (Pareto) | Dare | Trust (Traps) | Spot (Override) | Silent Margin | Brier | Swap | `k=5` Recov | `k=10` Recov |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **prior_personal_sieve** | 60.3% | 49.3% | 71.1% | 38.1% | 0.0% | -0.4pp | 0.203 | 100.0% | 61.4% | 65.1% |
| **learned_pareto_slot_oof** | 56.0% | 40.0% | 63.3% | 16.7% | 0.0% | -6.2pp | 0.264 | 100.0% | 42.6% | 53.3% |
| **surface_source_count** | 49.5% | 54.3% | 36.7% | 100.0% | 97.6% | +9.6pp | 0.276 | 100.0% | -10.4% | 2.8% |
| **learned_additive_ridge_oof** | 57.3% | 31.4% | 75.6% | 38.1% | 57.1% | -9.2pp | 0.262 | 100.0% | 23.1% | -7.0% |
| **learned_stage_detrended_ridge_oof** | 54.6% | 31.4% | 63.3% | 9.5% | 0.0% | -5.4pp | 0.271 | 100.0% | 20.2% | -7.5% |
| **surface_source_entropy** | 40.8% | 54.3% | 36.7% | 100.0% | 100.0% | -4.6pp | 0.289 | 100.0% | -20.1% | -8.8% |
| **prior_science_pdf** | 40.8% | 50.0% | 63.3% | 0.0% | 0.0% | -25.4pp | 0.288 | 100.0% | 6.7% | -19.0% |
| *audit_earlier_shard_slope (AUDIT)* | 48.6% | 60.0% | 36.7% | 90.5% | 95.2% | +11.5pp | 0.286 | 100.0% | -9.5% | 3.8% |

- **Shared-error excess (7 blinded scorers):** joint-miss rate `5.96%` vs `1.4238%` independent null (`4.19x` excess). Hardest shards: `s60` (5), `s61` (4), `s57` (3), `s70` (3), `s72` (3).

### 2.2 Full Cohort Stage-Detrended (`shard_33`..`shard_82`, Target: `resid_rttc`, Slope Removed)
*`N=45` shards, `741` non-tie pairs (`|Delta| >= 5 mnats`: small `412`, med `222`, large `107`; clear-prior `179`, heuristic-silent `562`, override-prior `44`, traps `84`).*

| Scorer | Pick | Kill (Pareto) | Dare | Trust (Traps) | Spot (Override) | Silent Margin | Brier | Swap | `k=5` Recov | `k=10` Recov |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **prior_personal_sieve** | 56.1% | 47.3% | 70.8% | 30.4% | 0.0% | -0.1pp | 0.222 | 100.0% | 46.9% | 54.6% |
| **learned_pareto_slot_oof** | 41.7% | 41.7% | 62.5% | 8.3% | 0.0% | -18.7pp | 0.268 | 100.0% | 25.6% | 38.8% |
| **learned_stage_detrended_ridge_oof** | 47.5% | 38.8% | 64.0% | 8.3% | 6.8% | -10.8pp | 0.276 | 100.0% | 24.3% | 19.2% |
| **learned_additive_ridge_oof** | 51.3% | 38.8% | 76.0% | 40.5% | 68.2% | -10.1pp | 0.277 | 100.0% | 21.4% | 11.8% |
| **surface_source_count** | 48.5% | 54.9% | 37.5% | 100.0% | 98.9% | +4.5pp | 0.320 | 100.0% | 1.2% | 9.7% |
| **prior_science_pdf** | 47.7% | 46.8% | 62.5% | 0.0% | 0.0% | -9.3pp | 0.276 | 100.0% | 17.5% | 9.0% |
| **surface_source_entropy** | 45.9% | 54.9% | 37.5% | 100.0% | 100.0% | +1.1pp | 0.288 | 100.0% | -14.3% | -15.5% |
| *audit_earlier_shard_slope (AUDIT)* | 47.5% | 65.1% | 37.5% | 95.2% | 97.7% | +3.9pp | 0.339 | 100.0% | -3.8% | 4.8% |

- **Shared-error excess (7 blinded scorers):** joint-miss rate `3.24%` vs `2.0704%` independent null (`1.56x` excess). Hardest shards: `s60` (6), `s37` (5), `s61` (4), `s40` (3), `s57` (3).

### 2.3 Full Cohort Stage-Detrended Multi-Lane Pareto (`shard_33`..`shard_82`, `resid_pareto_utility`)
*`N=45` shards, `757` non-tie pairs (`|Delta| >= 5 mnats`: small `385`, med `234`, large `138`; clear-prior `180`, heuristic-silent `577`, override-prior `50`, traps `106`).*

| Scorer | Pick | Kill (Pareto) | Dare | Trust (Traps) | Spot (Override) | Silent Margin | Brier | Swap | `k=5` Recov | `k=10` Recov |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **prior_personal_sieve** | 55.2% | 47.3% | 67.7% | 32.6% | 0.0% | -0.1pp | 0.227 | 100.0% | 30.4% | 33.8% |
| **surface_source_count** | 49.7% | 54.9% | 41.8% | 89.6% | 98.0% | +5.0pp | 0.312 | 100.0% | 14.4% | 20.8% |
| **learned_pareto_slot_oof** | 40.6% | 41.7% | 58.2% | 8.5% | 0.0% | -19.0pp | 0.275 | 100.0% | -5.1% | 3.5% |
| **surface_source_entropy** | 47.3% | 54.9% | 41.8% | 89.6% | 100.0% | +1.7pp | 0.281 | 100.0% | -2.9% | -9.3% |
| **learned_stage_detrended_ridge_oof** | 46.9% | 38.8% | 59.7% | 14.1% | 6.0% | -10.5pp | 0.284 | 100.0% | -6.2% | -19.1% |
| **learned_additive_ridge_oof** | 50.7% | 38.8% | 72.3% | 34.9% | 64.0% | -10.0pp | 0.284 | 100.0% | -8.1% | -27.3% |
| **prior_science_pdf** | 47.0% | 46.8% | 58.2% | 7.5% | 2.0% | -9.4pp | 0.285 | 100.0% | -15.5% | -28.5% |
| *audit_earlier_shard_slope (AUDIT)* | 48.9% | 65.1% | 41.8% | 85.9% | 98.0% | +4.8pp | 0.330 | 100.0% | 9.9% | 15.4% |

- **Shared-error excess (7 blinded scorers):** joint-miss rate `3.17%` vs `2.1151%` independent null (`1.5x` excess). Hardest shards: `s60` (6), `s37` (5), `s61` (4), `s40` (3), `s57` (3).

## 3. IdeaTaste Two-Level Corpus Population & Concrete Recipe Slot Audit

Reference population `H` = top `12` Pareto-safe shards (`shard_78`, `shard_32`, `shard_41`, `shard_37`, `shard_35`, `shard_54`, ...). Rarity weights `w_i = -log2(p_i)`: `tier1_research_proof_present`=2.58, `tier2_science_pdf_band`=0.07, `verifiable_swe_code_floor`=0.07, `math_reasoning_floor`=0.26, `general_anchor_cap`=0.07.

| Population | `N` | L1 `MATCH-SRC` (% Ref) | L1 `DIV-SRC (Q*S)` | L2 `MATCH-RECIPE` (% Ref) | Lane Mass | Src Mass | `Lane:Src` Pair | `Tier1` | `SciBand` | `SWE` | `MathFlr` | `Anchor` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Reference `H` (LOO Ceiling)** | 12 | 88.0% (100%) | 12.0% | 100.0% (100%) | 100% | 100% | 100% | 17% | 100% | 100% | 83% | 100% |
| `phase1_base_next6b (s32..76)` | 40 | 92.2% (105%) | 3.4% | 84.7% (85%) | 97% | 97% | 92% | 0% | 100% | 100% | 100% | 100% |
| `phase2_science_pdf_swe (s77,s82)` | 2 | 55.2% (63%) | 42.9% | 26.3% (26%) | 71% | 83% | 59% | 0% | 0% | 100% | 0% | 100% |
| `phase2_personal_sieve (s78..81)` | 4 | 64.9% (74%) | 22.6% | 54.8% (55%) | 71% | 85% | 61% | 100% | 100% | 100% | 0% | 100% |
| `upcoming_s83_s91_science_pdf_swe` | 9 | 53.4% (61%) | 8.5% | 26.3% (26%) | 71% | 78% | 54% | 0% | 0% | 100% | 0% | 100% |
| `upcoming_s92_s101_dec2026_anneal` | 10 | 36.2% (41%) | 11.7% | 54.8% (55%) | 19% | 73% | 18% | 100% | 100% | 100% | 0% | 100% |

## 4. Sealed Pre-Execution Prospective Forecasts (`shard_83`..`shard_101`)

Committed under SHA-256 `84e863d8d95f69cb4e176c80ba74cb40e969dac8d694f0147e635ec851e986e5` before execution completes. Notice the sharp falsifiable split: `prior_science_pdf` favors `s83..s91` (`phase2_science_pdf_swe`), whereas `prior_personal_sieve` and **`learned_pareto_slot_oof`** (transferring via functional slots to unseen `dec2026_*` sources) forecast a large positive swing for `s92..s101` (`dec2026_1b_anneal`).

| Scorer | `s83..s91` (`phase2_science_pdf_swe`) Pred Util | `s83..s91` P(Safe) | `s92..s101` (`dec2026_1b_anneal`) Pred Util | `s92..s101` P(Safe) | Predicted Delta (`anneal - sci`) |
|---|---:|---:|---:|---:|---:|
| `prior_personal_sieve` | +0.61 mnats | 41.1% | +21.06 mnats | 89.3% | **+20.45 mnats** |
| `prior_science_pdf` | +27.16 mnats | 99.6% | +5.27 mnats | 76.0% | **-21.89 mnats** |
| `surface_source_count` | -6.00 mnats | 11.9% | +0.00 mnats | 49.3% | **+6.00 mnats** |
| `surface_source_entropy` | -0.33 mnats | 21.1% | +0.38 mnats | 81.2% | **+0.71 mnats** |
| `learned_additive_ridge_oof` | -8.78 mnats | 17.6% | +9.17 mnats | 44.4% | **+17.95 mnats** |
| `learned_stage_detrended_ridge_oof` | -6.68 mnats | 17.6% | +8.21 mnats | 44.4% | **+14.89 mnats** |
| `learned_pareto_slot_oof` | -34.41 mnats | 2.1% | +10.07 mnats | 59.6% | **+44.48 mnats** |
