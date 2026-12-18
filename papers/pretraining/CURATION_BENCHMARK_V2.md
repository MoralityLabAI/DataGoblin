# DataGoblin Data Curation Benchmark v2 (`BoleBench x IdeaTaste` on Aleph-A-1B `shard_32`..`shard_103`)

Upgrades DataGoblin's `SHARD_GAIN_INDEX.md` from single-source correlation into an audited, multi-track, two-level data-curation benchmark spanning `11.209B` tokens (`shard_32`..`shard_103`, `66` evaluated shards with full 4-lane `dev_panel_gold` receipts), grounded in:
- **BólèBench (ICLR 2027 submission):** five decision tracks (`Pick / Kill / Dare / Trust / Spot`), near-tie removal (`|Delta| >= 5 mnats`), heuristic-silent margin, Brier/ECE calibration, A/B mirror stability, `one-of-k` Copeland selection replay, shared-error excess, and confound audits.
- **IdeaTaste (Zhong et al., arXiv:2611.03424v1):** two-level population evaluation separating **Level-1 Source Selection** (`MATCH-SOURCE`, `DIVERSITY-SOURCE = Q*S`) from **Level-2 Concrete Recipe Allocation** (rarity-weighted 5-slot `MATCH-RECIPE`, `DIVERSITY-RECIPE`, and `lane:source` pair mass coverage).

- **Source ledger SHA-256:** `42af605a2d759ee1...` (`dev_panel_gold` `727c93abc865f5e5...`)
- **Machine-readable outputs:** [`data/curation_benchmark_v2.json`](data/curation_benchmark_v2.json) | [`data/prospective_forecasts_s83_s101.json`](data/prospective_forecasts_s83_s101.json) | [`data/prospective_grade_s83_s101.json`](data/prospective_grade_s83_s101.json)

## 1. Zero-Leakage Post-Cutoff Grade of Sealed `shard_83`..`101` Forecasts

Graded fail-closed against immutable pre-execution commitment SHA-256 `84e863d8d95f69cb4e176c80ba74cb40e969dac8d694f0147e635ec851e986e5` (committed from `shard_32`..`82` BEFORE inspecting any `shard_83`..`103` evaluation). Both **exact pre-hotswap** (`s83..97`, `N=15`) and **all realized** (`s83..100`, `N=18`) slices are reported:

| Committed Scorer | `s83..97` Pareto Acc (Brier) | `s83..97` `rttc` Acc | `s83..100` Pareto Acc | Pred `s83..91` Util (P Safe) | Pred `s92..101` Util (P Safe) |
|---|---:|---:|---:|---:|---:|
| `surface_source_entropy` | **71.6%** (0.178) | 71.3% | **73.5%** | -0.3 (21%) | +0.4 (81%) |
| `learned_pareto_slot_oof` | **71.6%** (0.175) | 71.3% | **73.5%** | -34.4 (2%) | +10.1 (60%) |
| `surface_source_count` | **64.7%** (0.183) | 64.4% | **69.4%** | -6.0 (12%) | +0.0 (49%) |
| `learned_additive_ridge_oof` | **63.7%** (0.170) | 64.4% | **69.4%** | -8.8 (18%) | +9.2 (44%) |
| `learned_stage_detrended_ridge_oof` | **63.7%** (0.171) | 64.4% | **69.4%** | -6.7 (18%) | +8.2 (44%) |
| `prior_personal_sieve` | **69.6%** (0.172) | 68.3% | **68.7%** | +0.6 (41%) | +21.1 (89%) |
| `prior_science_pdf` | **29.4%** (0.496) | 30.7% | **31.3%** | +27.2 (100%) | +5.3 (76%) |

- **Realized `s83..91` (`phase2_science_pdf_swe`, `N=9`, constant LR `2.5e-4`):** mean `rttc = -22.12` mnats, mean Pareto util = **`-51.77` mnats**, Pareto-safe = `11.1%`. `learned_pareto_slot_oof` predicted `-34.4` mnats (`2%` safe), whereas `prior_science_pdf` predicted `+27.2` mnats (`100%` safe) and scored **`29.4%` (`0.496` Brier)**.
- **Realized `s92..97` (`dec2026_1b_anneal`, `N=6`, WSD anneal):** mean `rttc = +28.89` mnats, mean Pareto util = **`+27.75` mnats**, Pareto-safe = `83.3%`. Note: `s92..97` combines restored Tier-1 personal/research synthesis with WSD cosine LR decay; even at `s91 -> s92` (`lr = 2.445e-4`, `-2.2%` LR, zero SWA confound), `s92` jumped **`+39.4 mnats` `rttc`** (`+23.9 mnats` overall, 4/4 lanes positive).

## 2. Four-Lane Deconfounding & Multi-Lane Pareto Trajectory (`shard_77`..`shard_103`)

LR-scaled 4-lane Leg-1 bounce (`scale = end_lr / 2.5e-4`; GPU bounce: `rt +44.7, tc +32.2, swe +27.3, ot3 +21.4`; TPU bounce: `rt +48.0, tc +37.8, swe +42.5, ot3 +24.5` mnats) + power-law stage detrending (`rttc_base(s) = -3.29 + 73.1 / (s - 29)`):

| Shard | Regime | `rt` | `tc` | `rt+tc` | `swe` | `ot3` | **Pareto Util** | Safe? |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| `shard_77` | `phase2_science_pdf_swe` | +7.9 | -43.3 | **-17.7** | +9.5 | -56.1 | **-52.4** | `FAIL` |
| `shard_78` | `phase2_personal_sieve` | +43.9 | +60.9 | **+52.4** | +5.6 | -11.1 | **+52.4** | `PASS` |
| `shard_79` | `phase2_personal_sieve` | +66.7 | +38.3 | **+52.5** | +50.4 | -97.2 | **+11.4** | `FAIL` |
| `shard_80` | `phase2_personal_sieve` | +1.3 | -3.5 | **-1.1** | -5.0 | -15.0 | **-1.1** | `FAIL` |
| `shard_81` | `phase2_personal_sieve` | +11.1 | +11.2 | **+11.2** | -12.2 | +1.4 | **+11.2** | `PASS` |
| `shard_82` | `phase2_science_pdf_swe` | -26.8 | -1.7 | **-14.2** | +6.3 | -11.4 | **-20.2** | `FAIL` |
| `shard_83` | `phase2_science_pdf_swe` | -56.5 | -58.1 | **-57.3** | -53.6 | -13.9 | **-118.9** | `FAIL` |
| `shard_84` | `phase2_science_pdf_swe` | -28.1 | -4.3 | **-16.2** | +11.3 | -25.6 | **-28.0** | `FAIL` |
| `shard_85` | `phase2_science_pdf_swe` | -35.1 | -57.0 | **-46.0** | -48.0 | -20.1 | **-96.1** | `FAIL` |
| `shard_86` | `phase2_science_pdf_swe` | -8.6 | +17.7 | **+4.6** | +3.7 | -14.0 | **+4.6** | `PASS` |
| `shard_87` | `phase2_science_pdf_swe` | -26.2 | -23.1 | **-24.6** | -15.4 | -16.9 | **-35.4** | `FAIL` |
| `shard_88` | `phase2_science_pdf_swe` | -19.3 | -195.3 | **-107.3** | -42.7 | -24.6 | **-218.2** | `FAIL` |
| `shard_89` | `phase2_science_pdf_swe` | -15.8 | +145.8 | **+65.0** | +19.4 | +1.3 | **+64.6** | `FAIL` |
| `shard_90` | `phase2_science_pdf_swe` | -14.2 | +6.8 | **-3.7** | +21.3 | -38.1 | **-15.3** | `FAIL` |
| `shard_91` | `phase2_science_pdf_swe` | -18.1 | -8.8 | **-13.5** | -2.5 | -31.3 | **-23.2** | `FAIL` |
| `shard_92` | `dec2026_1b_anneal` | +43.3 | +35.6 | **+39.4** | +9.2 | +7.5 | **+39.4** | `PASS` |
| `shard_93` | `dec2026_1b_anneal` | -2.2 | +3.3 | **+0.5** | +2.0 | -9.6 | **+0.5** | `PASS` |
| `shard_94` | `dec2026_1b_anneal` | +52.4 | +41.9 | **+47.1** | +29.2 | -28.7 | **+40.3** | `FAIL` |
| `shard_95` | `dec2026_1b_anneal` | +25.7 | +22.0 | **+23.9** | -4.0 | +8.1 | **+23.9** | `PASS` |
| `shard_96` | `dec2026_1b_anneal` | +16.1 | +4.8 | **+10.4** | +22.4 | +11.5 | **+10.4** | `PASS` |
| `shard_97` | `dec2026_1b_anneal` | +62.4 | +41.5 | **+51.9** | +36.2 | +37.6 | **+51.9** | `PASS` |
| `shard_98` | `oaimath_twingold_lucid_anneal` | +19.1 | +5.8 | **+12.5** | +4.0 | +1.9 | **+12.5** | `PASS` |
| `shard_99` | `oaimath_twingold_lucid_anneal` | -5.9 | +2.5 | **-1.7** | +12.6 | +3.6 | **-1.7** | `FAIL` |
| `shard_100` | `oaimath_twingold_lucid_anneal` | +20.9 | +18.2 | **+19.5** | +15.3 | +9.7 | **+19.5** | `PASS` |
| `shard_102` | `full_monty_neurips_tsinghua_anneal` | +28.1 | +16.4 | **+22.3** | +8.4 | -0.1 | **+22.3** | `PASS` |
| `shard_103` | `full_monty_neurips_tsinghua_anneal` | +52.6 | +25.0 | **+38.8** | +12.9 | +0.2 | **+38.8** | `PASS` |

## 3. BólèBench Multi-Track & One-of-k Selection Replay Report Cards

### 3.1 Constant-LR Mature Cohort (`shard_54`..`shard_91`, Zero LR Confound, Target: `rttc`)
*`N=33` shards, `444` non-tie pairs (`|Delta| >= 5 mnats`: small `145`, med `119`, large `180`; clear-prior `130`, heuristic-silent `314`, override-prior `29`, traps `181`).*

| Scorer | Pick | Kill (Pareto) | Dare | Trust (Traps) | Spot (Override) | Silent Margin | Brier | Swap | `k=5` Recov | `k=10` Recov |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **learned_pareto_slot_oof** | 69.6% | 59.1% | 79.7% | 97.2% | 51.7% | +15.0pp | 0.220 | 100.0% | 51.9% | 51.9% |
| **prior_personal_sieve** | 58.1% | 52.3% | 58.2% | 55.5% | 0.0% | +0.0pp | 0.218 | 100.0% | 44.9% | 50.4% |
| **learned_stage_detrended_ridge_oof** | 68.7% | 47.7% | 73.7% | 84.5% | 51.7% | +12.1pp | 0.224 | 100.0% | 54.9% | 44.6% |
| **learned_additive_ridge_oof** | 69.1% | 47.7% | 75.4% | 86.7% | 51.7% | +12.7pp | 0.222 | 100.0% | 55.1% | 44.6% |
| **surface_source_count** | 61.2% | 63.6% | 61.2% | 100.0% | 70.7% | +15.9pp | 0.235 | 100.0% | 12.0% | 12.2% |
| **surface_source_entropy** | 57.2% | 63.6% | 61.2% | 100.0% | 72.4% | +10.5pp | 0.243 | 100.0% | 4.9% | 4.8% |
| **prior_science_pdf** | 33.6% | 50.0% | 38.8% | 0.0% | 27.6% | -23.2pp | 0.416 | 100.0% | -51.9% | -43.7% |
| *audit_earlier_shard_slope (AUDIT)* | 59.9% | 59.1% | 61.2% | 97.8% | 69.0% | +15.6pp | 0.245 | 100.0% | 12.3% | 12.0% |

- **Shared-error excess (7 blinded scorers):** joint-miss rate `2.48%` vs `0.3342%` independent null (`7.41x` excess). Hardest shards: `s89` (7), `s61` (2), `s83` (2), `s87` (2), `s57` (1).

### 3.2 Constant-LR Stage-Detrended Pareto (`shard_33`..`shard_91`, Zero LR Confound, `resid_pareto`)
*`N=54` shards, `1174` non-tie pairs (`|Delta| >= 5 mnats`: small `445`, med `324`, large `405`; clear-prior `224`, heuristic-silent `950`, override-prior `58`, traps `405`).*

| Scorer | Pick | Kill (Pareto) | Dare | Trust (Traps) | Spot (Override) | Silent Margin | Brier | Swap | `k=5` Recov | `k=10` Recov |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **learned_additive_ridge_oof** | 63.9% | 53.3% | 78.5% | 84.7% | 62.1% | +8.5pp | 0.229 | 100.0% | 41.9% | 41.0% |
| **learned_pareto_slot_oof** | 67.9% | 56.7% | 81.7% | 95.8% | 62.1% | +15.0pp | 0.210 | 100.0% | 46.3% | 36.9% |
| **learned_stage_detrended_ridge_oof** | 65.0% | 53.3% | 75.9% | 83.5% | 62.1% | +9.9pp | 0.228 | 100.0% | 37.1% | 34.6% |
| **prior_personal_sieve** | 54.6% | 49.0% | 56.8% | 49.4% | 0.0% | +0.0pp | 0.232 | 100.0% | 29.0% | 34.4% |
| **surface_source_count** | 59.6% | 64.0% | 65.4% | 96.8% | 84.5% | +13.7pp | 0.264 | 100.0% | 40.3% | 31.6% |
| **surface_source_entropy** | 58.2% | 64.0% | 65.4% | 96.8% | 86.2% | +11.8pp | 0.244 | 100.0% | 29.9% | 17.1% |
| **prior_science_pdf** | 38.4% | 44.3% | 34.6% | 2.7% | 15.5% | -16.2pp | 0.406 | 100.0% | -85.5% | -102.3% |
| *audit_earlier_shard_slope (AUDIT)* | 58.4% | 68.7% | 65.4% | 95.6% | 84.5% | +12.7pp | 0.279 | 100.0% | 36.4% | 28.8% |

- **Shared-error excess (7 blinded scorers):** joint-miss rate `1.62%` vs `0.4251%` independent null (`3.81x` excess). Hardest shards: `s89` (7), `s37` (4), `s43` (3), `s39` (2), `s40` (2).

### 3.3 Full 11.209B Run Stage-Detrended Pareto (`shard_33`..`shard_103`, incl. WSD Anneal & Full Monty)
*`N=65` shards, `1756` non-tie pairs (`|Delta| >= 5 mnats`: small `554`, med `496`, large `706`; clear-prior `788`, heuristic-silent `968`, override-prior `131`, traps `635`).*

| Scorer | Pick | Kill (Pareto) | Dare | Trust (Traps) | Spot (Override) | Silent Margin | Brier | Swap | `k=5` Recov | `k=10` Recov |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **learned_pareto_slot_oof** | 75.2% | 59.7% | 82.4% | 92.1% | 34.4% | +15.9pp | 0.179 | 100.0% | 60.1% | 46.6% |
| **learned_stage_detrended_ridge_oof** | 68.2% | 57.7% | 73.0% | 81.1% | 43.5% | +8.0pp | 0.223 | 100.0% | 46.1% | 45.2% |
| **prior_personal_sieve** | 65.0% | 58.4% | 61.4% | 63.1% | 0.0% | +0.0pp | 0.193 | 100.0% | 49.6% | 44.6% |
| **learned_additive_ridge_oof** | 69.3% | 57.7% | 77.5% | 84.1% | 43.5% | +10.3pp | 0.226 | 100.0% | 52.4% | 44.4% |
| **surface_source_count** | 50.6% | 58.6% | 66.3% | 79.8% | 68.3% | +13.3pp | 0.318 | 100.0% | 16.6% | 13.9% |
| **surface_source_entropy** | 50.5% | 61.4% | 66.3% | 79.7% | 71.0% | +11.4pp | 0.279 | 100.0% | 13.1% | 5.0% |
| **prior_science_pdf** | 45.3% | 46.1% | 30.5% | 1.9% | 40.5% | -15.7pp | 0.391 | 100.0% | -63.9% | -86.6% |
| *audit_earlier_shard_slope (AUDIT)* | 42.9% | 61.0% | 54.3% | 63.0% | 76.3% | +12.2pp | 0.410 | 100.0% | 10.9% | 11.0% |

- **Shared-error excess (7 blinded scorers):** joint-miss rate `1.42%` vs `0.2230%` independent null (`6.38x` excess). Hardest shards: `s89` (7), `s93` (4), `s61` (4), `s43` (3), `s37` (2).

## 4. IdeaTaste Two-Level Corpus Population & Concrete Recipe Slot Audit (All 6 Regimes)

Reference population `H` = top `17` Pareto-safe shards (`shard_78`, `shard_97`, `shard_32`, `shard_92`, `shard_103`, `shard_41`, ...). Rarity weights `w_i = -log2(p_i)`: `tier1_research_proof_present`=0.92, `tier2_science_pdf_band`=0.18, `verifiable_swe_code_floor`=0.18, `math_reasoning_floor`=1.09, `general_anchor_cap`=0.07.

| Population | `N` | L1 `MATCH-SRC` (% Ref) | L1 `DIV-SRC (Q*S)` | L2 `MATCH-RECIPE` (% Ref) | `Tier1` | `SciBand` | `SWE` | `MathFlr` | `Anchor` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Reference `H` (LOO Ceiling)** | 17 | 87.2% (100%) | 13.8% | 100.0% (100%) | 53% | 88% | 88% | 47% | 100% |
| `phase1_base_next6b (s32..76)` | 40 | 74.7% (86%) | 3.5% | 61.6% (62%) | 0% | 100% | 100% | 100% | 100% |
| `phase2_science_pdf_swe (s77,s82..91)` | 11 | 47.4% (54%) | 8.7% | 16.7% (17%) | 0% | 0% | 100% | 0% | 100% |
| `phase2_personal_sieve (s78..81)` | 4 | 54.5% (62%) | 25.1% | 66.4% (66%) | 100% | 100% | 100% | 0% | 100% |
| `dec2026_1b_anneal (s92..97)` | 6 | 61.3% (70%) | 20.0% | 66.4% (66%) | 100% | 100% | 100% | 0% | 100% |
| `oaimath_twingold_lucid (s98..100)` | 3 | 49.9% (57%) | 31.9% | 55.1% (55%) | 100% | 0% | 100% | 0% | 100% |
| `full_monty_neurips_tsinghua (s102..103)` | 2 | 35.2% (40%) | 27.7% | 55.1% (55%) | 100% | 100% | 0% | 0% | 100% |
| `upcoming_s104_full_monty` | 1 | 34.9% (40%) | 55.3% | 55.1% (55%) | 100% | 100% | 0% | 0% | 100% |
