# Aleph-A-1B Shard Gain & Source Attribution Index (`shard_20`–`shard_103`, `11.209B` Tokens)

Quantitative index mapping which pretraining shards and corpus sources produced the largest `dev_panel_gold` NLL drops on **`research_taste_gold` (`rt`)** and **`teichai_frontier_gold` (`tc`)**, built as the empirical seed for a learned data-curation scoring system.

- **Canonical machine-readable index:** [`data/shard_gain_index.json`](data/shard_gain_index.json)
- **Eval pin:** `dev_panel_gold` (`65,536` pos/lane, SHA-256 `727c93abc865f5e53194654253763479c4bb6179eb8e2c9e29017384c9f10da7`)
- **Sign convention:** `gain (mnats) = -1000 × ΔNLL` (positive = NLL improved / dropped). `rt+tc` is the equal-weight mean of `research_taste_gold` and `teichai_frontier_gold` gains.
- **Deconfounding:** Het DiLoCo outer averaging (`0.5/0.5`, `2/3–1/3`, `0.75/0.25`) adds `~50–70 mnats` of SWA variance cancellation on merge, while stepping away from a merged anchor on Leg-1 adds a constant-LR unmerge bounce (Phase I median: GPU `+44.7 mnats` `rt` / `+32.2 mnats` `tc`; TPU `+48.0 mnats` `rt` / `+37.8 mnats` `tc`). We therefore separate **(1) direct unmerged→unmerged single-shard transitions**, **(2) anchor-normalized Leg-1 excess gains**, and **(3) canonical merged→merged rounds per shard**.

## 1. Headline Natural Experiment (`shard_74`–`shard_82`): What Drove the `< 2.10` Plunge?

At constant LR (`2.5e-4`), the corpus shifted at `shard_77` from Phase I into Phase II (`common_pile_pes2o`, `intellect3_science`, `finepdfs_edu`, SWE traces), and heavy **`personal_sieve_prose` + `personal_sieve_lean`** (`15.8M–21.1M/shard`) entered specifically on **`shard_78`–`shard_81`** before tapering to `1.3M` residual prose (`0.0M` lean) on `shard_82` and `0.0M` on `shard_83`–`shard_91`. This creates a direct natural ablation:

| Shard | Regime | Signal Type | `rt` gain (mnats) | `tc` gain (mnats) | `rt+tc` (mnats) | `pers_prose` | `pers_lean` | `pes2o` | `intellect3` | `finepdfs` | `SWE` | `goedel` |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `shard_74` | `phase1_base_next6b` | `leg1_excess_GPU` | -2.1 | +5.9 | **+1.9** | 0.0M | 0.0M | 12.8M | 12.5M | 6.1M | 11.4M | 1.6M |
| `shard_75` | `phase1_base_next6b` | `diloco_leg_unmerged_to_unmerged` | -16.1 | -12.7 | **-14.4** | 0.0M | 0.0M | 12.6M | 11.7M | 6.3M | 12.2M | 1.7M |
| `shard_76` | `phase1_base_next6b` | `leg1_excess_TPU` | -13.5 | -13.5 | **-13.5** | 0.0M | 0.0M | 12.7M | 11.8M | 5.9M | 12.0M | 1.6M |
| `shard_77` | `phase2_science_pdf_swe` | `leg1_excess_GPU` | +7.9 | -43.3 | **-17.7** | 0.0M | 0.0M | 19.9M | 19.1M | 17.0M | 16.3M | 0.0M |
| `shard_78` | `phase2_personal_sieve` | `diloco_leg_unmerged_to_unmerged` | +43.9 | +60.9 | **+52.4** | 6.1M | 9.8M | 16.4M | 15.9M | 19.0M | 16.0M | 0.7M |
| `shard_79` | `phase2_personal_sieve` | `leg1_excess_TPU` | +66.7 | +38.3 | **+52.5** | 8.5M | 12.6M | 16.0M | 15.4M | 17.4M | 15.5M | 0.9M |
| `shard_80` | `phase2_personal_sieve` | `leg1_excess_GPU` | +1.3 | -3.5 | **-1.1** | 5.4M | 13.4M | 16.9M | 16.3M | 19.1M | 15.6M | 1.2M |
| `shard_81` | `phase2_personal_sieve` | `diloco_leg_unmerged_to_unmerged` | +11.1 | +11.2 | **+11.2** | 8.0M | 7.8M | 15.8M | 15.6M | 19.4M | 15.6M | 5.1M |
| `shard_82` | `phase2_science_pdf_swe` | `leg1_excess_TPU` | -26.8 | -1.7 | **-14.2** | 1.3M | 0.0M | 18.1M | 17.6M | 20.2M | 15.9M | 11.2M |

**Key empirical observations from `shard_74`–`shard_82` (observational, not isolated causal proof):**
1. **The gain appeared when `personal_sieve_prose` (`6.1M`) + `personal_sieve_lean` (`9.8M`) entered the mix on `shard_78`** (`+52.4 mnats`: `rt +43.9`, `tc +60.9`, unmerged→unmerged A100), immediately after `shard_77` (Phase II science/PDF/SWE *without* personal sieve) posted `-43.3 mnats` `tc` excess (`rt +7.9`).
2. **`shard_79` (TPU solo, `personal_sieve_prose = 8.5M` + `personal_sieve_lean = 12.6M`) beat its SWA-merged anchor solo (`+66.7` `rt` / `+38.3` `tc` excess = `+52.5` `rt+tc`)**, though `openthoughts3_gold` regressed sharply (`-97.2 mnats` excess) when `open_math_reasoning` dropped.
3. **Heterogeneity and co-movement caveat:** `shard_80` (one of the four `phase2_personal_sieve` shards, with `5.4M` prose + `13.4M` lean) did **not** improve the combined score (`-1.1 mnats`), while `shard_81` gained `+11.2 mnats` and `shard_82` (`1.3M` prose / `0.0M` lean, `goedel_pset 11.2M`) fell to `-14.2 mnats`. Because multiple Phase II sources shifted together, this natural ablation shows the gain *appeared when the personal sieve entered the mix* rather than proving the export acted alone.
4. **NLL vs. decision quality:** A `-0.06 nat` drop near `3.0 nats` is `~2%` lower loss (`~5.8%` lower perplexity) — a strong language-modeling signal, but **not** yet evidence that the model makes better research decisions. Controlled isolation requires the 3-arm checkpoint fork (`generic research prose` vs `single-researcher traces` vs `multi-researcher traces`, whole-researcher and whole-problem holdout) preregistered in [`configs/preregistrations/transferable_research_judgment_v1.yaml`](../../configs/preregistrations/transferable_research_judgment_v1.yaml).

## 2. Regime Summary (`shard_32`–`shard_103`, Single-Shard Deconfounded Signal)

| Regime | Shards (`N`) | Mean `rt` (mnats) | Mean `tc` (mnats) | Mean `rt+tc` (mnats) | Median `rt+tc` (mnats) |
|---|---:|---:|---:|---:|---:|
| `phase1_base_next6b` | 40 | +2.27 | +2.30 | **+2.29** | +1.65 |
| `phase2_science_pdf_swe` | 11 | -21.88 | -20.12 | **-21.00** | -16.19 |
| `phase2_personal_sieve` | 4 | +30.72 | +26.73 | **+28.73** | +31.77 |
| `dec2026_1b_anneal` | 6 | +32.94 | +24.84 | **+28.89** | +31.66 |
| `oaimath_twingold_lucid_anneal` | 3 | +11.35 | +8.82 | **+10.09** | +12.46 |
| `full_monty_neurips_tsinghua_anneal` | 2 | +40.35 | +20.72 | **+30.54** | +30.54 |

## 3. Top 15 Single-Shard Gains (`shard_21`–`shard_103`, Direct Unmerged→Unmerged, Zero SWA Confound)

| Rank | Shard | Regime | Worker | `rt` gain (mnats) | `tc` gain (mnats) | `rt+tc` (mnats) | `overall` (mnats) | Dominant Sources |
|---:|---|---|---|---:|---:|---:|---:|---|
| 1 | `shard_89` | `phase2_science_pdf_swe` | A100 | -15.8 | +145.8 | **+65.0** | +37.7 | `common_pile_pes2o` 19.4M, `finepdfs_edu` 19.3M, `intellect3_science` 18.2M, `goedel_pset` 15.1M |
| 2 | `shard_78` | `phase2_personal_sieve` | A100 | +43.9 | +60.9 | **+52.4** | +24.8 | `finepdfs_edu` 19.0M, `common_pile_pes2o` 16.4M, `intellect3_science` 15.9M, `personal_sieve_lean` 9.8M |
| 3 | `shard_94` | `dec2026_1b_anneal` | TPU | +52.4 | +41.9 | **+47.1** | +23.7 | `open_swe_traces` 11.5M, `gh_alpoge_rh_mirror` 11.3M, `common_pile_pes2o` 10.1M, `intellect3_science` 9.9M |
| 4 | `shard_32` | `phase1_base_next6b` | A100-40GB | +22.8 | +58.2 | **+40.5** | +117.2 | `wikipedia_en` 14.0M, `common_pile_pes2o` 13.1M, `intellect3_science` 12.5M, `open_math_reasoning` 9.1M |
| 5 | `shard_92` | `dec2026_1b_anneal` | A100 | +43.3 | +35.6 | **+39.4** | +23.9 | `common_pile_pes2o` 10.0M, `open_swe_traces` 9.8M, `intellect3_science` 9.6M, `open_science_reasoning_2` 9.4M |
| 6 | `shard_23` | `stage_neon3110m` | H100-80GB | +27.9 | +24.1 | **+26.0** | +15.5 | *(stage_neon3110m)* |
| 7 | `shard_41` | `phase1_base_next6b` | H100-80GB | +32.4 | +16.1 | **+24.2** | +18.5 | `common_pile_pes2o` 13.0M, `intellect3_science` 12.3M, `open_math_reasoning` 9.2M, `wikipedia_en` 7.0M |
| 8 | `shard_37` | `phase1_base_next6b` | RTX-PRO-6000-G4-96GB | +21.6 | +26.5 | **+24.0** | +19.2 | `common_pile_pes2o` 12.1M, `intellect3_science` 11.7M, `open_math_reasoning` 9.1M, `fineweb_edu_100bt` 7.1M |
| 9 | `shard_26` | `stage_neon3110m` | H100-80GB | +8.1 | +20.7 | **+14.4** | +6.1 | *(stage_neon3110m)* |
| 10 | `shard_35` | `phase1_base_next6b` | RTX-PRO-6000-G4-96GB | +6.3 | +20.7 | **+13.5** | +16.4 | `common_pile_pes2o` 11.9M, `intellect3_science` 11.4M, `open_math_reasoning` 9.1M, `wikipedia_en` 7.3M |
| 11 | `shard_54` | `phase1_base_next6b` | TPU | +19.2 | +5.6 | **+12.4** | +10.6 | `common_pile_pes2o` 13.2M, `intellect3_science` 12.0M, `numinamath_lean_trajs` 8.9M, `open_math_reasoning` 8.4M |
| 12 | `shard_47` | `phase1_base_next6b` | A100-40GB | +2.9 | +21.6 | **+12.3** | +7.7 | `common_pile_pes2o` 12.2M, `intellect3_science` 11.7M, `open_math_reasoning` 9.0M, `fineweb_edu_100bt` 7.3M |
| 13 | `shard_21` | `stage_neon3110m` | H100-80GB | +19.7 | +3.5 | **+11.6** | +6.4 | *(stage_neon3110m)* |
| 14 | `shard_29` | `stage_neon3110m` | A100-40GB | +26.0 | -2.9 | **+11.5** | +16.4 | *(stage_neon3110m)* |
| 15 | `shard_81` | `phase2_personal_sieve` | A100 | +11.1 | +11.2 | **+11.2** | +2.9 | `finepdfs_edu` 19.4M, `common_pile_pes2o` 15.8M, `intellect3_science` 15.6M, `personal_sieve_prose` 8.0M |

## 4. Canonical Merged Rounds Ranked by `rt+tc` Gain Per 100M-Token Shard (`shard_53`–`shard_103`)

| Rank | Round | Mode | Advance | `merged_rt` | `merged_tc` | `rt` gain/sh | `tc` gain/sh | **`rt+tc`/sh** | Weighted `pers` | Weighted `sci+pdf` |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `round_A76` | `2to1` | `s76→s79` (3sh) | 3.1104 | 2.2903 | +26.6 | +17.8 | **+22.2** | 12.4M | 52.0M |
| 2 | `round_A94` | `2to1_wsd` | `s94→s97` (3sh) | 3.0012 | 2.2086 | +19.0 | +12.7 | **+15.8** | 10.1M | 34.8M |
| 3 | `round_A100` | `2to1_wsd` | `s100→s103` (3sh) | 2.9223 | 2.1596 | +19.9 | +10.8 | **+15.4** | 16.3M | 46.3M |
| 4 | `round_A55` | `2to1` | `s53→s58` (5sh) | 3.2133 | 2.3601 | +15.1 | +13.3 | **+14.2** | 0.0M | 31.1M |
| 5 | `round_A91` | `2to1_wsd` | `s90→s94` (4sh) | 3.0581 | 2.2468 | +12.3 | +12.1 | **+12.2** | 12.4M | 35.3M |
| 6 | `round_A79` | `2to1` | `s79→s82` (3sh) | 3.0730 | 2.2548 | +12.4 | +11.8 | **+12.1** | 11.9M | 53.0M |
| 7 | `round_A70` | `1to1` | `s70→s72` (2sh) | 3.1732 | 2.3467 | +19.3 | +4.1 | **+11.7** | 0.0M | 31.2M |
| 8 | `round_A97` | `2to1_wsd` | `s97→s100` (3sh) | 2.9819 | 2.1922 | +6.5 | +5.5 | **+6.0** | 24.6M | 10.9M |
| 9 | `round_A70_promo` | `2to1_promo` | `s70→s73` (3sh) | 3.1914 | 2.3530 | +6.8 | +0.6 | **+3.7** | 0.0M | 31.3M |
| 10 | `round_A62` | `3to1` | `s62→s66` (4sh) | 3.1974 | 2.3583 | +4.4 | +0.6 | **+2.5** | 0.0M | 30.8M |
| 11 | `round_A73` | `2to1` | `s73→s76` (3sh) | 3.1901 | 2.3438 | +0.5 | +3.1 | **+1.8** | 0.0M | 30.8M |
| 12 | `round_A58` | `3to1` | `s58→s62` (4sh) | 3.2149 | 2.3608 | -0.4 | -0.2 | **-0.3** | 0.0M | 31.1M |
| 13 | `round_A66` | `3to1` | `s66→s70` (4sh) | 3.2118 | 2.3549 | -3.6 | +0.8 | **-1.4** | 0.0M | 31.3M |
| 14 | `round_A87` | `2to1` | `s87→s90` (3sh) | 3.1074 | 2.2953 | -2.5 | -5.4 | **-3.9** | 0.0M | 56.7M |
| 15 | `round_A84` | `2to1` | `s84→s87` (3sh) | 3.1000 | 2.2791 | -4.9 | -5.0 | **-5.0** | 0.0M | 57.1M |
| 16 | `round_A82` | `1to1` | `s82→s84` (2sh) | 3.0852 | 2.2642 | -6.1 | -4.7 | **-5.4** | 0.0M | 58.1M |

## 5. Source Correlations Against Constant-LR Mature Single-Shard `rt+tc` Gain (`shard_54`–`shard_91`, Zero LR Confound)

> [!NOTE]
> Sources active only inside Phase II (`shard_77`–`shard_82`) share block collinearity; use the Section 1 natural ablation (`shard_77` vs `shard_78`–`81` vs `shard_82`) to separate `personal_sieve` from base Phase II science/PDF/SWE sources.

| Source | Present (`N`) | Mean M (when >0) | Pearson `r` (`rt+tc`) | Spearman `ρ` (`rt+tc`) | Spearman `ρ` (`rt`) | Spearman `ρ` (`tc`) |
|---|---:|---:|---:|---:|---:|---:|
| `personal_sieve_prose` | 5 | 5.9M | **+0.422** | +0.322 | +0.327 | +0.372 |
| `personal_sieve_lean` | 4 | 10.9M | **+0.403** | +0.390 | +0.442 | +0.360 |
| `open_swe_traces` | 33 | 5.2M | **+0.122** | -0.101 | -0.151 | +0.050 |
| `numinamath_lean_trajs` | 21 | 9.1M | **+0.117** | +0.175 | +0.479 | +0.007 |
| `fineweb_edu_100bt` | 33 | 5.3M | **+0.115** | +0.160 | +0.336 | -0.046 |
| `open_r1_math` | 33 | 3.2M | **+0.111** | +0.342 | +0.386 | +0.145 |
| `infiwebmath_4plus` | 33 | 1.1M | **+0.108** | +0.245 | +0.276 | +0.136 |
| `wikipedia_en` | 33 | 4.8M | **+0.107** | +0.235 | +0.283 | +0.104 |
| `open_math_reasoning` | 33 | 4.9M | **+0.103** | +0.198 | +0.381 | +0.006 |
| `smollm_cosmopedia` | 18 | 6.0M | **+0.101** | +0.201 | +0.324 | +0.017 |
| `finemath_4plus` | 18 | 1.9M | **+0.094** | +0.123 | +0.234 | -0.051 |
| `proof_pile_2_owm` | 18 | 2.6M | **+0.093** | +0.099 | +0.209 | -0.048 |
| `opc_annealing_qa` | 18 | 0.0M | **+0.088** | +0.105 | +0.201 | -0.003 |
| `open_code_reasoning` | 18 | 0.6M | **+0.086** | +0.126 | +0.237 | -0.007 |

## 6. Realized Validation of `shard_83`–`shard_103` & Terminal `shard_104` Outlook

1. **`shard_83`–`shard_91` (`phase2_science_pdf_swe`, constant LR `2.5e-4`) confirmed the v1/v2 warning:** Every single canonical round regressed (`round_A82` `-5.4/sh`, `round_A84` `-4.9/sh`, `round_A87` `-3.9/sh` `rttc`; overall NLL rose `+24.1 mnats` from `2.0924 → 2.1165`) when `personal_sieve` dropped to `0M` and `science/PDF` overloaded to `58M/shard`.
2. **`shard_92`–`shard_97` (`dec2026_1b_anneal`, WSD cosine anneal) & `shard_98`–`shard_100` (`oaimath_twingold_lucid_anneal`):** Immediately rebounded at `s91 → s92` (`+39.4 mnats` `rttc` at `lr = 2.445e-4`, zero SWA confound) and drove canonical NLL down to `2.0330` (`rt 2.9819`, `tc 2.1922`, `swe 1.3908`, `ot3 1.5672`).
3. **`shard_101`–`shard_103` (`full_monty_neurips_tsinghua_anneal` — `NeurIPS 2026 + Tsinghua 2026 + curated authors/sites/Thinking Machines + frontier Lean`) broke the deceleration curve:** Even at tail `lr = 2.88e-5–3.96e-5` (`2.5×` lower LR than `round_A97`), `round_A100` re-accelerated `3.1×` on `rt` (`+19.9 mnats/sh` `rt`, `+15.4 mnats/sh` `rttc`, overall **`2.005021`**, `rt = 2.9223`, `tc = 2.1596`, `swe = 1.3729`, `ot3 = 1.5655`).
4. **See [`CURATION_BENCHMARK_V2.md`](CURATION_BENCHMARK_V2.md)** for the full BólèBench × IdeaTaste multi-track benchmark and zero-leakage grade of the SHA-256-sealed `shard_83`–`101` prospective forecasts.

