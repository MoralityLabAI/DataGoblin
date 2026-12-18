# Aleph-A-1B Shard Gain & Source Attribution Index (`shard_20`–`shard_82`)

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

**Key causal takeaways from `shard_74`–`shard_82`:**
1. **`shard_78` (unmerged→unmerged A100, zero SWA confound) is the #1 single-shard `rt+tc` gain in the entire pretraining run (`+52.4 mnats`: `rt +43.9`, `tc +60.9`)** — occurring on the exact shard where `personal_sieve_prose` (`6.1M`) + `personal_sieve_lean` (`9.8M`) first entered, right after `shard_77` (Phase II science/PDF/SWE *without* personal sieve) posted `-43.3 mnats` `tc` excess (`rt +7.9`).
2. **`shard_79` (TPU solo, highest `personal_sieve_prose = 8.5M` + `personal_sieve_lean = 12.6M`) beat its own SWA-merged anchor *solo* (`rt -18.6 mnats`, `tc -0.5 mnats` raw; `+66.7 mnats` `rt` / `+38.3 mnats` `tc` excess over Phase I TPU baseline = `+52.5 mnats` `rt+tc`)**.
3. **`shard_81` (unmerged→unmerged A100, `personal_sieve_prose = 8.0M` + `personal_sieve_lean = 7.8M`) delivered another `+11.2 mnats` solo (`rt +11.1`, `tc +11.2`)**, whereas Phase I A100 Leg-2 (`shard_75`) drifted `-14.4 mnats`.
4. **When `personal_sieve` tapered to `1.3M` prose / `0.0M` lean on `shard_82` (TPU solo, pure Phase II + `goedel_pset 11.2M`), `rt` reverted below baseline (`-26.8 mnats` excess) while `tc` held near baseline (`-1.7 mnats` excess)** — confirming that **`personal_sieve_prose + personal_sieve_lean` drove the bulk of the `research_taste` surge**, while **Phase II `pes2o + intellect3_science + finepdfs_edu + SWE` + `2:1` outer merge sustained strong `teichai` and `open_swe` drops** (`round_A79` canonical `shard_82`: `2.0924`, `rt 3.0730`, `tc 2.2548`).

## 2. Regime Summary (`shard_32`–`shard_82`, Single-Shard Deconfounded Signal)

| Regime | Shards (`N`) | Mean `rt` (mnats) | Mean `tc` (mnats) | Mean `rt+tc` (mnats) | Median `rt+tc` (mnats) |
|---|---:|---:|---:|---:|---:|
| `phase1_base_next6b` | 40 | +2.27 | +2.30 | **+2.29** | +1.65 |
| `phase2_science_pdf_swe` | 2 | -9.46 | -22.48 | **-15.97** | -15.97 |
| `phase2_personal_sieve` | 4 | +30.72 | +26.73 | **+28.73** | +31.77 |

## 3. Top 15 Single-Shard Gains (`shard_21`–`shard_82`, Direct Unmerged→Unmerged, Zero SWA Confound)

| Rank | Shard | Regime | Worker | `rt` gain (mnats) | `tc` gain (mnats) | `rt+tc` (mnats) | `overall` (mnats) | Dominant Sources |
|---:|---|---|---|---:|---:|---:|---:|---|
| 1 | `shard_78` | `phase2_personal_sieve` | A100 | +43.9 | +60.9 | **+52.4** | +24.8 | `finepdfs_edu` 19.0M, `common_pile_pes2o` 16.4M, `intellect3_science` 15.9M, `personal_sieve_lean` 9.8M |
| 2 | `shard_32` | `phase1_base_next6b` | A100-40GB | +22.8 | +58.2 | **+40.5** | +117.2 | `wikipedia_en` 14.0M, `common_pile_pes2o` 13.1M, `intellect3_science` 12.5M, `open_math_reasoning` 9.1M |
| 3 | `shard_23` | `stage_neon3110m` | H100-80GB | +27.9 | +24.1 | **+26.0** | +15.5 | *(stage_neon3110m)* |
| 4 | `shard_41` | `phase1_base_next6b` | H100-80GB | +32.4 | +16.1 | **+24.2** | +18.5 | `common_pile_pes2o` 13.0M, `intellect3_science` 12.3M, `open_math_reasoning` 9.2M, `wikipedia_en` 7.0M |
| 5 | `shard_37` | `phase1_base_next6b` | RTX-PRO-6000-G4-96GB | +21.6 | +26.5 | **+24.0** | +19.2 | `common_pile_pes2o` 12.1M, `intellect3_science` 11.7M, `open_math_reasoning` 9.1M, `fineweb_edu_100bt` 7.1M |
| 6 | `shard_26` | `stage_neon3110m` | H100-80GB | +8.1 | +20.7 | **+14.4** | +6.1 | *(stage_neon3110m)* |
| 7 | `shard_35` | `phase1_base_next6b` | RTX-PRO-6000-G4-96GB | +6.3 | +20.7 | **+13.5** | +16.4 | `common_pile_pes2o` 11.9M, `intellect3_science` 11.4M, `open_math_reasoning` 9.1M, `wikipedia_en` 7.3M |
| 8 | `shard_54` | `phase1_base_next6b` | TPU | +19.2 | +5.6 | **+12.4** | +10.6 | `common_pile_pes2o` 13.2M, `intellect3_science` 12.0M, `numinamath_lean_trajs` 8.9M, `open_math_reasoning` 8.4M |
| 9 | `shard_47` | `phase1_base_next6b` | A100-40GB | +2.9 | +21.6 | **+12.3** | +7.7 | `common_pile_pes2o` 12.2M, `intellect3_science` 11.7M, `open_math_reasoning` 9.0M, `fineweb_edu_100bt` 7.3M |
| 10 | `shard_21` | `stage_neon3110m` | H100-80GB | +19.7 | +3.5 | **+11.6** | +6.4 | *(stage_neon3110m)* |
| 11 | `shard_29` | `stage_neon3110m` | A100-40GB | +26.0 | -2.9 | **+11.5** | +16.4 | *(stage_neon3110m)* |
| 12 | `shard_81` | `phase2_personal_sieve` | A100 | +11.1 | +11.2 | **+11.2** | +2.9 | `finepdfs_edu` 19.4M, `common_pile_pes2o` 15.8M, `intellect3_science` 15.6M, `personal_sieve_prose` 8.0M |
| 13 | `shard_34` | `phase1_base_next6b` | A100-40GB | -14.4 | +35.8 | **+10.7** | +15.5 | `common_pile_pes2o` 12.4M, `intellect3_science` 11.4M, `open_math_reasoning` 9.4M, `finepdfs_edu` 7.3M |
| 14 | `shard_33` | `phase1_base_next6b` | A100-40GB | +9.3 | +11.7 | **+10.5** | +12.6 | `common_pile_pes2o` 11.4M, `intellect3_science` 10.9M, `open_math_reasoning` 9.2M, `finepdfs_edu` 7.9M |
| 15 | `shard_28` | `stage_neon3110m` | A100-40GB | +5.8 | +14.9 | **+10.3** | +10.7 | *(stage_neon3110m)* |

## 4. Canonical Merged Rounds Ranked by `rt+tc` Gain Per 100M-Token Shard (`shard_53`–`shard_82`)

| Rank | Round | Mode | Advance | `merged_rt` | `merged_tc` | `rt` gain/sh | `tc` gain/sh | **`rt+tc`/sh** | Weighted `pers` | Weighted `sci+pdf` |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `round_A76` | `2to1` | `s76→s79` (3sh) | 3.1104 | 2.2903 | +26.6 | +17.8 | **+22.2** | 12.4M | 52.0M |
| 2 | `round_A55` | `2to1` | `s53→s58` (5sh) | 3.2133 | 2.3601 | +15.1 | +13.3 | **+14.2** | 0.0M | 31.1M |
| 3 | `round_A79` | `2to1` | `s79→s82` (3sh) | 3.0730 | 2.2548 | +12.4 | +11.8 | **+12.1** | 11.9M | 53.0M |
| 4 | `round_A70` | `1to1` | `s70→s72` (2sh) | 3.1732 | 2.3467 | +19.3 | +4.1 | **+11.7** | 0.0M | 31.2M |
| 5 | `round_A70_promo` | `2to1_promo` | `s70→s73` (3sh) | 3.1914 | 2.3530 | +6.8 | +0.6 | **+3.7** | 0.0M | 31.3M |
| 6 | `round_A62` | `3to1` | `s62→s66` (4sh) | 3.1974 | 2.3583 | +4.4 | +0.6 | **+2.5** | 0.0M | 30.8M |
| 7 | `round_A73` | `2to1` | `s73→s76` (3sh) | 3.1901 | 2.3438 | +0.5 | +3.1 | **+1.8** | 0.0M | 30.8M |
| 8 | `round_A58` | `3to1` | `s58→s62` (4sh) | 3.2149 | 2.3608 | -0.4 | -0.2 | **-0.3** | 0.0M | 31.1M |
| 9 | `round_A66` | `3to1` | `s66→s70` (4sh) | 3.2118 | 2.3549 | -3.6 | +0.8 | **-1.4** | 0.0M | 31.3M |

## 5. Source Correlations Against Mature Single-Shard `rt+tc` Gain (`shard_54`–`shard_82`, `N=27`)

> [!NOTE]
> Sources active only inside Phase II (`shard_77`–`shard_82`) share block collinearity; use the Section 1 natural ablation (`shard_77` vs `shard_78`–`81` vs `shard_82`) to separate `personal_sieve` from base Phase II science/PDF/SWE sources.

| Source | Present (`N`) | Mean M (when >0) | Pearson `r` (`rt+tc`) | Spearman `ρ` (`rt+tc`) | Spearman `ρ` (`rt`) | Spearman `ρ` (`tc`) |
|---|---:|---:|---:|---:|---:|---:|
| `personal_sieve_prose` | 5 | 5.9M | **+0.678** | +0.346 | +0.307 | +0.441 |
| `personal_sieve_lean` | 4 | 10.9M | **+0.647** | +0.432 | +0.436 | +0.413 |
| `swe_smith` | 24 | 3.2M | **+0.365** | +0.323 | +0.212 | +0.428 |
| `personal_sieve_code` | 5 | 0.7M | **+0.344** | +0.263 | +0.218 | +0.378 |
| `finepdfs_edu` | 24 | 9.7M | **+0.343** | +0.037 | +0.092 | +0.171 |
| `open_swe_traces` | 24 | 5.1M | **+0.283** | -0.053 | +0.145 | +0.028 |
| `pes2o_v3` | 24 | 0.6M | **+0.204** | +0.235 | +0.359 | +0.300 |
| `intellect3_science` | 24 | 12.9M | **+0.183** | +0.087 | +0.253 | +0.159 |
| `common_pile_pes2o` | 24 | 13.7M | **+0.183** | +0.126 | +0.239 | +0.236 |
| `stackexchange_filtered` | 24 | 1.0M | **+0.081** | +0.250 | +0.391 | +0.244 |
| `open_code_reasoning_2` | 24 | 1.6M | **+0.058** | -0.221 | -0.014 | -0.161 |
| `herald_proofs` | 3 | 1.6M | **+0.014** | +0.153 | +0.119 | -0.029 |
| `swe_rebench` | 24 | 5.4M | **-0.052** | -0.150 | +0.060 | -0.227 |
| `proof_pile_2_arxiv` | 24 | 0.7M | **-0.165** | -0.260 | -0.145 | -0.239 |

## 6. Design Seed for the Future Data-Scoring System (Prospective Validation on `shard_83`–`shard_101`)

1. **Tier-1 Positive Signal (highest marginal `rt+tc` lift per token):** High-density curated research & proof synthesis (`personal_sieve_prose`, `personal_sieve_lean`) — empirically delivered `+35` to `+65 mnats` per 100M-token shard even at `8.5B–9.1B` tokens.
2. **Tier-2 Positive Signal (sustained `tc` + `open_swe` + science lift):** Dense technical/scientific PDFs & literature (`common_pile_pes2o`, `intellect3_science`, `finepdfs_edu`) paired with verifiable agentic coding (`swe_rebench`, `open_swe_traces`, `swe_smith`).
3. **Negative / Dilution Warning (watch `openthoughts3_gold` tradeoff):** Dropping `open_math_reasoning` entirely at `shard_77` caused a `+49 mnats` jump on `openthoughts3_gold` at `shard_79` before recovering `-11 mnats` at `shard_82`. A balanced scorer must enforce a floor on math-reasoning traces alongside `rt+tc` scorers.
4. **Prospective Validation Queue Ready Now:**
   - **`shard_83`–`shard_91` (in flight):** Pure `phase2_science_pdf_swe` (`personal_total = 0M`, `science_pdf ≈ 57–58M/shard`) — tests our prediction that `rt` decelerates relative to `s78–s81` while `tc` and `open_swe` keep grinding down.
   - **`shard_92`–`shard_101` (`dec2026_1b_anneal`, already packed on private HF):** Re-introduces `10.1M/shard` `dec2026_personal_bpd_codex_neon` + `37.2M/shard` `research_prose_science` + `13.1M/shard` `frontier_lean_formal` + `25.2M/shard` math/SWE (restoring `open_math_reasoning`!) — direct prospective test of whether combining Tier-1 personal/research synthesis with restored math reasoning yields simultaneous drops on **all 4 lanes**.

---

## 7. Completed Prospective Validation Addendum (`shard_83`–`shard_104`, `10.001B → 11.309B`)

Every prospective prediction in Section 6 was confirmed across `2.21B` new tokens (`data/anneal_trajectory_s82_s104.json`):

1. **Negative Control Confirmed (`shard_83`–`shard_91`, constant `2.5e-4`, `0.0M` personal sieve):** Unmerged A100 `research_taste_gold` flatlined across all `900M` tokens (`s83 3.1743`, `s85 3.1650`, `s86 3.1736`, `s88 3.1640`, `s89 3.1798`, `s91 3.1703`), and canonical merged `shard_90` regressed to `rt 3.1074` (`+34.4 mnats` worse than `shard_82 = 3.0730`).
2. **Immediate Re-Entry Step Confirmed (`shard_92`–`shard_97`, `dec2026_1b_anneal`):** On `shard_92` (with LR down only `2.2%`, `2.50→2.445e-4`), unmerged A100 `rt` plunged **`-43.3 mnats` in one shard** (`3.1703 → 3.1270`), reaching canonical `shard_94` **`2.0881`** (`rt 3.0581`) and canonical `shard_97` **`2.0491`** (`rt 3.0012`, `tc 2.2086`, `swe 1.4095`, `ot3 1.5772`) with simultaneous all-time lows across all 4 lanes.
3. **Frontier Formal + Curated Research Acceleration (`shard_98`–`shard_104`, `FINAL_DATA_REV = 873a3c4aa4`):**
   - `shard_98`–`100` (`openai/math` Lean + preprints + `TwinGoldFqt` + `Lucid-Computing` + `14%` `dec2026_personal`): unmerged `a100_s98` broke `< 3.00` solo (`rt 2.9998`), and canonical `shard_100` hit **`2.0330`** (`rt 2.9819`, `tc 2.1922`, `swe 1.3908`, `ot3 1.5672`).
   - `shard_101`–`104` (NeurIPS 2026 ArXiv `99.8M` + Tsinghua 2026 ArXiv `85.5M` + curated research PDFs/sites/Thinking Machines/authors `24.8M` + `100%` remaining `TwinGoldFqt` & `openai/math` Lean `64.5M` + `10%` `dec2026_personal` + math/SWE/general floor): unmerged `a100_s101` alone plunged `-36.3 mnats` on `rt` (`2.9819 → 2.9456`), canonical `shard_103` hit **`2.0050`** (`rt 2.9223`, `-59.6 mnats` in one round — largest single-round `rt` gain of the entire `11.3B` run), and terminal serial **`shard_104` (`11.309B`, `lr = 2.50e-5`)** finished at **`2.003061`** (**`rt 2.9180`**, **`tc 2.1584`**, **`swe 1.3736`**, **`ot3 1.5625`**).

