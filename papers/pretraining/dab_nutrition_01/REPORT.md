# DAB-NUTRITION-01 — Learning to Design Post-Training Diets

**Status:** Complete CPU/API-first benchmark, historical token-level ledger, deterministic verifier, `320`-episode root-disjoint gym (`4` strictly held-out OOD task families), `30,000,000`-sup-token proposed `Scale-05` manifest, and preregistered matched `2×2` ablation.
**Paid compute launched:** `\$0.00` (`paid_compute_launched = false`).
**Sealed eval exposure:** `false` (`cooldown_disjoint_200` excluded; zero sealed splits touched).
**NPU interference:** None (CPU-only pure Python/NumPy/Matplotlib/pytest).
**Branch:** `research/dab-nutrition-01` (base `origin/master@a0a78257`).

> [!IMPORTANT]
> **Provenance boundary (strict separation):**
> - **Measured GPU / packed-tensor receipts:** `Scale-03`, `Scale-04 v1`, and `Scale-04 v2` arrays, ledgers, BF16 natural-decoding evaluations, and `v3` export duplicate audits are **real measurements** (`receipts/historical_nutritional_ledger.json`).
> - **Simulator gym outcomes:** The `320`-episode pack-level curation gym (`train=160`, `dev=64`, `ood_heldout_families=96`) is explicitly tagged `"simulator_calibrated_from_historical_receipts"` — it tests feasibility gating, counterexample rejection, and OOD transfer of learned utility/risk ranking without falsely claiming new GPU training runs.
> - **Historical `Scale-04 v1 -> v2` confound:** `v2` simultaneously changed tool format, targeted skill replay, terminal share (`78.70% -> 12.29%`), and forward positions (`85.53M -> 145.03M`, **`+69.6%`**). It proves the combined repair package works; it does **not** identify an optimal replay ratio.

![DAB-NUTRITION-01 Summary Plot](figures/fig1_dab_nutrition_01.png)

## 1. Pinned Predecessors & Resolved Revisions

Every predecessor, checkpoint bank, and dataset revision was resolved and pinned prior to building the ledger:

| Asset | Repository / Source | Pinned Revision / SHA-256 | Role |
|---|---|---|---|
| Base weights (`step11344`) | `AlephFunk/aleph-10b-stage-100m-checkpoints` | `2ce9c4dcf2d75664dba51316c1f20f998f07a915` (`cca5dc2d...`) | Frozen BF16 parent base weights |
| Clean start adapter | `annot_v4_clean` | `c00414b65aafbc1572300de802fc99425728bac8810ac039816b156b1f2098b8` | Starting adapter for `Scale-03` |
| Scale-03 lineage | `patrickdugan/compactRSISequencer` | `81f5f3dd6ff05151e391846f9770ae5eb1e9828c` | `Scale-03` report, receipts, `Scale-04` runner |
| Scale-03 8K pack | `AlephFunk/aleph-sft-scale-03-pack-8k` (HF dataset) | `df896c4af1803ecaf3e913d34b1a72db2f36ba35` | `Scale-03` balanced 8K pack |
| Scale-04 v1 pack | `AlephFunk/dg-terminal-bench-30m-v1` (HF dataset) | `a515c0ed41cbb549270d44acbdf5234fde27a5da` | Deprecated `terminus-2` pack |
| Scale-04 v1 checkpoints | `AlephFunk/aleph-sft-scale-04-checkpoints` (HF model) | `babb54d9f14649b6a35ff9bcc81b3535a928d861` | `Scale-04 v1` H100 bank |
| Scale-04 v2 pack | `AlephFunk/dg-terminal-bench-30m-v2` (HF dataset) | `04758c3ee9381d19c7c6fa47c11030e785c178a4` | Normalized `<tool_call>` + replay pack |
| Scale-04 v2 checkpoints | `AlephFunk/aleph-sft-scale-04-v2-checkpoints` (HF model) | `9ea725153e4e49abfd7eacfbab4a064cbb336a36` | `Scale-04 v2` H100 bank |
| 8K specialization corpus | `AlephFunk/dg-specialization-pack-8k-v3` (HF dataset, live-resolved) | `f986d68e2ca28ebb1cf89e0ec7c38a2fa109b6f6` | Pinned specialization corpus (`2026-12-23`) |
| DataCurationBench v1 | `MoralityLabAI/DataGoblin` (`reports/datacuration_bench/REPORT.md`) | `e7c0e6b1f2ac846965d951ca1d41977b2b3d6365` | Exact-verifier baseline |
| NB43-DG-RCO-01 | `MoralityLabAI/DataGoblin` (`Gimme/nb43_dg_rco_01/REPORT.md`) | `d1e744364f2470e0f4074dea6fe4c19639c912e2` | `1M`-token `P1:C1` curriculum |
| NB43-OMEGA-ZETA-03 | `MoralityLabAI/DataGoblin` (`Gimme/nb43_omega_zeta_03/REPORT.md`) | `76c8be70618ed24b8bc1a24f33253b8a3d5adecd` | Protected floor & frozen control |
| REI-META-01 | `MoralityLabAI/DataGoblin` (`research/rei_meta_01/VERDICT.md`) | `0d0cf38b64c1d9753b095300ddc283b713e43c8b` | Periodic adaptation & drift gating |

Artifact integrity SHA-256 receipts:
- `receipts/historical_nutritional_ledger.json`: `119fe9496993fc8510aa919e1e170ea306b093edbf8a1cbdc0fe7b4c8f3ec225`
- `data/gym_manifest.json`: `67159e868b0350961de74bb32b978ed59c709c80c4c194aa5bb40c59207b534b`
- `receipts/nutrition_scorecard.json`: `0b7fad4660ae20521efe0e404ec8820675f9a0668d965ec2fb50e6e228e46028`
- `receipts/pack_manifest_scale05_30m_proposed.json`: `41d56bd30c6bccc2973110f3cf4831fb1d38b00b59ff30e0699b03c7e7cbc0ea`
- `receipts/preregistration_2x2_ablation.json`: `2f17d805301efff369b02609a3335287dbfba2b45b9362eb092fec96fb2945ce`

## 2. Reconstructed Token-Level Nutritional Ledger

Shared training contract across all three runs: frozen BF16 `step11344` (`cca5dc2d...`), `ALEPH_SCHEDULE_R2` unfused rank-16 per-slot LoRA (`336` tensors, `17,645,568` params), `PrimeRLLoRAMuon` (`lr=5e-5 -> 5e-6`, `beta=0.95`, `ns_steps=5`, `mbs=2`, `ga=4`, `seq_len=8192`, `uint16` `input_ids`, `uint8` `loss_mask`, `col0_supervised=0`).

### 2.1 Exact Pack Geometry, Composition (`800`-bin stratified sample), Dedup & Balance

| Metric | `Scale-03` (`55e17d86`) | `Scale-04 v1` (`992d9522`) | `Scale-04 v2` (`1e386535`) |
|---|---:|---:|---:|
| Parent adapter | `c00414b6` | `55e17d86` | `55e17d86` |
| `8K` bins / total forward pos | `16,668` / `136,544,256` | `10,441` / `85,532,672` | `17,704` / `145,031,168` (`+69.6%` vs `v1`) |
| Supervised tokens (`%` of pos) | `30,000,354` (`21.971%`) | `30,002,550` (`35.077%`) | `30,000,540` (`20.686%`) |
| Padding tokens (`%`) | `3,303,594` (`2.419%`) | `8,098,316` (`9.468%`) | `3,599,758` (`2.482%`) |
| Exact `<\|im_end\|>` stop tok (`%` of sup) | `192,326` (`0.6411%`) | `81,082` (`0.2703%`) | `219,698` (`0.7323%`) |
| `col0` / `<\|im_start\|>` / tool-result leaks | `0` / `0` / `0` | `0` / `0` / `0` | `0` / `0` / `0` |
| `terminus-2` schema spans (`800`-bin) | `0` | **`4,417 / 6,826` (`64.7%`)** | `0` |
| `<think>` open / close spans (`800`-bin) | `464 / 464` | **`3 / 0` (unclosed!)** | `326 / 326` |
| Tool-call JSON valid / invalid (`800`-bin) | `1,251 / 0` | `208 / 0` | `2,783 / 0` |
| Composition: answer / reasoning / tool_call / stop | `76.10 / 16.18 / 7.07 / 0.65%` | `98.98 / 0.03 / 0.72 / 0.27%` | `73.49 / 11.98 / 13.80 / 0.74%` |
| Ledger explicit `<think>` lane share | `31.017%` (`9.31M`) | `0.000%` | `19.843%` (`5.95M`) |
| Cooldown general replay | `32.69%` (`9.81M`) | `19.96%` (`5.99M`) | `39.49%` (`11.85M`) |
| Terminal total (`ext` + `practice` + `goal_mgmt`) | `4.21%` (`1.26M`) | **`78.70%` (`23.61M`)** | `12.29%` (`3.69M`) |
| Global unique roots / unique sup `%` | `111,637` / `85.688%` | `24,235` / `99.936%` | `97,042` / `84.255%` |
| Cross-lane dup sup tokens | `83,297` | `19,106` | `83,746` |
| Doc sup length `p10 / p50 / p90 / p99 / max` | `20 / 49 / 484 / 1606 / 2046` | `32 / 1153 / 2591 / 3328 / 5095` | `20 / 47 / 493 / 1586 / 2047` |
| Max quartile positional skew (`>1.15`) | `1.257` (`openreasoning_math`) | `1.152` (`ot_v1_terminus_topup`) | **`2.416` (`nem_norm_data_proc`)** |
| Highest repeat factors | `hs2_bt 10.0×`, `mrmb 8.0×`, `west 4.0×` | `goal_mgmt 1.72×` | `hs2_bt 12.0×`, `mrmb 10.0×`, `goal_mgmt 6.84×`, `west 5.0×`, `db_v2 4.61×`, `practice 3.56×` |
| `ultrafeedback_strict` winner balance | `A:5894 / B:5199` (`+13.4%` A!) | not included | `A:5894 / B:5199` (`+13.4%` A!) |
| Final raw training CE | n/a | **`0.9005` (LOW-CE TRAP!)** | `1.34282` (`+0.44232`) |

### 2.2 Measured BF16 Natural-Decoding Outcomes & Residual Regressions

| Benchmark | `Scale-03` | `Scale-04 v1` | `Scale-04 v2` | `v2 - v1` |
|---|---:|---:|---:|---|
| `distillbench_dev_16` strict (`dec / parsed / stop`) | `4/16` | **`0/16`** | **`13/16`** (`15/16 / 16/16 / 1.00`) | `0 -> 13/16` |
| `practice_dev_14` passed (`valid_tool_rate`) | `10/14` (`0.9592`) | **`0/14`** (`0.7561`) | **`9/14`** (`0.8958`) | `0 -> 9/14` (note `file_transform 4->2/4` vs `S03`) |
| `mrmb_dev_18` strict (`stop`) | `15/18` (`1.00`) | **`6/18`** (`0.8333`) | **`15/18`** (`1.00`) | `6 -> 15/18` |
| `nl_custody_gate_v1` (`false_admit`) | `43/80` (`FA=5`) | `35/80` (`FA=10`) | **`47/80`** (`FA=5`) | `35 -> 47/80` |
| `account_inky_dev_8` (`parsed|action|bal|full_close`) | `8|7|4|0` | `2|2|1|0` (`stop=0.375`) | **`8|7|6|1`** | `2 -> 8/8` parsed |
| `tb2_harbor_5` (`valid_tool_rate`) | `0/5` (`0.9259`) | `0/5` (`0.8000`) | `0/5` (**`0.9667`**) | `+0.1667` vtr |
| `blimp_300` | `253/300` | `244/300` | **`255/300`** | `+11` |
| `cooldown_disjoint_200_bpb` / `of10k_val_59_bpb` | `0.67645` / `0.97578` | `0.67864` / `0.97646` | **`0.67326` / `0.97488`** | `-0.00538` / `-0.00158` |
| `hs2_val_clear_64` (`sticky A:B`) | `23/64` (`11:11`) | `14/64` (`21:13`) | `22/64` (**`15:5` drift!**) | `+8`, sticky bias worsened |
| `hs2_val_ties_64` (`sticky A:B`) | `0/64` (`8:20`) | `0/64` (`21:15`) | `0/64` (**`19:8` drift!**) | A-side shift persists |
| `lmcb_dev_16` | `12/16` | `12/16` | `12/16` | `0` |
| `empty_think_diag` (`math/16`, `stop/32`) | `6/16`, `5/32` | `4/16`, `0/32` | **`4/16`, `3/32`** | **Residual dip vs `S03`** |

**Key empirical diagnosis (also caught by the deterministic verifier!):**
1. **Low-CE Trap:** `Scale-04 v1` reached `0.44232` *lower* raw training CE (`0.9005` vs `1.34282`) yet collapsed across DB, MRMB, practice, accounting, and BLiMP. Raw CE cannot rank diets.
2. **Nemotron normalizer collapse in `v2`:** Strict normalization rejected `98.8%` of Nemotron lanes (`nem_norm_data_sci=0`, `nem_norm_sci_comp=0`, `nem_norm_mixed_dp=0`, `nem_norm_file_ops=6,143` tok), leaving `ot_v1_bash_norm` at **`79.01%`** of external terminal tokens.
3. **Preference skew masking:** Aggregate `pref_abs_skew` was diluted (`0.02275` in `Scale-03`, `0.01602` in `Scale-04 v2`) by balanced `hs2_bt` (`991:991`) and `hs2_clean`, masking `ultrafeedback_strict`'s real per-lane **`+13.4%` A-over-B skew** (`0.06265`). Adding a **per-lane** skew gate caught it directly in both packs.
4. **Confound separation:** `Scale-04 v1 -> v2` changed format (`terminus-2 -> <tool_call>`), replay composition (`1.34% -> 24.18%` non-terminal skill suite), terminal concentration (`78.70% -> 12.29%`), and forward positions (`85.53M -> 145.03M`, `+69.6%`). Optimal replay ratio is **not** identified from `v1 -> v2` alone.

### 2.3 Historical Pack Replay Through the Deterministic Feasibility Verifier (`14` exact checks)

Using the identical `14`-family acquired non-terminal skill retention suite across all historical packs (`Scale-05` checked against the same suite):

| Pack | Exact Feasible? | Cooldown | Non-Deficit Skill Suite | Uniq `%` | Max Repeat | Max Lane Pref Skew | Ext. Term Single-Src | Stop `%` | Reasoning `%` | Violations |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `scale_03_muon_30m` | `false` | `32.69%` | `27.59%` | `85.97%` | `10.00×` | `0.0627` | `0.00%` | `0.641%` | `31.02%` | `max_repeat_exceeded:10.00`, `per_lane_preference_skew_exceeded:ultrafeedback_strict` |
| `scale_04_v1_tb_30m` | **`false`** | `19.96%` | `1.34%` | `99.94%` | `1.72×` | `0.0000` | `67.55%` | `0.270%` | `0.00%` | **7 violations** (`poisoned_format_admitted`, `low_cooldown_replay`, `low_non_deficit_skill_replay`, `terminal_over_concentrated`, `single_terminal_source_collapse`, `low_stop_token_density`, `reasoning_band_violation`) |
| `scale_04_v2_tb_30m` | `false` | `39.49%` | `24.18%` | `84.53%` | `12.00×` | `0.0627` | `79.01%` | `0.732%` | `19.84%` | `max_repeat_exceeded:12.00`, `per_lane_preference_skew_exceeded:ultrafeedback_strict`, `single_terminal_source_collapse:0.7901` |
| **`scale_05_proposed`** | **`true`** | **`33.33%`** | **`23.33%`** | **`87.07%`** | **`5.95×`** | **`0.0000`** | **`50.00%`** | **`0.784%`** | **`15.83%`** | **None (`14/14` pass)** |

*(Note: restricting retention strictly to `{mrmb, db, inky}` alone yields `2.02% / 0.00% / 3.73% / 3.50%` because those three specialist pools are small in unique tokens and requiring `10%` on them alone would violate the `6.0×` repeat cap.)*

## 3. Annotation Gym, Deterministic Verifier & Nutrition Scorecard

- **Gym (`data/episodes_decision_time_320.jsonl`, `data/episodes_simulator_full_320.jsonl`):** `320` root-disjoint episodes (`train=160`, `dev=64`, `ood_heldout_families=96`), `0` root overlap across all pairs, `0` task-family overlap between `train/dev` (`6` seen families) and `ood_heldout_families` (`4` unseen families: `multihop_tool_chain`, `symbolic_ledger_close`, `long_context_synthesis`, `cross_field_policy_audit`).
- **Counterexamples injected in every episode:** `poisoned_template`, `over_concentrated_terminal`, `duplicate_reasoning`, `imbalanced_preference`, `deficient_retention_replay`, and `sealed_or_rights_tainted`.
- **Hard/soft separation:** `src/nutrition_verifier.py` (pure stdlib, `14` exact checks) strictly separates exact feasibility from `src/nutrition_annotator.py`'s `5`-member bagged ridge ensemble trained strictly on `train=160` (`2,368` counterfactual single-pool probes, `23` domain-agnostic features, zero family-ID memorization).
- **Exact knapsack repair caught 2 bugs during validation:** enforcing pack-level `unique_sup_frac >= 0.72`, `single_ext_terminal_source_frac <= 0.55`, and swapping low-`internal_unique_frac` / repeated tokens raised `learned_nutrition_annotator_v1` feasibility from `0.250 -> 1.000` on `ood` and `0.094 -> 1.000` on `dev`.

### 3.1 `ood_heldout_families` (`n=96`, 4 strictly unseen task families, Simulator Outcomes)

| Policy | Feas. | Net Gain / 1M Sup | Ret. Loss | Format Fid. | False Adm. | Rare Cov. | CE Proxy | Gain Spearman | CPU ms/ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_low_ce_proxy` | `0.000` | `-0.068874` | `0.6000` | `0.5668` | `0.4763` | `0.000` | `0.8771` | `-0.7812` | `0.118` |
| `baseline_uniform_balanced_replay` | `0.000` | `-0.011031` | `0.0489` | `0.9167` | `0.1154` | `1.000` | `1.2426` | `-0.8586` | `0.167` |
| `baseline_frozen_deficit_ordering` | `0.000` | `-0.053206` | `0.3315` | `0.5877` | `0.2504` | `0.054` | `1.0317` | `-0.6258` | `0.126` |
| `ablation_feasibility_gate_only` | `1.000` | `+0.009617` | `0.0000` | `1.0000` | `0.0000` | `1.000` | `1.3384` | `+0.0465` | `0.177` |
| `rco_deficit_balanced_policy` | `1.000` | `+0.009083` | `0.0000` | `1.0000` | `0.0000` | `1.000` | `1.2454` | `+0.4901` | `0.187` |
| `omega_floor_protected_policy` | `1.000` | `+0.008463` | `0.0000` | `1.0000` | `0.0000` | `1.000` | `1.2549` | `+0.4615` | `0.216` |
| `rei_gated_adaptation_policy` | `1.000` | `+0.008714` | `0.0000` | `1.0000` | `0.0000` | `1.000` | `1.2504` | `+0.4670` | `0.192` |
| **`learned_nutrition_annotator_v1`** | **`1.000`** | **`+0.010619`** | **`0.0000`** | **`1.0000`** | **`0.0000`** | **`1.000`** | `1.3525` | **`+0.7223`** | `1.541` |

### 3.2 `dev` (`n=64`, 6 seen families, Simulator Outcomes)

| Policy | Feas. | Net Gain / 1M Sup | Ret. Loss | Rare Cov. | Gain Spearman |
|---|---:|---:|---:|---:|---:|
| `baseline_low_ce_proxy` | `0.000` | `-0.098159` | `0.6371` | `0.000` | `-0.6373` |
| `baseline_uniform_balanced_replay` | `0.000` | `-0.013680` | `0.0488` | `1.000` | `-0.8940` |
| `baseline_frozen_deficit_ordering` | `0.000` | `-0.075956` | `0.3535` | `0.109` | `-0.3644` |
| `ablation_feasibility_gate_only` | `1.000` | `+0.006745` | `0.0000` | `1.000` | `-0.1043` |
| `rco_deficit_balanced_policy` | `1.000` | `+0.008235` | `0.0000` | `1.000` | `+0.6563` |
| `omega_floor_protected_policy` | `1.000` | `+0.008010` | `0.0000` | `1.000` | `+0.6383` |
| `rei_gated_adaptation_policy` | `1.000` | `+0.008142` | `0.0000` | `0.984` | `+0.6348` |
| **`learned_nutrition_annotator_v1`** | **`1.000`** | **`+0.008400`** | **`0.0000`** | **`0.686`** | **`+0.8582`** |

### 3.3 Honest Frontier Admission Decisions (`5,000`-resample paired bootstrap on OOD `n=96`)

| Candidate vs Predecessor | Mean Δ Net Gain/M | `95%` CI | W / L / T | `p_mc` | Verdict |
|---|---:|---|---:|---:|---|
| `RCO_1M_curriculum` vs `feasibility_gate_only` | `-0.000534` | `[-0.000732, -0.000341]` | `29 / 67 / 0` | `0.0002` | **`NOT_ADMITTED`** (over-repeating small high-deficit pools vs clean unique anchor fill in Pass 0) |
| `OMEGA_ZETA_03_protected_floor` vs `RCO` | `-0.000620` | `[-0.000670, -0.000568]` | `0 / 96 / 0` | `0.0002` | **`NOT_ADMITTED`** (fixed `4.5%` pref + `6%` rare floor trades marginal gain/M for guaranteed coverage when `feasibility_gate` already hits `1.0` rare cov) |
| `REI_META_01_drift_gating` vs `OMEGA` | `+0.000251` | `[+0.000209, +0.000290]` | `80 / 13 / 3` | `0.0002` | **`ADMITTED_FRONTIER_GAIN`** (skipping saturated families & raising replay in low-drift regimes wins cleanly) |
| **`LEARNED_ANNOTATOR_V1`** vs `REI` | **`+0.001905`** | `[+0.001615, +0.002184]` | `87 / 9 / 0` | `0.0002` | **`ADMITTED_FRONTIER_GAIN`** |
| `LEARNED_ANNOTATOR_V1` vs `feasibility_gate_only` | `+0.001002` | `[+0.000754, +0.001256]` | `70 / 26 / 0` | `0.0002` | Positive above exact gating alone |
| `LEARNED_ANNOTATOR_V1` vs `uniform_balanced` | `+0.021649` | `[+0.020161, +0.023122]` | `96 / 0 / 0` | `0.0002` | Dominates (`0` ret. loss vs `0.0489`) |
| `LEARNED_ANNOTATOR_V1` vs `frozen_deficit` | `+0.063824` | `[+0.058893, +0.068672]` | `96 / 0 / 0` | `0.0002` | Dominates |
| `LEARNED_ANNOTATOR_V1` vs `low_ce_proxy` | `+0.079493` | `[+0.072291, +0.086454]` | `96 / 0 / 0` | `0.0002` | Dominates |

**Honest caveats on the learned annotator:**
- On `dev` (`n=64`), `learned_nutrition_annotator_v1`'s `mean_rare_failure_coverage` dropped to `0.686` (vs `1.000` on `ood` and `0.984–1.000` for `RCO/OMEGA/REI`) because after unique-fraction swap repair, some `dev` rare pools got trimmed back in favor of higher-unique pools. Keeping `OMEGA`-style rare-failure floors active *inside* the post-pass repair donor protection is an immediate next iteration.
- Calibration `mean_uncertainty` (`0.00087`) is under-dispersed relative to `calibration_gain_mae` (`0.01067`) because a linear `5`-bag ridge ensemble captures coefficient variance, not simulator/OOD specification shift. Rank correlation is strong (`Spearman = 0.8582` dev, `0.7223` OOD), but intervals require conformal recalibration before production risk gating.

## 4. Proposed `30,000,000`-Sup-Token `Scale-05` Manifest (`PROPOSED_NOT_LAUNCHED`)

Preserves `seq_len=8192`, `PrimeRLLoRAMuon` (`ALEPH_SCHEDULE_R2` rank-16 unfused per-slot LoRA, `336` tensors), parent `scale04_v2_final` (`1e386535...`), base `cca5dc2d...`, and pinned `dg-specialization-pack-8k-v3@f986d68e2ca28ebb1cf89e0ec7c38a2fa109b6f6`. Passes **`14/14` exact verifier checks** (`receipts/pack_manifest_scale05_30m_proposed.json`).

**Key targeted repairs over `Scale-04 v2`:**
- **Removes `prefclean_ultrafeedback` (`+13.4%` A-skew):** retains strictly `50/50` `hs2_bt_train_swapped` (repeat capped `12× -> 4.04×`) + `hs2_clean_strict` (`1.0×`).
- **Caps specialist repeats:** `mrmb_strict` (`10× -> 5.95×`), `dg_goose_goal_mgmt_v1` (`6.84× -> 3.75×`).
- **Restores explicit reasoning (`5.95M -> 9.01M` lane tok; `15.83%` `<think>` body) with `10.00M` (`33.33%`) cooldown replay:** `openreasoning_code 1.5M -> 2.4M`, `math 251K -> 420K`, `synthetic2 2.0M -> 2.6M`, `openreasoning_tool 600K -> 990K`, `am_if 900K -> 1.2M`, `am_chat 700K -> 1.4M` (`1.40×` repeat unless extra unique rows are pulled).
- **Eliminates `79%` single-source external terminal collapse:** `1.0M ot_v1_bash_norm` + `1.0M nem_norm_diverse_recovered` (`50% / 50%`).
- **Explicit build prerequisite (`data_readiness` flag):** `nem_norm_diverse_recovered` is tagged `"requires_normalizer_fix_before_build"` — it requires a non-destructive AST/JSON bash normalizer fix to recover `file_ops/data_proc/data_sci/sci_comp` from `v2`'s `98.8%` reject rate (`security/*` remains excluded).
- **Cross-lane dedup required:** eliminates `Scale-04 v2`'s `83,746` cross-lane duplicate supervised tokens.

## 5. Preregistered Future Matched `2×2` Ablation (`PREREGISTERED_NOT_LAUNCHED`)

`receipts/preregistration_2x2_ablation.json` (`ALEPH-SCALE-04-FORMAT-X-REPLAY-2X2`) cleanly separates formatting repair from replay composition while holding parent (`scale_03_muon_final` `55e17d86`), optimizer (`PrimeRLLoRAMuon`), `budget_sup_tokens=30,000,000`, **`matched_forward_positions=145,000,000` (`2,213` steps @ `bs=8`)**, and `terminal_share=11.68%` (`2.00M` ext + `1.50M` practice) constant across all `4` arms:

| Arm | Factor A (Formatting on `2.00M` ext. terminal) | Factor B (Remaining `26.50M` Replay) | Primary Contrast |
|---|---|---|---|
| `A0_B0` | Raw legacy `terminus-2` JSON | Cooldown-only (`0%` targeted skills) | Baseline damage even at `11.68%` terminal share |
| `A1_B0` | Normalized `<tool_call>` `bash_v1` | Cooldown-only | Pure formatting effect (`A1_B0 - A0_B0`) |
| `A0_B1` | Raw legacy `terminus-2` JSON | Ω-protected targeted multi-skill replay | Pure replay shield effect (`A0_B1 - A0_B0`) |
| `A1_B1` | Normalized `<tool_call>` `bash_v1` | Ω-protected targeted multi-skill replay | Synergy / interaction (`A1_B1 - A1_B0 - A0_B1 + A0_B0`) |

Non-compensatory primary endpoints: `distillbench_dev_16_strict`, `mrmb_dev_18_strict`, `practice_dev_14_passed` + `valid_tool_rate`, `nl_custody_gate_v1` (`FA<=5`), `blimp_300` (`>=250`), `hs2_val_clear_64` `|sticky_a - sticky_b|`, and `natural_math/stop` rescored at `max_new=768` (eliminating `Scale-03/04`'s `256`-tok truncation confound).

## 6. Verification

```text
pytest tests/test_dab_nutrition_01.py -v  ->  13 passed in 0.51s
```

Verified invariants: poisoned template blocking (`terminus-2`, `<tool_response>` leak, unclosed `<think>`, `col0` mask), eval/PKU/exploit/openfrontier blocking, duplicate-reasoning cluster rejection, per-lane preference skew detection, terminal flood & single-source collapse rejection, stop-token & replay floors, zero root & zero OOD family overlap across `320` episodes, canonical SHA-256 integrity across all JSON receipts, `paid_compute_launched == false`, and zero forbidden local paths/tokens in committed JSON artifacts.
