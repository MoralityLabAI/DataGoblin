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

## 7. Materialized `Scale-05` Pack, Normalizer Fix & Tamper-Sealed Prospective Prediction Bank

- **Fixed non-destructive Nemotron normalizer (`Distillfall@c30dfb9404b8c8744a445d2bf7edcbb3b7f33271`, branch `feat/dg-scale-05-nutrition-pack`):**
  1. Heredoc-aware interactive filter (stopped rejecting Python comments like `# Determine top product` / `top = [...]`).
  2. JSON-inside-`<think>` recovery (`38` rows recovered in `Scale-05`, zero `<think>` tags leaked).
  3. Empty wait-poll skipping (`40` rows) & atomic multi-command splitting.
  4. `O(N)` binary-search line-boundary heredoc chunking (`1,062` chunked rows, **`max_asst_tok = 236 <= 240`**, byte-exact bash reconstruction verified by pytest `6/6`).
  - Pass yield on real benign Nemotron shards jumped from **`1.2%` -> `34.0%–51.2%`** (`file_ops: 0.26% -> 34.0%`, `data_proc: 0.08% -> 38.8%`, `data_sci: 0.00% -> 43.6%`, `sci_comp: 0.00% -> 22.4%`, `data_query: 2.54% -> 51.2%`).
- **Materialized private Hugging Face pack (`349 MB`, `private=true`):**
  - URI: `https://huggingface.co/datasets/AlephFunk/aleph-sft-scale-05-pack-8k/tree/d76e07caf218fea506fe02e98f535faf0f6c5516`
  - Repo receipt: `receipts/scale05_materialized_manifest.json` (`sha256: ae0149ab57f702507702e5d62f0b36ba4a1747dbd808b52d06c88c2c9c0f81ea`)
  - Tensor verification (`[13913, 8192]`, `uint16`/`uint8`, `113,975,296` pos, `30,000,551` sup tok == shifted, `pad=2.638%`, `2,000` checked bins incl. `800` ext. terminal): `0` `terminus-2` leaks, `0` `<tool_response>` leaks, `0` unclosed `<think>` (`1,267/1,267`), `9,214/9,214` valid `<tool_call>` JSON, `col0=0`, `im_start=0`, `max_id=49151`.
  - **`DAB-NUTRITION-01` exact verifier on real materialized bytes:** **`feasible = true` (`14/14`, `0` violations)** — `cooldown=38.46%` (`11.54M`), `skill_suite=21.82%`, `unique=90.43%` (`27.13M`), `cross_lane_duplicate_docs=0`, `max_repeat=5.946×`, `ext_terminal=1,000,027 ot_v1 / 935,832 Nemotron 10-domain (51.66%/48.34%)`, `contains_ultrafeedback=false`, `hs2_bt=991 A / 991 B (skew=0.0)`, `stop=0.5206%`, `reasoning=30.05%` (`9.01M` lane tok).
  - **Residual positional skew note:** `4` small Nemotron domains (`52K–101K` tok, `20–91` rows each) showed quartile skew `1.291–1.424` (`nem_norm_mixed_dp`, `nem_norm_sci_comp`, `nem_norm_data_proc`, `nem_norm_data_query`) due to small-count random sampling — far below `Scale-04 v2`'s `2.416` (`3` rows).
- **Hidden duplicate audit uncovered in `Scale-04 v2` by global dedup:**
  - `term_v4_practice`: `940 / 1,361` (`69%`) exact duplicate docs inside the source JSONL (`421` unique docs = `118,748` unique sup tok -> `474,992` at `4.0×` cap; `Scale-04 v2`'s `1.50M` repeated those same `421` docs `~12.6×`).
  - `annot_v4_west_strict`: `1,345 / 3,181` (`42%`) exact duplicate docs (`1,836` unique -> `270,040` at `5.0×` cap).
  - `goose_v1_contracts`: `421` cross-lane duplicates dropped (`259,537` unique -> `778,611` at `3.0×` cap).
  - `account_inky_verified`: `162` exact duplicate docs dropped (`1,087` unique -> `510,135` at `1.77×`).
- **Tamper-sealed prospective prediction bank (BEFORE training starts, `UNMEASURED_PROSPECTIVE`):**
  - Receipt: `receipts/scale05_prospective_predictions_v1.json` (`prediction_sha256: 5bdef37c0ddc1509158c04c5f98a6a6bb4e363dbbbf7a76e3ab343285ebcfe99`)
  - Seals **`20` falsifiable BF16 endpoint forecasts** (incl. direct tests of removing skewed UltraFeedback `hs2_val_clear_64 |sticky_a-sticky_b| 10 -> 4`, restoring reasoning `empty_think_math 4 -> 6/16` & `stop 3 -> 5/32`, recovering Nemotron domains `practice_dev_14 9 -> 11/14`, and holding `DB 13/16`, `MRMB 15/18`, `BLiMP 255/300`) plus honest covariate-shift disclosure on the raw linear ridge snapshot (`weighted_predicted_marginal_gain = -0.00186`, `epistemic_std = 0.00178`, under-dispersed due to `36` fine-grained real lanes vs `15` simulated pools).
  - Score once `Scale-05` GPU eval lands: `python -m src.score_scale05_outcome --bank receipts/scale05_prospective_predictions_v1.json --eval-json <eval_final_full.json> --train-receipt <train_receipt.json> --out receipts/scale05_measured_feedback_v1.json`.

## 8. Real `Scale-05` / `Scale-06` Outcomes, Prospective Audit, Compute-per-Useful-Token Gate & Calibration `v2`

The tamper-sealed `v1` bank (`receipts/scale05_prospective_predictions_v1.json`, `prediction_sha256: 5bdef37c0ddc1509158c04c5f98a6a6bb4e363dbbbf7a76e3ab343285ebcfe99`) is preserved byte-for-byte unmodified alongside its measured GPU scoring receipt (`receipts/scale05_measured_feedback_v1.json`, `feedback_sha256: 23631e1c1fe45eb9009c444c5305f8309fc0c63a58f2d515d31eba98cc5fac2f`).

### 8.1 Real `Scale-05` vs Sealed `20` Prospective Forecasts (`HOLD_FLOOR_BREACH`)

- **Checkpoints:** `AlephFunk/aleph-sft-scale-05-checkpoints@3a9dc3aca1eb5754cf65e2871591aa69eb2fb333` (`adapter_sha256: fda37f81...`, `113,975,296` pos / `30,000,551` sup = **`3.7991×` pos/sup**, **`4.2010×` pos/uniq**, `4,011.47s` H100, `start_raw_ce=0.9932 -> end_raw_ce=1.03654`, **`tail10_mean_raw_ce=1.21771`**).
- **Overall calibration score (`outcome_provenance: "measured_gpu_outcome"`):** **`ci80_coverage = 14/20 (70.0%)`** (under-covered by `10` pts vs nominal `80%`), **`strict_direction_hit_rate = 10/15 (66.7%)`**, **`3` regression-floor breaches**.
- **Hits & gains:** `distillbench_dev_16_strict 13 -> 15/16` (pred `13 [11,15]`), `practice_dev_14 9 -> 12/14` (`vtr 0.896 -> 0.967`), `mrmb_dev_18 15 -> 15/18`, `empty_think_diag_math_16 4 -> 6/16` (exact), `empty_think_diag_stop_32 3 -> 5/32` (exact), `account_inky_dev_8` `parsed=7, full_close=2`, `hs2_val_clear_64 both_order 22 -> 25/64`, `cooldown_bpb 0.67326 -> 0.67179`, `of10k_bpb 0.97488 -> 0.97267`. (`math_code_512_diag` at `max_new=512`: `math 2->3/16`, `code 0->0/16`, `stop_rate 0.0625->0.0938`, still `p50=512` truncated.)
- **Misses & `3` floor breaches:**
  1. `hs2_val_clear_64_abs_sticky_bias`: pred `4 [0,7]`, actual **`11` (`14:3`, breach `> 8`)**; `hs2_val_ties_64`: pred `6 [1,9]`, actual **`10` (`19:9`)** — removing UltraFeedback alone did **not** eliminate sticky A-bias.
  2. `blimp_300`: pred `255 [252,259]`, actual **`250`** (**breach `< 251`**).
  3. `tb2_harbor_5_valid_tool_rate`: pred `0.96 [0.92,1.0]`, actual **`0.90`** (**breach `< 0.92`**).
  4. `nl_custody_gate_v1_overall`: pred `49 [45,53]`, actual **`44`** (miss CI80; `false_admit=6` vs pred `4 [2,6]`).
  5. `train_end_raw_ce_warning`: pred static `1.36 [1.24,1.48]`, actual **`1.03654`** (`-2.70σ`) — single final microbatch noise masked a healthy **`tail10_mean_raw_ce = 1.21771`** (vs parent `Scale-04 v2` `tail10_mean = 1.19511`).
- **Promotion gate (`receipts/scale05_promotion_gate_receipt.json`):** `PROMOTE` vs `rlvr_pion_kp1`, **`DO_NOT_PROMOTE`** vs `Scale-04 v2` with NPU (`BLIMP_REGRESSION:255->250`, `NPU_PRACTICE_PARITY_DROP: bf16=12, npu=6`, `tb2_vtr npu=0.70`, `mrmb npu=15` at `0 MiB` VRAM).

### 8.2 Real `Scale-06` Compute-per-Useful-Token & NPU `Q4_1` Parity (`AlephFunk/aleph-sft-scale-06-checkpoints@347678e4`)

Receipt: `receipts/scale06_outcomes_and_efficiency.json` (`sha256: b2084fd46d002304d717719aad4a640de0b3dadbcd95dac9fd90d1323b79c6a8`).

| Run | Pos / Sup (`pos/sup`) | Uniq `%` (`pos/uniq`) | Wall (s) | End CE (`tail-10`) | `DB /16` | `Prac /14` (`vtr`) | `TB2 vtr` | `Inky p\|a\|b\|fc` | `HS2 clear (A:B)` | `BLiMP` | `NPU Q4_1` (`DB/MRMB/Prac`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `scale_03_muon_30m` | `136.5M / 30.0M` (`4.55×`) | `85.69%` (`5.31×`) | — | — (`1.304`) | `4` | `10` | — | `8\|7\|4\|0` | `23 (11:11)` | `253` | — |
| `scale_04_v1_tb_30m` | `85.5M / 30.0M` (`2.85×`) | `99.94%` (`2.85×`) | — | `0.901` (`0.895`) | `0` | `0` | `0.800` | `2\|—\|—\|0` | `14` | `244` | — |
| `scale_04_v2_tb_30m` | `145.0M / 30.0M` (`4.83×`) | `84.26%` (`5.74×`) | — | `1.343` (`1.195`) | `13` | `9` | `0.967` | `8\|—\|—\|1` | `22 (15:5)` | `255` | — |
| `scale_05` | `114.0M / 30.0M` (`3.80×`) | `90.43%` (`4.20×`) | `4,011` | `1.037` (`1.218`) | `15` | `12` (`0.967`) | `0.900` | `7\|6\|4\|2` | `25 (14:3)` | `250` | `12 / 15 / 6` |
| `s06_ordinary_5m` | `19.1M / 5.00M` (`3.81×`) | `99.85%` (`3.82×`) | `9,182` | `1.223` (`1.198`) | **`16`** | **`13`** (`1.000`) | **`0.967`** | **`7\|6\|6\|2`** | **`24 (10:7)`** | `250` | `12 / 16 / 8` |
| `s06_ordinary_5m_qar` | `19.1M / 5.00M` (`3.81×`) | `99.85%` (`3.82×`) | `10,213` | `1.238` (`1.207`) | `15` | `12` (`1.000`) | `0.967` | `7\|6\|6\|2` | `22 (5:11)` | `247` | **`14 / 18 / 13`** |
| `s06_targeted_3m` | `16.4M / 3.01M` (`5.47×`) | `88.93%` (`6.15×`*) | — | — | `15` | `10` (`1.000`) | `0.767` | `7\|6\|2\|1` | `22 (1:12)` | `250` | `11 / 16 / 10` |
| `s06_targeted_5m` | `27.9M / 5.02M` (`5.55×`) | `88.93%` (`6.25×`) | `12,499` | `0.802` (`1.048`) | `14` | `11` (`1.000`) | `0.933` | `7\|6\|1\|1` | `23 (7:6)` | `251` | `12 / 18 / 11` |

- **Low-CE trap + compute-per-useful-token law confirmed live:** `s06_targeted_5m` burned **`+46.2%` more forward positions (`+36.1%` wall time)** and dropped to `end_raw_ce=0.802` (`tail10=1.048`), yet **lost** to `s06_ordinary_5m` (`3.82× pos/uniq`, `tail10=1.198`) on `DB` (`14 vs 16`), `Practice` (`11 vs 13`), `TB2 vtr` (`0.933 vs 0.967`), `Inky` (`7|6|1|1 vs 7|6|6|2`), and `HS2 clear` (`23 vs 24`). (`*s06_targeted_3m` `pos/uniq` estimated from the `targeted_5m` pack's `88.93%` uniqueness.)
- **QAR dual-precision rescued NPU `Q4_1` parity (`0 MiB` VRAM)** on the **identical** `ordinary_5m` pack (`DB 12->14, MRMB 16->18, Prac 8->13`) at `+11.2%` wall time (still `18.3%` faster than `targeted_5m`).
- **Non-identifiability & open audit flags:**
  - Do **not** attribute `Scale-05` or `Scale-06` deltas to a single ingredient: `ordinary_5m` vs `targeted_5m` varied `unique_sup%`, `pos/sup`, `think%` (`30.1% vs 18.0%`), `terminal%` (`8.7% vs 14.1%`), `max_repeat` (`1.09× vs 4.07×`), and quartile skew (`1.33 vs 2.04`) together.
  - `hs2_val_clear_64` sticky bias swung `14:3 -> 10:7 -> 5:11 -> 1:12 -> 7:6` (flipping sign under `QAR` on the exact same pack), indicating high checkpoint/step volatility rather than UltraFeedback alone.
  - `fresh_heldout`: all 4 arms tied tightly (`DB 12/16`, `MRMB 15/18`, `Inky parsed 14/16`, `HS2 clear 17–18/42`), while **`lmcb_fresh_16 == 1/16` across all 4 arms** is flagged as an open suite/format audit item.

### 8.3 Pre-Launch Nutrition Gate CLI & Calibration `v2`

- **Product (`src/prelaunch_nutrition_gate.py`):** schema-compatible with `compactrsi_sequencer.posttrain_promotion_gate.evaluate_pack_hygiene` (`PACK_ADMIT` exit `0` / `PACK_BLOCK` exit `2`), uniting all hygiene/rights/tensor/dedup/`A:B`/repeat/stop/think checks **plus** explicit compute-per-useful-token caps (`warn > 4.50×`, `block > 5.25×` `pos/sup`; `warn > 5.00×`, `block > 6.00×` `pos/uniq`), severe quartile-skew warnings, **parent-conditioned `tail10_mean_raw_ce` expectations** (replacing static `1.36`), and automatic tamper-sealed `UNMEASURED_PROSPECTIVE` `v2` prediction banking.
- **Calibration `v2` (`receipts/nutrition_calibration_v2.json`, `sha256: d9fb8131de8417e2dfc64d21df21bb40f9a2018d7b4e929f9a707445852d5792`):** widens under-covered `ci80` intervals (`hs2_clear |A-B| ±8.0`, `hs2_ties |A-B| ±7.5`, `blimp_300 ±5.5`, `nl_custody ±5.5`, `tb2_vtr ±0.10`), tracks in-sample coverage (`20/20` on `Scale-05`, explicitly requiring `Scale-07+` for true out-of-sample calibration), and audits `6` historical packs (`Scale-03/04v1/04v2/06_targeted_5m -> PACK_BLOCK`; `Scale-05/06_ordinary_5m -> PACK_ADMIT`).
- **Figure:** `figures/fig2_scale05_06_calibration.{png,svg}` (Okabe-Ito palette).
- **Runnable pre-launch command:**

```bash
python -m src.prelaunch_nutrition_gate \
  --manifest <materialized_pack_manifest.json> \
  --parent-eval <parent_eval.json> \
  --parent-train-receipt <parent_train_receipt.json> \
  --calibration receipts/nutrition_calibration_v2.json \
  --prediction-id <next_run_id> \
  --out-gate receipts/<next_run_id>_gate.json \
  --out-bank receipts/<next_run_id>_prospective_v2.json
```
