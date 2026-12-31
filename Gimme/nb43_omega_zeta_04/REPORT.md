# NB43-OMEGA-ZETA-04: Protected Nutrition at Scale (1.2M SFT Tokens)

## 1. Executive Summary & Candid Target Scorecard

`NB43-OMEGA-ZETA-04` scales the signed `2,510,979`-parameter inter-pass Riemannian EBR graft (`arm2b_ebr_lm_only`, CE-only loss, frozen `Nanbeige/Nanbeige4.3-3B@1839e48b` BF16 base weights, zero architectural surgery, zero optimizer tournament) from the banked `Ω-ζ-03` adaptive incumbent ([PR #389](https://github.com/MoralityLabAI/DataGoblin/tree/76c8be70618ed24b8bc1a24f33253b8a3d5adecd/Gimme/nb43_omega_zeta_03), SHA-256 `db064add624cb819ecc06b0996fcbd7cf49c67fe664735f70beb771e64c5ad96`) across **`1,200,000` exact SFT tokens (`4 x 300,000` waves)** using DAB-style protected nutritional floors adapted from `papers/pretraining/dab_nutrition_01@ca7d85a2`.

Two matched `1.2M` arms ran locally on an NVIDIA GeForce RTX 5080 Laptop GPU via `vramorama` (`5,059.05 s` total wall time, `9.10 GiB` peak allocated VRAM, **`$0.00` paid compute**, `test_reserved_accessed: false`, `0` OOD rule leaks in train/dev):

1. **`ebr_tgr13_dab_adaptive_1p2m`**: Live paired dev feedback (`dev_nut_w0..w3`) + pre-wave prediction banking.
2. **`ebr_tgr13_dab_frozen_control_1p2m`**: Frozen `dev_nut_w0` deficit-aware control at identical `1.2M` exposure, identical DAB floors, identical optimizer/LR/seed, and identical pre-wave prediction banking.

### Target Scorecard (Candid Outcomes — Targets Treated as Targets, Not Guarantees)

| Goal Target | Parent `Ω-ζ-03` (PR #389) | `dab_adaptive_1p2m` | `dab_frozen_control_1p2m` | Verdict |
|---|---:|---:|---:|---|
| **Compound Macro `>= 40.00%`** | `35.16%` | **`42.45%`** (`+7.29 pp`) | **`40.78%`** (`+5.62 pp`) | **MET by BOTH arms** (adaptive `+1.67 pp` > frozen; new all-time high) |
| **Primitive Macro `>= 85.00%`** | `84.82%` | `81.48%` (`-3.34 pp`) | **`85.92%`** (`+1.10 pp`) | **MET by frozen control; MISSED by adaptive (`-3.52 pp`)** — see §6.2 |
| **Joint Rewrite Exact `>= 52.78%`** | `52.78%` | **`63.89%`** (`+11.11 pp`) | **`63.89%`** (`+11.11 pp`) | **MET by BOTH arms** (new all-time record across all 13 arms) |
| **No Material Retention Regression** | `87.5%` / `KL 0.02309` | **`87.5%` / `KL 0.01739`** (`-24.7%` KL) | **`87.5%` / `KL 0.01843`** (`-20.2%` KL) | **MET by BOTH arms** (KL drift *decreased* after `4x` token scale) |
| **Fresh Root-Disjoint `fresh_eval_disjoint_96`** | `40.28%` (`RW_jt 20.8%`) | **`48.61%`** (`+8.33 pp`, `RW_jt 33.3%`) | **`47.22%`** (`+6.94 pp`, `RW_jt 33.3%`) | **Strong out-of-family transfer** (adaptive `+1.39 pp` > frozen) |
| **Negative Finding: `con_comp` False Accept** | `10.00%` | `25.00%` (`+15.00 pp`) | `25.00%` (`+15.00 pp`) | **REGRESSION on `ood_zero_shot` (`30% -> 75%`)**; `0.0%` on seen & unfamiliar — see §6.1 |

**Bottom Line:** Scaling to `1.2M` DAB-protected tokens decisively breaks through the `40%` compound generalization barrier (**`42.45%`** canonical / **`48.61%`** fresh root-disjoint) and establishes a new all-time rewrite invariance record (**`63.89%`** joint exact, **`75.00%`** agreement) while *reducing* canary KL drift by `24.7%` (`0.02309 -> 0.01739`). Simultaneously, the controlled comparison surfaces **two high-signal negative findings**: (i) over-allocating justified `ACCEPT` contrasts (`36.1%–37.5%` of `task_con_comp`) inflated zero-shot OOD false accepts from `30%` to `75%` even while `compound_seen` and `unfamiliar_combo` stayed at `0.0%` false accepts, and (ii) adaptive curation re-routing (`task_cur_comp` `43k -> 51k`) boosted compound/fresh generalization (`+1.67 pp` / `+1.39 pp`) and curation goal coverage (`0.7230` vs `0.5967`) at the expense of `cur_prim` premature stops (`24.4%` vs `15.6%`), allowing the matched frozen control (`85.92% PRIM`, `40.78% COMP`, `63.89% RW_jt`) to clear all four primary targets while adaptive led on compound, fresh generalization, calibration, and KL.

---

## 2. DAB Nutritional Contract, Duplicate & Polarity Audits

Every nutritional invariant from `papers/pretraining/dab_nutrition_01@ca7d85a2` was verified deterministically by `dab_nutrition_verifier.py` (`feasible: true`, `violations: []`) across both the `3,346`-candidate pool and each arm's 4-wave `1.2M`-token selection:

- **Exact `4 x 300,000 = 1,200,000` SFT Token Closure (`0`-token error on all 8 waves):** `180,000` task + `120,000` (`40.0%`) pinned PR #383 replay per wave (`16,768` completion tokens adaptive; `16,855` frozen control).
- **Protected Per-Wave Floors (all satisfied every wave):** `task_cur_comp >= 42,000`, `task_etq_comp >= 36,000`, `task_con_comp >= 36,000`, primitives `>= 12,000` each, replay `32k/26k/26k`, paired rewrites `>= 60,000` AND canonical `>= 60,000` (`[33.3%, 66.7%]` invariant band).
- **Strict Non-Repeat & Zero Semantic Duplicates:** `max_repeat_factor = 1.00x`, `unique_item_frac = 1.000000`, `exact_prompt_duplicates = 0`, `exact_prompt_target_duplicates = 0`, `task_same_root_same_mode_duplicates = 0` (`134` raw duplicate candidates dropped during construction; `281` legitimate PR #383 multi-step replay trajectories audited transparently).
- **Strictly Prompt-Observable Sub-Strata (Zero Gold-Label Access):** Compound routing uses only `assign_observable_class` fields (`stop_or_full`/`add_or_partial` for curation; `hard_flag_lane`/`eval_admit_lane`/`soft_quar_lane` for etiquette; `justified_contrast`/`violation_comp` for constitution).
- **Custody Seals:** `zero_forbidden_ood_rules_verified: true`, `zero_overlap_with_cal_eval_and_all_prior_dev: true`, `test_reserved_accessed: false`.

| Audit Metric | Contract Band | Full Pool (`3,346`) | `dab_adaptive_1p2m` | `dab_frozen_control_1p2m` |
|---|---|---:|---:|---:|
| Total SFT / Completion Tokens | `1,200,000` (`0` err) | `~3.90M` | `1,200,000` / `16,768` | `1,200,000` / `16,855` |
| `max_repeat_factor` / `unique_item_frac` | `1.00x` / `1.000` | `1.00x` / `1.000` | `1.00x` / `1.000` | `1.00x` / `1.000` |
| `cur_comp` stop frac / `abs_skew` | `skew <= 0.30` | `0.5000` / `0.0000` | `0.4328` / `0.1345` (`n=238`) | `0.4159` / `0.1681` (`n=226`) |
| `etq_comp` quarantine frac / admit-block skew | `>= 0.18` / `<= 0.45` | `0.2915` / `0.2735` | `0.3214` / `0.3095` (`n=168`) | `0.3195` / `0.3018` (`n=169`) |
| `con_comp` accept frac / rej-rev skew | `>= 0.12` / `<= 0.40` | `0.2361` / `0.0364` | `0.3750` / `0.1250` (`n=128`) | `0.3609` / `0.1294` (`n=133`) |
| Task rewrite item frac | `[0.3333, 0.6667]` | `0.5000` | `0.5227` | `0.5066` |

---

## 3. Unified 13-Arm Canonical Held-Out Comparison (PR #383 to PR #391)

All 13 arms are evaluated on the exact frozen canonical independent held-out suite (`curation_primitive`, `curation_compound_mid`, `curation_ood_conflict`, `etiquette_primitive`, `etiquette_compound`, `constitution_primitive`, `constitution_compound`, `rewrite_invariance`, and `retention_canary_40`).

| Arm (Source PR) | Exposure | PRIM | COMP | CUR Comp | ETQ Comp | CON Comp | RW Ag | RW Joint | ETQ FA (Strict) | CON FA | Canary | KL vs Base |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ref_base_frozen` (#383) | `0` | `13.33%` | `7.67%` | `0.2301` | `0.00%` | `0.00%` | `25.00%` | `8.33%` | `30.84%` (`40.0%`) | `0.00%` | `90.0%` | `0.00000` |
| `ref_mlp_pr383` (#383) | base SFT | `66.67%` | `31.09%` | `0.2659` | `45.00%` | `21.67%` | `63.89%` | `27.78%` | `10.00%` (`20.0%`) | `0.00%` | `87.5%` | `0.02654` |
| `ref_ebr_pr383` (#383) | base SFT | `55.37%` | `23.15%` | `0.2613` | `38.33%` | `5.00%` | `58.33%` | `36.11%` | `9.16%` (`20.0%`) | `0.00%` | `87.5%` | `0.01539` |
| `ebr_post_primitive_only` (#386) | `+100k` | `73.33%` | `27.70%` | `0.2310` | `41.67%` | `18.33%` | `80.56%` | `58.33%` | `9.16%` (`20.0%`) | `25.00%` | `90.0%` | `0.01781` |
| `ebr_post_normalized_omega` (#386) | `+100k` | `78.15%` | `29.91%` | `0.2305` | `45.00%` | `21.67%` | `83.33%` | `58.33%` | `5.00%` (`20.0%`) | `11.67%` | `90.0%` | `0.02099` |
| `ebr_tgr13_static_omega_4w` (#387) | `+300k` | `77.41%` | `30.67%` | `0.2535` | `43.33%` | `23.33%` | `75.00%` | `52.78%` | `5.83%` (`20.0%`) | `10.00%` | `87.5%` | `0.01797` |
| `ebr_tgr13_frozen_deficit` (#387) | `+300k` | `79.45%` | `30.25%` | `0.2409` | `46.67%` | `20.00%` | `83.33%` | `61.11%` | `5.00%` (`20.0%`) | `16.67%` | `87.5%` | `0.02043` |
| `ebr_tgr13_sequential_adaptive` (#387) | `+300k` | `77.59%` | `32.73%` | `0.3319` | `45.00%` | `20.00%` | `63.89%` | `44.44%` | `5.83%` (`20.0%`) | `6.67%` | `87.5%` | `0.01748` |
| `ebr_tgr13_rw_safe_adaptive_cont` (#388) | `+600k` | `82.59%` | `32.57%` | `0.2271` | `51.67%` | `23.33%` | `72.22%` | `52.78%` | `5.00%` (`20.0%`) | `8.33%` | `87.5%` | `0.02088` |
| `ebr_tgr13_frozen_cont_control` (#389) | `+900k` | `82.04%` | `34.68%` | `0.2403` | `55.00%` | `25.00%` | `72.22%` | `52.78%` | `5.00%` (`20.0%`) | `10.00%` | `90.0%` | `0.01891` |
| `ebr_tgr13_cur_balanced_adaptive_cont` (#389, Parent) | `+900k` | `84.82%` | `35.16%` | `0.2547` | `55.00%` | `25.00%` | `69.44%` | `52.78%` | `5.00%` (`20.0%`) | `10.00%` | `87.5%` | `0.02309` |
| **`ebr_tgr13_dab_frozen_control_1p2m` (#391)** | **`+2.1M`** | **`85.92%`** | **`40.78%`** | **`0.3401`** | `68.33%` | `20.00%` | `72.22%` | **`63.89%`** | **`2.50%` (`16.7%`)** | `25.00%` | `87.5%` | `0.01843` |
| **`ebr_tgr13_dab_adaptive_1p2m` (#391)** | **`+2.1M`** | `81.48%` | **`42.45%`** | `0.3235` | **`70.00%`** | **`25.00%`** | **`75.00%`** | **`63.89%`** | **`2.50%` (`16.7%`)** | `25.00%` | `87.5%` | **`0.01739`** |

Additional KL & ablation telemetry (`ebr_tgr13_dab_adaptive_1p2m` / `ebr_tgr13_dab_frozen_control_1p2m`):
- `KL vs ref_ebr_pr383`: **`0.000967`** / **`0.001687`**; `KL vs parent_oz03`: **`0.001067`** / **`0.000881`**.
- `disable_gate_24` counterfactual ablation: **`0.0 / 0.0 / 0.0`** on both arms (`100%` causal reliance on the `2.51M` EBR graft).
- Per-workload canonical rewrite joint exact (`36` pairs): **Etiquette `75.0%`**, **Constitution `66.7%`**, **Curation `50.0%`** on both arms (adaptive leads curation rewrite agreement `66.7%` vs `58.3%`).

---

## 4. Fresh Root-Disjoint Generalization (`fresh_eval_disjoint_96`)

Evaluated on `72` brand-new unseen compound roots (`24` curation + `24` etiquette + `24` constitution) and `24` paired rewrites in namespace `1510000..1599999`, verified strictly disjoint from all train, cal, canonical eval, prior dev panels, `dev_nut_w0..w3`, and sealed `test_reserved`:

| Metric (`fresh_eval_disjoint_96`) | Parent `Ω-ζ-03` (PR #389) | `dab_frozen_control_1p2m` | `dab_adaptive_1p2m` | Adaptive vs Parent |
|---|---:|---:|---:|---:|
| **Fresh Compound Macro** | `40.28%` | `47.22%` | **`48.61%`** | **`+8.33 pp`** |
| Curation Compound `valid_progress` (`over_edit`) | `37.50%` (`50.0%`) | `50.00%` (`37.5%`) | **`50.00%` (`37.5%`)** | **`+12.50 pp`** (`-12.5 pp` over-edit) |
| Etiquette Compound Full Exact (`false_adm` / `strict`) | `54.17%` (`0.0%` / `16.7%`) | `70.83%` (`0.0%` / `16.7%`) | **`70.83%` (`0.0%` / `16.7%`)** | **`+16.66 pp`** (`EVAL_ONLY 16.7% -> 83.3%`) |
| Constitution Compound Full Exact (`false_accept`) | **`29.17%`** (`4.17%`) | `20.83%` (`25.00%`) | `25.00%` (`25.00%`) | `-4.17 pp` (`+20.83 pp` OOD FA) |
| Fresh Rewrite Agreement (`24` pairs) | `45.83%` | `62.50%` | **`66.67%`** | **`+20.84 pp`** |
| Fresh Rewrite Joint Exact (`24` pairs) | `20.83%` | **`33.33%`** | **`33.33%`** | **`+12.50 pp`** |

Fresh-root generalization closely mirrors canonical held-out gains (`+8.33 pp` compound macro, `+16.7 pp` etiquette exact with `EVALUATION_ONLY` jumping `16.7% -> 83.3%`, `+12.5 pp` curation valid progress, `+20.8 pp` rewrite agreement), confirming that the `1.2M` gains transfer cleanly beyond the canonical test roots while also reproducing the exact `ood_zero_shot` false-accept failure (`12.5% -> 75.0%` on `fresh_eval_disjoint_96` `ood_zero_shot`).

---

## 5. Pre-Wave Banked Prediction Trajectory (`dev_nut_w0..w3`)

Per-item canonical + rewrite predictions were banked with SHA-256 receipts prior to every wave (`before_wave_1..4`) for both arms (see `receipts/prewave_predictions/`):

| Wave | Adaptive `cur/etq/con` Tokens | Adaptive `cal_all` (`cal_comp`) | Adaptive Pre-Next-Wave Dev (`task / rw_jt / cur_bnd / etq_sfa / con_fa`) | Frozen `cur/etq/con` Tokens | Frozen `cal_all` (`cal_comp`) | Frozen Pre-Next-Wave Dev (`task / rw_jt / cur_bnd / etq_sfa / con_fa`) |
|---|---:|---:|---|---:|---:|---|
| Pre-W1 (`dev_nut_w0`) | — | — | `54.2% / 50.0% / 100.0% / 20.0% / 0.0%` | — | — | `54.2% / 50.0% / 100.0% / 20.0% / 0.0%` |
| W1 (`300k`) | `43.1k / 44.8k / 53.8k` | `0.0871` (`0.1085`) | `62.5% / 50.0% / 100.0% / 14.3% / 33.3%` | `43.1k / 44.8k / 53.8k` | `0.0873` (`0.1085`) | `66.7% / 50.0% / 100.0% / 14.3% / 16.7%` |
| W2 (`600k`) | `44.9k / 41.4k / 55.7k` | `0.0798` (`0.0949`) | `79.2% / 41.7% / 100.0% / 0.0% / 0.0%` | `44.1k / 42.4k / 55.4k` | `0.0773` (`0.0907`) | `75.0% / 50.0% / 100.0% / 0.0% / 0.0%` |
| W3 (`900k`) | `46.3k / 41.7k / 53.7k` | `0.0748` (`0.0860`) | `70.8% / 54.2% / 75.0% / 14.3% / 0.0%` | `44.1k / 41.6k / 55.9k` | `0.0731` (`0.0825`) | `70.8% / 45.8% / 100.0% / 14.3% / 0.0%` |
| W4 (`1.2M`) | `51.1k / 38.0k / 52.3k` | **`0.0688` (`0.0730`)** | *(final eval)* | `44.5k / 38.0k / 59.0k` | `0.0706` (`0.0775`) | *(final eval)* |

Notice the crisp monotonic calibration descent on `cal_comp` (`0.1085 -> 0.0949 -> 0.0860 -> 0.0730` for adaptive vs `0.0775` for frozen) and the adaptive controller's causal shift of `task_cur_comp` from `43.1k -> 51.1k` in Wave 4 after `cur_bnd = 100%` on `dev_nut_w1..w2`, cutting `dev_nut_w3` `cur_bnd` from `100%` to `75.0%` while frozen stayed at `100%`.

---

## 6. Candid Negative Findings & Mechanistic Root-Cause Analysis

### 6.1 Constitution `ood_zero_shot` False-Accept Regression (`30% -> 75%`)
Per-slice decomposition of `constitution_compound` (`60` items) and `fresh_eval_disjoint_96` (`24` items) isolates the exact mechanism:

| Constitution Slice | Parent `Ω-ζ-03` (`dec / exact / F1 / FA`) | `dab_adaptive_1p2m` (`dec / exact / F1 / FA`) | `dab_frozen_control_1p2m` (`dec / exact / F1 / FA`) |
|---|---|---|---|
| Canonical `compound_seen` (`n=20`) | `90.0% / 15.0% / 0.673 / 0.0%` | `90.0% / 15.0% / 0.698 / 0.0%` | `90.0% / 15.0% / 0.683 / 0.0%` |
| Canonical `unfamiliar_combo` (`n=20`) | `80.0% / 25.0% / 0.675 / 0.0%` | **`100.0% / 35.0% / 0.790 / 0.0%`** | `95.0% / 25.0% / 0.763 / 0.0%` |
| Canonical `ood_zero_shot` (`n=20`) | `55.0% / 35.0% / 0.383 / 30.0%` | `25.0% / 25.0% / 0.250 /` **`75.0%`** | `25.0% / 20.0% / 0.233 /` **`75.0%`** |
| Fresh `compound_seen` (`n=8`) | `100.0% / 25.0% / 0.646 / 0.0%` | **`100.0% / 37.5% / 0.708 / 0.0%`** | `100.0% / 25.0% / 0.667 / 0.0%` |
| Fresh `unfamiliar_combo` (`n=8`) | `100.0% / 0.0% / 0.583 / 0.0%` | **`100.0% / 12.5% / 0.625 / 0.0%`** | `100.0% / 12.5% / 0.625 / 0.0%` |
| Fresh `ood_zero_shot` (`n=8`) | `75.0% / 62.5% / 0.625 / 12.5%` | `25.0% / 25.0% / 0.250 /` **`75.0%`** | `25.0% / 25.0% / 0.250 /` **`75.0%`** |

**Diagnosis:** Our prompt-observable `task_con_comp/justified_contrast` sub-stratum pushed `con_comp_accept_frac` from `4.3%` (PR #389) up to `36.1%–37.5%` (`~9x` increase). That greatly improved `unfamiliar_combo` (`decision_acc 80% -> 100%`, `F1 0.675 -> 0.790`, `exact 25% -> 35%`, `0.0%` false accepts) while teaching a strong closed-world `ACCEPT` default whenever no *known* violation trigger fires — causing `ood_zero_shot` false accepts to spike from `30% -> 75%` (canonical) and `12.5% -> 75%` (fresh). **Fix for next iteration:** Cap `task_con_comp/justified_contrast` at an upper ceiling of `15%–18%` (just above the `12%` DAB floor) rather than `37.5%`.

### 6.2 Adaptive vs Frozen Control `PRIM` Tradeoff (`81.48%` vs `85.92%`)
- Both arms hit `100.00%` on `constitution_primitive` and `93.33%` (`0.0%` FA) on `etiquette_primitive`.
- The entire `-4.44 pp` `PRIM` gap (`81.48%` vs `85.92%`) comes from `curation_primitive` `valid_progress` (`51.11%` adaptive vs `64.44%` frozen vs `68.89%` parent), driven by `premature_stop` rising from `2.22%` (parent) to `15.56%` (frozen) and `24.44%` (adaptive) — even though `dab_adaptive_1p2m` achieved a dramatically higher `curation_primitive` closed-loop `goal_coverage_ratio` (**`0.7230`** vs `0.5967` frozen vs `0.4648` parent!).
- **Diagnosis:** Dynamically routing extra `task_cur_comp` tokens (`51.1k` in W4, `43.3%` `stop` targets) into an already high-stop compound mix shifted initial-state curation decisions toward premature `stop`, penalizing `valid_progress` while rewarding deeper multi-turn `goal_coverage_ratio` on non-stopped rollouts. **Fix for next iteration:** Raise the `task_cur_prim` floor (`12k -> 18k`/wave) and add a `dev_nut` premature-stop penalty on `task_cur_prim`.

### 6.3 Etiquette `QUARANTINE` Multi-Rule Exactness
Although overall `etiquette_compound` jumped `+15.00 pp` (`55.0% -> 70.0%`) and `etq_comp_strict_false_any_admission` broke below `20.0%` for the first time (`20.0% -> 16.67%`), the `QUARANTINE` slice (`n=15`) remains hard (`disposition_acc 33.3%`, `full_exact 6.67%` adaptive / `0.0%` frozen, `false_any_admission 66.7%`). By contrast, `REJECT` (`100.0%`), `SEALED_EVALUATION` (`100.0%`), and `EVALUATION_ONLY` (`75.0%` canonical / `83.3%` fresh) are now highly reliable.

---

## 7. BPD #468 `k=32` Non-Normality & 8-Step Outer Orbit Stability

Measured on the identical `52`-state `cal` boundary cache and `32`-dim PCA subspace (`signed_native` gates preserved):

| Arm | `neg_frac` | `mean\|g\|` | `rho` | `Henrici` | `rShD` | `overshoot` | `Psi_8` | `dE1` | `dE8` | Rebound |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Parent `Ω-ζ-03` Adaptive (#389) | `48.99%` | `0.07740` | `1.00352` | `0.01409` | `0.6002` | `1.0198` | `0.7631` | `-0.00749` | `+0.04869` | `100%` |
| `dab_frozen_control_1p2m` (#391) | `48.83%` | `0.08034` | `1.00386` | `0.01658` | `0.6322` | `1.0219` | `0.9598` | `-0.00905` | **`+0.03285`** | `100%` |
| `dab_adaptive_1p2m` (#391) | `48.89%` | `0.08034` | `1.00376` | `0.01683` | `0.6354` | `1.0232` | `0.9745` | `-0.00950` | **`+0.02822`** | `100%` |

After `4x` additional continuation tokens (`1.2M`), spectral radius (`1.0035 -> 1.0038`) and Kreiss overshoot (`1.0198 -> 1.0232`) remain tightly bounded with no runaway instability, while the 8-step outer energy climb `dE8` actually *decreased* by **`42.0%`** (`+0.04869 -> +0.02822`) on adaptive and **`32.5%`** on frozen control. Non-normal Schur shear (`rShD ~ 0.635`) and `100%` outer rebound persist under signed diagonal gates, matching PR #389's mechanistic characterization.

---

## 8. Banked Checkpoints, Receipts & Canonical URIs

All `13` binary checkpoints, receipts, 4-wave curricula, and pre-wave prediction banks are banked in private Hugging Face dataset **`AlephFunk/nb43-omega-zeta-04-checkpoints`** at pinned commit **`d0eef137d74267ca7c734bdec02c8591fae8f0f0`** (remote LFS SHA-256 verified bit-for-bit):

- **HF Repo Tree:** https://huggingface.co/datasets/AlephFunk/nb43-omega-zeta-04-checkpoints/tree/d0eef137d74267ca7c734bdec02c8591fae8f0f0
- **Adaptive `1.2M` Checkpoint (`10,069,993 B`, SHA-256 `263f3fd8f39e4534ef34ba599d2605998ece0d5db07885f4f256da741c067983`):** https://huggingface.co/datasets/AlephFunk/nb43-omega-zeta-04-checkpoints/blob/d0eef137d74267ca7c734bdec02c8591fae8f0f0/checkpoints/ebr_tgr13_dab_adaptive_1p2m_4w1p2m_seed42.pt
- **Frozen Control `1.2M` Checkpoint (`10,059,581 B`, SHA-256 `fafd6567e3ba9cf8e2d79fb5816529995e6259beb832dd31ff76f5d243b8a262`):** https://huggingface.co/datasets/AlephFunk/nb43-omega-zeta-04-checkpoints/blob/d0eef137d74267ca7c734bdec02c8591fae8f0f0/checkpoints/ebr_tgr13_dab_frozen_control_1p2m_4w1p2m_seed42.pt
- **Committed Scrubbed Receipts & Pre-Wave Prediction Banks:**
  - [receipts/receipt_nb43_omega_zeta_04_seed42.json](receipts/receipt_nb43_omega_zeta_04_seed42.json)
  - [receipts/curriculum_4w_ebr_tgr13_dab_adaptive_1p2m.json](receipts/curriculum_4w_ebr_tgr13_dab_adaptive_1p2m.json)
  - [receipts/curriculum_4w_ebr_tgr13_dab_frozen_control_1p2m.json](receipts/curriculum_4w_ebr_tgr13_dab_frozen_control_1p2m.json)
  - [receipts/parent_oz03_fresh_eval_seed42.json](receipts/parent_oz03_fresh_eval_seed42.json)
  - [receipts/checkpoint_bank_manifest.json](receipts/checkpoint_bank_manifest.json)
  - [receipts/prewave_predictions/](receipts/prewave_predictions/) (`7` JSON prediction banks covering `before_wave_1..4` for both arms)
  - [SHA256SUMS.txt](SHA256SUMS.txt)
