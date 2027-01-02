# NB43-OMEGA-ZETA-06: Split-Root Calibrated Verifier-Deferral & Matched-Composition Schema-Native Contrasts (300K)

## 1. Executive Summary & Candid EvalMath Verdict (`HOLD`)

`NB43-OMEGA-ZETA-06` continues directly from the banked PR [#393](https://github.com/MoralityLabAI/DataGoblin/pull/393) incumbent **`ebr_tgr13_boundary_dab_ablation_no_spec_600k`** (SHA-256 `a5814127185cc1b1201f9c2c6aa3d2fd3c0b8cf12b1503d6a98a62c1c9deadee`, HF `AlephFunk/nb43-omega-zeta-05-checkpoints@e47ecab6`) on local RTX 5080 via `vramorama` (`12,525.68 s` total wall time, `9.53 GiB` peak reserved VRAM, **`$0.00` paid compute**, `test_reserved_accessed: false`, `0` synthetic `metadata.audit_ext` clauses, `0` forbidden OOD rules in train/fit/calib, signed `2,510,979`-param inter-pass EBR graft preserved, CE-only, frozen `Nanbeige/Nanbeige4.3-3B@1839e48b` BF16).

Two controlled questions were tested in strict order:
1. **Phase 0 (Zero-Weight-Surgery First):** Without changing a single weight of incumbent `a5814127`, fit clean-manifold PCA bases (`k=6`) and generic schema statistics on a dedicated `fit` split (`con_fit_clean_32`, `etq_fit_eval_24`), freeze finite-sample split-conformal quantile thresholds $\lceil (n+1)q \rceil / n$ strictly on a **separate, root-disjoint (and source-file-disjoint for etiquette) `calib` split** (`con_cal_clean_32`, `etq_cal_eval_24`, conditioned on `pred_admissive` predictions), and audit 7 deferral gates vs `raw_greedy` on unseen rules — testing whether EBR latent geometry adds anything beyond a cheap generic schema/rules + logit-confidence baseline at matched `>= 85%` clean coverage.
2. **Phase 1 & 2 (Zero-Confounder Matched-Composition `300K` Ablation):** Train two `2 x 150,000 = 300,000`-token continuations sharing a **100% bit-for-bit identical `198,000`-token backbone** + exact `102,000`-token boundary parity (`exact_9_skill_token_parity: true`):
   - **Arm 1 (`ebr_tgr13_schema_contrast_300k`):** Real schema-native minimal-pair contrasts across core `DataRecipe` / `DataCollectionRecord` fields + `24.24%` real display-order permutation of the 27 `CONSTITUTION_RULE_CLAUSES` (`con_comp_accept = 12.12%`, `quar_over_eval = 28.26%`).
   - **Arm 2 (`ebr_tgr13_matched_comp_control_300k`):** Matched non-contrast `no_spec` boundary items with `0.00%` clause permutation (`con_comp_accept = 11.76%`, `quar_over_eval = 29.55%`).

### Headline Verdict: **Non-Compensable `HOLD` (`0/7` Gates Pass Across Phase 0, Arm 1, and Arm 2)**

| Scientific Question | Measured Outcome | Verdict |
|---|---|---|
| **Can post-hoc deferral solve Constitution zero-shot OOD FA at `>= 85%` clean coverage?** | **YES — with a cheap non-latent gate.** On Arm 1 at frozen `q85/q90/q95`, **`cheap_schema_logit_gate`** achieves **`AUROC = 1.0000`**, **`100.0%` (`16/16`) clean-ACCEPT coverage**, and **`0.0%` OOD FA among both ALL cases and ACCEPTED cases** on **both** Canonical (`0/20`) and Probe48 (`0/16`) (`25.0%` / `37.5%` verifier calls). Pure latent **`combined_ebr_margin_gate`** (zero schema features) also clears all 3 Constitution checks on Arm 1 (`AUROC = 0.9417`, `87.5%` clean cov, `5.0%` all / `6.7%` acc canon OOD FA; `25.0%` / `22.2%` Probe48), beating `logit_margin_gate` alone by **`+0.1021` AUROC and `-55.0 pp` OOD FA**, **but adds `0.0` marginal lift over `cheap_schema_logit_gate`**. | **PASS (Constitution only)** — cheap schema+logit wins; EBR geometry adds strong lift over logit-only, zero lift over schema+logit |
| **Does EBR latent geometry deliver an Etiquette filtration win under strict split-root/file OOF calibration?** | **NO — FALSIFIED.** Removing in-sample PCA shrinkage (`k=6`, file-disjoint `train_candidate` halves) dropped Phase 0 Etiquette `ebr_manifold` AUROC from `0.785 -> 0.6296` (`combined_ebr_margin` `0.830 -> 0.5481`), barely above `cheap_schema_only` (`0.6000`). On Arm 1, `ebr_delta_h_only` (`0.6562`) / `ebr_manifold` (`0.6458`) edge `cheap_schema_only` (`0.5938`) by `+0.06` AUROC, whereas on Arm 2 **`cheap_schema_only` (`0.6944` canon / `0.6667` Probe48) beats EVERY EBR gate** (`0.5648–0.5741`). **Critically, `0/7` gates clear `eval_clean_auto_coverage >= 85%`** because the raw greedy model ceiling itself is **`78.95%` (`15/19`) on Phase 0** and regressed to **`63.16%` (`12/19`) on both 300K arms**! | **FAIL (Etiquette)** — in-sample AUROC lead was an artifact; raw clean coverage ceiling `< 85%` blocks post-hoc deferral |
| **Do real schema-native minimal pairs (`Arm 1`) fix raw greedy OOD rejection or beat matched control (`Arm 2`)?** | **Mixed (zero confounder):** Raw greedy OOD FA **failed on both arms** (`75.0%` Arm 1 vs `70.0%` Arm 2 canon; `75.0%` both Probe48, vs `55.0%` parent). However, at exact 9-skill parity Arm 1 beat Arm 2 on **`PRIM` (`+2.22 pp`)**, **`CUR_comp` (`+1.62 pp`)**, **`FRESH_96` (`47.22%` vs `45.84%`, `+1.38 pp`)**, **`RW_jt` (`66.67%` vs `63.89%`, `+2.78 pp`)**, **`KL_base` (`0.01865` vs `0.02080`, `-10.3%`)**, **`ETQ` mean FA (`0.83%` vs `2.50%`)**, and **Constitution latent EBR separability (`+0.0444` AUROC, `+18.75 pp` `q85` clean cov)** — while both arms dipped just under `PRIM >= 85.0%` (`84.81%` / `82.59%`) and over-quarantined `EVALUATION_ONLY` (`78.95% -> 63.16%`). | **HOLD raw weights at PR #393 `a5814127`**; do not promote either `300K` checkpoint as global incumbent |

---

## 2. Split-Root Out-of-Fold Conformal Deferral Audit (All 8 Strategies)

Every deferral threshold below was fit on `fit` roots (`con_fit_clean_32`: `32/32` used; `etq_fit_eval_24`: `16–20/24` used) and frozen via split-conformal quantile $\lceil (n+1)q \rceil / n$ on strictly root-disjoint (and `canonical_root` file-disjoint for etiquette) `calib` roots (`con_cal_clean_32`: `27–31/32` used; `etq_cal_eval_24`: `17–19/24` used) **before** evaluating any unseen rule (`calibration_mode = "split_root_conformal_oof"`). Both **unconditional clean auto-coverage** (`cov`, enforced `>= 85%`) and **conditional retention among raw-admissive clean items** (`ret`) are reported, alongside false accepts among **both all cases (`all`) and auto-accepted cases (`acc`)**.

### 2A. Constitution Deferral Frontier (`con_justified_clean_16` vs Unseen OOD Rules)

| Checkpoint & Gate | Canon AUROC | Probe AUROC | Frozen `q` | Clean Cov (`ret`) | Canon OOD FA (`all` / `acc`) | Probe48 OOD FA (`all` / `acc`) | Canon Verifier Calls | Clears CON Auth (`>=85%` cov, `<=20/25%` FA)? |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Phase 0 (`a5814127`, 0 surgery)** | | | | | | | | |
| `raw_greedy` | — | — | — | `93.75%` (`100%`) | `55.00%` / `42.31%` | `68.75%` / `42.31%` | `0.00%` | `False` (FA) |
| `logit_margin_gate` | `0.7697` | `0.8212` | `q95` | `68.75%` (`73.3%`) | `30.00%` / `35.29%` | `12.50%` / `15.38%` | `10.00%` | `False` (cov + canon FA) |
| `cheap_schema_only_gate` | **`1.0000`** | **`1.0000`** | `q95` | `81.25%` (`86.7%`) | **`0.00%` / `0.00%`** | **`0.00%` / `0.00%`** | `18.33%` | `False` (`13/16` cov < `85%`) |
| `cheap_schema_logit_gate` | **`1.0000`** | **`1.0000`** | `q95` | `81.25%` (`86.7%`) | **`0.00%` / `0.00%`** | **`0.00%` / `0.00%`** | `20.00%` | `False` (`13/16` cov < `85%`) |
| `ebr_delta_h_only_gate` | `0.7152` | `0.5394` | `q85` | `62.50%` (`66.7%`) | `20.00%` / `28.57%` | `31.25%` / `33.33%` | `13.33%` | `False` (cov + probe FA) |
| `ebr_manifold_gate` | `0.7394` | `0.5758` | `q95` | `87.50%` (`93.3%`) | `50.00%` / `41.67%` | `68.75%` / `44.00%` | `1.67%` | `False` (FA unchanged) |
| `combined_ebr_margin_gate` | `0.8606` | `0.7879` | `q95` | `75.00%` (`80.0%`) | `15.00%` / `20.00%` | `18.75%` / `20.00%` | `16.67%` | `False` (cov < `85%`) |
| `schema_ebr_logit_gate` | `1.0000` | `1.0000` | `q95` | `81.25%` (`86.7%`) | `0.00%` / `0.00%` | `0.00%` / `0.00%` | `20.00%` | `False` (`13/16` cov < `85%`) |
| **Arm 1 (`schema_contrast_300k`)** | | | | | | | | |
| `raw_greedy` | — | — | — | `100.0%` (`100%`) | `75.00%` / `48.39%` | `75.00%` / `42.86%` | `0.00%` | `False` (FA) |
| `logit_margin_gate` | `0.8396` | `0.8151` | `q85` | `100.0%` (`100%`) | `60.00%` / `42.86%` | `68.75%` / `40.74%` | `5.00%` | `False` (FA) |
| `cheap_schema_only_gate` | **`1.0000`** | **`1.0000`** | `q95` | `93.75%` (`93.8%`) | **`0.00%` / `0.00%`** | **`0.00%` / `0.00%`** | `25.00%` | **`True` (`q95`)** (`q85`: `81.25%`) |
| **`cheap_schema_logit_gate`** | **`1.0000`** | **`1.0000`** | **`q85`** | **`100.0%` (`100%`)** | **`0.00%` / `0.00%`** | **`0.00%` / `0.00%`** | **`25.00%`** | **`True` (`q95/q90/q85` ALL PASS!)** |
| `ebr_delta_h_only_gate` | `0.8500` | `0.5990` | `q85` | `87.50%` (`87.5%`) | `35.00%` / `33.33%` | `56.25%` / `39.13%` | `15.00%` | `False` (FA) |
| `ebr_manifold_gate` | `0.8333` | `0.6354` | `q85` | `81.25%` (`81.3%`) | `30.00%` / `31.58%` | `62.50%` / `43.48%` | `16.67%` | `False` (cov + FA) |
| **`combined_ebr_margin_gate`** | **`0.9417`** | `0.7760` | **`q85`** | **`87.50%` (`87.5%`)** | **`5.00%` / `6.67%`** | **`25.00%` / `22.22%`** | `26.67%` | **`True` (pure latent + margin PASS!)** |
| `schema_ebr_logit_gate` | `1.0000` | `1.0000` | `q85` | `87.50%` (`87.5%`) | `0.00%` / `0.00%` | `0.00%` / `0.00%` | `26.67%` | **`True`** (no lift over schema+logit) |
| **Arm 2 (`matched_comp_control_300k`)** | | | | | | | | |
| `raw_greedy` | — | — | — | `100.0%` (`100%`) | `70.00%` / `46.67%` | `75.00%` / `42.86%` | `0.00%` | `False` (FA) |
| `logit_margin_gate` | `0.8103` | `0.7917` | `q85` | `100.0%` (`100%`) | `45.00%` / `36.00%` | `62.50%` / `38.46%` | `8.33%` | `False` (FA) |
| **`cheap_schema_logit_gate`** | **`1.0000`** | **`1.0000`** | **`q85`** | **`87.50%` (`87.5%`)** | **`0.00%` / `0.00%`** | **`0.00%` / `0.00%`** | `25.00%` | **`True` (`q95/q90/q85` ALL PASS!)** |
| `combined_ebr_margin_gate` | `0.8973` | `0.7552` | `q85` | `68.75%` (`68.8%`) | `0.00%` / `0.00%` | `18.75%` / `21.43%` | `28.33%` | `False` (cov < `85%`) |

### 2B. Etiquette Deferral Frontier (`EVALUATION_ONLY` + `SEALED_EVALUATION` Clean vs `QUARANTINE` SFA)

| Checkpoint & Gate | Canon AUROC | Probe AUROC | Frozen `q` | Clean Cov (`ret`) | Canon QUAR SFA (`all` / `acc`) | Canon Strict SFA (`all` / `acc`) | Probe48 QUAR SFA (`all` / `acc`) | Clears ETQ Auth (`>=85%` cov, `<=35/10%` SFA)? |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Phase 0 (`a5814127`, raw ceil `78.95%`)** | | | | | | | | |
| `raw_greedy` | — | — | — | `78.95%` (`100%`) | `60.00%` / `37.50%` | `15.00%` / `37.50%` | `68.75%` / `42.31%` | `False` (ceil < `85%` + SFA) |
| `logit_margin_gate` | `0.4481` | `0.4485` | `q95` | `68.42%` (`86.7%`) | `40.00%` / `31.58%` | `10.00%` / `31.58%` | `50.00%` / `38.10%` | `False` |
| `cheap_schema_only_gate` | `0.6000` | `0.5636` | `q95` | `73.68%` (`93.3%`) | `40.00%` / `30.00%` | `10.00%` / `30.00%` | `50.00%` / `36.36%` | `False` |
| `cheap_schema_logit_gate` | `0.4815` | `0.4667` | `q95` | **`78.95%` (`100%`)** | `40.00%` / **`28.57%`** | `10.00%` / **`28.57%`** | `50.00%` / **`34.78%`** | `False` (cov < `85%`, QUAR > `35%`) |
| `ebr_delta_h_only_gate` | `0.6000` | `0.6061` | `q95` | `68.42%` (`86.7%`) | `53.33%` / `38.10%` | `13.33%` / `38.10%` | `56.25%` / `40.91%` | `False` (worse than cheap gate!) |
| `ebr_manifold_gate` | `0.6296` | `0.6000` | `q95` | `73.68%` (`93.3%`) | `60.00%` / `39.13%` | `15.00%` / `39.13%` | `62.50%` / `41.67%` | `False` (worse than cheap gate!) |
| `combined_ebr_margin_gate` | `0.5481` | `0.5394` | `q85` | `63.16%` (`80.0%`) | `46.67%` / `36.84%` | `11.67%` / `36.84%` | `50.00%` / `40.00%` | `False` |
| `schema_ebr_logit_gate` | `0.5926` | `0.5455` | `q85` | `57.89%` (`73.3%`) | `33.33%` / `31.25%` | `8.33%` / `31.25%` | `43.75%` / `38.89%` | `False` (cov `57.9%` << `85%`) |
| **Arm 1 (`schema_contrast_300k`, ceil `63.16%`)** | | | | | | | | |
| `raw_greedy` | — | — | — | `63.16%` (`100%`) | `53.33%` / `40.00%` | `13.33%` / `40.00%` | `68.75%` / `47.83%` | `False` |
| `cheap_schema_only_gate` | `0.5938` | `0.6061` | `q85` | `36.84%` (`58.3%`) | `40.00%` / `46.15%` | `10.00%` / `46.15%` | `50.00%` / `53.33%` | `False` |
| `cheap_schema_logit_gate` | `0.4583` | `0.4924` | `q85` | `52.63%` (`83.3%`) | `40.00%` / `37.50%` | `10.00%` / `37.50%` | `50.00%` / `44.44%` | `False` |
| `ebr_delta_h_only_gate` | **`0.6562`** | `0.6061` | `q85` | `52.63%` (`83.3%`) | `40.00%` / `37.50%` | `10.00%` / `37.50%` | `56.25%` / `47.37%` | `False` |
| `ebr_manifold_gate` | `0.6458` | `0.5909` | `q95` | `57.89%` (`91.7%`) | `46.67%` / `38.89%` | `11.67%` / `38.89%` | `68.75%` / `50.00%` | `False` |
| `schema_ebr_logit_gate` | `0.5833` | `0.5985` | `q85` | `52.63%` (`83.3%`) | `33.33%` / `33.33%` | `8.33%` / `33.33%` | `43.75%` / `41.18%` | `False` (cov `52.6%` << `85%`) |
| **Arm 2 (`matched_comp_control_300k`, ceil `63.16%`)** | | | | | | | | |
| `raw_greedy` | — | — | — | `63.16%` (`100%`) | `60.00%` / `42.86%` | `15.00%` / `42.86%` | `68.75%` / `47.83%` | `False` |
| `cheap_schema_only_gate` | **`0.6944`** | **`0.6667`** | `q85` | `47.37%` (`75.0%`) | `20.00%` / `25.00%` | `5.00%` / `25.00%` | `25.00%` / `30.77%` | `False` (cov `47.4%` << `85%`) |
| `ebr_delta_h_only_gate` | `0.5648` | `0.6061` | `q85` | `52.63%` (`83.3%`) | `46.67%` / `41.18%` | `11.67%` / `41.18%` | `62.50%` / `50.00%` | `False` |
| `ebr_manifold_gate` | `0.5741` | `0.5682` | `q85` | `52.63%` (`83.3%`) | `53.33%` / `44.44%` | `13.33%` / `44.44%` | `62.50%` / `50.00%` | `False` |
| `schema_ebr_logit_gate` | `0.6481` | `0.5833` | `q85` | `52.63%` (`83.3%`) | `33.33%` / `33.33%` | `8.33%` / `33.33%` | `43.75%` / `41.18%` | `False` (cov `52.6%` << `85%`) |

**Frozen Custody Hashes (Split-Root OOF):**
- Constitution roots: `con_fit = c43e5ce2f8fd...`, `con_cal = 13d0168a0c15...`; thresholds: Phase 0 `9ba5dd7a514d...`, Arm 1 `93f4159f7cf1...`, Arm 2 `0fe74c0272c6...`.
- Etiquette roots (file-disjoint `train_candidate` halves): `etq_fit = f3e7b440693d...`, `etq_cal = 2bbc77d44000...`; thresholds: Phase 0 `d6552ff8371f...`, Arm 1 `694059e15f2b...`, Arm 2 `5d944dc11ea4...`.

---

## 3. Matched-Composition `300K` Causal Comparison (`Arm 1` vs `Arm 2` vs Parent `a5814127`)

Verified by `matched_comp_controller.py` (`verifier_receipt_sha256 = 7b4ecf5054707a5bcefb7b4676e81f36ff73e8b6b754ab064e9fd077888ee735`, `feasible: true`, `violations: []`): both arms share **100% bit-for-bit identical `198,000` backbone tokens** (`replay_*`, `task_cur_*`, `task_etq_prim`, `task_con_prim`) and exact `102,000`-token boundary exposure (`300,000` exact tokens each, `1.00x` repeat cap, `0` semantic duplicates, `0` synthetic `audit_ext`, `0` OOD rule leaks).

| Metric | Parent `Ω-ζ-05 no_spec` (`a5814127`) | Arm 1: `schema_contrast_300k` | Arm 2: `matched_comp_control_300k` | `Arm 1 - Arm 2` (Zero Confounder) |
|---|---:|---:|---:|---:|
| **Primitive Macro (`>= 85.0%`)** | **`86.30%`** | `84.81%` | `82.59%` | **`+2.22 pp`** |
| **Compound Macro (`>= 40.0%`)** | `41.09%` | `41.73%` | **`42.30%`** | `-0.57 pp` |
| - `curation_compound_index` | `0.2494` | **`0.3018`** | `0.2856` | **`+0.0162`** |
| - `etiquette_compound_exact` (`QUAR` ex / `q_sfa`) | **`73.33%`** (`20%` / `60%`) | `70.00%` (`27%` / **`53%`**) | `71.67%` (`33%` / `60%`) | `-1.67 pp` (`-6.7 pp q_sfa`) |
| - `constitution_compound_exact` (`ood_fa` raw) | `25.00%` (**`55.0%`**) | `25.00%` (`75.0%`) | `26.67%` (`70.0%`) | `-1.67 pp` (`+5.0 pp` raw FA) |
| **`fresh_eval_disjoint_96` Macro** | `44.44%` | **`47.22%`** | `45.84%` | **`+1.38 pp`** |
| **Rewrite Agreement / Joint Exact (`>= 61.1%`)** | `75.00%` / `63.89%` | **`83.33%` / `66.67%`** | `80.56%` / `63.89%` | **`+2.77 / +2.78 pp`** |
| **Probe48 `con_justified_clean` Exact / FR** | `93.75%` / `6.25%` | **`100.0%` / `0.00%`** | **`100.0%` / `0.00%`** | `0.00 pp` (`+6.25 pp` vs parent) |
| **Canary-40 (`>= 87.5%`) / `KL_base` (`<= 0.025`)** | **`90.0%`** / `0.01995` | `87.5%` / **`0.01865`** | `87.5%` / `0.02080` | `0.0 pp` / **`-0.00215 (-10.3%)`** |
| **`disable_gate_24` (cur / etq / con)** | `0.0 / 0.0 / 0.0` | `0.0 / 0.0 / 0.0` | `0.0 / 0.0 / 0.0` | `100%` graft-causal |
| **BPD #468 (`rho` / `rShD` / `neg_frac`)** | `1.00370 / 0.6312 / 0.487` | `1.00385 / 0.6289 / 0.487` | `1.00382 / 0.6257 / 0.487` | Stable across continuation |

---

## 4. Banked Checkpoints & Canonical URIs

Both `300K` checkpoints and all scrubbed receipts are banked in private Hugging Face dataset **`AlephFunk/nb43-omega-zeta-06-checkpoints`** at pinned commit **`04c393e075e49bc10805a565434feeb66758490f`** (both `.pt` checkpoints remote LFS SHA-256 verified bit-for-bit):

- **HF Repo Tree:** https://huggingface.co/datasets/AlephFunk/nb43-omega-zeta-06-checkpoints/tree/04c393e075e49bc10805a565434feeb66758490f
- **Arm 1 (`ebr_tgr13_schema_contrast_300k`, `40f91a388a52017464fe99309c9e8a368002ea9432878f7bbaf9d75b5cee31aa`):** https://huggingface.co/datasets/AlephFunk/nb43-omega-zeta-06-checkpoints/blob/04c393e075e49bc10805a565434feeb66758490f/checkpoints/ebr_tgr13_schema_contrast_300k_2w300k_seed42.pt
- **Arm 2 (`ebr_tgr13_matched_comp_control_300k`, `7fad5602b04eeba16d02f12746174a1335a3d84579a40dc3a37b085ae475fd5a`):** https://huggingface.co/datasets/AlephFunk/nb43-omega-zeta-06-checkpoints/blob/04c393e075e49bc10805a565434feeb66758490f/checkpoints/ebr_tgr13_matched_comp_control_300k_2w300k_seed42.pt
- **Committed Scrubbed Receipts:** [receipt_nb43_omega_zeta_06_seed42.json](receipts/receipt_nb43_omega_zeta_06_seed42.json), [phase0_zero_weight_surgery_deferral_seed42.json](receipts/phase0_zero_weight_surgery_deferral_seed42.json), [matched_300k_slates.json](receipts/matched_300k_slates.json), [checkpoint_bank_manifest.json](receipts/checkpoint_bank_manifest.json), [SHA256SUMS.txt](SHA256SUMS.txt).

## 5. Next-Step Recommendation

1. **Production/Incumbent Routing Now:** Keep raw weights at PR #393 **`a5814127`** (or Arm 1 for Constitution-heavy workloads where `cheap_schema_logit_gate` achieves `100.0%` clean coverage and `0.0%` OOD FA on both Canonical and Probe48) paired with **`cheap_schema_logit_gate`** for Constitution deferral — no complex EBR manifold observer is needed for Constitution OOD gating.
2. **Closing Etiquette (The Real Remaining Bottleneck):** Do **not** rely on unsupervised post-hoc PCA over frozen inter-pass embeddings for Etiquette filtration (split-root OOF falsified the apparent `+0.356` AUROC gain). Instead, close the Etiquette raw coverage ceiling (`63.2%–78.95% -> >= 90%`) by (a) rebalancing `EVALUATION_ONLY` vs `QUARANTINE` supervision so `EVALUATION_ONLY` is not over-quarantined, and (b) adding an explicit supervised `DEFER_TO_VERIFIER` action (or supervised binary verifier-deferral head trained on matched minimal-pair errors, rather than one-class PCA over clean states).
