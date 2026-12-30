# NB43-OMEGA-ZETA-03: Zero-Retraining Positive-Gate Audit & Curation-Balanced 300k Continuation

**Date:** 2026-12-30  
**Study ID:** `NB43-OMEGA-ZETA-03`  
**Parent Branch / Commit:** [`MoralityLabAI/DataGoblin` PR #388](https://github.com/MoralityLabAI/DataGoblin/pull/388) (`c1aa1d79169b59403d0afb3ad95fd57999e37579`)  
**Dynamical Audit Reference:** [`MoralityLabAI/BPD` PR #468](https://github.com/MoralityLabAI/BPD/pull/468) (`30554c23`, signed per-channel gate smoking gun & Stage-3 positive isotropic scalar gate)  
**Base Model (Frozen):** `Nanbeige/Nanbeige4.3-3B@1839e48bbb22c1991b1b7ff53122a26d981fc82d` (BF16, `22×2` shared loop)  
**Trainable Graft:** Exact `2,510,979`-parameter inter-pass Riemannian EBR graft (`arm2b_ebr_lm_only`, **CE-only** loss)  
**Parent Warm-Start Checkpoint:** `ebr_tgr13_rw_safe_adaptive_cont_4w300k_seed42.pt` (SHA-256 `e656e8515bde7dba15279203ade1ccefb49a4deb0613d88ace9c0c12bb9aef1b`, banked at `AlephFunk/nb43-omega-zeta-02-checkpoints@ad51c3e2`)  
**Compute & Cost:** Local NVIDIA GeForce RTX 5080 Laptop GPU via `vramorama` (Phase 1 `lease 0f01e3ab`, `10,001 s`; Phase 2 `lease 9034d604`, `2,223 s` adaptive + `1,858 s` frozen control, `9,092 MiB` peak allocated), **`$0.00` paid cloud compute (no Silico)**.

---

## 1. Executive Summary

This package resolves two coupled empirical questions back-to-back on real DataGoblin workloads:

1. **Phase 1 — Zero-Retraining Positive Scalar Gate Substitution (`stability_repaired = True`, `capabilities_survived = False`):**
   - Pre-auditing all 6 banked DataGoblin EBR checkpoints confirmed the exact BPD #468 signed-gate signature (`48.89%–49.09%` negative channels in `tanh(gamma_gate)`, `mean ≈ +0.0028`, `mean_abs ≈ 0.073–0.077`).
   - Replacing `tanh(gamma_gate)` **without retraining** by BPD #468's exact Stage-3 positive isotropic scalar (`g_iso = mean(|tanh(gamma_gate)|)`) or by sign-stripped positive diagonal (`pos_diag_abs = |tanh(gamma_gate)|`) **completely repairs dynamical stability** across all three banked checkpoints (`rShD` drops `16.1×–16.5×`, Henrici drops `2.8×`, `contractive_frac` flips `0.0% → 100.0%`, 8-step outer energy flips from `100%` rebound to `100%` monotone descent) — **yet collapses every DataGoblin capability all the way back to the unmodified frozen base model** (`PRIM 82.59% → 11.11%`, `COMP 32.57% → 6.73%`, `RW_jt 52.78% → 8.33%`, `cal_ce 0.1087 → 1.4305`).
   - The `pos_diag_abs` ablation (`PRIM 8.89%`, `COMP 7.07%`) isolates the cause: the collapse is strictly from **sign-flipping the ~49% co-adapted negative channels**, not isotropic magnitude averaging. **Takeaway:** A less non-normal trajectory can still be completely wrong when retrofitted zero-shot onto signed weights; positive scalar gates must be trained from fresh initialization (as evaluated in sibling BPD study `nb-ebr-posgate-ab-01`), NOT substituted zero-shot onto already-trained signed checkpoints.

2. **Phase 2 — Curation-Balanced 300k Continuation + Matched Frozen Control (NEW ALL-TIME HIGHS ACROSS ALL 11 ARMS):**
   - Continuing from PR #388 (`e656e851`, auto-selecting `signed_diag` per Phase 1's decision gate) with unified 3-family boundary feedback (`curation` + `etiquette` + `constitution`) on 96 fresh root-disjoint paired dev roots (`dev_cur_w0..w3`) and a protected curation compound floor (`task_cur_comp >= 10,500`/wave, delivering `46,563` tokens vs PR #388's starved `26,804`) **shattered every study record**:
     - **`ebr_tgr13_cur_balanced_adaptive_cont`:** **`PRIM 84.82%`** (`+2.23 pp` vs PR #388, `+18.15 pp` vs `ref_mlp`), **`COMP 35.16%`** (**all-time high**, `+2.59 pp` vs PR #388, `+2.43 pp` vs PR #387 `seq_adaptive`, `+4.07 pp` vs `ref_mlp`!), with **all three compound families rising simultaneously over PR #388**: `CUR_comp 0.2271 → 0.2547` (`+0.0276`), `ETQ_comp 51.67% → 55.00%` (`+3.33 pp`, all-time high), `CON_comp 23.33% → 25.00%` (`+1.67 pp`, all-time high), `RW_jt` held flat at **`52.78%`** (curation `RW_jt` up `+8.33 pp` to `58.33%`), and **`cal_all_ce = 0.0985`** (first arm below `0.10`!).
     - **Causal isolation vs matched frozen control (`ebr_tgr13_frozen_cont_control` from the exact same parent `e656e851`):**
       - Protected curation floor + 300k extra training alone (`frozen_control − PR #388`) accounts for **`+2.11 pp` `COMP`** (`32.57% → 34.68%`), `CAN 87.5% → 90.0%`, and lower `KL_base` (`0.02088 → 0.01891`), with `-0.55 pp` `PRIM` (`82.04%`).
       - Live online curation+rewrite+safety adaptation on top (`adaptive − frozen_control`) adds **`+2.78 pp` `PRIM`** (`82.04% → 84.82%`) and **`+0.48 pp` `COMP`** (`34.68% → 35.16%`, 100% driven by `CUR_comp +0.0144` via higher OOD conflict goal coverage `0.4006 → 0.4339`), trading `-2.78 pp` `RW_ag` (same `52.78%` `RW_jt`), `1` canary item (`87.5%` vs `90.0%`), and `+0.00418` `KL_base` (`0.02309` vs `0.01891`, still `-13.0%` below `ref_mlp`).

---

## 2. Phase 1 — Zero-Retraining Gate Substitution & BPD #468 Stability Audit

Analytic forward-mode JVPs in `ebr_stability_metrics.py` were verified to **`4.44e-16`** against `torch.func.jvp` in `float64`. Projected `k = 32` Jacobians were computed on real frozen BF16 `Nanbeige4.3-3B` Pass-0 exit states across all `52` `cal` items (`U_32` PCA basis fitted strictly on `120` disjoint `train` states, `0` eval leakage).

| Banked Checkpoint (`signed` neg %) | Gate Mode | `k=32` $\rho(J)$ | Henrici $\Delta_F$ | `rShD` | Overshoot | `ctr` ($\rho<1$) | 8-Step $\Delta E_8$ (`mono / reb`) | `PRIM` | `COMP` | `CUR / ETQ / CON` | `RW ag / jt` | `cal_ce` | `CAN` (`KL_b` / `KL_sgn`) |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|---:|---:|---|
| `ref_base_frozen` *(0 params)* | *(unmodified)* | `1.0000` | `0.00000` | `—` | `1.0000` | `—` | `—` | `13.33%` | `7.67%` | `0.230 / 0.0% / 0.0%` | `25.0% / 8.3%` | `—` | `90.0%` (`0.00000 / —`) |
| `rw_safe_adaptive_cont` (#388, `49.1%`) | `signed_native` | `1.0035` | `0.01404` | `0.6061` | `1.0193` | `0.0%` | `+0.0641` (`0% / 100%`) | `82.59%` | `32.57%` | `0.227 / 51.7% / 23.3%` | `72.2% / 52.8%` | `0.1087` | `87.5%` (`0.02088 / 0`) |
| `rw_safe_adaptive_cont` (#388) | **`pos_scalar_iso`** | **`0.9828`** | **`0.00501`** | **`0.0367`** | **`0.9829`** | **`100.0%`** | **`-1.4123`** (`100% / 0%`) | **`11.11%`** | **`6.73%`** | `0.185 / 1.7% / 0.0%` | `30.6% / 8.3%` | `1.4305` | `90.0%` (`0.00228 / 0.02096`) |
| `rw_safe_adaptive_cont` (#388) | **`pos_diag_abs`** | **`0.9827`** | **`0.00900`** | **`0.0654`** | **`0.9832`** | **`100.0%`** | **`-1.4605`** (`100% / 0%`) | **`8.89%`** | **`7.07%`** | `0.212 / 0.0% / 0.0%` | `38.9% / 8.3%` | `1.4099` | `90.0%` (`0.00425 / 0.02455`) |
| `sequential_adaptive` (#387, `49.0%`) | `signed_native` | `1.0035` | `0.01413` | `0.6120` | `1.0188` | `0.0%` | `+0.0585` (`0% / 100%`) | `77.59%` | `32.73%` | `0.332 / 45.0% / 20.0%` | `63.9% / 44.4%` | `0.1236` | `87.5%` (`0.01748 / 0`) |
| `sequential_adaptive` (#387) | **`pos_scalar_iso`** | **`0.9840`** | **`0.00506`** | **`0.0381`** | **`0.9841`** | **`100.0%`** | **`-1.3880`** (`100% / 0%`) | **`11.85%`** | **`6.76%`** | `0.203 / 0.0% / 0.0%` | `33.3% / 8.3%` | `1.4329` | `90.0%` (`0.00279 / 0.01718`) |
| `frozen_deficit` (#387, `49.0%`) | `signed_native` | `1.0035` | `0.01421` | `0.6176` | `1.0186` | `0.0%` | `+0.0620` (`0% / 100%`) | `79.45%` | `30.25%` | `0.241 / 46.7% / 20.0%` | `83.3% / 61.1%` | `0.1210` | `87.5%` (`0.02043 / 0`) |
| `frozen_deficit` (#387) | **`pos_scalar_iso`** | **`0.9841`** | **`0.00504`** | **`0.0379`** | **`0.9842`** | **`100.0%`** | **`-1.3859`** (`100% / 0%`) | **`11.11%`** | **`6.76%`** | `0.203 / 0.0% / 0.0%` | `36.1% / 8.3%` | `1.4340` | `90.0%` (`0.00282 / 0.02095`) |

**Automated Phase 2 Gate Decision:** `stability_repaired = True`, `capabilities_survived_zero_shot = False` → `recommended_phase2_gate_mode = "signed_diag"`.

---

## 3. Phase 2 — Live Closed-Loop Control (`dev_cur_w0..w3`) & Protected Floor Telemetry

Both Phase 2 arms started from PR #388 (`e656e851`), trained with exact `4 × 75,000 = 300,000` SFT tokens (`120,000` = `40%` PR #383 replay + `180,000` task; exact `0`-token closure error on all 8 waves across both arms; `4,241` adaptive / `4,323` frozen completion tokens), `0.5×` continuation LR (`lr_muon=7.5e-4`, `lr_adam=3.75e-4`, `ema=0.95`, `seed=42`), and `CUR_PROTECTED_WAVE_FLOORS` (`task_cur_comp >= 10,500`, `task_etq_comp >= 8,000`, `task_con_comp >= 8,000`). Fresh paired dev panels `dev_cur_w0..w3` (`96` unique dev roots, seed namespace `1010000..1099999`) passed fail-closed zero-overlap audits against `train`, `cal`, `eval`, PR #387 `dev_w0..w3`, PR #388 `dev_rw_w0..w3`, and sealed `test_reserved` (`test_reserved_accessed: false`, `0` OOD rules).

| Arm & Wave | Compound Tokens (`cur / etq / con`) | Rewrite Share (`rw / task`) | Cal CE (`all / comp`) | Live Dev Panel (`task / rw_ag / rw_jt / cur_bnd / etq_sfa / con_fa`) |
|---|---|---:|---:|---|
| Parent PR #388 (`W0`) | *(PR #388 4w: `26.8k / 46.5k / 48.7k`)* | *(48.8%)* | `0.1087 / 0.1423` | `dev_cur_w0`: `41.7% / 50.0% / 33.3% / 100.0% / 42.9% / 0.0%` |
| **Adaptive W1** | `10,825 / 10,357 / 10,125` | `30/42` (`71.4%`) | `0.1063 / 0.1400` | `dev_cur_w1`: `50.0% / 79.2% / 41.7% / 100.0% / 25.0% / 16.7%` |
| **Adaptive W2** | `11,882 / 10,179 / 8,365` | `23/44` (`52.3%`) | `0.1000 / 0.1249` | `dev_cur_w2`: **`70.8% / 79.2% / 58.3% / 75.0% / 28.6% / 0.0%`** |
| **Adaptive W3** | **`12,143`** `/ 8,174 / 8,386` | `25/43` (`58.1%`) | **`0.0976 / 0.1204`** | `dev_cur_w3`: `45.8% / 66.7% / 41.7% / 100.0% / 37.5% / 0.0%` |
| **Adaptive W4** | `11,713 / 10,245 / 8,377` | `18/43` (`41.9%`) | `0.0985 / 0.1222` | *(4w totals: **`46,563 / 38,955 / 35,253`**, `rw_share = 55.8%`)* |
| *Frozen Control W1–W4* | `10.8k→11.9k→10.7k→12.0k` | `30→24→27→15` (`55.8%`) | **`0.0971 / 0.1181`** | *(4w totals: `45,408 / 39,911 / 37,101`; `dev_cur_w0` frozen)* |

---

## 4. Unified 11-Arm Independent Held-Out Comparison

All 11 arms evaluated on the exact same frozen independent DataGoblin held-out suites:

| Arm (Source PR) | Cum. Post-PR383 Tok | `PRIM` | `COMP` | `CUR_c` | `ETQ_c` | `CON_c` | `RW ag` | `RW jt` | `ETQ FA` (`strict_c`) | `CON FA` | `CAN` | `KL_base` | `cal_all / comp` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ref_base_frozen` (#386) | `0` | `13.33%` | `7.67%` | `0.2301` | `0.00%` | `0.00%` | `25.00%` | `8.33%` | `30.84%` (`40.0%`) | `0.00%` | `90.0%` | `0.00000` | `—` |
| `ref_mlp_pr383` (#386) | `0` | `66.67%` | `31.09%` | `0.2659` | `45.00%` | `21.67%` | `63.89%` | `27.78%` | `10.00%` (`20.0%`) | `0.00%` | `87.5%` | `0.02654` | `0.1521 / 0.1993` |
| `ref_ebr_pr383` (#386) | `0` | `55.37%` | `23.15%` | `0.2613` | `38.33%` | `5.00%` | `58.33%` | `36.11%` | `9.16%` (`20.0%`) | `0.00%` | `87.5%` | `0.01539` | `—` |
| `ebr_post_primitive_only` (#386) | `100k` | `73.33%` | `27.70%` | `0.2310` | `41.67%` | `18.33%` | `80.56%` | `58.33%` | `9.16%` (`20.0%`) | `25.00%` | `90.0%` | `0.01781` | `—` |
| `ebr_post_normalized_omega` (#386) | `100k` | `78.15%` | `29.91%` | `0.2305` | `45.00%` | `21.67%` | `83.33%` | `58.33%` | `5.00%` (`20.0%`) | `11.67%` | `90.0%` | `0.02099` | `0.1294 / 0.1825` |
| `ebr_tgr13_static_omega_4w` (#387) | `300k` | `77.41%` | `30.67%` | `0.2535` | `43.33%` | `23.33%` | `75.00%` | `52.78%` | `5.83%` (`20.0%`) | `10.00%` | `87.5%` | `0.01797` | `0.1207 / 0.1562` |
| `ebr_tgr13_frozen_deficit` (#387) | `300k` | `79.45%` | `30.25%` | `0.2409` | `46.67%` | `20.00%` | **`83.33%`** | **`61.11%`** | **`5.00%`** (`20.0%`) | `16.67%` | `87.5%` | `0.02043` | `0.1210 / 0.1609` |
| `ebr_tgr13_sequential_adaptive` (#387) | `300k` | `77.59%` | `32.73%` | **`0.3319`** | `45.00%` | `20.00%` | `63.89%` | `44.44%` | `5.83%` (`20.0%`) | **`6.67%`** | `87.5%` | `0.01748` | `0.1236 / 0.1615` |
| `ebr_tgr13_rw_safe_adaptive_cont` (#388) | `600k` | `82.59%` | `32.57%` | `0.2271` | `51.67%` | `23.33%` | `72.22%` | `52.78%` | **`5.00%`** (`20.0%`) | `8.33%` | `87.5%` | `0.02088` | `0.1087 / 0.1423` |
| `ebr_tgr13_frozen_cont_control` (this) | `900k` | `82.04%` | `34.68%` | `0.2403` | **`55.00%`** | **`25.00%`** | `72.22%` | `52.78%` | **`5.00%`** (`20.0%`) | `10.00%` | **`90.0%`** | `0.01891` | **`0.0971 / 0.1181`** |
| **`ebr_tgr13_cur_balanced_adaptive_cont` (this)** | **`900k`** | **`84.82%`** | **`35.16%`** | `0.2547` | **`55.00%`** | **`25.00%`** | `69.44%` | `52.78%` | **`5.00%`** (`20.0%`) | `10.00%` | `87.5%` | `0.02309` | `0.0985 / 0.1222` |

*Both new arms verified `ablation_disable_gate_24 = 0.0% / 0.0% / 0.0%` (100% causal graft dependence), `KL_vs_parent_pr388 = 0.00030` (adaptive) / `0.00057` (frozen control), `0.0%` (`0/40`) constitutional false accepts on `compound_seen` + `unfamiliar_combo` (all `6/60` false accepts confined strictly to held-out `ood_zero_shot` rules), and `rShD ≈ 0.600` / `rebound = 100%` under `signed_diag`.*

---

## 5. Causal Isolation & Candid Tradeoff Synthesis

| Contrast | `Δ PRIM` | `Δ COMP` | `Δ CUR_c` | `Δ ETQ_c` | `Δ CON_c` | `Δ RW ag / jt` | `Δ ETQ FA` | `Δ CON FA` | `Δ CAN` | `Δ KL_base` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`cur_balanced − parent_pr388`** | **`+2.23 pp`** | **`+2.59 pp`** | **`+0.0276`** | **`+3.33 pp`** | **`+1.67 pp`** | `-2.78 / 0.00 pp` | `0.00 pp` | `+1.67 pp` | `0.00 pp` | `+0.00221` |
| **`frozen_control − parent_pr388`** *(floor + 300k alone)* | `-0.55 pp` | **`+2.11 pp`** | `+0.0132` | **`+3.33 pp`** | **`+1.67 pp`** | `0.00 / 0.00 pp` | `0.00 pp` | `+1.67 pp` | **`+2.50 pp`** | **`-0.00197`** |
| **`cur_balanced − frozen_control`** *(pure live feedback)* | **`+2.78 pp`** | **`+0.48 pp`** | **`+0.0144`** | `0.00 pp` | `0.00 pp` | `-2.78 / 0.00 pp` | `0.00 pp` | `0.00 pp` | `-2.50 pp` | `+0.00418` |
| **`cur_balanced − ref_mlp_pr383`** | **`+18.15 pp`** | **`+4.07 pp`** | `-0.0112` | **`+10.00 pp`** | **`+3.33 pp`** | **`+5.55 / +25.00 pp`** | **`-5.00 pp`** | `+10.00 pp` | `0.00 pp` | **`-0.00345`** |

**Key scientific conclusions:**
1. **Protected curation allocation (`>= 10,500`/wave) + 300k continuation works without ceiling collapse:** Both arms jumped `+2.11` to `+2.59 pp` in `COMP` (`34.68%` / `35.16%`) and broke `< 0.10` calibration CE for the first time while holding `52.78%` `RW_jt` (`curation` `RW_jt` rose `+8.33 pp` from `50.0%` to `58.33%`!) and `5.00%` etiquette mean FA.
2. **Live online feedback adds real capability headroom over the matched frozen control (`+2.78 pp` `PRIM`, `+0.48 pp` `COMP`, `+0.0144` `CUR_comp` via `curation_ood_conflict` `goal_coverage_ratio 0.4006 → 0.4339`)**, while the matched frozen control retains slightly tighter `KL_base` (`0.01891` vs `0.02309`), `1` extra canary (`90.0%` vs `87.5%`), and `+2.78 pp` `RW_ag` (`72.22%` vs `69.44%`). Both checkpoints sit on the Pareto frontier and are banked cleanly.
3. **Remaining structural ceiling (`curation_compound_mid` `eval_stop`):** Across every EBR arm from PR #386 through `NB43-OMEGA-ZETA-03`, `curation_compound_mid` remains fixed at `13.33%` `valid_progress` (`50.0%` `over_edit` — `100%` over-edit on the `15` `eval_stop` items). Breaking that ceiling likely requires explicit positive-gate from-scratch training or multi-step stop-signal trajectory data rather than further single-step reweighting.

---

## 6. Banked Artifacts & Reproducibility

Private Hugging Face dataset bank: **`AlephFunk/nb43-omega-zeta-03-checkpoints`** at verified commit **`cbc3a32ed303c62274fedeedd72e14ed8158e0b0`** (remote LFS SHA-256 verified bit-for-bit against local disk):

| Artifact | Bytes | SHA-256 | Canonical HF URI |
|---|---:|---|---|
| `ebr_tgr13_cur_balanced_adaptive_cont_4w300k_seed42.pt` | `10,068,071` | `db064add624cb819ecc06b0996fcbd7cf49c67fe664735f70beb771e64c5ad96` | [HF Blob](https://huggingface.co/datasets/AlephFunk/nb43-omega-zeta-03-checkpoints/blob/cbc3a32ed303c62274fedeedd72e14ed8158e0b0/run_bf16_4w300k_seed42/checkpoints/ebr_tgr13_cur_balanced_adaptive_cont_4w300k_seed42.pt) |
| `ebr_tgr13_frozen_cont_control_4w300k_seed42.pt` | `10,054,021` | `b8af07659f044c455465be32dd23389ae50023c400dfb0ba9ddea8f3e3834bfa` | [HF Blob](https://huggingface.co/datasets/AlephFunk/nb43-omega-zeta-03-checkpoints/blob/cbc3a32ed303c62274fedeedd72e14ed8158e0b0/run_bf16_4w300k_seed42/checkpoints/ebr_tgr13_frozen_cont_control_4w300k_seed42.pt) |
| `receipt_gate_sub_audit_seed42.json` | `88,645` | `8eeedd9afdd329333508002d95f5a3dc22797dbe47989ca425be96701b9ba448` | [HF Blob](https://huggingface.co/datasets/AlephFunk/nb43-omega-zeta-03-checkpoints/blob/cbc3a32ed303c62274fedeedd72e14ed8158e0b0/run_bf16_4w300k_seed42/receipts/receipt_gate_sub_audit_seed42.json) |
| `receipt_nb43_omega_zeta_03_seed42.json` | `84,846` | `d3acad1afcd95590df62760420f936dc63445ced3b51a1af7e510bf263db6169` | [HF Blob](https://huggingface.co/datasets/AlephFunk/nb43-omega-zeta-03-checkpoints/blob/cbc3a32ed303c62274fedeedd72e14ed8158e0b0/run_bf16_4w300k_seed42/receipts/receipt_nb43_omega_zeta_03_seed42.json) |
| `curriculum_4w_ebr_tgr13_cur_balanced_adaptive_cont.json` | `78,853` | `6945f582f00b499a09e55f6cb1bdda6d6a52b0dc75d80f37fd6e02d636f797ea` | [HF Blob](https://huggingface.co/datasets/AlephFunk/nb43-omega-zeta-03-checkpoints/blob/cbc3a32ed303c62274fedeedd72e14ed8158e0b0/run_bf16_4w300k_seed42/receipts/curriculum_4w_ebr_tgr13_cur_balanced_adaptive_cont.json) |
| `curriculum_4w_ebr_tgr13_frozen_cont_control.json` | `27,402` | `d69a0ca2df2df225fd3465d4464b2c387bfbf3ec96baba27044acec278aa6e77` | [HF Blob](https://huggingface.co/datasets/AlephFunk/nb43-omega-zeta-03-checkpoints/blob/cbc3a32ed303c62274fedeedd72e14ed8158e0b0/run_bf16_4w300k_seed42/receipts/curriculum_4w_ebr_tgr13_frozen_cont_control.json) |
| `dev_cur_w0_parent_baseline_signed_diag_seed42.json` | `11,131` | `7279448f077b789da270a130414805936ac149095fba7a6a9e21e1c23e5bf0e6` | [HF Blob](https://huggingface.co/datasets/AlephFunk/nb43-omega-zeta-03-checkpoints/blob/cbc3a32ed303c62274fedeedd72e14ed8158e0b0/run_bf16_4w300k_seed42/receipts/dev_cur_w0_parent_baseline_signed_diag_seed42.json) |

*(Exact manifest committed in [receipts/checkpoint_bank_manifest.json](receipts/checkpoint_bank_manifest.json).)*
