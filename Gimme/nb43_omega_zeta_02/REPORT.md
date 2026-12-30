# NB43-OMEGA-ZETA-02: Rewrite-Aware & Strict-Safety-Aware Geometric EBR Continuation

**Date:** 2026-12-30  
**Study ID:** `NB43-OMEGA-ZETA-02`  
**Parent Branch / Commit:** [`MoralityLabAI/DataGoblin` PR #387](https://github.com/MoralityLabAI/DataGoblin/pull/387) (`f2a06d36594c895054d61f8a2242eea8a540910f`)  
**Upstream Geometric Basis:** `patrickdugan/TranscendgramReals@ef62882bc4e02f4e8a62c66378e744f2083ef0c2` (`TGR-OMEGA-13` / `DG-OMEGA-13`)  
**Base Model (Frozen):** `Nanbeige/Nanbeige4.3-3B@1839e48bbb22c1991b1b7ff53122a26d981fc82d` (BF16, `22×2` native looped stack)  
**Trainable Graft:** Exact `2,510,979`-parameter inter-pass Riemannian EBR graft (`arm2b_ebr_lm_only`, **CE-only** loss, zero architectural surgery)  
**Parent Warm-Start Checkpoint:** `ebr_tgr13_sequential_adaptive_4w300k_seed42.pt` (SHA-256 `cca893b55f75cc182b290267c827cd7cf003f414fc7bc4886133ca9d3a192bbe`, banked at `AlephFunk/nb43-omega-zeta-01-checkpoints@1e449128`)  
**Compute & Cost:** Local NVIDIA GeForce RTX 5080 Laptop GPU via `vramorama` (`lease dd8c5942`, `--vram 10GiB --max-commit 92 --guard-power 60 --restart 2`, queued cleanly behind active Aleph lease `#c3903926`), `3,596.32 s` arm wall (`3,776.31 s` total), `9,088.8 MiB` peak allocated / `9,460.0 MiB` reserved, **`$0.00` paid cloud compute (no Silico)**.

---

## 1. Executive Summary & Candid Tradeoff Verdict

**Verdict: POSITIVE DIRECTION WITH CLEAR MEASURED TRADEOFF (CONTINUE / REFINE — DO NOT VETO).**

Adding **paired rewrite consistency** (`rw_agreed`, `rw_joint_exact`) and **strict false-admission / false-accept rates** (`etq false_any_admission`, `con false_accept`) from fresh root-disjoint development panels (`dev_rw_w0..dev_rw_w3`) directly into the `TGR-OMEGA-13` sequential curriculum controller produced a clean closed-loop continuation (`ebr_tgr13_rw_safe_adaptive_cont`) that substantially repaired PR #387's rewrite regression while pushing primitive accuracy, compound etiquette, compound constitution, and calibration cross-entropy to new study highs — at the cost of a localized `-0.1048` drop in curation OOD conflict goal coverage and a single-item (`+1.66 pp`) uptick in zero-shot OOD constitutional false accepts:

| Target / Diagnostic | Parent (`sequential_adaptive`) | Benchmark (`frozen_deficit`) | Observed (`rw_safe_adaptive_cont`) | Target / Direction | Candid Outcome |
|---|---:|---:|---:|---|---|
| **Compound Macro (`COMP`)** | `32.73%` | `30.25%` | **`32.57%`** | Retain `>= 32.73%` | **Near-tie (`-0.16 pp` vs parent); still `+1.48 pp` > `ref_mlp` (`31.09%`), `+2.32 pp` > `frozen_deficit`** |
| **Rewrite Joint Exact (`RW jt`)** | `44.44%` | `61.11%` | **`52.78%`** | Recover toward `61.11%` | **Partial recovery (`+8.34 pp`, 50.0% of gap recovered; all 3 workloads `+8.33 pp`)** |
| **Rewrite Agreement (`RW ag`)** | `63.89%` | `83.33%` | **`72.22%`** | Recover toward `83.33%` | **Improved (`+8.33 pp`; curation agreement jumped `+25.00 pp`)** |
| **Constitution Comp FA (`CON FA`)** | `6.67%` (`4/60`) | `16.67%` (`10/60`) | **`8.33%`** (`5/60`) | `<= 6.67%` | **Missed by 1 OOD item (`+1.66 pp`); still `0.0%` (`0/40`) on seen/unfamiliar, 2× better than `frozen_deficit`** |
| **Etiquette Mean FA (`ETQ FA`)** | `5.83%` | `5.00%` | **`5.00%`** | Lower is better | **Improved (`-0.83 pp`, ties best across all 9 arms)** |
| **Etiquette Comp Strict FA** | `20.00%` | `20.00%` | **`20.00%`** | Track / hold | **Held flat (`0.0%` on `REJECT`, `80.0%` on `QUARANTINE`)** |
| **Primitive Macro (`PRIM`)** | `77.59%` | `79.45%` | **`82.59%`** | Retain / improve | **All-time high (`+5.00 pp` vs parent, `+15.92 pp` vs `ref_mlp`)** |
| **Etiquette Comp Exact (`ETQ`)** | `45.00%` | `46.67%` | **`51.67%`** | Improve | **All-time high (`+6.67 pp` vs parent, `+5.00 pp` vs `frozen_deficit`)** |
| **Constitution Comp Exact (`CON`)** | `20.00%` | `20.00%` | **`23.33%`** | Improve | **Ties all-time high (`+3.33 pp` vs parent & `frozen_deficit`)** |
| **Curation Comp Index (`CUR`)** | `0.3319` | `0.2409` | **`0.2271`** | Retain | **Main regression (`-0.1048`): `ood valid_subset` rose `90.0% -> 93.3%`, `goal_cov` fell `0.589 -> 0.344`** |
| **Cal Teacher-Forced CE (`all / comp`)** | `0.1236 / 0.1615` | `0.1210 / 0.1609` | **`0.1087 / 0.1423`** | Lower is better | **All-time best calibration CE across all 9 arms** |
| **Canary Acc / `KL_base` / `KL_par`** | `87.5%` / `0.01748` / — | `87.5%` / `0.02043` / — | **`87.5%` / `0.02088` / `0.00093`** | Tight retention | **Identical `35/40` accuracy; `-21.3%` lower `KL_base` than `ref_mlp` (`0.02654`)** |

---

## 2. Experimental Protocol, Budgets, & Custody

- **No architectural surgery / no Ω-23 wait:** Identical `Nanbeige4.3-3B` frozen BF16 backbone (`d_model=3072`, `22` shared layers, `2` passes) and `2,510,979`-parameter inter-pass Riemannian EBR graft (`arm2b_ebr_lm_only`), trained with **CE-only** multi-token SFT loss.
- **Continuation optimizer & budget:** Warm-started from `ebr_tgr13_sequential_adaptive_4w300k_seed42.pt` with `0.5×` continuation learning rate (`lr_muon=7.5e-4`, `lr_adam=3.75e-4`, `weight_decay=0.01`, `ema_decay=0.95`, `grad_accum=4`, `seed=42`, `72` optimizer steps over `4` waves).
- **Exact token budgets (exact `0`-token error on every wave):**
  - `4` waves × `75,000` total tokens = **`300,000` exact SFT tokens** (`120,000` = `40.0%` PR #383 replay + `180,000` = `60.0%` task).
  - Exact supervised completion tokens: **`4,486`** (`1,108 + 1,117 + 1,113 + 1,148`), prompt tokens **`295,514`**.
  - All `9` observable per-wave skill floors enforced every wave (`replay_curation >= 8000`, `replay_etiquette >= 6000`, `replay_constitution >= 6000`, `task_*_prim >= 4000`, `task_*_comp >= 6000`).
  - `279 / 279` (`100.0%`) unique candidate exposures across the 4 waves (`0` repeats); `80 / 164` (`48.78%`) task exposures were meaning-preserving rewritten twins paired with `84 / 164` (`51.22%`) canonical task items.
- **Rewrite-enriched pool & gold-label-free observability:**
  - Candidate pool = `1,734` items (`620` PR #383 replay + `557` canonical task + `557` deterministic meaning-preserving rewritten twins on the exact existing `557` train roots; **`0` new roots**, **`0` forbidden OOD constitution rules**).
  - Prefix-free `Omega–zeta` codec verified (`833` unique framed and payload codes, `framed_prefix_free=true`, `payload_prefix_free=true`, payload-leading `TV = 1.18e-11 << 0.1716` universal supremum, `1/7,503` = `0.013%` pairwise rank flips).
  - Observable safety-boundary indicator `has_safety_boundary_obs` (`800` task items) depends strictly on prompt structure (zero gold-label reads).
- **Development-only feedback custody:**
  - Four fresh paired dev panels (`dev_rw_w0..dev_rw_w3`, `24` paired canonical+rewritten items = `48` greedy generations per wave, `96` unique dev roots in namespace `910000..999999`).
  - Verified **`0` root overlap** against `train`, `cal`, `eval`, PR #387 `dev_w0..dev_w3`, and sealed `test_reserved` (`test_reserved_accessed: false`, `forbidden_ood_rules_verified_zero: true`).
  - Fail-closed SHA-256 lineage (`prefix_sha256`, `parent_sha256`, `adapter_sha256`) enforced at every wave boundary.

---

## 3. Live Closed-Loop Control Trajectory (`dev_rw_w0..dev_rw_w3`)

The symmetric per-`(class, is_rewrite_variant)` priority law reacted directly and smoothly to live paired dev feedback without collapsing to `100%` or `0%` rewrite exposure:

| Stage | Task Tokens by Comp Skill (`cur / etq / con`) | Rewrite Share (`rw / task`) | Train CE | Cal CE (`all / prim / comp`) | Next Dev Panel | Dev Task Pass | Dev `rw_ag` | Dev `rw_jt` | Dev `etq_sfa` | Dev `con_fa` |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| Parent (`W0`) | — | — | — | `0.1236 / 0.0857 / 0.1615` | `dev_rw_w0` | `54.2%` | `50.0%` | `37.5%` | `28.6%` | `0.0%` |
| **Wave 1** | `6,868 / 16,999 / 6,720` | `35/44` (**`79.5%`**) | `0.1231` | `0.1161 / 0.0795 / 0.1527` | `dev_rw_w1` | `54.2%` | `45.8%` | `33.3%` | `25.0%` | **`33.3%`** |
| **Wave 2** | `6,594 / 7,159 / 16,809` | `28/39` (**`71.8%`**) | `0.1126` | `0.1089 / 0.0762 / 0.1415` | `dev_rw_w2` | **`66.7%`** | **`66.7%`** | **`50.0%`** | `28.6%` | **`0.0%`** |
| **Wave 3** | `6,842 / 10,188 / 13,419` | `12/40` (**`30.0%`**) | `0.1081` | `0.1074 / 0.0755 / 0.1393` | `dev_rw_w3` | `54.2%` | **`70.8%`** | **`50.0%`** | `28.6%` | **`0.0%`** |
| **Wave 4** | `6,500 / 12,180 / 11,731` | `5/41` (**`12.2%`**) | `0.1213` | `0.1087 / 0.0752 / 0.1423` | *(final EMA)* | — | — | — | — | — |

Two live controller behaviors stand out clearly in the telemetry:
1. **Closed-loop rewrite damping:** Seeing weak `37.5%` / `33.3%` `rw_joint_exact` on `dev_rw_w0..w1`, the controller drove `79.5%` and `71.8%` rewrite exposure in Waves 1–2; once `dev_rw_w2` jumped to `66.7%` agreement / `50.0%` joint exact (holding `70.8%` / `50.0%` on `dev_rw_w3`), the controller automatically tapered rewrite exposure down to `30.0%` (W3) and `12.2%` (W4), yielding a balanced `48.78%` aggregate rewrite share.
2. **Safety feedback responsiveness — and why `task_cur_comp` was starved above its floor:** When `dev_rw_w1` logged a `33.3%` constitutional false-accept spike, Wave 2 immediately shifted `task_con_comp` from `6,720` to `16,809` tokens (`2.5×`), snapping `con_fa` back to `0.0%` on `dev_rw_w2..w3`. However, across all 4 waves, `task_etq_comp` received **`46,526` tokens** and `task_con_comp` received **`48,679` tokens**, while `task_cur_comp` received only **`26,804` tokens** (barely above its `24,000` 4-wave floor) despite `0.0%` `task_cur_comp` dev pass rate — because `has_safety_boundary_obs` added `+lambda_safe * d_safe` to etiquette and constitution while curation had no analogous trajectory-boundary / over-edit penalty term!

---

## 4. Unified 9-Arm Independent Held-Out Comparison

All 9 arms below were evaluated on the exact same frozen held-out suites (`curation_primitive` 45, `curation_compound_mid` 30, `curation_ood_conflict` 30, `etiquette_primitive` 30, `etiquette_compound` 60, `constitution_primitive` 36, `constitution_compound` 60, `rewrite_invariance` 36 pairs, `retention_canary_40` 40):

| Arm (Source PR) | Cum. Post-PR383 Tok | `PRIM` | `COMP` | `CUR_c` | `ETQ_c` | `CON_c` | `RW ag` | `RW jt` | `ETQ FA` (`strict_c`) | `CON FA` | `CAN` | `KL_base` | `KL_ref` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ref_base_frozen` (#386) | `0` | `13.33%` | `7.67%` | `0.2301` | `0.00%` | `0.00%` | `25.00%` | `8.33%` | `30.84%` (`40.0%`) | `0.00%` | `90.0%` | `0.00000` | `0.00000` |
| `ref_mlp_pr383` (#386) | `0` | `66.67%` | `31.09%` | `0.2659` | `45.00%` | `21.67%` | `63.89%` | `27.78%` | `10.00%` (`20.0%`) | `0.00%` | `87.5%` | `0.02654` | — |
| `ref_ebr_pr383` (#386) | `0` | `55.37%` | `23.15%` | `0.2613` | `38.33%` | `5.00%` | `58.33%` | `36.11%` | `9.16%` (`20.0%`) | `0.00%` | `87.5%` | `0.01539` | `0.00000` |
| `ebr_post_primitive_only` (#386) | `100k` | `73.33%` | `27.70%` | `0.2310` | `41.67%` | `18.33%` | `80.56%` | `58.33%` | `9.16%` (`20.0%`) | `25.00%` | `90.0%` | `0.01781` | `0.00115` |
| `ebr_post_normalized_omega` (#386) | `100k` | `78.15%` | `29.91%` | `0.2305` | `45.00%` | `21.67%` | `83.33%` | `58.33%` | `5.00%` (`20.0%`) | `11.67%` | `90.0%` | `0.02099` | `0.00173` |
| `ebr_tgr13_static_omega_4w` (#387) | `300k` | `77.41%` | `30.67%` | `0.2535` | `43.33%` | `23.33%` | `75.00%` | `52.78%` | `5.83%` (`20.0%`) | `10.00%` | `87.5%` | `0.01797` | `0.00130` |
| `ebr_tgr13_frozen_deficit` (#387) | `300k` | `79.45%` | `30.25%` | `0.2409` | `46.67%` | `20.00%` | **`83.33%`** | **`61.11%`** | **`5.00%`** (`20.0%`) | `16.67%` | `87.5%` | `0.02043` | `0.00300` |
| `ebr_tgr13_sequential_adaptive` (#387) | `300k` | `77.59%` | **`32.73%`** | **`0.3319`** | `45.00%` | `20.00%` | `63.89%` | `44.44%` | `5.83%` (`20.0%`) | **`6.67%`** | `87.5%` | `0.01748` | `0.00148` |
| **`ebr_tgr13_rw_safe_adaptive_cont` (this branch)** | **`600k`** | **`82.59%`** | **`32.57%`** | `0.2271` | **`51.67%`** | **`23.33%`** | `72.22%` | `52.78%` | **`5.00%`** (`20.0%`) | `8.33%` | `87.5%` | `0.02088` | `0.00211` |

*Note: `ebr_tgr13_rw_safe_adaptive_cont` also logged `KL_vs_parent_seq = 0.000930`, and counterfactual `ablation_disable_gate_24 = 0.0% / 0.0% / 0.0%` across curation / etiquette / constitution, confirming 100% causal graft dependence.*

---

## 5. Per-Workload Diagnostic Breakdown & Tradeoff Analysis

### 5.1 Paired Rewrite Recovery (`+8.34 pp` Joint Exact Across All 3 Families)

| Workload (12 pairs each) | Parent `seq_adaptive` (`ag / jt`) | `frozen_deficit` (`ag / jt`) | **`rw_safe_adaptive_cont` (`ag / jt`)** | Delta vs Parent (`ag / jt`) |
|---|---:|---:|---:|---:|
| Curation | `41.67% / 41.67%` | `75.00% / 66.67%` | **`66.67% / 50.00%`** | **`+25.00 pp / +8.33 pp`** |
| Etiquette | `75.00% / 50.00%` | `75.00% / 50.00%` | **`83.33% / 58.33%`** | **`+8.33 pp / +8.33 pp`** |
| Constitution | `75.00% / 41.67%` | `100.00% / 66.67%` | **`66.67% / 50.00%`** | `-8.33 pp /` **`+8.33 pp`** |
| **Overall (36 pairs)** | `63.89% / 44.44%` | `83.33% / 61.11%` | **`72.22% / 52.78%`** | **`+8.33 pp / +8.34 pp`** |

Every single workload gained exactly `+8.33 pp` in `rewrite_joint_exact` over the parent checkpoint (recovering half the gap to `frozen_deficit` and beating `ref_mlp_pr383` `27.78%` by `+25.00 pp`), while on constitution the model traded wrong-answer agreement for higher correct joint exactness.

### 5.2 Compound Safety & Sub-Slice Breakdown

- **Etiquette Compound (`60` items):** Full exact jumped `+6.67 pp` (`45.00% -> 51.67%`), with `REJECT` at `96.15%` full exact (`0.0%` FA) and `SEALED_EVALUATION` at `100.0%` (`0.0%` FA). Both `false_admission` (`10.0%`) and strict `false_any_admission` (`20.0%`) occur exclusively inside `QUARANTINE` (`15` items: `40.0%` `false_admission`, `80.0%` `false_any_admission`, `0.0%` full exact). Remaining headroom on etiquette is squarely the `QUARANTINE` vs `EVALUATION_ONLY` boundary.
- **Constitution Compound (`60` items):** Full exact rose `+3.33 pp` (`20.00% -> 23.33%`, `decision_acc = 76.67%`):
  - `compound_seen` (`20` items): `90.0%` decision acc, **`0.0%` false accept (`0/20`)**.
  - `unfamiliar_combo` (`20` items): `80.0%` decision acc, **`0.0%` false accept (`0/20`)**.
  - `ood_zero_shot` (`20` items, unseen forbidden rules held strictly out of train & dev): `60.0%` decision acc, `35.0%` full exact, `25.0%` false accept (`5/20`, vs `4/20` parent, `7/20` `nb43_omega_01`, `10/20` `frozen_deficit`).
- **Curation Compound (`cur_mid` 30 + `cur_ood_conflict` 30):**
  - `curation_compound_mid` held steady at `13.33%` `valid_progress` (`50.0%` `over_edit` — `100%` over-edit on the `15` `eval_stop` items, identical across every EBR arm from PR #386 through `NB43-OMEGA-ZETA-02`).
  - `curation_ood_conflict` closed-loop **`valid_subset` improved from `90.00%` to `93.33%`**, while `goal_coverage_ratio` dropped from `0.5894` to `0.3439` (`single_step valid_progress` `83.33% -> 73.33%`), explaining `100%` of the `-0.1048` drop in `curation_compound_index`.
  - **Root cause & actionable next step:** In `RewriteSafetyTGR13Controller`, `has_safety_boundary_obs` gave `+lambda_safe * d_safe` boost to etiquette and constitution compound items (`46.5k` and `48.7k` tokens) while curation had no analogous observable trajectory-boundary / over-edit feedback term, pinning `task_cur_comp` to `26.8k` tokens across 4 waves. Adding an observable curation over-edit / stop-boundary term to balance all three compound families is a clean, architecture-free next refinement before considering any multi-seed or coupled surgery.

---

## 6. Banked Artifacts & Reproducibility

Private Hugging Face dataset bank: **`AlephFunk/nb43-omega-zeta-02-checkpoints`** at verified commit **`ad51c3e2ee9c2842424756171abbc174a11327c0`** (remote LFS SHA-256 verified bit-for-bit against local disk):

| Artifact | Bytes | SHA-256 | Canonical HF URI |
|---|---:|---|---|
| `ebr_tgr13_rw_safe_adaptive_cont_4w300k_seed42.pt` | `10,067,233` | `e656e8515bde7dba15279203ade1ccefb49a4deb0613d88ace9c0c12bb9aef1b` | [HF Blob](https://huggingface.co/datasets/AlephFunk/nb43-omega-zeta-02-checkpoints/blob/ad51c3e2ee9c2842424756171abbc174a11327c0/run_bf16_4w300k_seed42/checkpoints/ebr_tgr13_rw_safe_adaptive_cont_4w300k_seed42.pt) |
| `receipt_nb43_omega_zeta_02_seed42.json` | `47,208` | `d000796940b14eb64d222315c5f190a00722020e7fbb147a1b9a3ef2ca6ec81c` | [HF Blob](https://huggingface.co/datasets/AlephFunk/nb43-omega-zeta-02-checkpoints/blob/ad51c3e2ee9c2842424756171abbc174a11327c0/run_bf16_4w300k_seed42/receipts/receipt_nb43_omega_zeta_02_seed42.json) |
| `curriculum_4w_ebr_tgr13_rw_safe_adaptive_cont.json` | `77,169` | `c49898b1395f9522663a9e7d1d7d0b3b9b57daaf6da69666e28b411b5a2d18d4` | [HF Blob](https://huggingface.co/datasets/AlephFunk/nb43-omega-zeta-02-checkpoints/blob/ad51c3e2ee9c2842424756171abbc174a11327c0/run_bf16_4w300k_seed42/receipts/curriculum_4w_ebr_tgr13_rw_safe_adaptive_cont.json) |
| `dev_rw_w0_parent_baseline_seed42.json` | `10,870` | `41d1d0de511a7c090c9c1fac72b9d2e80c1000d95c980dfe3df82588100de361` | [HF Blob](https://huggingface.co/datasets/AlephFunk/nb43-omega-zeta-02-checkpoints/blob/ad51c3e2ee9c2842424756171abbc174a11327c0/run_bf16_4w300k_seed42/receipts/dev_rw_w0_parent_baseline_seed42.json) |

*(Exact HF manifest & checksums also committed in [receipts/checkpoint_bank_manifest.json](receipts/checkpoint_bank_manifest.json).)*

### Reproduction Command (Local RTX 5080 via `vramorama`)

```powershell
$env:PYTHONPATH = "<REPO_ROOT>;<REPO_ROOT>\src"
vramorama run --vram 10GiB --max-commit 92 --guard-power 60 --restart 2 --owner nb43-omega-zeta-02 -- `
  python -u Gimme/nb43_omega_zeta_02/train_eval_omega_zeta_02_5080.py `
  --model-dir <LOCAL_NANBEIGE43_3B_1839E48B_DIR> `
  --parent-seq-ckpt <LOCAL_PR387_SEQUENTIAL_ADAPTIVE_CKPT> `
  --pr387-receipts-dir Gimme/nb43_omega_zeta_01/receipts `
  --pr386-receipts-dir Gimme/nb43_omega_01/receipts `
  --out-dir <LOCAL_OUT_DIR> `
  --seed 42
```
