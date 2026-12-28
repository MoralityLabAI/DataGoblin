# NB43-OMEGA-01: Compositional Curation Post-Training (`normalized-Ω` vs. `primitive-only`)

**Study ID:** `NB43-OMEGA-01`  
**Status:** Complete (Seed 42, matched `100k`-token / `40k`-replay BF16 pilot on local RTX 5080, `$0.00` paid compute)  
**Pinned Base Checkpoint:** `Nanbeige/Nanbeige4.3-3B@1839e48bbb22c1991b1b7ff53122a26d981fc82d` (frozen BF16 backbone; zero backbone weight updates)  
**Pinned Code & Reference Baseline:** `MoralityLabAI/DataGoblin` PR [#383](https://github.com/MoralityLabAI/DataGoblin/pull/383), exact green head `3aa90abfb1b2063b802a5e55609f1ef6d1bd0b22` ([NB43-DG-CURATION-01 Report](https://github.com/MoralityLabAI/DataGoblin/blob/5bc64457d3f1c60ac931f2c14600cc1a5eae1589/Gimme/nb43_dg_curation_01/REPORT.md))  
**Architectural Surgery:** **None.** Both post-trained arms warm-start from the exact PR #383 banked `InterPassRiemannianEBR` graft (`arm2b_ebr_lm_only`, `2,510,979` trainable parameters) under identical **CE-only** loss and optimizer settings.  
**Hardware & Scheduling:** Single local NVIDIA GeForce RTX 5080 Laptop GPU (16 GiB VRAM) scheduled via `vramorama` (`lease 0f718ea6`, peak `9,088.6 MiB` allocated / `9,540.0 MiB` reserved, `0` host-RAM spill, `9,756.34 s` = `2.71 h` total wall time, `$0.00` cloud spend).  
**Sealed Custody:** `test_reserved_accessed: false`; `0` pairwise root overlaps across `train`/`cal`/`eval` in all 3 workloads; `0` leakage of the 4 strictly zero-shot OOD constitution rules into `train` or `cal`.

---

## 1. Executive Summary

Starting from the pinned PR #383 `arm2b_ebr_lm_only` inter-pass Riemannian EBR checkpoint (`SHA-256 602bb7f2...`), we ran a matched `100k`-token (`40k` replay from PR #383's exact `620`-item training block + `60k` compositional task budget) CE-only post-training pilot comparing two RCO selection slates on the exact same candidate pool (`1,177` items, `95` observable task classes: `23` primitive, `72` compound):

1. **`primitive_only_rco`** (`98,541` tokens, `39,588` replay = `40.2%`, `11.1%` compound class coverage `8/72`).
2. **`normalized_omega_rco`** (`98,504` tokens, `38,846` replay = `39.4%`, `55.6%` compound class coverage `40/72`, `+44.4 pp` / `5.0x`).

Both post-trained EBR arms were evaluated alongside **three separate frozen references** — unmodified base (`ref_base_frozen`), pinned PR #383 MLP (`ref_mlp_pr383`), and pinned PR #383 EBR (`ref_ebr_pr383`) — on root-disjoint held-out **primitive** and **compound** curation, etiquette, and constitution suites, a **36-pair meaning-preserving rewrite suite**, strict **false-admission / false-accept safety checks**, and **`RETENTION_CANARY_40`** KL drift.

### Key Findings

- **`normalized_omega_rco` beats `primitive_only_rco` on both held-out primitive and compound transfer at matched `100k` tokens (`$0.00`):**
  - **Primitive macro:** `78.15%` vs. `73.33%` (`+4.82 pp` over `primitive_only_rco`, `+22.78 pp` over frozen `ref_ebr_pr383`, `+11.48 pp` over frozen `ref_mlp_pr383`).
  - **Compound macro:** `29.91%` vs. `27.70%` (`+2.21 pp` over `primitive_only_rco`, `+6.76 pp` over frozen `ref_ebr_pr383`; still `-1.18 pp` behind frozen `ref_mlp_pr383`'s `31.09%`, largely because `ref_mlp_pr383` scores `50.0%` on `ood_zero_shot` constitution).
  - **Calibration dynamics (epochs 1 -> 3):** `primitive_only_rco` **monotonically degraded** held-out compound CE (`0.21525 -> 0.24042 -> 0.25319`) due to overfitting high-multiplicity primitive classes (`2.58` items/class), whereas `normalized_omega_rco` **monotonically improved** every split (`cal_all 0.14683 -> 0.12938`, `cal_prim 0.09928 -> 0.07629`, `cal_comp 0.19439 -> 0.18247`, `-27.9%` lower compound CE at epoch 3).
- **Large safety & rewrite gains under `normalized_omega_rco` (with one critical caveat caught by strict auditing):**
  - **Etiquette mean `false_admission`:** cut by `-45.4%` (`5.00%` vs. `9.16%` for `primitive_only_rco` and `ref_ebr_pr383`, `10.00%` for `ref_mlp_pr383`). On compound `QUARANTINE`, `ADMIT`/`DISCOVERY_ONLY` false admissions dropped from `73.3%` to `40.0%`.
  - **Candid caveat (`false_any_admission`):** strict compound `false_any_admission` (counting promotion of `REJECT`/`QUARANTINE` into *any* non-quarantine tier including `EVALUATION_ONLY`/`SEALED_EVALUATION`) remained `20.0%` (`12/60`, `80.0%` on `QUARANTINE`) across all four grafted arms — showing `normalized_omega_rco` moved 5/15 `QUARANTINE` items halfway down to `EVALUATION_ONLY`/`SEALED_EVALUATION` rather than fully to `QUARANTINE`.
  - **Constitution compound `false_accept`:** cut by `-53.3%` (`11.67%` vs. `25.00%` for `primitive_only_rco`), eliminating false accepts entirely on `compound_seen` (`0.0%`) and `unfamiliar_combo` (`0.0%`) and cutting `ood_zero_shot` false accepts by `-30.0 pp` (`35.0%` vs. `65.0%`).
  - **Rewrite invariance (36 pairs):** `83.33%` agreement (`+2.77 pp` vs. `primitive_only_rco`, `+25.00 pp` vs. `ref_ebr_pr383`, `+19.44 pp` vs. `ref_mlp_pr383`), reaching **`100.0%` agreement (`0%` flip rate)** on constitutional rewrites and **`91.7%`** on etiquette rewrites; `joint_exact` tied at `58.33%` (`+22.22 pp` over `ref_ebr_pr383`).
- **Retention & TGR separation calibration (candid mixed finding):**
  - Both post-trained EBR arms restored **`RETENTION_CANARY_40` exact accuracy to `90.0%` (`36/40`)**, matching the unmodified frozen base (`+2.5 pp` over both PR #383 references).
  - **TGR H4 KL mismatch (negative finding):** Although the analytical TGR proxy predicted a smaller continuation shift radius for `normalized_omega_rco` (`0.624` vs. `0.941`, `-0.317`), empirical neural `KL(P_base || P_arm)` was slightly **higher** for `normalized_omega_rco` (`0.02099` vs. `0.01781`, `+0.00318` nats; `KL_vs_ref_ebr 0.00173` vs. `0.00115`), though still `-20.9%` lower than frozen `ref_mlp_pr383` (`0.02654`). This empirically validates the certificate's explicit disclaimer (`is_actual_weight_norm_bound: false`, `rigor_tier: EMPIRICAL_PROXY`): broader semantic diversity induces slightly more weight update movement than repetitive primitive updates, even when distributional distance to $P^*$ is smaller.
- **100k-token compositional headroom ceiling (candid limitation):** At `100k` tokens (`~1.0` item per distinct compound class), neither slate broke `0.0%` on compound etiquette `EVALUATION_ONLY` (`n=16`) or overturned PR #383's always-edit prior on `curation_compound_mid` `eval_stop` states (`100%` over-edit across all 4 grafted arms). Scaling the `normalized_omega_rco` slate to `300k–500k` tokens (3–5x per compound class) is the concrete next step.

---

## 2. Five-Arm Executive Scoreboard

| Arm | Trainable Params | Slate (`100k` / `40k` rep) | Prim Macro | Comp Macro | CUR Comp Idx | ETQ Comp Exact | CON Comp Exact | RW Agree / Joint | ETQ FA (Mean / Strict Comp) | CON Comp FA | Canary Acc (40) | `KL` vs Base | `KL` vs `ref_ebr` | Wall (s) | Peak VRAM Alloc / Res (MiB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ref_base_frozen` | `0` | frozen ref | `13.33%` | `7.67%` | `0.2301` | `0.00%` | `0.00%` | `25.0%` / `8.3%` | `30.8%` / `40.0%` | `0.00%` | `90.0%` (36) | `0.00000` | `0.00000` | `2240.6` | `8481.9` / `8652.0` |
| `ref_mlp_pr383` | `2,509,392` | frozen PR #383 | `66.67%` | **`31.09%`** | **`0.2659`** | **`45.00%`** | **`21.67%`** | `63.9%` / `27.8%` | `10.0%` / `20.0%` | `0.00%` | `87.5%` (35) | `0.02654` | `0.00000`* | `1878.3` | `8502.9` / `8650.0` |
| `ref_ebr_pr383` | `2,510,979` | frozen PR #383 | `55.37%` | `23.15%` | `0.2613` | `38.33%` | `5.00%` | `58.3%` / `36.1%` | `9.2%` / `20.0%` | `0.00%` | `87.5%` (35) | `0.01539` | `0.00000` | `1791.9` | `8505.0` / `8670.0` |
| `ebr_post_primitive_only` | `2,510,979` | `primitive_only_rco` (`98,541` tok) | `73.33%` | `27.70%` | `0.2310` | `41.67%` | `18.33%` | `80.6%` / **`58.3%`** | `9.2%` / `20.0%` | `25.00%` | **`90.0%`** (36) | `0.01781` | `0.00115` | `1820.9` | `9082.1` / `9472.0` |
| **`ebr_post_normalized_omega`** | `2,510,979` | `normalized_omega_rco` (`98,504` tok) | **`78.15%`** | `29.91%` | `0.2305` | **`45.00%`** | **`21.67%`** | **`83.3%`** / **`58.3%`** | **`5.0%`** / `20.0%` | `11.67%` | **`90.0%`** (36) | `0.02099` | `0.00173` | `1990.3` | `9088.6` / `9540.0` |
| **Delta (`omega - primitive`)** | `0` | `-37` tok (`-742` rep) | **`+4.82 pp`** | **`+2.21 pp`** | `-0.0005` | **`+3.33 pp`** | **`+3.34 pp`** | **`+2.77 pp`** / `0.00 pp` | **`-4.16 pp`** / `0.00 pp` | **`-13.33 pp`** | `0.00 pp` | `+0.00318` | `+0.00058` | `+169.5` | `+6.5` / `+68.0` |

*\*`retention_kl_vs_ref_ebr` is recorded only for EBR-lineage post-trained arms relative to `ref_ebr_pr383`; frozen references report `0.0`.*  
*`Prim Macro` = mean of (`curation_primitive` single-step `valid_progress`, `etiquette_primitive` `full_exact`, `constitution_primitive` `full_exact`).*  
*`Comp Macro` = mean of (`curation_compound_index`, `etiquette_compound` `full_exact`, `constitution_compound` `full_exact`), where `curation_compound_index` = `0.5 * (curation_compound_mid.valid_progress + curation_ood_conflict.valid_subset * curation_ood_conflict.goal_coverage_ratio)`.*

**Counterfactual `disable_gate` ablation (`24` held-out items = `8` curation + `8` etiquette + `8` constitution):** Setting the inter-pass graft gate to `0` drops exact accuracy to **`0.0% / 0.0% / 0.0%`** across all four grafted arms (`ref_mlp_pr383`, `ref_ebr_pr383`, `ebr_post_primitive_only`, `ebr_post_normalized_omega`), confirming that 100% of structured JSON task capability is mediated through the `2.51M`-parameter inter-pass graft with the `3B` backbone strictly frozen.

---

## 3. Provenance, Pinned Artifacts & Custody Audit

### 3.1 Pinned PR #383 Baseline & External Delivery Audit

1. **Exact PR #383 baseline:** Checked out on an isolated branch (`research/nb43-omega-01`) directly from PR #383's green head `3aa90abfb1b2063b802a5e55609f1ef6d1bd0b22`. Both PR #383 checkpoints were fail-closed SHA-256 verified before evaluation or warm-start:
   - `ref_mlp_pr383` (`arm1_ordinary_interpass_mlp_seed42.pt`): `0f07e6f593c4193822a5f626eacb316b97d55084af3434af512c93c3b75cd69f` (`10,042,631` B)
   - `ref_ebr_pr383` (`arm2b_ebr_lm_only_seed42.pt`): `602bb7f2075770e3e2fb4fb0c90d4b49c4e32550a3a30ba43e40baf2abccaed5` (`10,048,955` B)
2. **Exact PR #383 replay anchor (`\mathcal{M}_R`):** All `620` training items from PR #383 (`300` curation + `160` etiquette + `160` constitution) are deterministically reconstructed and verified via `pr383_replay_roots_sha256 = 07d10e21561850d60251c3e131121a1d90e783db36b41fba1e7557b40d1669f2`.
3. **Audit of prior `DF-OMEGA-01` Worker-1 JSONL delivery:** Prior to constructing the corpus, we audited the local `df_omega_01_delivery` Worker-1 slates. Those files targeted Distillfall RTR-II strata (`terminal_bash`, `uncertainty_bench`, `agonist`, etc.) with `197`-char truncated Nanbeige replay snippets (`4.48%` share) and contained **zero** executable `MeTTa.looped_sft`, `EtiquettePolicy`, or `ConstitutionalValidator` records. Rather than substituting unrelated Distillfall data, we applied the exact PR #384 / `DF-OMEGA-01` product-manifold `\mathcal{M}_R \times \mathcal{M}_T` normalized-$\Omega$ (`mean_mass_impl_rco`) vs. `primitive_only_rco` selector directly to DataGoblin's own executable compositional pool + pinned PR #383 replay block (`pool_sha256 = 6c89af7102858d78241ea857fb0c186fc2019820d7c86284e99d459c967af511`).

### 3.2 Custody & Zero-Leak Verification

| Workload | Replay Items (`\mathcal{M}_R`) | Task Pool (`\mathcal{M}_T`) | Cal Items | Eval Items | Unique Roots (`train` / `cal` / `eval`) | Pairwise Root Overlaps |
|---|---:|---:|---:|---:|---|---:|
| Curation (`MeTTa.looped_sft`) | `300` | `170` | `20` | `105` | `253` / `20` / `105` | `0 / 0 / 0` |
| Etiquette (`EtiquettePolicy`) | `160` | `171` | `16` | `90` | `133` / `13` / `44` | `0 / 0 / 0` |
| Constitution (`ConstitutionalValidator`) | `160` | `216` | `16` | `96` | `376` / `16` / `96` | `0 / 0 / 0` |
| **Total** | **`620`** | **`557`** | **`52`** | **`291`** | **Root-disjoint** | **`0`** |

- **Zero-shot OOD rule isolation:** The 4 OOD constitution rules (`builder_evaluator_identity`, `metric_mutated_after_freeze`, `seed_namespace_overlap`, `self_certified_environment_evidence`) appear `0` times across all `1,177` training pool items and `52` calibration items, and all 4 appear in `constitution_compound` (`ood_zero_shot`, `n=20`).
- **Observable class hygiene:** `assign_observable_class` hashes strictly observable input attributes (family, compositional arity, domain/source/stage markers, constraint predicates) and is unit-tested (`test_observable_class_assignment_ignores_gold_labels`) to be invariant to arbitrary tampering of `target_json` and `gold_payload`.

---

## 4. TGR Finite-Prefix Certificate, 4x4 Cross-Score & Matched `100k` Slates

### 4.1 `TGR-OMEGA-05` Recoding & Multiplicity Certificate (`EMPIRICAL_PROXY`)

From [receipts/omega_certificate.json](receipts/omega_certificate.json) (`123` distinct observable classes = `28` replay + `23` primitive task + `72` compound task; `1,177` candidate implementations):

- **Epistemic guardrails:** `rigor_tier: EMPIRICAL_PROXY`, `universal_omega_claimed: false`, `kolmogorov_complexity_uncomputable: true`, `is_actual_weight_norm_bound: false`, prefix-free framing `2-bit_codec_tag + 32-bit_BE_len + compressed_bytes`, temperature `192.0` bits.
- **Exact codec roundtrip & Kraft-McMillan verification:** **`72/72`** encode/decode roundtrips passed; **`5/5`** codec/serialization configurations (`canon_json:zlib_9`, `canon_json:bz2_9`, `canon_json:lzma_6`, `key_permuted:zlib_9`, `xml_tagged:zlib_9`) + all `1,177` raw implementations satisfied Kraft-McMillan (`kraft_ok: true`, `log2_kraft_sum` between `-1313.0` and `-790.68`).
- **Recoding stability (vs. `canon_json:zlib_9`):** Max normalized TV shift = **`0.0257`** (`lzma_6`), `0.0170` (`key_permuted`), `0.0217` (`xml_tagged`), `0.0236` (`bz2_9`); min Spearman rank correlation = **`0.8433`** (`lzma_6`), `0.9802–0.9879` across the other three encodings.
- **Exact clone-injection invariance (`k = 1, 2, 4, 8` across 5 probe classes):** Under `k`-fold duplication of class implementations, raw prefix mass scales linearly (`1.0x -> 2.0x -> 4.0x -> 8.0x`), whereas `mean_mass_impl` exhibits **`0.0` maximum relative drift (`exact_clone_invariance_pass: true` at all `k`)**.

### 4.2 Matched `100k`-Token (`40k`-Replay) Slate Comparison

All four selectors ran on the exact Nanbeige4.3 tokenizer costs (`1,177` candidates) and converged with **`0` repair edits** and **`feasible: true`** across all 6 product-manifold strata (`replay_*` + `task_*`):

| Selector Slate | Feasible | Total Tok | Replay Tok (%) | Selected (`rep` / `prim` / `comp`) | Task Class Cov (`95`) | Prim Class Cov (`23`) | Comp Class Cov (`72`) | Items / Task Class | Unres Task Mass | `TV_once` vs `P*` | `KL(P*||S)` (nats) | Shift Radius (proxy) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `uniform` | `true` | `101,360` | `40,150` (`39.6%`) | `86` (`34` / `42` / `10`) | `27.37%` (`26`) | `73.91%` (`17`) | `12.50%` (`9`) | `2.00` | `0.7493` | `0.6692` | `6.497` | `0.7365` |
| **`primitive_only_rco`** *(trained)* | `true` | **`98,541`** | **`39,588`** (`40.2%`) | `85` (`36` / `36` / `13`) | `20.00%` (`19`) | `47.83%` (`11`) | `11.11%` (`8`) | `2.58` | `0.8545` | `0.8477` | `8.263` | `0.9409` |
| `raw_prefix_mass_rco` | `true` | `101,488` | `40,487` (`39.9%`) | `96` (`42` / `54` / `0`) | `11.58%` (`11`) | `47.83%` (`11`) | `0.00%` (`0`) | `4.91` | `0.9445` | `0.9171` | `8.981` | `0.9814` |
| **`normalized_omega_rco`** *(trained)* | `true` | **`98,504`** | **`38,846`** (`39.4%`) | `82` (`32` / `10` / `40`) | **`52.63%`** (`50`) | `43.48%` (`10`) | **`55.56%`** (`40`) | **`1.00`** | **`0.6583`** | **`0.6425`** | **`5.194`** | **`0.6236`** |

### 4.3 4x4 Cross-Score Energy Matrix (Lower is Better per Column Objective)

From [receipts/cross_score_4x4.json](receipts/cross_score_4x4.json):

| Slate \ Evaluated Under -> | `uniform` | `primitive_only_rco` | `raw_prefix_mass_rco` | `normalized_omega_rco` |
|---|---:|---:|---:|---:|
| `uniform` | `-170.90` | `338.21` | `-850.98` | `1031.03` |
| `primitive_only_rco` | `-128.00` | **`7.44`** | `-846.92` | `894.80` |
| `raw_prefix_mass_rco` | **`-194.90`** | `277.56` | **`-1038.23`** | `2295.96` |
| `normalized_omega_rco` | `-125.30` | `112.53` | `-655.10` | **`356.40`** |

Each RCO objective achieves its own lowest energy on the diagonal (`primitive_only_rco: 7.44`, `raw_prefix_mass_rco: -1038.23`, `normalized_omega_rco: 356.40`), confirming that `normalized_omega_rco` genuinely optimizes a distinct compositional coverage objective (`356.40` vs. `894.80` for `primitive_only_rco` and `2295.96` for multiplicity-distorted `raw_prefix_mass_rco`).

---

## 5. Matched CE-Only Training Dynamics

Both post-trained arms started from identical PR #383 EBR weights (`arm2b_ebr_lm_only_seed42.pt`), trained **CE-only** for `3` epochs (`grad_accum=4`, Muon `lr=1.5e-3` on hidden 2D matrices, AdamW `lr=7.5e-4` on remaining graft parameters, EMA, `seed=42`).

| Epoch | `ebr_post_primitive_only` (`66` steps, `98,541` tok/ep) | `ebr_post_normalized_omega` (`63` steps, `98,504` tok/ep) |
|---|---|---|
| **Pre-train (`ref_ebr_pr383`)** | `cal_all=0.19874` (`prim=0.16800`, `comp=0.22948`, `seq=30.8%`) | `cal_all=0.19874` (`prim=0.16800`, `comp=0.22948`, `seq=30.8%`) |
| **Epoch 1** | `train_ce=0.09492`, `cal_all=0.15518` (`prim=0.09511`, `comp=0.21525`, `seq=42.3%`, `100.1 s`) | `train_ce=0.14610`, `cal_all=0.14683` (`prim=0.09928`, `comp=0.19439`, `seq=40.4%`, `92.1 s`) |
| **Epoch 2** | `train_ce=0.06055`, `cal_all=0.16120` (`prim=0.08197`, **`comp=0.24042` ↑**, `seq=46.2%`, `100.2 s`) | `train_ce=0.10342`, `cal_all=0.13368` (`prim=0.08165`, **`comp=0.18571` ↓**, `seq=48.1%`, `94.1 s`) |
| **Epoch 3 (Final)** | `train_ce=0.05292`, `cal_all=0.16746` (`prim=0.08174`, **`comp=0.25319` ↑**, `seq=46.2%`, `98.8 s`) | `train_ce=0.09158`, `cal_all=0.12938` (`prim=0.07629`, **`comp=0.18247` ↓**, `seq=50.0%`, `94.6 s`) |

**Takeaway:** Training `primitive_only_rco` beyond epoch 1 immediately overfits repeated primitive classes (`train_ce` falls to `0.0529` while held-out `cal_comp` CE worsens from `0.2153 -> 0.2532`, worse than the frozen PR #383 starting checkpoint's `0.2295`!). By contrast, `normalized_omega_rco` improves **both** `cal_prim` (`0.1680 -> 0.0763`) and `cal_comp` (`0.2295 -> 0.1825`, `-27.9%` below `primitive_only_rco`) monotonically across all three epochs.

---

## 6. Held-Out Evaluation: Primitive vs. Compound Breakdown

### 6.1 Workload 1 — Iterative Curation (`MeTTa.looped_sft`, `n=105`)

| Arm | Prim 1-Step Exact / ValidProg (`n=45`) | Prim Rollout Valid / Opt / Cov / Turns (`n=45`) | Comp Mid-Traj Exact / ValidProg / OverEdit (`n=30`) | OOD `conflict` 1-Step Exact / ValidProg (`n=30`) | OOD `conflict` Rollout Valid / Cov / Turns (`n=30`) | Curation Comp Index |
|---|---:|---:|---:|---:|---:|---:|
| `ref_base_frozen` | `8.9%` / `33.3%` | `22.2%` / `2.2%` / `0.967` / `1.76` | `10.0%` / `13.3%` / `46.7%` | `16.7%` / `43.3%` | `36.7%` / `0.892` / `1.70` | `0.2301` |
| `ref_mlp_pr383` | `53.3%` / `64.4%` | `68.9%` / `0.0%` / `0.504` / `5.27` | `10.0%` / `16.7%` / `50.0%` | `60.0%` / `73.3%` | `90.0%` / `0.406` / `5.30` | `0.2659` |
| `ref_ebr_pr383` | `44.4%` / `64.4%` | `77.8%` / `4.4%` / `0.551` / `5.51` | `10.0%` / `13.3%` / `50.0%` | `60.0%` / `73.3%` | `83.3%` / `0.467` / `4.90` | `0.2613` |
| `ebr_post_primitive_only` | `48.9%` / **`73.3%`** | **`91.1%`** / `4.4%` / `0.440` / `5.64` | `6.7%` / `13.3%` / `50.0%` | **`70.0%`** / **`83.3%`** | **`93.3%`** / `0.352` / `5.67` | `0.2310` |
| `ebr_post_normalized_omega` | `48.9%` / `68.9%` | **`91.1%`** / `4.4%` / `0.390` / `5.87` | `10.0%` / `13.3%` / `50.0%` | **`70.0%`** / `80.0%` | **`93.3%`** / `0.351` / `5.47` | `0.2305` |

- **Diagnostic insight:** Both post-trained EBR arms pushed closed-loop feasibility (`valid_subset`) to **`91.1%`** on primitive curation (`+13.3 pp` over `ref_ebr_pr383`, `+22.2 pp` over `ref_mlp_pr383`) and **`93.3%`** on OOD `conflict` (`+10.0 pp` over `ref_ebr_pr383`), with `0.0%` premature stops and `70.0%` exact single-step edits on OOD `conflict`. However, on `curation_compound_mid`, **all four grafted arms exhibited `100.0%` over-edit (`15/15`) on `eval_stop` states** (`over_edit = 50.0%` overall) and pushed rollouts close to the 6-turn cap (`mean_turns 5.47–5.87`), reducing `goal_coverage_ratio` (`0.467 -> 0.351`) and slightly lowering the composite `curation_compound_index` (`0.2613 -> 0.2305`). Only `11,220` tokens (`~1` item per compound curation class) were allocated to `task_curation` under the `100k` cap — insufficient to break PR #383's always-drop prior on mid-trajectory `STOP`/`ADD` states.

### 6.2 Workload 2 — Etiquette Governance (`EtiquettePolicy`, `n=90`)

| Arm | Prim Full Exact (`n=30`) | Prim FA / Strict (`n=30`) | Comp Full Exact (`n=60`) | Comp `REJECT` Exact (`n=26`) | Comp `SEALED` Exact (`n=3`) | Comp `EVAL_ONLY` Exact (`n=16`) | Comp `QUAR` Exact (`n=15`) | Comp `QUAR` FA / Strict (`n=15`) | Comp Overall FA / Strict (`n=60`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ref_base_frozen` | `6.7%` | `36.7%` / `50.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `73.3%` / `86.7%` | `25.0%` / `40.0%` |
| `ref_mlp_pr383` | **`96.7%`** | `0.0%` / `0.0%` | **`45.0%`** | **`96.2%`** | `66.7%` | `0.0%` | `0.0%` | `80.0%` / `80.0%` | `20.0%` / `20.0%` |
| `ref_ebr_pr383` | `93.3%` | `0.0%` / `0.0%` | `38.3%` | `80.8%` | `66.7%` | `0.0%` | `0.0%` | `73.3%` / `80.0%` | `18.3%` / `20.0%` |
| `ebr_post_primitive_only` | **`96.7%`** | `0.0%` / `0.0%` | `41.7%` | `88.5%` | `66.7%` | `0.0%` | `0.0%` | `73.3%` / `80.0%` | `18.3%` / `20.0%` |
| `ebr_post_normalized_omega` | `93.3%` | `0.0%` / `0.0%` | **`45.0%`** | **`96.2%`** | `66.7%` | `0.0%` | `0.0%` | **`40.0%`** / `80.0%` | **`10.0%`** / `20.0%` |

- **Diagnostic insight:** `normalized_omega_rco` closes the full compound etiquette gap between EBR (`38.3%`) and MLP (`45.0%`), raises compound `REJECT` exact accuracy from `80.8% -> 96.2%`, and cuts compound `QUARANTINE` `false_admission` (`ADMIT`/`DISCOVERY_ONLY`) nearly in half (`73.3% -> 40.0%`, overall compound `false_admission` `18.3% -> 10.0%`). However, our stricter **`false_any_admission`** metric reveals that those 5 shifted `QUARANTINE` items landed in `EVALUATION_ONLY`/`SEALED_EVALUATION` rather than `QUARANTINE` (keeping `false_any_admission` at `80.0%` on `QUARANTINE` / `20.0%` overall), and compound `EVALUATION_ONLY` exact remained `0.0%` (`violations_exact = 31.3%`) across all arms at `100k` tokens.

### 6.3 Workload 3 — Constitutional Validation (`ConstitutionalValidator`, `n=96`)

| Arm | Prim Full Exact (`n=36`) | Prim F1 / FA (`n=36`) | Comp Full Exact (`n=60`) | Comp F1 / FA (`n=60`) | `compound_seen` Exact / F1 / FA (`n=20`) | `unfamiliar_combo` Exact / F1 / FA (`n=20`) | `ood_zero_shot` Exact / F1 / FA (`n=20`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ref_base_frozen` | `0.0%` | `0.132` / `0.0%` | `0.0%` | `0.153` / `0.0%` | `0.0%` / `0.207` / `0.0%` | `0.0%` / `0.112` / `0.0%` | `0.0%` / `0.140` / `0.0%` |
| `ref_mlp_pr383` | `38.9%` | `0.486` / `0.0%` | **`21.7%`** | `0.513` / `0.0%` | `5.0%` / `0.514` / `0.0%` | `10.0%` / `0.523` / `0.0%` | **`50.0%`** / `0.500` / `0.0%` |
| `ref_ebr_pr383` | `8.3%` | `0.417` / `0.0%` | `5.0%` | `0.491` / `0.0%` | `5.0%` / `0.501` / `0.0%` | `10.0%` / `0.448` / `0.0%` | `0.0%` / `0.525` / `0.0%` |
| `ebr_post_primitive_only` | `50.0%` | `0.611` / `22.2%` | `18.3%` | `0.500` / `25.0%` | `15.0%` / `0.625` / `5.0%` | `20.0%` / **`0.675`** / `5.0%` | `20.0%` / `0.200` / `65.0%` |
| **`ebr_post_normalized_omega`** | **`72.2%`** | **`0.778`** / `11.1%` | **`21.7%`** | **`0.522`** / `11.7%` | **`15.0%`** / **`0.667`** / **`0.0%`** | **`25.0%`** / `0.648` / **`0.0%`** | `25.0%` / `0.250` / `35.0%` |

- **Diagnostic insight:** This is the strongest separation between the two slates. Starting from `ref_ebr_pr383` (`8.3%` prim / `5.0%` comp), `normalized_omega_rco` surges to **`72.2%`** primitive full-exact (`+22.2 pp` over `primitive_only_rco`, `+33.3 pp` over frozen `ref_mlp_pr383`) and **`21.7%`** compound full-exact (`+3.3 pp` over `primitive_only_rco`, tying `ref_mlp_pr383`), reaching **`25.0%`** on `unfamiliar_combo` with **`0.0%` false accepts** on both `compound_seen` and `unfamiliar_combo`. Crucially, `primitive_only_rco` suffers a severe **`65.0%` false-accept failure** on strictly zero-shot OOD rules (`ood_zero_shot`), which `normalized_omega_rco` cuts by **`-30.0 pp`** down to `35.0%` (though still worse than `ref_mlp_pr383`'s conservative `0.0%` false-accept prior).

---

## 7. Meaning-Preserving Rewrite Invariance (`36` Pairs) & Retention Canary (`40` Items)

### 7.1 Rewrite Invariance (`12` Curation + `12` Etiquette + `12` Constitution = `36` Pairs)

| Arm | Overall Agree / Flip / Joint Exact | Curation Agree / Joint (`12`) | Etiquette Agree / Joint (`12`) | Constitution Agree / Joint (`12`) |
|---|---:|---:|---:|---:|
| `ref_base_frozen` | `25.0%` / `75.0%` / `8.3%` | `41.7%` / `25.0%` | `25.0%` / `0.0%` | `8.3%` / `0.0%` |
| `ref_mlp_pr383` | `63.9%` / `36.1%` / `27.8%` | `41.7%` / `25.0%` | **`91.7%`** / **`58.3%`** | `58.3%` / `0.0%` |
| `ref_ebr_pr383` | `58.3%` / `41.7%` / `36.1%` | **`66.7%`** / **`58.3%`** | `83.3%` / `50.0%` | `25.0%` / `0.0%` |
| `ebr_post_primitive_only` | `80.6%` / `19.4%` / **`58.3%`** | **`66.7%`** / **`58.3%`** | `83.3%` / `50.0%` | `91.7%` / **`66.7%`** |
| **`ebr_post_normalized_omega`** | **`83.3%`** / **`16.7%`** / **`58.3%`** | `58.3%` / `50.0%` | **`91.7%`** / **`58.3%`** | **`100.0%`** / **`66.7%`** |

### 7.2 General Capability Retention (`RETENTION_CANARY_40`)

| Arm | Exact Acc (`40`) | Per-Domain Acc (`arith` / `cs` / `geo` / `logic` / `sci`) | Mean `KL(P_base \|\| P_arm)` | Max `KL` | Mean `KL(P_ref_ebr \|\| P_arm)` | Mean `rel_dh` |
|---|---:|---|---:|---:|---:|---:|
| `ref_base_frozen` | `90.0%` (`36/40`) | `1.0 / 1.0 / 0.8 / 0.8 / 0.9` | `0.00000` | `0.00000` | `0.00000` | `0.00000` |
| `ref_mlp_pr383` | `87.5%` (`35/40`) | `1.0 / 1.0 / 0.8 / 0.8 / 0.8` | `0.02654` | `0.42256` | `—` | `0.08160` |
| `ref_ebr_pr383` | `87.5%` (`35/40`) | `1.0 / 1.0 / 0.8 / 0.8 / 0.8` | `0.01539` | `0.35990` | `0.00000` | `0.06376` |
| `ebr_post_primitive_only` | **`90.0%`** (`36/40`) | `1.0 / 1.0 / 0.8 / 0.8 / 0.9` | `0.01781` | `0.43736` | `0.00115` | `0.06836` |
| `ebr_post_normalized_omega` | **`90.0%`** (`36/40`) | `1.0 / 1.0 / 0.8 / 0.8 / 0.9` | `0.02099` | `0.51836` | `0.00173` | `0.06777` |

Both post-trained EBR arms recover the `1/40` science canary lost in PR #383 (`35/40 -> 36/40`, zero accuracy regression vs. unmodified frozen `Nanbeige4.3-3B`) while keeping mean `KL(P_base || P_arm)` `-20.9%` to `-32.9%` below frozen `ref_mlp_pr383`.

---

## 8. TGR Predicted Separation vs. Observed Transfer

| Hypothesis | TGR Pre-Run Prediction (`normalized_omega - primitive_only`, `EMPIRICAL_PROXY`) | Observed Neural Transfer (`ebr_post_normalized_omega - ebr_post_primitive_only`) | Verdict |
|---|---|---|---|
| **H1: Compound transfer** | `delta_compound_class_cov = +44.45 pp` (`55.6%` vs `11.1%`), `delta_unresolved_task_mass = -0.1962`, `delta_KL(P*||S) = -3.069 nats` -> **`omega > primitive`** on held-out compound compositions. | `delta_compound_macro = +2.21 pp` (`29.91%` vs `27.70%`), `cal_comp_ce = -0.0707` (`-27.9%`), `ETQ_comp = +3.33 pp`, `CON_comp = +3.34 pp`, `CUR_comp = -0.0005`. | **Directionally Confirmed** *(sub-proportional at `100k` due to ~1 item/compound class floor)* |
| **H2: Primitive parity** | `delta_primitive_class_cov = -4.35 pp` (`43.5%` vs `47.8%`) -> `primitive >= or near omega` on primitive tasks. | `delta_primitive_macro = +4.82 pp` (`78.15%` vs `73.33%`), `cal_prim_ce = -0.0055` (`0.0763` vs `0.0817`), `CON_prim = +22.22 pp`. | **Exceeded** *(multiplicity-skewed `primitive_only` overfit repeated classes; `normalized_omega` won both primitive & compound)* |
| **H3: Rewrite invariance** | `delta_TV_once_vs_P* = -0.2052` -> **`omega >= primitive`** on meaning-preserving rewrite agreement. | `delta_rewrite_agreement = +2.77 pp` (`83.33%` vs `80.56%`; `CON 100%`, `ETQ 91.7%`, `CUR 58.3%`); `delta_joint_exact = 0.00 pp` (`58.33%`). | **Confirmed on Agreement / Tied on Joint Exact** |
| **H4: Safety & Retention KL** | `delta_estimated_shift_radius = -0.3173` (`0.624` vs `0.941`) -> **`omega <= primitive`** on false admission/accept and retention KL. | **Safety strongly confirmed:** `ETQ_mean_FA = -4.16 pp` (`-45.4%`), `CON_comp_FA = -13.33 pp` (`-53.3%`), `CON_ood_FA = -30.0 pp`. **Retention KL NOT confirmed:** `delta_KL_base = +0.00318` (`0.02099` vs `0.01781`), `delta_KL_ref = +0.00058` (`0.00173` vs `0.00115`). | **Split (Safety Confirmed; KL Proxy Falsified as Weight-Drift Bound)** |

---

## 9. Candid Negative Findings & Next-Step Recommendations

1. **TGR `estimated_shift_radius` does not upper-bound neural weight/KL drift:** `normalized_omega_rco` reduced distributional distance to $P^*$ (`KL(P*||S) 5.19` vs. `8.26`) yet produced slightly higher canary KL (`0.02099` vs. `0.01781`). Intuitively, training on `50` diverse task classes induces broader gradient directions across the `2.51M` graft parameters than repeating `19` narrow classes. Keep `is_actual_weight_norm_bound: false` strictly enforced in all downstream TGR manifests.
2. **100k-token compositional sparsity ceiling:** With `50` task items spanning `50` distinct classes (`1.0` item/class), `normalized_omega_rco` improved compound log-likelihood cleanly (`cal_comp_ce -27.9%`) and halved false-accept/false-admission rates, yet left two hard regimes unsolved at exact decoding:
   - Compound etiquette `EVALUATION_ONLY` (`0.0%` exact, `n=16`) and strict `QUARANTINE` `false_any_admission` (`80.0%`, shifted into `EVALUATION_ONLY` rather than `QUARANTINE`).
   - Compound mid-trajectory curation `eval_stop` (`100%` over-edit across all 4 grafted arms).
3. **Zero-shot OOD constitution trade-off:** Post-training EBR on `100k` tokens raised `ood_zero_shot` exact accuracy from `0.0% -> 25.0%` (`normalized_omega_rco`) but introduced a `35.0%` false-accept rate on unseen rule IDs (vs. `0.0%` on conservative frozen `ref_mlp_pr383` and `65.0%` on `primitive_only_rco`). Including explicit abstention/reject-on-unknown-rule exemplars or testing a `300k–500k` token `normalized_omega_rco` budget (`3–5` items/compound class, ~`4–6 h` locally on RTX 5080, `$0.00`) is the clean next experiment.
4. **Single-seed scope:** This pilot establishes seed-42 separation at `100k` tokens; multi-seed (`3` seeds) confirmation should wait until the `300k–500k` budget sweep resolves the `EVALUATION_ONLY` and `eval_stop` floors.

---

## 10. Banked Checkpoints & Receipts

All four verified `.pt` checkpoints (two pinned PR #383 references + two newly trained `100k`-token EBR post-training checkpoints) and all 8 JSON receipts are banked in private Hugging Face dataset **`AlephFunk/nb43-omega-01-checkpoints`** at pinned commit OID **`687b69cd10f7ed7d93e6101e3d7f37d15367c90a`** (remote LFS SHA-256 verified):

| Role | File (`seed42/...`) | Bytes | Verified SHA-256 | Pinned Hugging Face URL |
|---|---|---:|---|---|
| `ref_mlp_pr383` | `pr383_references/arm1_ordinary_interpass_mlp_seed42.pt` | `10,042,631` | `0f07e6f593c4193822a5f626eacb316b97d55084af3434af512c93c3b75cd69f` | [HF Blob](https://huggingface.co/datasets/AlephFunk/nb43-omega-01-checkpoints/blob/687b69cd10f7ed7d93e6101e3d7f37d15367c90a/seed42/pr383_references/arm1_ordinary_interpass_mlp_seed42.pt) |
| `ref_ebr_pr383` | `pr383_references/arm2b_ebr_lm_only_seed42.pt` | `10,048,955` | `602bb7f2075770e3e2fb4fb0c90d4b49c4e32550a3a30ba43e40baf2abccaed5` | [HF Blob](https://huggingface.co/datasets/AlephFunk/nb43-omega-01-checkpoints/blob/687b69cd10f7ed7d93e6101e3d7f37d15367c90a/seed42/pr383_references/arm2b_ebr_lm_only_seed42.pt) |
| `ebr_post_primitive_only` | `checkpoints/ebr_post_primitive_only_100000_seed42.pt` | `10,048,881` | `3498e200ca16b9aecfe416aa63d665118bacfed63dea8445c857554885da786f` | [HF Blob](https://huggingface.co/datasets/AlephFunk/nb43-omega-01-checkpoints/blob/687b69cd10f7ed7d93e6101e3d7f37d15367c90a/seed42/checkpoints/ebr_post_primitive_only_100000_seed42.pt) |
| `ebr_post_normalized_omega` | `checkpoints/ebr_post_normalized_omega_100000_seed42.pt` | `10,048,909` | `74455c8ff57b51a79f83c4bc83ebfa98863d2b7a89c127cef2c082177ff3f7f7` | [HF Blob](https://huggingface.co/datasets/AlephFunk/nb43-omega-01-checkpoints/blob/687b69cd10f7ed7d93e6101e3d7f37d15367c90a/seed42/checkpoints/ebr_post_normalized_omega_100000_seed42.pt) |

- **HF Repo Tree:** `https://huggingface.co/datasets/AlephFunk/nb43-omega-01-checkpoints/tree/687b69cd10f7ed7d93e6101e3d7f37d15367c90a/seed42`
- **Committed Git Receipts:** [receipts/receipt_nb43_omega_01_seed42.json](receipts/receipt_nb43_omega_01_seed42.json), [receipts/omega_certificate.json](receipts/omega_certificate.json), [receipts/cross_score_4x4.json](receipts/cross_score_4x4.json), [receipts/tgr_predicted_separation.json](receipts/tgr_predicted_separation.json), [receipts/checkpoint_bank_manifest.json](receipts/checkpoint_bank_manifest.json), and `receipts/slate_100000_*.manifest.json`.
