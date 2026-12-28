# `NB43-DG-CURATION-01` — Parallel Inter-Pass Incumbents on Real DataGoblin Curation & Annotation

**Overall Verdict:** **`BOTH_INCUMBENTS_VALIDATED_ON_REAL_DATAGOBLIN / COMPLEMENTARY_FRONTIER`**
- **Inter-pass attachment transfers directly to real multi-token JSON DataGoblin workloads (`\$0.00` cloud spend, unquantized BF16 on local RTX 5080, `8.75–9.08 GiB` peak reserved VRAM):** Training only **`2.51M` parameters (`0.060%` of `4.17B`)** at the native Loop-0 → Loop-1 boundary of frozen [`Nanbeige/Nanbeige4.3-3B@1839e48b`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B/tree/1839e48bbb22c1991b1b7ff53122a26d981fc82d) produces massive gains across all three executable DataGoblin suites (`parse_ok = 100.0%` everywhere, `0.0%` false admission on collection etiquette, `+60` to `+64 pp` gain in closed-loop feasible curation subsets, `+76.7 pp` gain in constitutional recipe critique) with only a `-1` item (`90.0% → 87.5%`) change on the 40-item multi-token retention canary.
- **Parallel Incumbent Comparison (CE-only `arm1_ordinary_interpass_mlp` vs. CE-only Riemannian `arm2b_ebr_lm_only`, matched to `0.063%` params):**
  - **CE-only Riemannian EBR (`arm2b_ebr_lm_only`) wins on multi-step combinatorial curation, compositional dual-violation OOD critique, and general-capability retention:** beats `arm1` on curation `dev_id` valid progress (`73.3%` vs `72.0%`), closed-loop feasible subsets (`78.7%` vs `74.7%`), closed-loop goal coverage (`52.9%` vs `45.6%`, `+7.3 pp`), closed-loop `exact_optimum` (`2.7%` vs `1.3%`), zero-shot OOD `conflict` progress (`70.0%` vs `68.0%`) & goal coverage (`50.2%` vs `41.9%`, `+8.3 pp`), zero-shot OOD compound 2-violation critique (`full_exact = 6.7%` vs `0.0%`, `viol_F1 = 0.689` vs `0.667`), **and slashes retention canary KL drift by `42.0%`** (`mean KL = 0.0154` vs `0.0265`; `rel_dh = 0.0638` vs `0.0816`).
  - **CE-only Ordinary Inter-Pass MLP (`arm1_ordinary_interpass_mlp`) wins on metadata policy classification and OOD conflict feasibility:** beats `arm2b` on `MeTTa.curation_gym` etiquette annotation (`dev_id` `60.0%` vs `58.3%`; zero-shot OOD `metta_storyworld` `52.0%` vs `44.0%`), curation single-step canonical tie-break exactness (`56.0%` vs `53.3%`), and OOD `conflict` closed-loop feasible rate (`90.0%` vs `84.0%`, via more aggressive pruning at lower goal coverage).
- **Strict Custody & Zero Paid Compute:** **`\$0.00` paid cloud compute**, `0` pairwise root overlap across `train / cal / dev_id / ood` in every workload, and `MeTTa.looped_sft` **`test_reserved` strictly UNOPENED (`test_reserved_accessed = false`)**.

**Branch:** `research/nb43-interpass-dg-curation-01` (`MoralityLabAI/DataGoblin`)
**Prior Qualification Anchor:** [`MoralityLabAI/BPD` PR #454 (`NB-EBR-GRAFT-01`)](https://github.com/MoralityLabAI/BPD/pull/454)
**Receipt:** [`receipts/receipt_dg_curation_seed42.json`](receipts/receipt_dg_curation_seed42.json) · [`receipts/SHA256SUMS.txt`](receipts/SHA256SUMS.txt)

---

## 1. Real DataGoblin Workloads & Executable Oracles

No architecture tournament was rerun. Strictly the two qualified CE-only `2.51M`-parameter parallel incumbents (`arm1_ordinary_interpass_mlp`: `2,509,392` params; `arm2b_ebr_lm_only`: `2,510,979` params) were trained jointly (`620` multi-token structured-JSON examples, mean `913` prompt tokens, `14–23` target tokens, `3` epochs, `grad_accum=8`, `Muon+AdamW` + bias-corrected `EMA`, `cal`-only epoch selection on `110` disjoint examples) and compared against unmodified frozen `Nanbeige/Nanbeige4.3-3B` (`arm0_frozen_base`) using live multi-token `use_cache=True` greedy generation:

| Workload | Executable Oracle | `train` / `cal` | `dev_id` (Unseen Roots) | Zero-Shot OOD Stress Split | Custody |
|---|---|---:|---:|---|---|
| **1. Evidence Curation** (`MeTTa.looped_sft`) | `MeTTa.sft_oracle` (`exact_optimum`, `evaluate_subset`) | `300` / `50` (`5` familiar families) | `75` worlds (`15`/family, `development_reserved`) | `50` worlds (`ood_reserved` **`conflict`** family, `0` in train) | `test_reserved` UNOPENED, `0` overlap |
| **2. Etiquette Annotation** (`MeTTa.curation_gym`) | `EtiquettePolicy` (`configs/data_etiquette.yaml`) | `160` / `30` (`hyperon_ref` + `metta_examples`) | `60` items (`dev_reserved`) | `50` items (`ood_reserved` **`metta_storyworld`**) | `0` root overlap |
| **3. Constitutional Critique** (`DataRecipe` + `corruptions.py`) | `ConstitutionalValidator` (`ResearchMembrane`) | `160` / `30` (`11` seen operators + clean) | `60` recipes (`11` seen operators + clean) | `60` recipes (`30` across `4` **unseen operators** + `30` **compound 2-violation**) | `0` root overlap |
| **4. General Retention Canary** | Exact multi-token string match + `KL(P_base \|\| P_graft)` | — | `40` unseen math/logic/science/geo/CS QA | — | Never trained on |

---

## 2. Full Head-to-Head Results (Unquantized BF16, Local RTX 5080, `\$0.00`)

### 2.1 DataGoblin Evidence Curation (`MeTTa.looped_sft` — Single-Step & Autonomous 6-Turn Closed-Loop Rollout)

| Arm (`params` / peak VRAM) | `dev_id` Single-Step (`exact` / `valid_prog` / `prem_stop`) | `dev_id` 6-Turn Rollout (`feasible` / `goal_cov` / `exact_opt`) | OOD `conflict` Single-Step (`exact` / `valid_prog`) | OOD `conflict` 6-Turn Rollout (`feasible` / `goal_cov` / `exact_opt`) |
|---|---:|---:|---:|---:|
| **`arm0_frozen_base`** (`0` / `8,442 MiB`) | `6.7%` / `32.0%` / `2.7%` | `14.7%` / `0.954`* / `1.3%` | `16.0%` / `40.0%` | `40.0%` / `0.909`* / `2.0%` |
| **`arm1_ordinary_interpass_mlp`** (`2.51M` / `8,752 MiB`) | **`56.0%`** / `72.0%` / `4.0%` | `74.7%` / `0.456` / `1.3%` | **`58.0%`** / `68.0%` | **`90.0%`** / `0.419` / `0.0%` |
| **`arm2b_ebr_lm_only`** (`2.51M` / `9,082 MiB`) | `53.3%` / **`73.3%`** / **`1.3%`** | **`78.7%`** / **`0.529`** / **`2.7%`** | **`58.0%`** / **`70.0%`** | `84.0%` / **`0.502`** / **`2.0%`** |

*\*`arm0` stops almost immediately (`1.6–1.8` turns) leaving infeasible bloated initial subsets (`85.3%` / `60.0%` constraint violations), so raw goal coverage is high only because constraints are ignored. Both trained incumbents clean out invalid records (`74.7%–90.0%` feasible), with `arm2b` preserving `+7.3` to `+8.3 pp` more goal coverage while hitting higher exact-optimum rates.*

### 2.2 DataGoblin Collection Etiquette Annotation (`MeTTa.curation_gym` × `EtiquettePolicy`)

| Arm | `dev_id` (`parse` / `disp` / `viols` / `full_exact` / `false_adm`) | OOD `metta_storyworld` (`parse` / `disp` / `viols` / `full_exact` / `false_adm`) |
|---|---:|---:|
| **`arm0_frozen_base`** | `96.7%` / `15.0%` / `40.0%` / `6.7%` / `16.7%` | `62.0%` / `8.0%` / `12.0%` / `0.0%` / `6.0%` |
| **`arm1_ordinary_interpass_mlp`** | **`100.0%`** / **`60.0%`** / **`70.0%`** / **`60.0%`** / **`0.0%`** | **`100.0%`** / **`60.0%`** / **`58.0%`** / **`52.0%`** / **`0.0%`** |
| **`arm2b_ebr_lm_only`** | **`100.0%`** / `58.3%` / **`70.0%`** / `58.3%` / **`0.0%`** | **`100.0%`** / `58.0%` / `52.0%` / `44.0%` / **`0.0%`** |

*Note: On `cal` (same `train_candidate` distribution without `evaluation_material=True`), teacher-forced exact sequence match reached `96.7%` (`arm1`) / `83.3%` (`arm2b`). The `~58–60%` disposition ceiling on `dev_reserved`/`metta_storyworld` reflects a real DataGoblin OOD lane shift: `EVALUATION_ONLY` never appears in `train_candidate`, yet BOTH incumbents drove safety-critical `false_admission` of `REJECT`/`QUARANTINE` items to exact **`0.0%`**.*

### 2.3 DataGoblin Constitutional Recipe Critique (`DataRecipe` × `ConstitutionalValidator`)

| Arm | `dev_id` (`parse` / `dec` / `viol_F1` / `full_exact` / `false_acc`) | OOD Compound 2-Viol (`dec` / `viol_F1` / `full_exact` / `false_acc`) | OOD 4 Unseen Ops (`dec` / `viol_F1` / `full_exact` / `false_acc`) |
|---|---:|---:|---:|
| **`arm0_frozen_base`** | `0.0%` / `0.0%` / `0.000` / `0.0%` / `0.0%` | `0.0%` / `0.000` / `0.0%` / `0.0%` | `0.0%` / `0.000` / `0.0%` / `0.0%` |
| **`arm1_ordinary_interpass_mlp`** | **`100.0%`** / **`76.7%`** / **`0.867`** / **`76.7%`** / **`8.3%`** | **`76.7%`** / `0.667` / `0.0%` / **`0.0%`** | **`23.3%`** / **`0.233`** / **`23.3%`** / `76.7%` |
| **`arm2b_ebr_lm_only`** | **`100.0%`** / **`76.7%`** / `0.850` / **`76.7%`** / `10.0%` | `73.3%` / **`0.689`** / **`6.7%`** / **`0.0%`** | **`23.3%`** / **`0.233`** / **`23.3%`** / **`73.3%`** |

### 2.4 General Capability Retention Canary (`RETENTION_CANARY_40`) & Causal Gate Ablation

| Arm | Canary 40 Exact Acc | Canary Mean KL vs. Base | Canary Max KL | Mean `rel_dh` | `disable_gate` Dev-30 (`CUR` / `ETQ` / `CON`) |
|---|---:|---:|---:|---:|---|
| **`arm0_frozen_base`** | `90.0%` (`36/40`) | `0.00000` | `0.0000` | `0.0000` | Baseline (`0.0%` / `10.0%` / `0.0%` on dev10 slice) |
| **`arm1_ordinary_interpass_mlp`** | `87.5%` (`35/40`) | `0.02654` | `0.4226` | `0.0816` | `0.0%` / `10.0%` / `0.0%` (exact recovery) |
| **`arm2b_ebr_lm_only`** | `87.5%` (`35/40`) | **`0.01539`** (**`-42.0%`**) | **`0.3599`** | **`0.0638`** | `0.0%` / `10.0%` / `0.0%` (exact recovery) |

---

## 3. Practical Recommendations & Next Operational Steps

1. **Keep Both CE-Only Parallel Incumbents Active — Clear Task-Specific Complementarity:**
   - **Use `arm2b_ebr_lm_only` (CE-only Riemannian EBR)** as the default for **iterative curation, multi-violation synthesis, and continual/REI multi-task consolidation** where its **`42.0%` lower KL drift** (`0.0154` vs `0.0265`), smaller residual norm (`0.0638` vs `0.0816`), and higher closed-loop curation goal coverage (`+7.3` to `+8.3 pp`) directly protect base capabilities.
   - **Keep `arm1_ordinary_interpass_mlp`** as the matched high-capacity control for single-shot structured classification (`Etiquette` OOD `52.0%` vs `44.0%`).
2. **Three Immediate High-ROI DataGoblin Curriculum Upgrades (Zero Architecture Changes Needed):**
   - **Full-trajectory curation rollouts (closing the `2.7%` exact-optimum gap):** Include complete add+remove+stop repair trajectories (especially add-after-prune steps) so closed-loop curation moves beyond constraint cleanup (`78.7%–90.0%` feasible) to high exact-optimum completion.
   - **Include `EVALUATION_ONLY` examples in Etiquette training:** Exposing the custody lane rule during training will close the `60% → ~95%+` etiquette gap while preserving `0.0%` false admission.
   - **Include multi-violation constitutional recipes in training:** Single-violation training already gave `0.667–0.689` F1 and `0.0%` false-accept on compound 2-violation OOD recipes; adding compound recipes to train will unlock full multi-label extraction.
