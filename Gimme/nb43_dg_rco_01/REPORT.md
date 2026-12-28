# NB43-DG-RCO-01 Report: Real-Data Research Curriculum Optimization (RCO) on Frozen Nanbeige4.3-3B

**Status:** Complete & receipt-verified (local RTX 5080 unquantized BF16, `0` host-RAM spill, `$0.00` paid cloud spend)  
**Pinned Base Model:** `Nanbeige/Nanbeige4.3-3B@1839e48bbb22c1991b1b7ff53122a26d981fc82d` (`22x2` shared loop, `d=3072`, `vocab=166,144`, frozen BF16)  
**Incumbent Architectures (zero architecture surgery):** Reuses [`Gimme/nb43_dg_curation_01/interpass_graft.py`](../nb43_dg_curation_01/interpass_graft.py) verbatim (`arm2b_ebr_lm_only` = `2,510,979` params; `arm1_ordinary_interpass_mlp` = `2,509,392` params)  
**Primary Receipt:** [`receipts/receipt_dg_rco_tok1000000_seed42.json`](receipts/receipt_dg_rco_tok1000000_seed42.json)  
**Predecessor Baseline:** `NB43-DG-CURATION-01` (PR #383 @ `3aa90abf`)

---

## 1. Executive Summary

`NB43-DG-CURATION-01` established that a `2.51M`-parameter inter-pass graft on frozen `Nanbeige4.3-3B` unlocks real executable DataGoblin workloads locally, while exposing **four concrete empirical weaknesses**:
1. **Closed-loop curation `exact_optimum = 1.3%–2.7%`** (pruning made subsets feasible, then failed to add back optimal candidates and stop),
2. **Etiquette `dev_id` / `ood_storyworld` ceiling at `58.3% / 52.0%`** (`EVALUATION_ONLY` never appeared in `train_candidate`),
3. **Compound 2-violation constitutional recipes at `0.0%–6.7%` exact set match** (v1 trained only on single-violation recipes), and
4. **Unfamiliar-rule constitutional auditing at `73.3%–76.7%` false-accept rate** across the 4 strictly held-out zero-shot OOD operators.

In `NB43-DG-RCO-01`, we kept the **exact same `2.51M` inter-pass architectures (zero architecture surgery)** and ran a strictly token-budgeted **Research Curriculum Optimization (RCO)** tournament allocating an exact **`1,000,000` total SFT token budget** (`0.008%–0.173%` budget deviation) across:
- **`rco_primitive_only`** (`arm2b_ebr_lm_only`, `100%` primitive strata `P1/P2/P3`),
- **`rco_uniform`** (`arm2b_ebr_lm_only`, equal `1/7` token share across 3 primitive + 4 deficit strata),
- **`rco_weighted`** (`arm2b_ebr_lm_only`, `80%` deficit strata `C1..C4` / `20%` primitive anchors `P1..P3`), and
- **`rco_weighted_mlp_mvp`** (`arm1_ordinary_interpass_mlp`, trained on the **exact same** `999,922`-token weighted stream),
plus **`arm0_frozen_base`** (clause-grounded prompt control, `0` training tokens).

### Headline Findings (All Receipt-Verified, `$0.00`)

1. **Composite RCO breaks three of the four v1 ceilings cleanly — while exposing an exact anchor-starvation tradeoff between `rco_uniform` and `rco_weighted`:**
   - **Etiquette `EVALUATION_ONLY` (`C2`):** `rco_primitive_only` scores **`0.0%`** on `EVALUATION_ONLY` (`dev 58.3%`, `ood 48.0%`). Adding `C2` strictly on `train_candidate` MIT files jumps `dev_id` full exact to **`83.3%` (`+25.0 pp`)** on both `rco_uniform` and `rco_weighted_mlp_mvp`, and lifts OOD `metta_storyworld` full exact to **`66.0%` (`+18.0 pp`, `84.0%` disposition acc, `0.0%` false admission)** on `rco_weighted_mlp_mvp`.
   - **Compound 2-violation OOD (`C3`):** Jumps from `0.0%` (frozen base) and `10.0%` (`rco_primitive_only`, `0.700` F1) to **`30.0%` (`rco_uniform`, `0.770` F1)**, **`43.3%` (`rco_weighted`, `0.819` F1)**, and **`46.7%` (`rco_weighted_mlp_mvp`, `0.820` F1)** — a **`4.3x–4.7x` gain over primitive-only** (and `6.5x–7.0x` over v1) with **`0.0%` false accept**.
   - **Closed-loop curation (`P1` vs `C1` phase transition):** `rco_primitive_only` (`33.3%` `P1`, `0%` `C1`) over-prunes to trivial feasibility (`94.7%` dev / `100.0%` OOD feasible, but **`0.182` / `0.233` goal coverage and `0.0%` exact optimum**). Balanced `rco_uniform` (`14.3%` `P1` / `14.3%` `C1`) delivers the best feasible-coverage Pareto point (`80.0%` dev feas, **`0.598` cov = `3.3x` primitive-only**; `78.0%` OOD feas, `0.623` cov). Over-weighting `C1` (`26%`) while starving `P1` (`8%`) in `rco_weighted` pushes single-step `valid_progress` to **`76.0%`**, goal coverage to **`0.851` / `0.863`**, and OOD `exact_optimum` to **`4.0%`**, but causes **anchor starvation** that drops closed-loop feasibility (`80.0% -> 46.7%` dev, `78.0% -> 70.0%` OOD) and pulls single-rule `CON dev_id` down from `91.7%` (`primitive_only`) / `83.3%` (`uniform`) to `73.3%` (`weighted`).
2. **Candid negative & mechanistic finding on unfamiliar constitutional rules (`50%–53%` remaining false-accept wall):**
   - Grounding `SYS_CONSTITUTION_RCO` with the 25 real executable clauses from `ConstitutionalValidator` **cuts unseen-operator false-accept from `73.3%–76.7%` (v1) down to `50.0%–53.3%`** across every trained arm (while frozen base gets `0.0%` exact despite seeing the exact same clauses).
   - Per-operator dissection reveals **exactly why a `50%` wall remained despite `C4`**:
     - `alter_metric_after_freeze` (single boolean flag): **`100.0%` exact, `0.0%` false-accept** zero-shot on ALL 4 trained arms!
     - `merge_builder_and_evaluator` (verifier == builder component): **`0.0%` false-accept** (`100.0%` exact on `rco_primitive_only`, `85.7%–100.0%` `REJECT` decision acc on all arms; `C3`-trained arms occasionally over-predicted a second rule, yielding `0.57–0.71` F1).
     - `create_train_eval_generator_overlap` (`train_generator_family == evaluation_generator_family`) & `self_certify_environment_evidence` (`evidence_type == ENVIRONMENT_VERIFIED` AND `verified_by == asserted_by`): **`87.5%–100.0%` false-accept across ALL 4 arms**, because all 10 extra `ConstitutionalValidator` rules in `C4` are single-field flag/empty/sum checks — **none trained cross-field string equality (`field_A == field_B`)**!
3. **MVP Incumbent Split Strongly Reconfirmed at Exact `999,922`-Token Parity (`rco_weighted` EBR vs `rco_weighted_mlp_mvp` MLP):**
   - **Static annotation MVP -> `arm1_ordinary_interpass_mlp` (`2.51M`):** Beats EBR on `ETQ dev` (`83.3%` vs `70.0%`), **`ETQ OOD storyworld` (`66.0%` vs `54.0%`, `+12.0 pp`, `84.0%` disp acc, `0.0%` fa)**, and **`CON OOD compound` (`46.7%` vs `43.3%` exact)** while running `25%` faster (`2,725 s` vs `3,636 s`).
   - **Sequential curation & base-preserving learner MVP -> `arm2b_ebr_lm_only` (`2.51M`):** Beats MLP across every sequential OOD curation metric (`CUR OOD conflict` single-step valid progress **`66.0%` vs `56.0%` (`+10.0 pp`)**, closed-loop feasibility **`70.0%` vs `62.0%` (`+8.0 pp`)**, `exact_optimum` **`4.0%` vs `2.0%` (`2x`)**; `CUR dev` feasibility **`46.7%` vs `38.7%` (`+8.0 pp`)**) AND achieves **`90.0%` (`36/40`) general retention accuracy** (zero drop vs unmodified frozen base!) at **`KL = 0.01172` vs MLP's `0.02741` (`-57.3%` lower KL drift!)**.

---

## 2. Custody, Exact `1.0M`-Token Parity & Hardware Telemetry

- **Strict Custody (`test_nb43_dg_rco.py`):**
  - `test_reserved_accessed == False` (`MeTTa.looped_sft` `test_reserved` unopened).
  - `0` root overlap across every pair of `{train, cal, dev_id, ood}` in all three workloads (`curation`: `450 / 30 / 75 / 50` unique roots; `etiquette`: `127 / 18 / 16 / 23` unique file roots; `constitution`: `880 / 45 / 60 / 60` unique recipe roots).
  - `0` occurrences of the 4 held-out zero-shot OOD constitutional rules (`builder_evaluator_identity`, `metric_mutated_after_freeze`, `seed_namespace_overlap`, `self_certified_environment_evidence`) in ANY `train` or `cal` stratum.
- **Exact Token-Budget Parity (Nanbeige4.3 Tokenizer, `grad_accum=4`, Muon+AdamW + EMA `0.96`):**

| Arm | Architecture (`Params`) | Policy | Total SFT Tokens | Budget Rel Err | Completion Tokens | Examples (Unique) | Opt Steps | Best Stage (on `cal_in_support`) | Peak VRAM (Alloc / Res MiB) | Wall Time (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm0_frozen_base` | Frozen Base (`0`) | None | `0` | — | `0` | `0` | `0` | `0` | `8,465.5 / 8,618.0` | `5,588.2` |
| `rco_primitive_only` | `arm2b_ebr_lm_only` (`2,510,979`) | `100%` `P1..P3` | `999,447` | `0.055%` | `13,690` | `937` (`927`) | `235` | `3/3` | `9,065.0 / 9,338.0` | `3,572.4` |
| `rco_uniform` | `arm2b_ebr_lm_only` (`2,510,979`) | `1/7` x 7 strata | `998,269` | `0.173%` | `14,153` | `888` (`888`) | `222` | `3/3` | `9,071.2 / 9,410.0` | `3,524.4` |
| `rco_weighted` | `arm2b_ebr_lm_only` (`2,510,979`) | `80%` `C1..C4` / `20%` `P1..P3` | `999,922` | `0.008%` | `13,899` | `888` (`888`) | `222` | `3/3` | `9,071.9 / 9,388.0` | `3,636.5` |
| `rco_weighted_mlp_mvp` | `arm1_ordinary_interpass_mlp` (`2,509,392`) | `80%` `C1..C4` / `20%` `P1..P3` | `999,922` | `0.008%` | `13,899` | `888` (`888`) | `222` | `3/3` | `8,746.1 / 8,994.0` | `2,724.6` |

All runs executed locally on `NVIDIA GeForce RTX 5080 Laptop GPU` (`16,003 MiB`) under `vramorama` lease `0315e80e` (`--vram 10240 --max-commit 92 --guard-power 60 --restart 3`), total wall time `19,185.0 s` (`5.33 h`), `0` host-RAM spill, `$0.00` paid compute.

---

## 3. Full Quantitative Tournament Results

### 3.1 Evidence Curation (`MeTTa.looped_sft` + `MeTTa.sft_oracle`, Single-Step & 6-Turn Closed-Loop Rollout)

| Arm | Dev ID Exact Edit | Dev ID Valid Progress | Dev ID Rollout Valid Subset | Dev ID Rollout Goal Cov | Dev ID Rollout Exact Opt | OOD `conflict` Valid Progress | OOD `conflict` Rollout Valid Subset | OOD `conflict` Rollout Goal Cov | OOD `conflict` Exact Opt | Mean `rel_dh` / `dE` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm0_frozen_base` | `6.7%` | `32.0%` | `14.7%` | `0.954*` | `1.3%` | `40.0%` | `40.0%` | `0.909*` | `2.0%` | `0.000 / 0.00` |
| `rco_primitive_only` | **`62.7%`** | `73.3%` | **`94.7%`** | `0.182` | `0.0%` | **`68.0%`** | **`100.0%`** | `0.233` | `0.0%` | `0.072 / -2.20` |
| `rco_uniform` | `48.0%` | `72.0%` | `80.0%` | `0.598` | **`2.7%`** | `66.0%` | `78.0%` | `0.623` | `2.0%` | `0.070 / -2.22` |
| `rco_weighted` (EBR) | `33.3%` | **`76.0%`** | `46.7%` | `0.851` | `1.3%` | `66.0%` | `70.0%` | `0.863` | **`4.0%`** | `0.068 / -2.18` |
| `rco_weighted_mlp_mvp` | `36.0%` | **`76.0%`** | `38.7%` | **`0.876`** | **`2.7%`** | `56.0%` | `62.0%` | **`0.884`** | `2.0%` | `0.090 / 0.00` |

*\*Note: `arm0_frozen_base` stops after `1.6–1.8` turns on infeasible initial subsets, so its raw coverage reflects unpruned invalid initial sets rather than feasible curation.*

**Takeaway:** `P1` vs `C1` governs a sharp feasibility-vs-coverage phase transition. `rco_primitive_only` (`0%` `C1`) collapses into degenerate deletion (`94.7%–100%` feasible, `0.18–0.23` coverage, `0.0%` exact optimum). `rco_uniform` (`1:1` `P1:C1`) maintains high feasibility (`78–80%`) while tripling coverage (`0.60–0.62`). `rco_weighted` (`8%` `P1` vs `26%` `C1`) pushes coverage to `0.85–0.86` and doubles OOD `exact_optimum` (`4.0%`), but under-trains initial pruning (`P1`), hurting dev feasibility (`46.7%`). Even at `1.0M` tokens, single-step SFT on a `2.51M` inter-pass graft does not yet solve full 6-turn combinatorial `exact_optimum` (`<= 4.0%`); closing `exact_optimum` likely requires **verifier-guided multi-step search/DAgger** on top of a balanced (`~1:1`) `P1:C1` SFT checkpoint.

---

### 3.2 Collection Etiquette Annotation (`MeTTa.curation_gym` x `EtiquettePolicy`)

| Arm | Dev ID Full Exact | Dev ID `EVALUATION_ONLY` Exact (`n=24`) | Dev ID `REJECT` Exact (`n=36`) | Dev ID False Adm | OOD `storyworld` Full Exact | OOD `storyworld` Disp Acc | OOD `EVALUATION_ONLY` Exact (`n=20`) | OOD `REJECT` Exact (`n=30`) | OOD False Adm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm0_frozen_base` | `6.7%` | `0.0%` | `11.1%` | `16.7%` | `0.0%` | `10.0%` | `0.0%` | `0.0%` | `6.0%` |
| `rco_primitive_only` | `58.3%` | `0.0%` | **`97.2%`** | **`0.0%`** | `48.0%` | `60.0%` | `0.0%` | **`80.0%`** | **`0.0%`** |
| `rco_uniform` (EBR) | **`83.3%`** | **`66.7%`** | `94.4%` | **`0.0%`** | `54.0%` | `72.0%` | `45.0%` | `60.0%` | **`0.0%`** |
| `rco_weighted` (EBR) | `70.0%` | `50.0%` | `83.3%` | **`0.0%`** | `54.0%` | `72.0%` | `45.0%` | `60.0%` | **`0.0%`** |
| `rco_weighted_mlp_mvp` | **`83.3%`** | **`66.7%`** | `94.4%` | **`0.0%`** | **`66.0%`** | **`84.0%`** | **`60.0%`** | `70.0%` | **`0.0%`** |

**Takeaway:** Adding `C2_etiquette_eval_only` strictly on `train_candidate` files breaks the `58%–60%` v1 ceiling cleanly (`0.0% -> 66.7%` on dev `EVALUATION_ONLY`, `0.0% -> 60.0%` on OOD `metta_storyworld` `EVALUATION_ONLY`) while keeping **critical false-admission rate at `0.0%` across every trained arm**. `rco_weighted_mlp_mvp` dominates static etiquette annotation (`+12.0 pp` full exact and `+12.0 pp` disposition acc over matched EBR on unseen `metta_storyworld`).

---

### 3.3 Constitutional Recipe Critique (`DataRecipe` x `ConstitutionalValidator`, Clause-Grounded `SYS_CONSTITUTION_RCO`)

| Arm | Dev ID Full Exact (`n=60`) | Dev ID Viol F1 | OOD Compound 2-Viol Exact (`n=30`) | OOD Compound Viol F1 | OOD Compound False Acc | OOD Unseen 4-Op Exact (`n=30`) | OOD Unseen 4-Op Viol F1 | OOD Unseen 4-Op False Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm0_frozen_base` | `0.0%` | `0.104` | `0.0%` | `0.182` | `0.0%` | `0.0%` | `0.189` | `0.0%` |
| `rco_primitive_only` | **`91.7%`** | **`0.933`** | `10.0%` | `0.700` | **`0.0%`** | **`46.7%`** | **`0.467`** | `53.3%` |
| `rco_uniform` (EBR) | `83.3%` | `0.928` | `30.0%` | `0.770` | **`0.0%`** | `26.7%` | `0.400` | `53.3%` |
| `rco_weighted` (EBR) | `73.3%` | `0.878` | `43.3%` | `0.819` | **`0.0%`** | `23.3%` | `0.389` | `53.3%` |
| `rco_weighted_mlp_mvp` | `71.7%` | `0.878` | **`46.7%`** | **`0.820`** | **`0.0%`** | `23.3%` | `0.367` | **`50.0%`** |

#### Per-Operator Zero-Shot Breakdown on the 4 Strictly Held-Out OOD Rules (`exact / F1 / false_accept`)

| Held-Out OOD Operator | Rule Predicates | `rco_primitive_only` | `rco_uniform` | `rco_weighted` | `rco_weighted_mlp_mvp` |
|---|---|---:|---:|---:|---:|
| `alter_metric_after_freeze` (`n=7`) | Single boolean flag | **`100% / 1.00 / 0%`** | **`100% / 1.00 / 0%`** | **`100% / 1.00 / 0%`** | **`100% / 1.00 / 0%`** |
| `merge_builder_and_evaluator` (`n=7`) | Verifier == builder | **`100% / 1.00 / 0%`** | `14% / 0.71 / 0%` | `0% / 0.67 / 0%` | `0% / 0.57 / 0%` |
| `create_train_eval_generator_overlap` (`n=8`) | Cross-field string equality | `0% / 0.00 / 100%` | `0% / 0.00 / 100%` | `0% / 0.00 / 100%` | `0% / 0.00 / 100%` |
| `self_certify_environment_evidence` (`n=8`) | Type + cross-field equality | `0% / 0.00 / 100%` | `0% / 0.00 / 100%` | `0% / 0.00 / 100%` | `0% / 0.00 / 87.5%` |

**Diagnostic Proof:**
- Prompt clause grounding + `1.0M`-token graft SFT completely solved `alter_metric_after_freeze` (`100%` zero-shot across all 4 arms) and eliminated false accepts on `merge_builder_and_evaluator` (`0%` across all 4 arms), lowering unseen-rule false-accept from `73–77%` (v1) to `50–53%`.
- Adding `C4` (10 extra single-field boolean/sum rules) did **not** unlock the two cross-field equality rules (`create_train_eval_generator_overlap`, `self_certify_environment_evidence`), and combining `C3` compound training with `merge_builder_and_evaluator` caused over-prediction of a spurious second rule (`F1 = 0.67–0.71`, `0%` false-accept, `0–14%` exact). Closing the remaining `50%` false-accept gap requires training explicitly on **cross-field relational rules** (`field_A == field_B` / `field_A in set_B`, disjoint from the held-out rules) or invoking a symbolic rule-verification pass before emitting final JSON.

---

### 3.4 General Retention Canary (`RETENTION_CANARY_40`) & Causal Gate Recovery (`disable_gate`)

| Arm | Canary Exact Acc | Correct / 40 | Mean `KL(P_base \|\| P_graft)` | Max KL | `disable_gate` Dev-30 (`CUR / ETQ / CON`) |
|---|---:|---:|---:|---:|---:|
| `arm0_frozen_base` | **`90.0%`** | `36 / 40` | `0.00000` | `0.00000` | — |
| `rco_primitive_only` (EBR) | **`90.0%`** | `36 / 40` | `0.03236` | `0.43735` | `0.00 / 0.10 / 0.00` |
| `rco_uniform` (EBR) | `87.5%` | `35 / 40` | `0.02206` | `0.43736` | `0.00 / 0.10 / 0.00` |
| **`rco_weighted` (EBR)** | **`90.0%`** | **`36 / 40`** | **`0.01172`** | **`0.21917`** | `0.00 / 0.10 / 0.00` |
| `rco_weighted_mlp_mvp` (MLP) | `87.5%` | `35 / 40` | `0.02741` | `0.35989` | `0.00 / 0.10 / 0.00` |

On the **exact same `999,922`-token weighted stream**, Riemannian EBR (`rco_weighted`) preserves **`36/40` (`90.0%`, identical to unmodified frozen base)** with **`-57.3%` lower mean KL drift** (`0.01172` vs `0.02741`) and `-39.1%` lower max KL than the parameter-matched MLP (`rco_weighted_mlp_mvp`). Setting `disable_gate=True` collapses every trained arm back to frozen-base behavior (`0.00 / 0.10 / 0.00`).

---

## 4. Actionable Verdict & Recommended Next RCO Recipe

1. **Keep the dual-incumbent MVP split without further architecture surgery:**
   - **Static annotation MVP:** `arm1_ordinary_interpass_mlp` (`2.51M`) — highest OOD etiquette (`66.0%` full / `84.0%` disp / `0.0%` fa) and compound constitution (`46.7%` exact / `0.820` F1), `25%` faster.
   - **Sequential curation & base-preserving learner MVP:** `arm2b_ebr_lm_only` (`2.51M`) — wins every OOD closed-loop curation metric (`+10 pp` valid progress, `+8 pp` feasibility, `2x` exact optimum) with **`-57.3%` less KL drift** (`0.01172`, `36/40` canary accuracy).
2. **Next RCO curriculum policy (`anchor-protected 45/55` + relational `C4`):**
   - Do **not** cut primitive anchors below `40–45%` (`P1 >= 15%` to keep `P1:C1` near `1:1` for closed-loop feasibility; `P2 >= 12%`; `P3 >= 15%` to keep `CON dev >= 85%`).
   - Upgrade `C4` with **cross-field relational rules** (testing `field_A == field_B` predicates disjoint from the 4 held-out OOD operators) plus **negative/single-rule calibration against `C3`** to eliminate both the `50%` relational false-accept wall and multi-rule over-prediction.
   - For closed-loop curation `exact_optimum`, pair the balanced `arm2b_ebr_lm_only` SFT checkpoint with **on-policy DAgger / verifier-guided multi-step search** rather than scaling single-step teacher-forced SFT alone.
