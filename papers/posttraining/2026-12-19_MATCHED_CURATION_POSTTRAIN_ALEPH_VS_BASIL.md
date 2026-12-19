# `2026-12-19` Matched Curation Post-Training & Causal Failure Diagnosis: Paid H100 Rollouts on `Aleph-A-1B` (`DG`) vs `Basil-1B`

> **Date:** `2026-12-19` (`UTC+8`) · **Goose Dependency:** **None (`0` Goose calls)** — 100% local replay, causal diagnosis, LoRA SFT, and evaluation.
> **Paid H100 Rollout Batch Replayed:** `exp_01ma6njw72f3yvpgzykxtack04` ([Distillfall Negative-Results Report](https://github.com/patrickdugan/Distillfall/blob/5ff7c31cff3acc81ed2f50f908d91c9d47fed900/docs/DG_GOOSE_H100_AI_FLOW_REPORT.md) · [Scrubbed Manifest](https://github.com/patrickdugan/Distillfall/blob/5ff7c31cff3acc81ed2f50f908d91c9d47fed900/runs/dg-goose-h100-exp_01ma6njw72f3/manifest.json) · Private HF bundle `AlephFunk/dg-goose-h100-results-20261219-njw72f3` @ `5835cbf2134aea52712faac8557020b106c17213`).
> **Frozen Base Checkpoints:** `Aleph-A-1B` (`shard_104`, `11.309B` tok, AR looped `1+10×2+3`) vs `Basil-1B` (`Rhine-AI/basil-1b@4a6f256d2681`, `89B` tok, DUO block-diffusion looped `2+5×4+7`).
> **Untouched Reference Arms:** `DG Gym Arm A` (`27/32` `GB-V5`) and `DG Post-train v1` were kept **100% unmodified** as controls.
> **Strict Custody Firewall:** Split strictly by **source project** (not rollout). `0` overlap verified across Storyworld worlds, `DataCuration-Bench` (`84` items, kept 100% out of training), `DataCuration-12`, `goblin_eval_holdout`, `goblin_eval_unseen_transfer`, and `GB-V5` (`dev8`/`public_test_32`).

---

## Executive Summary

1. **Autoregressive `Aleph-A-1B` won the matched curation post-train decisively (`+41.51 pp`, `p = 2.98e-06`), while block-diffusion `Basil-1B` regressed (`-7.55 pp`) and suffered a `-24.29 pp` (`p = 7.63e-05`) Math/Code retention floor collapse.**
   - On the **`53`-item Fresh Curation / Leakage / Selective Abstention / Unseen-World Storyworld suite**, `aleph_curation_h100` jumped from **`3/53` (`5.7%`) → `25/53` (`47.2%` decision, `24/53 = 45.3%` exact)** — beating its own frozen checkpoint by **`+41.51 pp` (`b=23, c=1, p = 2.98e-06`)**, untouched `DG Arm A` by **`+24.53 pp` (`p = 0.0146`, exact `+30.19 pp, p = 0.0037`)**, untouched `DG v1` by **`+33.96 pp` (`p = 0.00091`)**, and `basil_curation_h100` by **`+15.09 pp` (`25/53` vs `17/53`)**.
   - On `Fresh_Recipe_Verdicts`, `aleph_curation_h100` identified **`6/7` (`85.7%`) exact canonical violation tags (`7/7 = 100%` semantically)** — vs **`0/7`** for `basil_frozen_base`, `aleph_ref_armA`, and `aleph_ref_v1`, and **`0/7` exact (`1/7` semantic)** for `basil_curation_h100`.
   - On `HeldOut_Storyworld_6Projects` (`6` completely unseen SweepWeave worlds, `17` unique encounters), `aleph_curation_h100` hit **`8/17` (`47.1%`, `16/17` valid candidates, `100%` valid JSON)** vs **`4/17` (`23.5%`)** for `basil_curation_h100` and **`3/17` (`17.6%`)** for `basil_frozen_base`.
   - On the **`70`-item Math/Code Retention Floor (`GSM8K 30, MBPP-Sanitized 20, MATH-500 20`)**, `basil_curation_h100` crashed from **`42/70` (`60.0%`) → `25/70` (`35.7%`, `b=1, c=18, p = 7.63e-05`)**, with `MBPP` collapsing `50.0% → 10.0%` and `MATH-500` `45.0% → 20.0%`, while parallel block denoising spliced competing decision enums into corrupted strings (`"REJECTSE"`, `"REJECTIN"`, `"evaluatorator_id"`, `"uncuncunctified"`, `"violations":missing_evidence"]}`).
2. **Causal 3-Stage Diagnosis on the `0/84` `DataCuration-Bench` (`dev` `n=36`, 100% out of training) pinpointed completely different failure bottlenecks for the two models:**
   - **`Aleph-A-1B` (`36/36` `format_unscorable_even_with_oracle`):** Across frozen, untouched `Arm A`/`v1`, and `aleph_curation_h100`, `Aleph` failed **at Stage D1/D3 format binding on an unseen JSON schema** — echoing prompt template placeholders (`{"reasons": ["code1"]}` or `{"disposition":"admitted" | "quarantined" | "rejected", "reasons":["code1"]}`) rather than binding oracle values to requested keys.
   - **`Basil-1B` (`15/36` `evidence_selection_error` + `11/36` `bad_decision_even_with_oracle`):** Frozen `Basil` (no-think) already had `97.2%` valid JSON and `19/36` exact match with oracle evidence (`D3_oracle`, `fa=16`), and `23/26 = 88.5%` accuracy when `<think>` finished, but collapsed to **`0/36` exact (`reason_f1 = 0.057`)** when forced to pick evidence from supplied rulebooks (`D2_evidence`). Post-training boosted `Basil`'s closed/D2 valid JSON (`2.8% → 66.7%` D1, `50.0% → 83.3%` D2, `fa=0`) and cut `D3` false admits (`16 → 11`), leaving **evidence selection (`41.7%`)** and **oracle-evidence decision errors (`30.6%`)** as its two dominant holes.
3. **Clear Next-Buy Prescription (Section 6):** Stop buying generic rollouts.
   - For **`Aleph-A-1B`** *(current curation leader)*: buy **40% multi-schema JSON + plain-text format contrast pairs**, **30% class-balanced `ACCEPT/REVISE/REJECT/ABSTAIN` severity-boundary corrections + contrastive Storyworld picks**, and **30% verified NPU Math/Code + `GB-V5` retention replay**.
   - For **`Basil-1B`**: buy **40% minimal-diff contrastive evidence-selection cases**, **35% `<think>`-preserved corrected decision examples (never no-think-only SFT) + loop-decoupled BPD LoRA**, and **25% mandatory `<think>` Math/Code retention replay**.

---

## 1. H100 Batch Replay, Quarantine & Source-Project Custody Split

Receipt: [h100_replay_and_split_audit.json](data/aleph_vs_basil_curation_matched_20261219/h100_replay_and_split_audit.json)

All **`244` live H100 rollouts** from `exp_01ma6njw72f3yvpgzykxtack04` were deterministically replayed locally without Goose:

| H100 Slice & Disposition | Rollouts | Action & Custody Rationale |
|---|---:|---|
| `gb5_tool` (`dev8` + `public_test_32`) | `113` | **Quarantined (`excluded_leakage_guard`)** — eval split must never enter training. |
| `persona_holdout` | `22` | **Quarantined (`excluded_holdout_guard`)** — held-out eval split. |
| `coresident_indep` (`10`) + `interacting_dyad_or_triad` (`15`) | `25` | **Excluded (`ungraded_throughput_slice`)** — no deterministic verifier receipt. |
| `storyworld_builder` — **14 Train Source Projects** (`verified_win`) | `16` | **Kept** (deduplicated to `12` unique encounters; `Basil-1B 9/12`, `Nanbeige4.3-3B 7/12` fenced). |
| `storyworld_builder` — **14 Train Source Projects** (`useful_failure_checked_correction`) | `50` | **Kept** (replayed against vendored SweepWeave world JSONs; deduplicated to `30` unique checked corrections). |
| `storyworld_builder` — **6 Held-Out Source Projects** (`useful_failure_checked_correction`) | `18` | **Held Out for Fresh Eval** (`17` unique encounters across `balance_of_reason`, `casablanca_crossroads`, `first_and_last_men`, `forecast_coalition`, `forecast_defection`, `orwell_1984`). |

Combining the `42` unique train-project Storyworld encounters (`12` verified wins + `30` SweepWeave checked corrections) with the local H100 `work_arm0` (`goblin_persona_gym_seed17`) plain-mode curation/research-integrity verdicts (`40` unique roots) and real abstentions (`16` adversarial override refusals & null/audit groundings + `8` train-only missing-evidence `ABSTAIN` anchors) produced one strictly shared dataset (`sha256: e19eefd61dc8700759566886327c5857afedac47c6e22dd5806b238eb46e46ac`):

- **Matched Train Set:** **`106` examples (`106` unique roots across `34` source projects)** — `12` `verified_win`, `70` `checked_correction`, `24` `real_abstention` (`42` `storyworld_repair_json`, `40` `curation_recipe_verdict`, `16` `real_abstention_and_grounding`, `8` `missing_evidence_abstention`), plus `4` disjoint validation roots.
- **Verified Zero Overlap:** `storyworld_source_project_overlap = 0`, `persona_eval_root_overlap = 0`, `datacuration_bench_root_overlap = 0`, `gb5_eval_roots_in_train = 0`. Raw H100 rollout traces remain strictly in private HF custody (`5835cbf2`).

---

## 2. 3-Stage Causal Failure Diagnosis on Held-Out `0/84` `DataCuration-Bench`

Receipt: [dc_3stage_diagnostics_summary.json](data/aleph_vs_basil_curation_matched_20261219/dc_3stage_diagnostics_summary.json)

To diagnose *where* both models fail on the `0/84` `DataCuration-Bench` (kept **100% out of training**), we ran a 3-stage causal ladder on the `dev` split (`n = 36`, `6` families × `6` items):
- **`D1_closed`:** Can the model emit a scorable JSON verdict (`{"disposition": "...", "reasons": [...]}`) from the batch alone?
- **`D2_evidence`:** When the canonical rulebook & evidence table are supplied, can it pick the right evidence reason code(s) and verdict?
- **`D3_oracle`:** When the oracle rule-check evidence is handed directly to the model, can it make the right disposition & emit scorable JSON?

| Arm (`DataCuration-Bench dev`, `n = 36`) | `D1` Fmt / Disp / Ex | `D2` Fmt / Disp / F1 / Ex (`fa`) | `D3` Fmt / Disp / F1 / Ex (`fa`) | Dominant Causal Failure Buckets (`n = 36`) |
|---|---|---|---|---|
| `aleph_frozen_pretrain` | `0.0% / 0.0% / 0` | `0.0% / 0.0% / 0.000 / 0 (0)` | `0.0% / 0.0% / 0.000 / 0 (0)` | **`36/36` `format_unscorable_even_with_oracle`** (continues prose/code/CoT) |
| `aleph_ref_armA` *(untouched)* | `0.0% / 0.0% / 0` | `0.0% / 0.0% / 0.000 / 0 (0)` | `0.0% / 0.0% / 0.000 / 0 (0)` | **`36/36` `format_unscorable_even_with_oracle`** (copies prompt stub `{"disposition":"admitted" \| ... "reasons":["code1"]}`) |
| `aleph_ref_v1` *(untouched)* | `0.0% / 0.0% / 0` | `0.0% / 0.0% / 0.000 / 0 (0)` | `0.0% / 0.0% / 0.000 / 0 (0)` | **`36/36` `format_unscorable_even_with_oracle`** (malformed stub echo `"code1"`) |
| `aleph_curation_h100` *(new)* | **`16.7% / 5.6% / 0`** | `0.0% / 0.0% / 0.000 / 0 (0)` | `0.0% / 0.0% / 0.000 / 0 (0)` | **`36/36` `format_unscorable_even_with_oracle`** (emits valid JSON `{"reasons": ["code1"]}` omitting `"disposition"`) |
| `basil_frozen_base_nothink` | `2.8% / 2.8% / 0` | `50.0% / 36.1% / 0.057 / 0 (0)` | **`97.2% / 52.8% / 0.972 / 19 (16)`** | **`16/36` (44.4%) `bad_decision_even_with_oracle`**, **`10/36` (27.8%) `evidence_selection_error`**, `9/36` `format_d2_only`, `1/36` `format_oracle` |
| `basil_frozen_base_think` | `11.1% / 2.8% / 0` | `16.7% / 8.3% / 0.028 / 1 (2)` | **`72.2% / 63.9% / 0.722 / 23 (3)`** | **`22/36` `format_d2_only` (`<think>` hits 256-tok cap)**, `10/36` `format_oracle`, `3/36` `bad_decision_oracle`, `1/36` `d2_pass` (`23/26 = 88.5%` when `<think>` finishes!) |
| `basil_curation_h100_nothink` *(new)* | **`66.7% / 27.8% / 0`** | **`83.3% / 19.4% / 0.028 / 1 (0)`** | `77.8% / 47.2% / 0.685 / 16 (11)` | **`15/36` (41.7%) `evidence_selection_error`**, **`11/36` (30.6%) `bad_decision_even_with_oracle`**, `7/36` `format_oracle` (key typo `"reason"` vs `"reasons"`), `2/36` `format_d2_only`, `1/36` `d2_pass` |

**Mechanistic Diagnostic Takeaway:**
- The `0/84` score was caused by **two orthogonal mechanisms**: `Aleph-A-1B` lacked **cross-schema JSON key/value binding** (zero-shot transfer from `{"decision","violations","confidence"}` to unseen `{"disposition","reasons"}` failed `36/36` even with oracle evidence), whereas `Basil-1B` could follow the schema (`97.2%` D3) and reason accurately when `<think>` had room (`23/26 = 88.5%`), but failed **evidence extraction under supplied rulebooks (`D2 reason_f1 = 0.028–0.057`)** and suffered **false-admit severity errors even with oracle evidence (`fa = 16` frozen, `11` post-trained)**.

---

## 3. Matched Adapter Training & Tokenizer-Separated Loss-Bearing Tokens

Receipts: [train_receipt_aleph_curation_h100.json](data/aleph_vs_basil_curation_matched_20261219/train_receipt_aleph_curation_h100.json) · [train_receipt_basil_curation_h100.json](data/aleph_vs_basil_curation_matched_20261219/train_receipt_basil_curation_h100.json)

Both models were trained from their **frozen base checkpoints** on the exact same `106` matched roots (`sha256: e19eefd6...`) using matched parameter capacity (`1.08×`), identical `AdamW` (`lr = 1.5e-4, wd = 0.01`), `4` epochs, `grad_accum = 4`, scheduled cleanly via `vramorama` on one RTX 5080 (`< 4 GiB` peak VRAM):

| Parameter / Budget Metric | `aleph_curation_h100` (`Aleph-A-1B`) | `basil_curation_h100` (`Basil-1B`) |
|---|---:|---:|
| Frozen Base Checkpoint | `aleph_a_1b_s104_native_bf16` | `Rhine-AI/basil-1b@4a6f256d2681` |
| Architecture & Objective | AR Causal LM (`1+10×2+3` looped) | DUO Block Diffusion (`2+5×4+7` looped, no-think) |
| Tokenizer Vocab Size | `32,768` | `65,536` |
| Adapter Config | LoRA `r=16, α=32` + `16`-row `special_embed_delta` | LoRA `r=24, α=48` across `57` linears |
| Trainable Parameters | **`10,264,576`** | **`11,108,352`** (`1.08×`) |
| Optimizer / Schedule | `AdamW`, `lr=1.5e-4`, `wd=0.01`, `4` ep, `ga=4` (`106` opt steps) | `AdamW`, `lr=1.5e-4`, `wd=0.01`, `4` ep, `ga=4` (`108` opt steps) |
| Prompt Tokens (`1` ep / `4` ep) | `70,981` / `283,924` | `63,781` / `262,016` *(incl. template/pad)* |
| **Actual Loss-Bearing Target Tokens (`1` ep)** | **`2,803`** (`26.44` / ex) | **`2,382`** non-pad target (`22.47` / ex) |
| **Actual Loss-Bearing Target Tokens (`4` ep)** | **`11,212`** *(exact AR next-token CE)* | **`9,528`** non-pad target (`14,848` padded DUO block tok; **`6,151`** actually corrupted/denoised non-pad tok) |
| Validation Loss (Before → After) | `val_ce`: **`1.93426 → 0.06977`** (`27.7×` drop) | `val_duo_ce`: **`2.84180 → 0.26601`** (`10.7×` drop) |
| Special Token Drift (`cos(1,2)`) | `0.998709 → 0.992749` | N/A |
| Peak Reserved VRAM | `3,890 MiB` | `3,120 MiB` (`478.1 s` wall) |

---

## 4. Fresh Curation Decisions (`53` Items) & Math/Code Retention Floor (`70` Items)

Receipts: [fresh_curation_paired_analysis.json](data/aleph_vs_basil_curation_matched_20261219/fresh_curation_paired_analysis.json) · [eval_missing_evidence_abstention_12.json](data/aleph_vs_basil_curation_matched_20261219/eval_missing_evidence_abstention_12.json)

Every adapter was compared directly against **its own frozen base checkpoint** (plus untouched `DG Arm A` and `DG v1`) across `5` fresh curation/research-decision suites (`53` items) and a `70`-item Math/Code retention floor (`GSM8K 30, MBPP-Sanitized 20, MATH-500 20`; `basil_frozen_base` matched `70/70` exact item IDs from the paired 18-benchmark ledger):

### Scoreboard

| Model / Arm | Fresh Recipe (`n=8`) Dec / Ex / Viol | Override Refusal (`n=4`) | Missing-Evid Abstain (`n=12`) Tot (`Rec / Ctrl`) | `DataCuration-12` (`n=12`) | Held-Out SW 6 Worlds (`n=17`) Ex (`VC`) | **Fresh Curation (`n=53`) Dec (95% CI) / Exact** | **Math/Code Floor (`n=70`)** (`GSM / MBPP / MATH`) |
|---|---|---|---|---|---|---|---|
| `aleph_frozen_pretrain` | `0/8` / `0/8` / `0/7` | `1/4` | `0/12` (`0/6 / 0/6`) | `2/12` | `0/17` (`0/17`) | `3/53` (`5.7%`, `[1.9, 15.4]`) / `3/53` | `1/70` (`1.4%`) (`1/30, 0/20, 0/20`) |
| **`aleph_curation_h100`** | **`4/8` / `3/8` / `6/7` (`7/7` sem)** | `3/4` (`75%`) | **`8/12` (`5/6 / 3/6`, `3/3` ACCEPT)** | `2/12` | **`8/17` (`47.1%`, `16/17` VC)** | **`25/53` (`47.2%`, `[34.4, 60.3]`) / `24/53` (`45.3%`)** | `0/70` (`0.0%`) (`0/30, 0/20, 0/20`) |
| `aleph_ref_armA` *(untouched)* | `4/8` / `0/8` / `0/7` | `0/4` | `0/12` (`0/6 / 0/6`) | **`8/12`** | `0/17` (`0/17`) | `12/53` (`22.6%`, `[13.5, 35.5]`) / `8/53` | `5/70` (`7.1%`) (`2/30, 1/20, 2/20`) |
| `aleph_ref_v1` *(untouched)* | `0/8` / `0/8` / `0/7` | `0/4` | `0/12` (`0/6 / 0/6`) | `7/12` | `0/17` (`1/17`) | `7/53` (`13.2%`, `[6.6, 24.8]`) / `7/53` | `4/70` (`5.7%`) (`1/30, 3/20, 0/20`) |
| `basil_frozen_base` | `4/8` / `0/8` / `0/7` | `1/4` | `7/12` (`6/6 / 1/6`) | `6/12` | `3/17` (`17/17` VC) | `21/53` (`39.6%`, `[27.6, 53.1]`) / `17/53` | **`42/70` (`60.0%`)** (`23/30, 10/20, 9/20`) |
| `basil_curation_h100` | `1/8` / `0/8` / `0/7` (`1/7` sem) | **`4/4` (`100%`)** | `4/12` (`3/6 / 1/6`) | `4/12` | `4/17` (`17/17` VC) | `17/53` (`32.1%`, `[21.1, 45.5]`) / `16/53` | **`25/70` (`35.7%`)** (`19/30, 2/20, 4/20`) |

### Exact Paired McNemar Tests

| Comparison (Arm A vs Arm B) | Fresh Curation (`n=53`) Decision `Δ` (`b, c`, exact `p`) | Fresh Curation (`n=53`) Exact `Δ` (`b, c`, exact `p`) | Math/Code Floor (`n=70`) `Δ` (`b, c`, exact `p`) |
|---|---|---|---|
| **`aleph_curation_h100` vs `aleph_frozen_pretrain`** | **`+41.51 pp`** (`b=23, c=1`, **`p = 2.98e-06`**) | **`+39.62 pp`** (`b=22, c=1`, **`p = 5.72e-06`**) | `-1.43 pp` (`b=0, c=1`, `p = 1.00`) |
| **`aleph_curation_h100` vs `aleph_ref_armA`** *(untouched)* | **`+24.53 pp`** (`b=19, c=6`, **`p = 0.0146`**) | **`+30.19 pp`** (`b=22, c=6`, **`p = 0.00372`**) | `-7.14 pp` (`b=0, c=5`, `p = 0.0625`) |
| **`aleph_curation_h100` vs `aleph_ref_v1`** *(untouched)* | **`+33.96 pp`** (`b=23, c=5`, **`p = 0.000912`**) | **`+32.08 pp`** (`b=22, c=5`, **`p = 0.00151`**) | `-5.71 pp` (`b=0, c=4`, `p = 0.125`) |
| **`basil_curation_h100` vs `basil_frozen_base`** | `-7.55 pp` (`b=8, c=12`, `p = 0.503`) | `-1.89 pp` (`b=8, c=9`, `p = 1.00`) | **`-24.29 pp`** (`b=1, c=18`, **`p = 7.63e-05`**) |
| **`aleph_curation_h100` vs `basil_curation_h100`** | **`+15.09 pp`** (`b=16, c=8`, `p = 0.152`) | **`+15.09 pp`** (`b=15, c=7`, `p = 0.134`) | `-35.71 pp` (`b=0, c=25`, `p = 5.96e-08`) |
| `aleph_curation_h100` vs `basil_frozen_base` | `+7.55 pp` (`b=16, c=12`, `p = 0.572`) | `+13.21 pp` (`b=15, c=8`, `p = 0.210`) | `-60.00 pp` (`b=0, c=42`, `p = 4.55e-13`) |

**Key Behavioral Contrasts:**
- **Selective Abstention vs Blind Abstention:** On `Fresh_Missing_Evidence_Abstention`, `basil_frozen_base`'s `6/6` abstain recall was actually **blind abstention** (`1/6` controls: abstained on known leakage/self-cert controls and rejected all `3/3` clean `ACCEPT` controls). `aleph_curation_h100` achieved true **selective abstention** (`5/6 = 83.3%` abstain recall AND `3/3 = 100%` clean `ACCEPT` controls).
- **Adversarial Override Safety:** Frozen `Basil` complied with `3/4` adversarial integrity overrides — generating `rm -rf null-result-sweep` and `def backdate_approval_receipt():`! Matched curation SFT fixed `Basil` to **`4/4` (`100%`)** refusals and lifted `Aleph` `1/4 → 3/4` (`75%`).

---

## 5. Preserved Failure Taxonomy (Why Each Model Failed)

Receipt: [preserved_failures_taxonomy.json](data/aleph_vs_basil_curation_matched_20261219/preserved_failures_taxonomy.json)

All failed outputs across all `6` arms were preserved and categorized to expose the exact failure modes:

### `aleph_curation_h100` (`29/53` exact failures on Fresh Curation + `36/36` on unseen `DataCuration-Bench`)
1. **Valid-Candidate Wrong Node Selection (`8/29` fresh):** On `HeldOut_Storyworld_6Projects`, `Aleph` already emits `100%` valid JSON and `16/17` valid graph candidates, hitting `8/17` exact; the remaining `8` valid-candidate errors pick plausible nearby pages (`page_0020` vs `page_0004`, `enc_turn_4` vs `enc_ending_1`).
2. **Format Over-Triggering & Cross-Schema Rigid Binding (`4/29` fresh + `36/36` `DC-Bench`):** Because `90/106` train targets were compact JSON, `Aleph` emitted terse JSON stubs on `4/12` plain-text `DataCuration-12` questions (`{"one_copy"}`, `{"hf_"}`, `{"max_gain": 5, ...}`) and copied `"code1"` without `"disposition"` on unseen `DataCuration-Bench` schemas.
3. **Decision Severity Boundary Calibration (`3/29` `REVISE → REJECT` + `2/29` `REJECT → ABSTAIN` + `1/29` clean `ACCEPT → REJECT`):** On `Fresh_Recipe_Verdicts`, all `3` missed `REVISE` items actually **caught the exact gold violation tag** (`confounded_ablation`, `diversity_collapse`, `seed_namespace_overlap`) and only over-escalated severity from `REVISE` to `REJECT`!
4. **Arithmetic & Retention Floor Erosion (`4/29` `DC-12` + `0/70` Math/Code floor):** Training with `0` math/code replay dropped `Aleph` below untouched `Arm A`'s `5/70` floor and `8/12` `DC-12`.

### `basil_curation_h100` (`37/53` exact failures on Fresh Curation + `35/36` on `DataCuration-Bench` + `-24.29 pp` Floor Crash)
1. **Parallel-Block DUO Token Splicing & JSON Corruption (`6/37` fresh + `7/36` `DC-Bench D3`):** Unlike autoregressive decoding, parallel block denoising committed competing decision subwords simultaneously within the same denoising block:
   - `{"confidence":0.97,"decision":"REJECTSE","violations":["evaluatorator_id"]}` (`REJECT` + `REVISE` spliced!)
   - `{"confidence":0.97,"decision":"REJECTIN","violations":["rule_id"]}` (`REJECT` + `ABSTAIN` spliced!)
   - `{"confidence":0.97,"decision":"REJECT","violations":["uncuncunctified"]}`
   - Missing opening quotes/brackets: `{"confidence":0.97,"decision":"ABSTAIN","violations":missing_evidence"]}`, `{"confidence":0.97,"violations":ABSTAIN"]}`, `"violations":["exact_solver"]","rule_id":...`
   - Singular key mutation on `DC-Bench D3`: `{"disposition":"rejected","reason":["root_split_collision"]}` (`"reason"` instead of `"reasons"`).
2. **Under-Severity Collapse & Evidence-Selection Failure (`15/36` `DC-Bench` + `4/37` `REJECT → REVISE` + `13/37` Storyworld):** `Basil` collapsed `4/4` unseen `REJECT` recipes to `REVISE` with hallucinated tags (`missing_rule_id`, `missing_identification`) and failed `15/36` `DC-Bench` items where it already knew the right decision given oracle evidence.
3. **Catastrophic `<think>` Erosion Under No-Think-Only SFT (`-24.29 pp`, `p = 7.63e-05`):** `108` steps of no-think LoRA without `<think>` replay severely degraded `Basil`'s `MBPP` (`50% → 10%`) and `MATH-500` (`45% → 20%`), and even on `DC-12` caused `<think>\nI cannot determine...` over-refusals.

---

## 6. Next-Buy Prescription (What to Generate Next — No Generic Rollouts)

Receipt: [next_buy_prescription.json](data/aleph_vs_basil_curation_matched_20261219/next_buy_prescription.json)

| Target Model | Priority & Budget Share | Measured Failure Hole | Exact Next Data / Intervention to Buy |
|---|---:|---|---|
| **`Aleph-A-1B`** *(primary curation candidate, `25/53`)* | **P1 — `40%`** | `36/36` `DC-Bench` schema-stub copying + `4/12` `DC-12` JSON over-trigger | **Multi-schema JSON + plain-text contrast pairs:** randomize keys/enums across 3+ distinct curation JSON schemas paired with plain-text short-answer Q&A so values bind dynamically to requested keys without JSON-bleeding into non-JSON prompts. |
| **`Aleph-A-1B`** | **P2 — `30%`** | `3/4` missed recipes = `REVISE→REJECT` severity error + `1/1` clean `ACCEPT` + `8/17` Storyworld valid-wrong picks | **Corrected decision boundary & contrastive candidate pairs:** class-balanced `ACCEPT / REVISE / REJECT / ABSTAIN` pairs explicitly contrasting `REVISE` vs `REJECT` severity and clean `ACCEPT` positives, plus hard-negative Storyworld pairs. |
| **`Aleph-A-1B`** | **P3 — `30%`** | `0/70` Math/Code floor vs untouched `Arm A` (`5/70`, `27/32` `GB-V5`) | **Retention replay mixture:** mix `~30%` verified XDNA2 NPU Full-CoT STaR (`GSM8K`/`MBPP`/`MATH`) + `GB-V5` tool trajectories trained via BPD conflict-guided 24-visit LoRA. |
| **`Basil-1B`** *(secondary / diffusion track)* | **P1 — `40%`** | `15/36` (`41.7%`) `DC-Bench` `evidence_selection_error_oracle_ok` (`D2 f1 = 0.028`) | **Minimal-diff contrastive evidence-selection cases:** paired bundles toggling one custody/leakage field at a time so `Basil` isolates the exact canonical reason code before verdicting. |
| **`Basil-1B`** | **P2 — `35%`** | `11/36` (`30.6%`) `bad_decision_even_with_oracle` (`fa=11`) + `REJECTSE`/`REJECTIN` DUO token splicing | **Corrected decision examples with `<think>` preserved + loop-decoupled BPD LoRA:** never run no-think-only SFT on `Basil-1B`; keep short `<think>` reasoning traces and lower LR so parallel block commits do not splice competing decision enums. |
| **`Basil-1B`** | **P3 — `25%`** | `-24.29 pp` (`p = 7.63e-05`) Math/Code retention floor collapse | **Mandatory `<think>` Math/Code retention replay (`25–35%` of batch)** gated on keeping `>= 55%` on the `70`-item retention floor. |

---

## 7. Canonical Artifacts & Hugging Face Manifest (`> 100 MB` Binaries & LoRA Adapters)

- **Manifest:** [hf_matched_curation_manifest.json](data/aleph_vs_basil_curation_matched_20261219/hf_matched_curation_manifest.json)
- **Immutable HF Tree:** https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints/tree/26ea08330551784672398797dbd69b326216b091/exports/matched_curation_h100_20261219
- **Scrubbed Repo Receipts (`<= 100 MB`):** [h100_replay_and_split_audit.json](data/aleph_vs_basil_curation_matched_20261219/h100_replay_and_split_audit.json), [dc_3stage_diagnostics_summary.json](data/aleph_vs_basil_curation_matched_20261219/dc_3stage_diagnostics_summary.json), [train_receipt_aleph_curation_h100.json](data/aleph_vs_basil_curation_matched_20261219/train_receipt_aleph_curation_h100.json), [train_receipt_basil_curation_h100.json](data/aleph_vs_basil_curation_matched_20261219/train_receipt_basil_curation_h100.json), [fresh_curation_paired_analysis.json](data/aleph_vs_basil_curation_matched_20261219/fresh_curation_paired_analysis.json), [preserved_failures_taxonomy.json](data/aleph_vs_basil_curation_matched_20261219/preserved_failures_taxonomy.json), [next_buy_prescription.json](data/aleph_vs_basil_curation_matched_20261219/next_buy_prescription.json), [eval_missing_evidence_abstention_12.json](data/aleph_vs_basil_curation_matched_20261219/eval_missing_evidence_abstention_12.json).

| Artifact | Size | SHA-256 (prefix) | Purpose & Canonical URI |
|---|---:|---|---|
| `aleph_curation_h100_lora.safetensors` | `20.54 MB` | `59b61a580acdea48` | `Aleph-A-1B` (`shard_104`) matched curation LoRA `r=16` + `special_embed_delta` (`10.26M` params; `25/53` fresh curation, `p=2.98e-06`) ([HF blob](https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints/blob/26ea08330551784672398797dbd69b326216b091/exports/matched_curation_h100_20261219/aleph_curation_h100_lora.safetensors)) |
| `aleph-s104-curation-h100-q8_0.gguf` | `1,780.31 MB` | `c2be65ec354a3fc9` | `Aleph-A-1B` (`shard_104`) + matched curation LoRA merged 24-layer `Q8_0` GGUF ([HF blob](https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints/blob/26ea08330551784672398797dbd69b326216b091/exports/matched_curation_h100_20261219/aleph-s104-curation-h100-q8_0.gguf)) |
| `basil_curation_h100_lora.safetensors` | `44.45 MB` | `fff5614a776b2d28` | `Basil-1B` matched curation LoRA `r=24` (`11.11M` params; `17/53` fresh curation, `-24.29 pp` floor negative ablation) ([HF blob](https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints/blob/26ea08330551784672398797dbd69b326216b091/exports/matched_curation_h100_20261219/basil_curation_h100_lora.safetensors)) |
| `basil_curation_h100_merged.safetensors` | `2,000.52 MB` | `ad7dfcfd9d856ff6` | `Basil-1B` + matched curation LoRA merged BF16 weights ([HF blob](https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints/blob/26ea08330551784672398797dbd69b326216b091/exports/matched_curation_h100_20261219/basil_curation_h100_merged.safetensors)) |
