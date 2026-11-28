# DG-LEAN-01 Scientific Monograph — Lean Foundry & Recurrent Proof Transformer Discovery

> **Campaign:** `DG-LEAN-01` (PR #133, branch `research/dg-lean-foundry-01`)  
> **Scientific Architect:** `claude-fable-5-2` (`custody: research_only`, `training_eligible: false`)  
> **Training Supervision:** 100% independently sourced & Lean-verified datasets (`teacher_data_included: false`)  
> **Consolidated Corpus (HF):** [https://huggingface.co/datasets/AlephFunk/dg-lean-01-consolidated-corpus](https://huggingface.co/datasets/AlephFunk/dg-lean-01-consolidated-corpus) (commit `7539f3bfde63207424fde4b76ef8f861c7a72383`)  
> **Budget Reconciled:** `$2.7383` across `8` batch requests (`0` in / `0` out+thinking tokens; `$8.00` global reserve untouched; zero GPU allocations; live Aleph untouched)  
> **Campaign Receipt SHA-256:** `4adfba3f2a82e3e59d50cb5e5a03ef7dd15d1db9f46ce94885dccacd6e41a39f`

---

## Executive Summary

1. **Corpus & Inventory Collation:** Discovered `35` owned `MoralityLabAI` / `patrickdugan` Git checkouts (`393` tracked Lean paths, `393` unique Git blobs, `28,570,493` unique bytes; separated reference sources, quarantined research-only files, reserved evals, and giant numerical certificates). Collated `40,122` certified roots / `366,164` action-ranking rows (`319,463` train, `6,153` dev, `40,548` reserved test splits; `0` cross-split leaks; `481.18 MB` uncompressed) from `lcgrt_v1` (`256,271`), `lcgrt_mirror` (`109,571`), and `mathlib_pilot` (`322`), plus pinned **BPD-LG-02** (`384` cases = `192` positives + `192` negative refutations, `6/6` Lean files verified clean by Lean 4.35). Published gzipped corpus to Hugging Face and committed scrubbed manifests to Git.
2. **Round-1 Architecture Selection (`reread`):** Given actual corpus counts, PPT Plan A, LCGrt scaling/pipeline reports, DG-RPG-01 depth aliasing/loss factorial results, BPD-LG-02, and Compactification Theory (`CGC-01`), Fable derived the closed-form RLT telescoping law (`z_{K-1} = (1/K)z_0 + Σ u_j / ((K-j)(K-j+1))`), identified `reread` as the structural hub inherited by 5/9 tournament arms, and selected **`reread`** against mandatory controls `flat`, `tied`, and `untied` with quantitative falsifiers.
3. **Actual CPU PyTorch Training & Lean 4.35 Kernel-Verified Search (`pilot_r1` + `search_r1`):** Trained all `8/8` matched cells (`4` arms × seeds `137`, `163`, `120` updates, `width=64`, `4,096` train / `512` dev) and ran archived DFS proof search with live **Lean 4.35** kernel replay (`32` independent roots, `budget=48`, `loops=4`). Every closed proof (`312/312`) compiled cleanly with zero axioms (`'foundry_certificate' does not depend on any axioms`). **Key empirical surprise:** `flat` (`0.7812` K=4 top-1, `0.7475` mirror, `389–403` search actions) outperformed `reread` (`0.7754` / `0.7255`, `414–435` actions, `3.35×` slower), `tied`, and `untied`, tripping Fable's own Round-1 falsifiers. Per-root audit confirms `common_single_hard_root_confirmed = True` (missed root(s): `8011903f05637df81626a92a5c36b06bf92be71f7e32aed38dad0f2653121023`).
4. **Round-2 Dependent Critique & Revised Architecture (`FRT-v2` + `value_aux`):** Returning the exact `pilot_r1` and `search_r1` receipts to Fable produced a rigorous audit: Fable graded all 6 Round-1 falsifiers, diagnosed the inert-recurrence regime (`960` training states under terminal-only loss; core only `7.7%` of parameters) and the `SlotBlock` parameter confound (`reread == tied == flat == 653,506`), derived **4 novel mathematical objectives with explicit gradients** (`L_A` cost-tempered listwise, `L_B` waste-weighted pairwise upper-bounding wasted Lean calls, `L_C` height-truncated least-fixpoint provability breaking readout-null fixed points, `L_D` fixed-point extrapolation), specified revised architecture **`FRT-v2`** (`~0.44M` params, `73%` in tied core, incidence-biased encoder, per-candidate slots, learned update gate), and selected **`value_aux`** (with `shuffled_aux` and `coprime` controls) as the next registered tournament arm.

---

## Independent Empirical Measurements (`pilot_r1` & `search_r1`)

### PyTorch CPU Training Results (`8/8` Cells, `width=64`, `120` Steps, `batch_size=8`)

| Arm | Seed | Unique Params | Wall Time | Train Loss (`1 -> 120`) | Dev `K=1` | Dev `K=4` | Dev `K=8` | Mirror `K=4` | Pool Avail Acc |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `flat` | `137` | `653,506` | `13.1s` | `0.579 -> 0.090` | `0.7812` | `0.7930` | `0.7930` | `0.7794` | `1.0000` |
| `tied` | `137` | `653,506` | `14.1s` | `0.576 -> 0.091` | `0.7793` | `0.7871` | `0.7871` | `0.7598` | `1.0000` |
| `untied` | `137` | `804,226` | `15.0s` | `0.576 -> 0.090` | `0.7715` | `0.7852` | `0.7930` | `0.7549` | `1.0000` |
| `reread` | `137` | `653,506` | `39.6s` | `0.573 -> 0.090` | `0.7734` | `0.7871` | `0.7871` | `0.7598` | `1.0000` |
| `flat` | `163` | `653,506` | `10.4s` | `0.210 -> 0.333` | `0.7656` | `0.7695` | `0.7617` | `0.7157` | `1.0000` |
| `tied` | `163` | `653,506` | `9.4s` | `0.251 -> 0.350` | `0.7754` | `0.7617` | `0.7676` | `0.7010` | `1.0000` |
| `untied` | `163` | `804,226` | `10.4s` | `0.251 -> 0.351` | `0.7793` | `0.7676` | `0.7715` | `0.7108` | `1.0000` |
| `reread` | `163` | `653,506` | `39.4s` | `0.282 -> 0.344` | `0.7715` | `0.7637` | `0.7695` | `0.6912` | `1.0000` |

### Independent Lean 4.35 Kernel-Verified Proof Search (`32` Dev Roots, `budget=48`, `loops=4`)

| Policy | Closed | Lean 4.35 Kernel-Certified (`0` Axioms) | Actions Tried |
| --- | ---: | ---: | ---: |
| `flat-137` | `31/32` | `31/32` | `403` |
| `flat-163` | `31/32` | `31/32` | `389` |
| `lexical` | `32/32` | `32/32` | `428` |
| `reread-137` | `31/32` | `31/32` | `435` |
| `reread-163` | `31/32` | `31/32` | `414` |
| `shortest_oracle` | `32/32` | `32/32` | `203` |
| `tied-137` | `31/32` | `31/32` | `442` |
| `tied-163` | `31/32` | `31/32` | `412` |
| `untied-137` | `31/32` | `31/32` | `443` |
| `untied-163` | `31/32` | `31/32` | `415` |

- **Missed roots across all 8 neural checkpoints:** `{'flat-137': ['8011903f05637df81626a92a5c36b06bf92be71f7e32aed38dad0f2653121023'], 'tied-137': ['8011903f05637df81626a92a5c36b06bf92be71f7e32aed38dad0f2653121023'], 'untied-137': ['8011903f05637df81626a92a5c36b06bf92be71f7e32aed38dad0f2653121023'], 'reread-137': ['8011903f05637df81626a92a5c36b06bf92be71f7e32aed38dad0f2653121023'], 'flat-163': ['8011903f05637df81626a92a5c36b06bf92be71f7e32aed38dad0f2653121023'], 'tied-163': ['8011903f05637df81626a92a5c36b06bf92be71f7e32aed38dad0f2653121023'], 'untied-163': ['8011903f05637df81626a92a5c36b06bf92be71f7e32aed38dad0f2653121023'], 'reread-163': ['8011903f05637df81626a92a5c36b06bf92be71f7e32aed38dad0f2653121023']}` (`common_single_hard_root_confirmed = True`).

---

## Part I — Fable Round 1 Scientific Print (`decision_sha256: 2bc07fc68ea03a5810fe66e16ce1d0668098b4207f67a9ee13725b620ab74319`)

> **Custody:** `research_only` (`training_eligible: false`) | **Selected Arm:** `reread` | **Controls:** `['tied', 'flat', 'untied']`  
> **Decision Proxy:** Run `reread` first: all five more elaborate arms (coprime, value_aux, shuffled_aux, answer_rlt, answer_damp) include rereading, yet no report isolates it. It differs from `tied` by one factor, and `untied` bounds the capacity explanation. Offline ranking only; pool availability cannot move; closure is underpowered at seed sd of about 18 points.

# DG-LEAN-01: next arm selection — `reread`

## 1. What the pinned evidence supports

**Status.** `actual_development_report`, `actual_search_report` and `prior_frozen_decision` are all null. Every delta below is therefore a prior, not a measurement.

**Corpus arithmetic.**

- The rows total 109,571 + 256,271 + 322 = 366,164, which matches the split sum (train 319,463).
- There are 40,122 roots, so about 9.1 rows per root. The root, not the row, is the independent unit, and intervals must be root-clustered.
- The Lean inventory has 1,219 files and 84,889,171 bytes. Seven giant certificate files hold 74,515,825 bytes (87.8%), so the usable non-certificate source is about 10.4 MB.
- `mathlib_pilot` has 322 rows, `test_file` 44 and `test_long` 79. At n = 44 a Wilson half-width is about ±15 points, so these splits cannot discriminate arms.
- The near-duplicate audit is still open.

**Prior campaign facts (LoopedTransformers c1–c4).**

- Original holdouts saturate: validation top-1 is 99.9%, and the report attributes the solved depth splits to local structural cues.
- Only the mirror split separates models.
- Seed sd is about 18 closure points, and HRM-vs-flat flips sign with size.
- Training-time recurrence mattered (T = 1 → 8 gave 8.9 → 50.8 on mirror, one seed).
- RLT-01/02 did not establish a benefit of rectified over direct or matched-damped feedback.

**Consequence.** The only informative splits here are `test_mirror_id` (2,420 rows) and `test_mirror_deep` (6,445 rows). The primary metric must be offline top-1 with paired seeds, not closure.

## 2. Recurrence equations

Let c = E(x) be the encoded public packet (goal, hypotheses, candidate menu), z_k the workspace state, K the loop count, and R the ranking readout over menu candidates.

- **flat:** z_1 = F_θ(z_0(c)), K = 1.
- **tied:** z_{k+1} = F_θ(z_k), for k = 0..3. The source enters only through z_0.
- **untied:** z_{k+1} = F_{θ_k}(z_k), with four distinct cores.
- **reread:** u_{k+1} = F_θ(z_k) + X_ψ(z_k, c), where X_ψ is shared cross-attention to c. Then z_{k+1} = u_{k+1}.
- **feedback family:** z_{k+1} = z_k + η_k (u_{k+1} − z_k).
  - direct: η_k = 1.
  - RLT: η_k = 1/(K − k).
  - damp: constant η.
- **coprime:** K is sampled from {3,4,5} per batch (I assume uniformly, giving a mean of 4 visits), with the same terminal loss.
- **value_aux:** L = L_rank + 0.25·L_cost. The cost target is c(a) = 1 + Σ size[g′] over the child goals of a, and is null if any child is unprovable.
- **shuffled_aux:** the same loss with cost targets permuted.

**Implementation caveat.** If z already contains all source tokens under self-attention, `reread` is nearly redundant with `tied`. The code must be checked for this before interpreting the result.

**RLT closed form.** For K = 4, η = (1/4, 1/3, 1/2, 1). Because η_{K−1} = 1, the terminal state is z_K = u_K exactly, so RLT acts only through the penultimate state. Telescoping gives:

z_{K−1} = (1/K)·z_0 + Σ_{j=1}^{K−1} u_j / ((K−j)(K−j+1))

For K = 4 the weights are 1/4, 1/12, 1/6, 1/2, which sum to 1. Two consequences follow:

- The trajectory depends on the requested K, so a K = 4 prefix cannot be read out of a longer run.
- A constant damp matching the z_0 weight needs (1−η)³ = 1/4, so η ≈ 0.37. The registered damp constant is not in the packet, so "matched" is unverified.

**Depth aliasing.** In the linear rotation toy, terminal-only training at depth T fits A^T = B. This admits T aliases, θ = φ + 2πj/T. Alias j has zero error at depth K iff T divides jK. With per-depth targets at two coprime depths, 3θ ≡ 3φ and 4θ ≡ 4φ force θ ≡ φ, so mixing identifies the operator.

The theorem transfers to ranking only by analogy. Here the label is the same at every depth. Mixing therefore imposes readout invariance R(z_3) ≈ R(z_4) ≈ R(z_5), a pressure toward a readout-stable fixed set. It also cuts guaranteed compute to three loops, which could hurt deep mirror states.

## 3. Parameter and visit accounting

Symbols: P_e encoder, P_b core, P_x cross-attention, P_h rank head, P_v cost head. Actual counts are not in the packet and must come from the training receipts.

| arm | parameters | core visits | source reads | extra loss |
|---|---|---:|---:|---|
| flat | P_e + P_b + P_h | 1 | 1 (init) | none |
| tied | P_e + P_b + P_h | 4 | 1 (init) | none |
| untied | P_e + 4P_b + P_h | 4 | 1 (init) | none |
| reread | P_e + P_b + P_x + P_h | 4 | 4 | none |
| coprime | as reread | 3/4/5 (mean 4) | = visits | none |
| value_aux | as reread + P_v | 3/4/5 | = visits | 0.25 true cost |
| shuffled_aux | as reread + P_v | 3/4/5 | = visits | 0.25 shuffled cost |
| answer_rlt | as reread | 4 | 4 | none |
| answer_damp | as reread | 4 | 4 | none |

Structural observations:

- Five of nine arms sit on top of `reread`, so it is the hub of the tournament.
- `reread` vs `tied` is single-factor in architecture but adds P_x and four cross-attention passes. No registered arm removes this capacity and FLOP confound.
- `untied` (4× core parameters, no rereading) bounds the capacity explanation.
- The auxiliary factorial is incomplete: no arm has the auxiliary loss without mixing.
- Slot count and typed roles are not a registered factor, so the workspace hypothesis is untestable in this tournament.

## 4. Competing hypotheses

- **H1 (rereading):** Mirror decoys copy the true derivation rule for rule, with dead leaves. Discriminating them requires chasing each chain to its leaves. With `tied`, all rules must be packed into z_0 and survive four rewrites. With rereading, each loop can look up the producers of the current frontier atom. Prediction: gain on mirror splits, largest on `test_mirror_deep`, none on saturated splits.
- **H0 (redundancy):** The state already carries the source, so rereading adds only parameters. Prediction: reread − tied ≈ 0, or no larger than untied − tied.
- **H2 (tying):** Shared weights give a depth-transferable step, and untied gives capacity. The c1 evidence (flat ≥ HRM, no size trend) forbids presupposing either.
- **H3 (coprime mixing):** Mixing improves stability at K ≠ 4. It can only be tested by evaluating at K ∈ {3,4,5,6,8}, and it needs `reread` as its matched control.
- **H4 (value cost):** The cost target refines the rank label, since the positive is the candidate with minimal finite cost. On mirror, though, negatives are already "unprovable", which the rank loss sees, so I expect the marginal information to be modest. The decisive contrast is value_aux > coprime ≥ shuffled_aux. If value_aux ≈ shuffled_aux, any gain is regularisation.
- **H5 (damping):** Since z_K = u_K, RLT is a penultimate-state smoother. Prior campaigns found no reliable benefit, so I expect a small effect of unknown sign.

The Compactification results (CGC-01/02) are unformalised and unmeasured on trained models. They may later serve as a diagnostic for effective workspace rank, but they are not evidence for any arm. BPD-LG-02 (384 kernel-checked cases) is an evaluation-only stress set, and its BFS/union-find oracle scores 100% on the Horn fragment. That oracle is a mandatory zero-neural baseline: the scientific question here is architecture, not capability.

## 5. Offline ranking is not proof search, and pool misses are not rank errors

**Decomposition.** Top-1 = A · R, where A = P(menu contains a verified positive) and R = P(positive ranked first | present). Architecture changes only R.

- On LCGRT on-path states, A = 1 by construction, because the theorems are certified and the menu is Lean's `expand`.
- Off-path states in live search may have no positive at all and need an explicit "none" outcome.
- On real goals the balance reverses. In the historical 588-goal replay, automation@8 closed 307, and only 20 of the 281 misses had a witness in the menu. Thus 261/281 (92.9%) of misses were pool misses that no ranker can fix, and the ceiling was 327/588 (55.6%). That archive is evaluation-only.

**Closure amplifies and obscures.** On mirror, one wrong choice can consume the b1 budget, so closure behaves roughly like p^n. As an illustration with assumed n = 8, moving p from 0.92 to 0.95 moves closure from 51% to 66%. Even that 15-point swing is below one seed sd of 18. Resolving 8 points unpaired would need about 2·18²·2.8²/8² ≈ 80 seeds per arm.

Closure is therefore not a decision metric for this pilot, and nothing here licenses a kernel-verified search claim.

## 6. Why `reread` is selected

`value_aux` plausibly has the highest ceiling. It also differs from any interpretable base by three factors (rereading, mixing, auxiliary loss). Under prior seed noise, a win or loss there could not be attributed.

`reread` is the smallest step that validates the component every later arm assumes. It also becomes the matched control for `coprime`, `answer_rlt` and `answer_damp`.

**Expected gains (priors, 80% intervals).**

| quantity | comparison | expected | interval |
|---|---|---:|---|
| Mirror top-1 | reread − tied | +3 points | [−2, +10] |
| Saturated-split top-1 | reread − tied | 0 | ±0.5 |
| Deep-minus-id gap | reread − tied | +2 points | [−4, +9] |
| Pool availability | any arm pair | 0 | exact |
| Closure | not measured | — | — |

## 7. Experimental design

- **Arms:** `reread`, with `tied`, `flat` and `untied` as controls.
- **Matching:** identical data order, step count, batch size and optimiser. The seed schedule is the registered one. With fewer than five paired seeds, the result is labelled pilot evidence only.
- **Checkpointing:** evaluate the final checkpoint, with no selection on any test split.
- **Primary metric:** top-1 on choice states of `test_mirror_id` and `test_mirror_deep`, with root-clustered bootstrap within seed and paired-seed intervals across seeds.
- **Secondary metrics:**
  - top-1 on saturated splits, as a regression guard;
  - evaluation at K ∈ {2,4,6,8} for the looped arms;
  - parameter counts and FLOPs per decision from receipts;
  - A and R reported separately.
- **Baselines:** lexical-order ranker and BFS/union-find oracle.

**Refutation thresholds.**

- **Rereading unsupported:** reread − tied below +1.0 point on mirror, or a 90% paired interval that includes 0.
- **Capacity explanation:** untied − tied ≥ reread − tied.
- **Recurrence check:** tied − flat below +5 points triggers an implementation audit.
- **Pool integrity:** any nonzero availability difference voids the run.
- **Depth instability:** a drop of more than 5 points at K = 6 or 8 relative to K = 4 prioritises `coprime`.

**Next steps.**

- If supported: `coprime` vs `reread` with multi-K evaluation, then the value_aux / shuffled_aux / coprime triple.
- If refuted: re-base on `tied` and register non-reread mixing and auxiliary arms.
- Independently of the outcome: a fresh, lineage-disjoint pool-miss vs rank-miss audit.

No arm is promoted automatically.

---

## Part II — Fable Round 2 Dependent Critique & Architecture Revision (`decision_sha256: cf283ad25c517870775ac60a7e1b02a6b2524536128a43e385783287377476bf`)

> **Custody:** `research_only` (`training_eligible: false`) | **Next Registered Arm:** `value_aux` | **Controls:** `['shuffled_aux', 'coprime', 'reread', 'flat', 'tied']`  
> **Decision Proxy:** Reread refuted: +0.10 pt vs tied (mirror -0.49), identical parameters, about 3.4x wall time. Flat is non-inferior, depth curves are flat, so recurrence is inert after 960 training examples. The bottleneck is supervision, so run value_aux, the only registered objective change, against shuffled_aux and coprime on seeds 137/163.

# DG-LEAN-01 Round 2: critique, new objectives, and next arm (`value_aux`)

## 1. What was run

All 8 cells completed (4 arms × seeds 137 and 163), 120 updates each. `visit_examples` = 960 for flat is 120 × 8, so batch size was 8 and each model saw 960 training states, 0.3% of the 319,463 train rows. Campaign c1 used 768k samples.

Evaluation used 512 development rows (348 lineages; 204 `lcgrt_mirror`, 308 `lcgrt_v1`). It did not use `test_mirror_id` or `test_mirror_deep`, the splits my Round-1 primary metric named. Search used 32 development roots at budget 48 and `loops: 4`.

Recurrences as registered: flat z₁ = F_θ(z₀(c)); tied z_{k+1} = F_θ(z_k); untied z_{k+1} = F_{θ_k}(z_k); reread z_{k+1} = F_θ(z_k) + X(z_k, c), with K = 4 in training.

| arm | unique params | core visits/example | mean wall s | top-1 K=4 (137 / 163) | mirror rows K=4 (mean) | search actions (137 / 163) | closed |
|---|---:|---:|---:|---|---:|---|---|
| flat (trained K=1) | 653,506 | 1 | 11.8 | 0.7930 / 0.7695 | 0.7475 | 403 / 389 | 31/32 |
| tied | 653,506 | 4 | 11.8 | 0.7871 / 0.7617 | 0.7304 | 442 / 412 | 31/32 |
| untied | 804,226 | 4 | 12.7 | 0.7852 / 0.7676 | 0.7328 | 443 / 415 | 31/32 |
| reread | 653,506 | 4 | 39.5 | 0.7871 / 0.7637 | 0.7255 | 435 / 414 | 31/32 |
| lexical | – | – | – | not reported | – | 428 | 32/32 |
| shortest_oracle | – | – | – | – | – | 203 | 32/32 |

Flat at its native K=1 scores 0.7813 / 0.7656.

## 2. Grading Round 1

**Predictions**

| prediction | measured | grade |
|---|---|---|
| reread − tied, mirror: +3 [−2, +10] | 0.00 and −0.98 pt; mean −0.49 (development mirror rows) | Point estimate wrong; inside the interval only because it was wide |
| reread − tied, "saturated" originals: 0 ± 0.5 | 0.00 and +0.97; mean +0.49 | Marginal. The premise failed: `lcgrt_v1` top-1 is about 0.80, not 0.999 |
| Depth transfer: +2 [−4, +9]; degradation away from K=4 | Mirror test splits not run. reread K=8 − K=4: 0.00 / +0.59; tied: 0.00 / +0.59 | Primary metric ungradable; "degradation" not observed |
| Pool availability delta: exactly 0 | 1.0 and 0 misses in all 56 cell-depths | Correct |
| Closure: "not measured"; if measured, +5 [−15, +25] | reread − tied = 0 roots (31 vs 31), at budget 48 on development roots | Inside interval; uninformative |
| reread = P_e + P_b + P_x + P_h | reread = tied = 653,506, so counted P_x = 0 | Wrong |
| untied = P_e + 4P_b + P_h | +150,720 = 3 × 50,240 | Correct; P_b = 50,240 |

**Falsifiers**

1. *reread − tied < +1.0 on mirror, or 90% interval includes 0.* **Fired.** With n = 2 (t = 6.31) the overall interval is +0.10 [−0.52, +0.71] and the mirror interval is −0.49 [−3.6, +2.6]. Rereading is unsupported.
2. *untied − tied ≥ reread − tied.* **Fired, vacuously.** The means are +0.20 and +0.10 pt (one row or less); there is no gain to attribute.
3. *tied − flat < +5 on mirror.* **Fired.** Tied K=4 minus flat K=1 is +0.98 / −0.49 (mean +0.25). An implementation audit is due.
4. *Pool availability differs.* Not fired.
5. *More than 1 pt spread on saturated splits.* Not fired at native depth (maximum 0.97), but the guard is void because nothing is saturated.
6. *Reread drops more than 5 pt at K=6/8.* Not fired. Every arm varies by at most 1.6 pt over K ∈ {1,…,8}.

By my registered `if_refuted` rule, later arms should re-base on tied. The data go further: flat is at least as good.

## 3. Diagnosis

**D1. Arm differences are below resolution.** The binomial standard error at p ≈ 0.78, n = 512 is 1.8 pt. The same arm differs by about 2.3 pt between seeds. All arm contrasts are 1–4 rows (at most 0.8 pt). "Flat beat the others" is therefore a statement of non-inferiority at a quarter of the core visits, not a ranking.

**D2. The recurrence is functionally inert.** Three observations support this:

- Flat, trained at K=1, is unchanged when run at K=8 (0.7930 and 0.7617). The loop updates δ_k = F(z_k) − z_k must then lie close to the readout's null space: R(z_k + δ_k) ≈ R(z_k).
- Within a seed, batch losses at steps 40, 80 and 120 agree across arms to about 0.02 (for example 0.354–0.373 at step 40). The batch, not the arm, determines the loss.
- Tied costs the same wall time as flat (11.8 s) despite four times the visits. The core is 50,240 of 653,506 parameters (7.7%) and a negligible share of compute.

The model is an encoder with a small residual perturbation. A terminal-only loss over 960 examples gives the loop nothing it must compute.

**D3. Identical parameter counts.** Reread changes the function (step-1 loss 0.5729 vs 0.5762) and the cost (3.4× wall time) but adds zero counted parameters. Either the reread path is parameter-free or weight-shared, or its module is allocated in every arm. The receipts cannot distinguish these. Either way, reread is dominated at this budget: equal accuracy at over three times the cost.

**D4. Untied is clone-initialised.** Its step-1 loss equals tied's to 16 digits in both seeds. Untied therefore starts as tied and has had only 120 small steps to diverge, so the capacity control is weak.

**D5. Top-1 of about 0.78 is uninterpretable.** Initial losses of 0.21–0.58 are below ln 2. If the loss is a listwise cross-entropy (an inference), many menus are forced or tiny and contribute zero gradient. The lexical, random and step-0 offline top-1 values are missing.

**D6. One seed-specific hint.** In seed 137, mirror top-1 rises with K for tied (0.716 at K=1 to 0.784 at K=8) while `lcgrt_v1` falls (0.821 to 0.789). Seed 163 shows nothing of the kind. This is 5–14 rows, unreplicated, and I treat it as a hypothesis only.

**D7. Search.** Search results are separate from offline ranking: they are kernel-certified closures on archived accepted menus.

- Flat uses 396 actions on average, against 428 for lexical order and 203 for the oracle. It removes 32 of the 225 excess actions (14%).
- Tied, untied and reread (425–429) are indistinguishable from lexical order.
- Each of the eight neural runs closes 31/32. The Wilson 95% interval for 31/32 is [0.84, 0.99], so this is not a demonstrated regression against 32/32.
- Lexical and oracle close every root from the same menus. The neural miss is therefore a ranking or budget failure, not a pool miss.
- Eight of eight runs missing exactly one root suggests a common cause, but aggregates cannot confirm it is the same root. Candidates: a decoy subtree ranked first that exhausts the 48-action budget, input truncation on a large context, or tie-handling. Per-root receipts are needed.
- Flat appears to have been searched at loops = 4, off its training depth.
- The replay kernel is Lean 4.35; the data authority was Lean 4.19.0. This should be recorded even though the fragment is `apply`/`constructor` only.

**D8. Pool versus rank.** Availability is 1.0 on all 512 menus, so every one of the roughly 110–120 errors per model is a ranking error. This pilot says nothing about pool misses on real goals.

## 4. New training objectives

Notation: menu candidates a with scores s_a and p = softmax(s). c_a is Lean's minimal proof cost through a (∞ if any child is unprovable). h_a is the derivation height from the same least fixpoint over `table`. The positive is "+".

**A. Cost-tempered listwise loss.** The `alt` skeleton has valid but longer derivations, which one-hot cross-entropy treats as wrong.

- Target: q_a ∝ 1[c_a < ∞] · exp(−(c_a − c_min)/τ).
- Loss: L_A = −Σ_a q_a log p_a.
- Gradient: ∂L_A/∂s_a = p_a − q_a.
- As τ → 0 this recovers the one-hot loss. Provable alternatives stop receiving a full negative push.

**B. Waste-weighted pairwise loss, aligned with actions tried.** Let w_a be the number of Lean calls a score-ordered search spends under dead candidate a before backtracking (1 for `dead`, 2–4 for `deep`).

- Loss: L_B = Σ_{a: c_a = ∞} w_a · log(1 + exp(s_a − s_+)).
- Gradients: ∂L_B/∂s_a = w_a σ(s_a − s_+), and ∂L_B/∂s_+ = −Σ_a w_a σ(s_a − s_+).
- Since log(1 + eˣ) ≥ ln 2 · 1[x ≥ 0], L_B / ln 2 upper-bounds the wasted actions Σ_a w_a 1[s_a ≥ s_+]. This is the quantity separating 396–429 from 203.

**C. Height-truncated provability, a depth-identifying target.** Backward chaining on Horn clauses is the least fixpoint of the immediate-consequence operator. Give each loop k a per-candidate logit v_a^{(k)} with a target that changes with k:

- Target: y_a^{(k)} = 1[c_a < ∞ and h_a ≤ k]. It is monotone in k and stationary once k ≥ h.
- Loss: L_C = Σ_k Σ_a BCE(σ(v_a^{(k)}), y_a^{(k)}).
- Gradient: ∂L_C/∂v_a^{(k)} = σ(v_a^{(k)}) − y_a^{(k)}.

For a tied core with J_i = ∂F/∂z at z_{i−1} and g_k = ∂ℓ_k/∂z_k:

∇_θ L = Σ_k Σ_{j ≤ k} (∂F/∂θ at z_{j−1})ᵀ · (J_{j+1}ᵀ ⋯ J_kᵀ) · g_k

- Terminal-only training keeps only k = K. Visit j is reached through K − j Jacobians, and a readout-null core (D2) is a stationary solution.
- Under L_C, every visit gets a direct j = k term. Because y^{(k)} ≠ y^{(k+1)} below the fixpoint, an identity-like core cannot fit.
- Targets at consecutive depths are coprime, which is the identifying condition in the alias argument. The learned step should be one propagation round, so more loops means more rounds.

It also supplies about |menu| bits per state per loop, and a "none" probability Π_a (1 − σ(v_a)) for off-path states.

**D. Fixed-point term for extrapolation.** For K ≥ h_root: L_D = ‖F(z_K) − z_K‖² / ‖z_K‖². With the denominator stop-gradiented, ∇_{z_K} L_D = 2 (J − I)ᵀ (F(z_K) − z_K) / ‖z_K‖². It makes surplus loops harmless.

**Proposed total (to be registered):** L = L_A + 0.5 L_B + 0.25 L_C + 0.05 L_D.

## 5. Architecture proposal: FRT-v2 (unregistered)

Pilot bottlenecks addressed: the 7.7% core, uncounted rereading, lexical inputs under alpha-renaming, and the absence of per-candidate state.

- **Input.** Atom, fact and rule nodes with same-atom and premise/conclusion incidence attention biases. Atoms get per-example random identifiers, since names carry no meaning. Earlier campaigns found graph incidence mattered.
- **Slots.** One per menu candidate (permutation-equivariant), one per frontier goal, 8 free workspace slots, plus GOAL, VALUE and NONE.
- **Core.** Two tied blocks at d = 96. Each has slot self-attention, a separately counted cross-attention to c, and a feed-forward layer.
- **Update.** A learned gate replaces fixed schedules: z_{k+1} = z_k + g_k ⊙ (u_{k+1} − z_k), with g_k = σ(W[z_k; u_{k+1}]). RLT and constant damping are special cases.
- **Depth.** K ~ U{3,4,5} in training; evaluation at K up to 8, with a halt when v^{(k)} stabilises.
- **Heads.** Rank s_a, per-loop provability v_a^{(k)}, log-cost, and none.

Approximate parameter budget:

| component | parameters |
|---|---:|
| Tied core (2 blocks × ~149k) | ~299k |
| Gate | ~19k |
| One encoder block | ~112k |
| Embeddings and heads | ~7k |
| **Total** | **~0.44M** |

The core would be about 73% of parameters, and visits become the dominant compute.

## 6. Next registered arm: `value_aux`

**Why this arm.** The diagnosis says the limit is supervision, not architecture. Only `value_aux` and `shuffled_aux` change the objective. The cost target c(a) = 1 + Σ size[g′] is the registered proxy for objectives A and C: fitting it requires information about subtree depth, which the rank label does not demand.

**Why not the others.**

- `coprime` alone targets a depth instability that was not observed.
- `answer_rlt` and `answer_damp` damp a loop that is already inert.

**Design.**

- Arms: `value_aux`, `shuffled_aux`, `coprime`, on seeds 137 and 163 with the identical schedule.
- Anchors: the existing `reread`, `flat` and `tied` cells.
- Contrasts: value_aux − shuffled_aux isolates cost information; value_aux − coprime isolates the auxiliary term.
- Evaluation: K ∈ {1,…,8}, by source; search with per-root receipts.
- Pre-run checks: the cost-loss scale (an unnormalised regression at weight 0.25 could swamp a rank loss of 0.1–0.5) and null-cost handling.

**Predictions (80% intervals).**

| quantity | expected | interval |
|---|---:|---|
| value_aux − shuffled_aux, top-1 at K=4 | +0.4 pt | [−1.5, +2.5] |
| value_aux − coprime, top-1 at K=4 | +0.4 pt | [−1.5, +2.5] |
| value_aux − flat, top-1 at K=4 | −0.2 pt | [−2.5, +2.0] |
| Depth spread over K ∈ {3,…,8} | ≤ 2 pt | – |
| Pool availability delta | 0 | exact |
| Closure, value_aux − coprime | 0 roots | [−1, +1] |
| Actions tried, value_aux − coprime | −5 | [−35, +25] |

I put about 15% on value_aux beating both controls by at least 1 pt in both seeds. With two seeds and 512 rows the minimum detectable effect is about 1.5 pt, so this remains pilot evidence.

**Refutation.**

- value_aux − shuffled_aux below +1.0 pt, or opposite signs across seeds.
- shuffled_aux − coprime at least as large as value_aux − coprime (regularisation only).
- value_aux at or below flat's 0.78125.
- Any pool difference.
- Depth spread above 3 pt.
- Parameter receipts inconsistent with a counted cost head.
- Search actions at or above 428.

**Independent of the outcome.** Run the implementation audit, a 120/480/1920-update ladder for flat and tied, and the fresh lineage-disjoint pool-miss audit. No arm is promoted automatically.
