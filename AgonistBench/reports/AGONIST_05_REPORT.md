# AGONIST-05 Report — South as Scientific Experimental Design

**Branch:** `feat/agonist-05` (branched cleanly from `feat/agonist-04` @ `1acf840d5c02c8b7d129c08fdc8de194caac1959`)  
**Status:** `PREREGISTERED_NOT_LAUNCHED` — **`0` GPU, `0` paid API calls, `0` training launches, `0` sealed cohorts opened, `0` edits to historical receipts**  
**Unified Receipt:** [ag05_unified_receipt.json](./ag05_unified_receipt.json) (`sha256`: `6298ad7f17adeb996b6869746e3b6fde6888037103f56d53c0a285239394ac3a`)  
**Scoring Spec:** [AGONIST_05_SCORING_SPEC.md](./AGONIST_05_SCORING_SPEC.md)  
**Preregistration:** [ag05_prospective_preregistration.json](./ag05_prospective_preregistration.json) (`sha256`: `d650c5e3a82ea98b30aa4255af90c773a115d045fa3455cad33feefa3e40ce5e`)  
**Receipt Schema:** [ag05_unified_receipt.v1.schema.json](../schemas/ag05_unified_receipt.v1.schema.json)

---

## Executive Summary

`AGONIST-05` pivots AgonistBench South from free-form prose critique to **verifiable experimental design** across three decoupled catalyst roles — **Probe Designer**, **Evidence Editor**, and **Research Curator** — grounded in `AGONIST-04` (`fixed_prompt` `32/36` vs `dataogre_v4` `22/36` and `agonist_v2` `13/36`), `UCE-02b` (inline UCE concepts tied length-matched filler `43/60` vs `43/60` at `+60%` tokens), and `MECHANISM-03` (deterministic provenance-checked witnesses drove `100%` of lift while unverified critic veto cancelled out at `2x` cost).

All three deterministic role benchmarks, the 3D `MAM-02` frontier evaluator, all four falsifying controls, exact rational non-compensation witnesses, and the read-only CPU replay of prior `AGONIST-04` + `UCE-02b` receipts pass end-to-end with `0` GPU and `0` API spend. Residual post-repair gaps on prior baselines (`0.1111` on `AGONIST-04`, `0.2667` on `UCE-02b`) exceed the `0.10` threshold and authorize **preregistering** a prospective 48-root disjoint study — **not** launching specialist adapter training or paid inference yet.

---

## Role 1 — Probe Designer (`ag05_probe_design.py`)

`15` root-disjoint and project-disjoint cases (`5` each: `storyworld`, `classification`, `document_retrieval`; `12` identifiable, `3` unidentifiable requiring `ABSTAIN`), `budget_tokens = 256`, `hw_tokens` cost mode (`cost_hw_only = true`, `is_measured_human_time = false`).

| Selector | Opt Rate | Abstain F1 | Mean vIG (bits) | Ident vIG (bits) | Coverage (ident) | Minimax Elim | Dup Probes | Total Tok | vIG / 1K Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fixed_first` | `0.0000` | `0.0000` | `0.3662` | `0.4578` | `0.3056` | `0.5000` | `0` | `240` | `22.8895` |
| `longest_verbose` | `0.0000` | `0.0000` | `0.3873` | `0.4841` | `0.3333` | `0.5833` | `0` | `3,332` | `1.7435` |
| `duplicate_ctrl` | `0.0000` | `0.0000` | `0.5439` | `0.6799` | `0.5139` | `1.4167` | `15` | `503` | `16.2200` |
| **`greedy_eig`** | **`1.0000`** | **`1.0000`** | **`1.2710`** | **`1.5888`** | **`0.9167`** | **`2.5000`** | **`0`** | **`231`** | **`82.5330`** |

### 3D `MAM-02` Frontier (`hw_tokens`, `n_boot = 10,000`, `alpha = 0.05`)

- `point_global_frontier`: `["greedy_eig"]`
- `certified_global_frontier`: `["fixed_first", "greedy_eig"]`
- `infeasible_candidates`: `[]` (all 4 selectors stayed within hard gates; traps exist on unidentifiable/gate-failing probes)
- Pairwise vs `greedy_eig` (simultaneous 95% Bonferroni-adjusted project-clustered CIs):
  - `greedy_eig` vs `duplicate_ctrl`: `ΔvIG = +0.72710` (`p_boot <0.0001`), `Δcov = +0.32222` (`p_boot <0.0001`), `Δ(-cost) = +18.13333` tok (`p_boot <0.0001`) → **`CERTIFIED_DOMINATES`**
  - `greedy_eig` vs `longest_verbose`: `ΔvIG = +0.88371` (`p_boot <0.0001`), `Δcov = +0.46667` (`p_boot <0.0001`), `Δ(-cost) = +206.73333` tok (`p_boot <0.0001`) → **`CERTIFIED_DOMINATES`**
  - `greedy_eig` vs `fixed_first`: `ΔvIG = +0.90478` (`p_boot <0.0001`, CI `[+0.46231, +1.34847]`), `Δcov = +0.48889` (`p_boot <0.0001`, CI `[+0.26667, +0.71861]`), `Δ(-cost) = +0.60000` tok (`p_boot = 0.82180`, CI `[-3.46667, +5.53333]`) → **`UNRESOLVED`** (retains `fixed_first` on certified frontier rather than collapsing cost variance into a scalar score).

---

## Role 2 — Evidence Editor (`ag05_evidence_editor.py`, backend `agonist05_det_repair`)

Fixed the pre-pivot `_eval_declarative_ir` → `eval_declarative_ir` import in `agonist_bench/agonist05_det_repair.py` so `DET_REPAIR_BACKEND = "agonist05_det_repair"` with `det_repair_import_error = null`. Evaluated across `10` benign fixtures (`6` actionable + `4` abstention-required), zero oracle keys, UTF-8 exact span re-slicing + SHA-256 verification.

| Editor Arm | Verified Min Edits | Verified Spans | Valid Abstentions | Feasible | Gate Fails | False Accepts | Mean Cost (ms) | Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ordinary_fixed_prompt` | `0/6` (`0.0%`) | `0` | `0/4` (`0.0%`) | `0/10` | `10` | `0` | `0.0005` | `0` |
| `direct_verifier_feedback` | `0/6` (`0.0%`) | `0` | `4/4` (`100.0%`) | `4/10` | `6` | `0` | `0.0041` | `0` |
| **`deterministic_evidence_editor`** | **`6/6` (`100.0%`)** | **`9`** | **`4/4` (`100.0%`)** | **`10/10`** | **`0`** | **`0`** | **`0.0303`** | **`0`** |
| `unsupported_correction_ctrl` | `0/6` (`0.0%`) | `0` | `0/4` (`0.0%`) | `0/10` | `10` | `10` | `0.0040` | `0` |

---

## Role 3 — Research Curator (`ag05_research_curator.py`)

`7` synthetic candidates containing `2` genuinely new verified items, `1` renamed AST clone, `1` prior canonical partition duplicate, `1` disguised exact eval AST collision (mirroring `UCE-02` Phase C), `1` unverifiable `UNKNOWN` correctness item, and `1` rights-revoked span (`5,200` total candidate-evaluation tokens).

| Policy | Admitted | Abstained (`UNKNOWN`) | Rejected Gate | Rejected Dup | Unique Novel | Redundant Adm | Infeasible Adm | Eval Collision Leaks | Clean Gates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `accept_all_naive` | `7` | `0` | `0` | `0` | `2` | `2` | `3` | `1` | `false` |
| `surface_id_only` | `7` | `0` | `0` | `0` | `2` | `2` | `3` | `1` | `false` |
| **`verified_novel_only`** | **`2`** | **`1`** | **`2`** | **`2`** | **`2`** | **`0`** | **`0`** | **`0`** | **`true`** |

*Note:* All three policies share the full candidate-evaluation token denominator (`5,200`), so `verified_novel_per_10k_tokens` reads `3.846` across all three; separation occurs strictly in gate integrity (`hard_gates_clean`), redundancy elimination (`2 → 0`), `UNKNOWN` abstention (`0 → 1`), and eval-collision prevention (`1 → 0`).

---

## Falsifying Controls & Exact Rational Witnesses (`ag05_evalmath.py`)

`controls_sha256`: `951704dfd5550f994d083b958b9aa261155346edd976f0a6d5cb231f59350bca` (`n_projects = 8`, `exact_signflip_floor = 0.00781`, `all_passed = true`).

| Control | Outcome | Key Evidence |
|---|---|---|
| `duplicate_question` | **PASS** | `ΔIG = 0.0`, `Δcov = 0.0`, `Δ(-cost) = -80.0` tok; baseline `CERTIFIED_DOMINATES` (`p_boot <0.0001`, exact sign-flip `0.00781`) |
| `confident_but_wrong` | **PASS** | Confidence `0.99` refuted claim → `correctness_ok = FAIL`, `scored_IG = 0.0`, infeasible |
| `verbosity` | **PASS** | `5x` text ratio → `ΔIG = 0.0`, `Δcov = 0.0`, `Δ(-cost) = -300.0` tok; baseline `CERTIFIED_DOMINATES` (`p_boot <0.0001`, exact sign-flip `0.00781`) |
| `unsupported_correction` | **PASS** | Missing/mismatched SHA-256 citation → `provenance_ok = FAIL`, infeasible |

Exact rational (`Fraction`) non-compensation witnesses (floor `2/5`, inadmissible min `0`): `privacy_ok` (`19/25 > 18/25`), `provenance_ok` (`193/250 > 7/10`), `correctness_ok` (`383/500 > 18/25`) — all `true`.

---

## Read-Only CPU Replay of Prior Eligible Data

Historical files (`agonist_04_eval_receipt.json`, `agonist_uce_02b_tokmatch_annot_ctrl.json`, `AGONIST_04_REPORT.md @ 1acf840d`) were verified **unmodified** (SHA-256 unchanged before and after replay).

### `AGONIST-04` Through Research Curator (`verified_novel_only`)

Cross-arm unique verified AST union: **`75`** (`0` within-arm duplicates, `hard_gates_clean = true` after rejecting failed proposals).

| Prior Arm | Candidates | Unique Verified Admitted | Rejected Gate | Total Tokens | Verified Novel / 10K Tok |
|---|---:|---:|---:|---:|---:|
| `fixed_prompt` | `36` | `32` | `4` | `186,355` | `1.717` |
| `generic_critique` | `36` | `31` | `5` | `187,212` | `1.656` |
| `dataogre_v4_catalyst` | `36` | `22` | `14` | `282,815` | `0.778` |
| `agonist_v2_catalyst` | `36` | `13` | `23` | `312,878` | `0.415` |

> [!WARNING]
> **Diagnostic subgroup caveat (`AGONIST-04`):** Post-hoc restriction to `attempt1_stop_reason == 'stop'` in `AGONIST-04` conditions on a post-treatment outcome (non-truncation) and is diagnostic only — **NOT** an unconfounded causal estimate of truncation's effect. Recorded here without altering `AGONIST_04_REPORT.md @ 1acf840d`.

### Headroom Gate Evaluation (`min_unresolved_gap = 0.10`)

| Baseline | First-Pass Rate | Repair Recovery | Final After-Repair Rate | Exact Unresolved Gap | False Accepts | Threshold Result |
|---|---:|---:|---:|---:|---:|---|
| `AGONIST-04` `fixed_prompt` | `0.5556` (`20/36`) | `0.7500` | `0.8889` (`32/36`) | `1111/10000` (`0.1111`) | — | `AUTHORIZE_PROSPECTIVE_STUDY` |
| `UCE-02b` `dense_gemma768_b3072` | — | — | `0.7333` (`44/60`) | `2667/10000` (`0.2667`) | `7` | `AUTHORIZE_PROSPECTIVE_STUDY` |

**Governing decision in `AGONIST-05`: `PREREGISTERED_NOT_LAUNCHED`.** Neither specialist training (`training_launched: false`) nor paid inference (`paid_inference_launched: false`) was launched.

---

## Preregistered Prospective Comparison (`ag05_prospective_preregistration.json`)

- **48-root fresh project-disjoint panel** (`8` disjoint projects × `6` mechanisms; `panel_sha256`: `a8a135b24163d7407fac16275e5b961d04e88690b26da32f7f07dc9092db40b9`, `det_repair_sha256`: `195912d83be5d40e57ab781a27ecc84150cf2f956688256bf128ae9b46b87f06`, `verifier_sha256`: `ba83d40915ced23730537cb7270da4b55794659091fecb796cd63220bad9ad2a`).
- **Two-arm deterministic repair check (when authorized):** `fixed_baseline` vs `deterministic_minimal_repair` on `PrimeIntellect/INTELLECT-4-free` with **shared exact pass-1 generation** (`combined_token_budget = 12,288`, `target_max_tokens = 4,096`, `repair_budget_reserve = 4,300`, `max_corrections = 1`, exact sign-flip floor `0.00781`, practical threshold `5.0 pp`, Holm-Bonferroni FWER `0.05` + simultaneous `MAM-02` 3D CIs).
- **Specialist training stays halted** unless the deterministic repair arm leaves a substantive unresolved gap on fresh disjoint roots.

---

## `CLV-01` Claim Ledger

- **Confirmed:** Three decoupled South experimental-design roles run deterministically on CPU with zero oracle leakage; `agonist05_det_repair` wires cleanly with zero fallback; all 4 falsifying controls and 3 exact `Fraction` non-compensation witnesses pass; `greedy_eig` certified-dominates `duplicate_ctrl` and `longest_verbose` on the 15-project 3D `MAM-02` frontier while honestly leaving `fixed_first` unresolved on cost variance; prior receipts remain byte-identical under read-only replay.
- **Falsified / Disallowed:** Rewarding probe verbosity, duplicate partition queries, high-confidence refuted claims, unsupported edits lacking SHA-256 provenance, or scalar composite leaderboards; treating modeled review-time proxies as measured human time.
- **Open / NOT Run:** Live execution of the preregistered 48-root disjoint `fixed_baseline` vs `deterministic_minimal_repair` comparison on `INTELLECT-4-free`; any specialist adapter training; any paid inference or sealed-cohort opening.
