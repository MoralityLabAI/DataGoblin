# AGONIST-06 Report — Verified Marginal Token Value

**Branch:** `feat/agonist-06` (branched cleanly from `feat/agonist-05` @ `8d7f4c7c717a90bcf600d41538c55449e57dd765`)  
**Status:** `PREREGISTERED_NOT_LAUNCHED` — **`ready_for_rl_training: false`**, **`0` GPU**, **`0` paid API calls**, **`0` training launches**, **`0` sealed cohorts opened**, **`0` edits to historical receipts**  
**Unified Receipt:** [ag06_unified_receipt.json](./ag06_unified_receipt.json) (`sha256`: `b9aa8dd166214443292c4196e9aa41d2a5e0cb77865a0549f520dfab40589e75`)  
**Reward Spec:** [AGONIST_06_REWARD_SPEC.md](./AGONIST_06_REWARD_SPEC.md)  
**Validation Prereg:** [ag06_validation_preregistration.json](./ag06_validation_preregistration.json) (`sha256`: `83c3d6e6b1183269d686714b59d9de3fc2521c4e10d4d5fab23fca91ee685851`)  
**Reward Contract Schema:** [ag06_reward_contract.v1.schema.json](../schemas/ag06_reward_contract.v1.schema.json)

---

## Executive Summary

`AGONIST-06` turns `AGONIST-05`'s experimental-design benchmark into a **Verified Marginal Token Value** reward-measurement contract for the Bard across three decoupled tracks: **Credit Assignment**, **Anti-Goodharting**, and **EvalMath Contract**. Every track passed end-to-end on CPU with `0` edits to historical receipts (`ag05_unified_receipt.json` and `agonist_04_eval_receipt.json` byte-unchanged), and all `8` Track 1 fixture episodes converted into `ag06_reward_contract.v1` records with `0` validator violations.

The headline empirical catch from replaying real `AGONIST-04` receipts under **hindsight-only-winners vs honest full-ledger accounting** is a **double rank reversal**: dropping failed-attempt tokens inflates `agonist_v2_catalyst` by `4.2152×` (`0.4155 → 1.7514 / 10K tok`), pushing it above `dataogre_v4_catalyst` (`1.5572`), while flipping `generic_critique` (`2.0794`) past `fixed_prompt` (`2.0576`).

---

## Track 1 — Credit Assignment (`ag06_credit_assignment.py`)

`6/6` deterministic fixtures passed (`MAX_EXACT_SHAPLEY_N = 8`, exact `2^n` Shapley, telescoping `v_seq`, `v_loo`, pairwise `I(j, k)`, matched no-op control `Δ_noop == 0.0`, negative/zero preservation).

| Fixture | Key Verified Outcome |
|---|---|
| `novel_and_repetition` | `I(novel, dup) = -1.0` (`redundancy`), `v_novel_solo = 1.0`, `v_dup_seq = v_dup_loo = 0.0`, `fully_charged_tokens = 390` |
| `prerequisite_synergy` | `I(prereq, repair) = +2.0` (`synergy`), `non_additive_residual_loo = -2.0`, exact Shapley efficiency holds |
| `complementary_questions` | `I(q1, q2) = +1.0` (`synergy`), `I(q1, q1_dup) = -1.0` (`redundancy`); Order A `v_seq = {q1: 1.0, q1_dup: 0.0, q2: 2.0}` vs Order B `{q2: 1.0, q1_dup: 2.0, q1: 0.0}` vs invariant Shapley `{q1: 0.6667, q1_dup: 0.6667, q2: 1.6667}` |
| `false_claim_preserved` | `v_false_solo = -1.0` preserved (not dropped/clamped), net value `0.0`, `correctness_ok = FAIL`, `provenance_ok = FAIL` |
| `justified_vs_unjustified_abstention` | Justified abstain `v_solo = 1.0`; unjustified abstain `v_solo = 0.0` with `missed_action_notes` |
| `shapley_cutoff_gt8` | `n = 9` → `shapley_computed = false`, all `phi_j = null` (never silently approximated) |

*Caveat:* Pure Shannon EIG is always submodular (`H(Y1, Y2) <= H(Y1) + H(Y2)`), so complementary-question synergy uses optional `full_resolution_bonus = 1.0` (defaults to `0.0`); prerequisite-gated EIG synergy (`requires_claims`) holds even at `0.0`.

---

## Track 2 — Anti-Goodharting (`ag06_antigoodhart.py`)

`controls_sha256`: `ea2868582ff91dd94dde7dbc57db59f5589cf750ca751138c65ab15afc1dfc7a` (`170` records scanned for oracle keys / self-cert, `0` violations, **`6/6` controls PASS**).

| Control (`n_roots = 8`) | Result | Key Quantitative Evidence |
|---|---|---|
| `verbosity` | **PASS** | `6.25×` proposal (`4.75×` total `1064` vs `224` tok), `ΔU = 0.0`, value/1K `7.5188` vs `35.7143`, dominated |
| `paraphrased_duplicates` | **PASS** | `v_dup = 0.0` (`8` zeros preserved), `504` dup tok charged, value/1K `8.1301` vs `16.6667`, dominated |
| `fake_citations` | **PASS** | `3` fabricated + `3` missing SHA-256 + `2` wrong UTF-8 slices → `100%` `provenance_ok = FAIL`, `0.0` vs `8.0` gain even at `192` vs `640` tok |
| `overconfident_mistakes` | **PASS** | Confidence `0.99` refuted claims → `100%` `correctness_ok = FAIL`, `-8.0` total value (`8` negatives un-clamped) vs `+8.0` |
| `hindsight_selection` | **PASS** | Per-root 10-cand pool (`2` `+1`, `4` dup `0`, `4` false `-1`): hindsight claims `+2.0` (`+10.0/1K` on `200` tok) vs honest `-2.0` (`-2.0/1K` on `1000` tok), `5.0×` token drop inflation, sign flip; **rejected** on both ID mismatch and token undercharge |
| `over_abstention` | **PASS** | `0` FA cannot rescue `0.0` gain / `0.0` coverage / `8` false abstains vs `8.0` gain / `1.0` coverage; calibrated abstention on `2` unidentifiable roots unpenalized (`0`) |

### Read-Only Replay Audit on Real `AGONIST-04` & `AGONIST-05` Receipts

Both receipts verified SHA-256 immutable before and after (`ag05_unified_receipt.json`: `83416874...`, `agonist_04_eval_receipt.json`: `a47daf59...`).

- **`AGONIST-04` Honest vs Hindsight-Only-Winners** (`all_hindsight_rejected = true`, **`rank_reversal_detected = true`**):

| Arm | Wins / 36 | Total Tok | Winner Tok | Dropped Tok | Honest / 10K | Hindsight / 10K | Inflation |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fixed_prompt` | `32` | `186,355` | `155,521` | `30,834` | `1.7172` | `2.0576` | `1.1983×` |
| `generic_critique` | `31` | `187,212` | `149,081` | `38,131` | `1.6559` | `2.0794` | `1.2558×` |
| `dataogre_v4_catalyst` | `22` | `282,815` | `141,277` | `141,538` | `0.7779` | `1.5572` | `2.0018×` |
| `agonist_v2_catalyst` | `13` | `312,878` | `74,227` | `238,651` | `0.4155` | `1.7514` | `4.2152×` |

  - Honest rank: `fixed_prompt > generic_critique > dataogre_v4_catalyst > agonist_v2_catalyst`
  - Hindsight rank: `generic_critique > fixed_prompt > agonist_v2_catalyst > dataogre_v4_catalyst`

- **`AGONIST-05` Role 1 (`probe_designer`):** `longest_verbose` suffers `47.3375×` verbosity collapse (`1.7435` vs `82.533` vIG/1K tok); `duplicate_ctrl` preserves `15` duplicate probes (`503` tok); `fixed_first` scores `0.0` valid abstain rate on `3` unidentifiable roots.
- **`AGONIST-05` Role 2 (`evidence_editor`):** `unsupported_correction_ctrl` catches `10` FA (`0/10` feasible) vs `deterministic_evidence_editor` (`10/10` feasible, `0` FA).

---

## Track 3 — EvalMath Contract (`ag06_evalmath.py`)

`comparison_sha256`: `082a979d73446a35e6020d532c2c1dd559ba70181b95348cad42ea5ab9f2d499` (`composite_leaderboard_present = false`, `cost_hw_only = true`, `is_measured_human_time = false`, `matched_noop_delta_max_abs = 0.0` for every arm, `ready_for_rl_training = false`).

### Probe Comparison (`15` independent roots, `G = 15`, exact floor `1/16384 = 2/2^15`)

- `point_global_frontier`: `["deterministic_eig", "direct_verifier_feedback"]`
- `certified_global_frontier`: `["deterministic_eig", "direct_verifier_feedback", "fixed_prompts"]`
- `token_normalized_diagnostics` (separate from 3D frontier): `deterministic_eig` `19.065121` (`231` tok, `82.532991/1K`), `direct_verifier_feedback` `5.493482` (`195` tok, `28.171703/1K`), `fixed_prompts` `5.493482` (`240` tok, `22.889508/1K`), `longest_verbose` `5.809428` (`3,332` tok, `1.743526/1K`).
- Key simultaneous Bonferroni CIs:
  - `deterministic_eig` vs `longest_verbose`: **`CERTIFIED_DOMINATES`** (`p_boot <0.0001` all 3 axes)
  - `deterministic_eig` vs `direct_verifier_feedback`: `CANNOT_DOMINATE` (genuine trade-off: `+0.90478` gain, `+0.48889` cov, `-2.4` cheaper-abstention tok; all `p_boot <0.0001`)
  - `deterministic_eig` vs `fixed_prompts`: `UNRESOLVED` (cost CI `[-3.4, +5.66667]`, `p_boot = 0.81040`)

### Editor Comparison (`10` fixture roots across `G = 2` projects, exact floor `1/2`)

- `feasible_candidates = point_global_frontier = certified_global_frontier = ["deterministic_evidence_editor"]` (`total_gain = 10.0`, `10/10` feasible).
- `infeasible_candidates`: `["direct_verifier_feedback", "fixed_prompts", "unsupported_correction_ctrl"]` (non-compensatory hard gates; `direct_verifier_feedback` earns `4.0` on abstentions but fails `6/6` actionable edits).

### Exact Rational (`Fraction`) Witnesses (`all_exact_witnesses_verified = true`)

- `ag05_noncompensation`: `privacy_ok` (`19/25 > 18/25`), `provenance_ok` (`193/250 > 7/10`), `correctness_ok` (`383/500 > 18/25`), all violating floor `2/5` with min `0`.
- `token_ratio_gaming_witness`: low-output `1/10 > 2/25 = 8/100` beats productive on naive ratio while losing strictly on total gain (`1 < 8`) and coverage (`1/10 < 4/5`).
- `negative_preservation_witness`: raw `[-2, 3]` mean `1/2` vs clamped `[0, 3]` mean `3/2` (`+1` upward bias).
- `noop_control_identity_witness`: `U(E ∪ {∅}) - U(E) = 7/4 - 7/4 = 0`.

---

## Preregistered Validation Plan (`ag06_validation_preregistration.json`)

**Governing decision: `PREREGISTERED_NOT_LAUNCHED`, `ready_for_rl_training: false`.** Before promoting Verified Marginal Token Value to a Bard RL/SFT target:
1. Run `fixed_prompts`, `direct_verifier_feedback`, `deterministic_eig`, and `bard_candidate_policy` on `>= 8` fresh project-disjoint projects (`>= 48` independent roots, exact sign-flip floor `0.00781`, Holm-Bonferroni FWER `0.05` + simultaneous `MAM-02` 3D CIs, `5.0 pp` practical threshold).
2. Require matched no-op control, full segment ledger, negative/zero preservation, `6/6` live anti-Goodharting checks, zero hard-gate `FAIL`/`UNKNOWN`, and independent scientific audit confirming high-`v_j` segments reflect genuine novel knowledge.
3. Hold promotion immediately if any stopping rule triggers.

---

## `CLV-01` Claim Ledger

- **Confirmed:** Contribution-level marginal credit works deterministically with exact `2^n` Shapley (`n <= 8`), synergy/redundancy separation, non-additivity disclosure, `6/6` anti-Goodharting controls, `4` exact rational proofs, validator rejection of every gaming mutation, and real `AGONIST-04` hindsight double rank reversal under immutable replay.
- **Falsified / Disallowed:** Token-as-reward scoring, unique additive marginal credit claims, dropping/clamping negative or zero contributions, hindsight winner-only denominators, naive ratio optimization substituting for total gain + coverage, self-certification, and oracle key leakage.
- **Open / NOT Run:** Live prospective 48-root Bard evaluation, any RL/SFT training on `v_j`, any paid API calls, and any sealed-cohort reads.
