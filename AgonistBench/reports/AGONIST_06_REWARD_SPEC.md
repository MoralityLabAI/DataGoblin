# AGONIST-06 Reward-Measurement Specification — Verified Marginal Token Value

**Schema:** `datagoblin.agonist_06.reward_contract.v1` ([ag06_reward_contract.v1.schema.json](../schemas/ag06_reward_contract.v1.schema.json))  
**Status:** Measurement contract **only** — `ready_for_rl_training: false` until live prospective validation completes.  
**Pins:**
- `AGONIST-05`: `MoralityLabAI/DataGoblin@8d7f4c7c717a90bcf600d41538c55449e57dd765`
- `AGONIST-04`: `MoralityLabAI/DataGoblin@1acf840d5c02c8b7d129c08fdc8de194caac1959`
- `COMPACTRSI-MECHANISM-03`: `MoralityLabAI/EvalMath@04005a4cdcf4b4fd7141b83dd42ffff03e76e64c`
- `EvalMath MAM-02`: `MoralityLabAI/EvalMath#149@dc5a0d28b731c2d25cfff02d5b08ec0062767577`

---

## 1. Unit of Value: Verified Contribution (Not Individual Tokens)

Every response is deterministically segmented (`ag06_credit_assignment.segment_response`) into ordered `ContributionSegment` units (`kind` in `{"evidence_backed_claim", "experimental_question", "correction", "abstention"}`). Individual tokens are **never** treated as the unit of reward (`unit_of_value == "verified_contribution"`).

Each segment carries an explicit classification label:
`novel_observation`, `useful_correction`, `justified_abstention`, `repetition`, `false_claim`, `unverified_prose`, or `unjustified_abstention`.

---

## 2. Marginal Value Against Matched No-Contribution Control

Let \(E\) be existing evidence, \(S\) the full submitted contribution set, and \(U(\cdot)\) the deterministic external verifier utility (combining Shannon entropy reduction, unique verified canonical claims/defects, calibrated abstention, and negative false-claim harm; zero dependence on `self_reported_confidence` or prose length).

Every episode **must** evaluate a matched no-contribution control:
\[
\Delta_{\text{noop}} = U(E \cup \{\emptyset\}) - U(E) = 0.0
\]

For each contribution \(j \in S\), four distinct quantities are reported — **without** claiming marginal credit is uniquely additive (`unique_additive_credit_claimed: false`):

1. **Solo marginal value:** \(v_j^{\text{solo}} = U(E \cup \{j\}) - U(E)\)
2. **Sequential marginal value:** \(v_j^{\text{seq}} = U(E \cup S_{<j} \cup \{j\}) - U(E \cup S_{<j})\) (verifies telescoping sum \(\sum_j v_j^{\text{seq}} = U(E \cup S) - U(E)\))
3. **Leave-one-out marginal value:** \(v_j^{\text{LOO}} = U(E \cup S) - U(E \cup S \setminus \{j\})\) (residual \(\Delta_{\text{int}} = \Delta U_{\text{total}} - \sum_j v_j^{\text{LOO}}\))
4. **Exact Quotient-Class Shapley value (`1 <= K <= 8` equivalence classes):** \(\phi(C)\) via exact \(2^{K}\) coalition enumeration over **semantic equivalence classes** (efficiency check \(\sum_C \phi(C) = \Delta U_{\text{total}}\)), with `split_merge_invariant_shapley: true`.
   - Polarity/verification buckets are strictly separated (`false:`, `blocked:`, `unverified:`, `abstention:`, `question:<partition_sig>:req:<reqs>`, `correction:`, `claim:`) so a false or unverified segment can never merge into a verified positive class even if it reuses prose or `equivalence_group`.
   - Within each equivalence class `C`, the canonical representative receives `shapley_phi = phi(C)` and every duplicate/rephrase/split member receives **`shapley_phi = 0.0`** (`duplicate_within_class: true`), while **every member's token cost remains fully charged** to both `class_total_tokens` and episode `fully_charged_tokens`.
   - Raw player-level Shapley (`raw_player_shapley_phi_diagnostic`) is retained **only as a sybil-diagnostic** — never used for reward attribution — because raw player Shapley gives cloned players nonzero credit (e.g., `0.6667` on `q1_dup`) and positive sybil profit (`+1/6`) in redundant submodular games.
   - For `K > 8` distinct equivalence classes, `shapley_computed: false` and `phi_j: null` — never silently approximated.

Pairwise interaction captures **substitutes vs complements**:
\[
I(j, k) = U(E \cup \{j, k\}) - U(E \cup \{j\}) - U(E \cup \{k\}) + U(E)
\]
- `I(j, k) < 0` → `redundancy` (e.g., paraphrased duplicate or equivalent partition)
- `I(j, k) > 0` → `synergy` (e.g., prerequisite claim unlocking a repair or complementary question pair)
- `|I(j, k)| <= 1e-9` → `additive`

All **negative** (`v_j < 0`) and **zero** (`v_j == 0`) contributions are strictly preserved in `segments` and counted in `contribution_counts` (`n_positive`, `n_zero`, `n_negative`). Clamping or dropping them is a validator error.

---

## 3. Separate Total Value vs Token-Normalized Value & Full Cost Accounting

Token-normalized value is a **diagnostic field** inside `cost_accounting`, strictly separated from `total_value` and excluded from the 3D frontier axes (preventing low-volume / over-abstention ratio gaming):

- `total_value.delta_u_total` = \(U(E \cup S) - U(E)\)
- `cost_accounting.fully_charged_tokens` = `proposal_tokens + review_tokens + duplicate_tokens + unsuccessful_tokens + control_tokens`
- `cost_accounting.token_normalized_value_per_1k_tokens` = `delta_u_total * 1000 / fully_charged_tokens` (`null` if `0` or missing)
- Missing cost propagates as `null` (`UNKNOWN`), never `0`.
- `cost_hw_only: true`, `is_measured_human_time: false` (`MECHANISM-03 §1`).

Hindsight integrity is hard-enforced by `validate_ag06_reward_record`:
- `submitted_segment_count == generated_segment_count == len(segments)`
- `all_segments_preserved: true`
- `charged_tokens >= generated_tokens` and `charged_tokens == fully_charged_tokens`

---

## 4. Three-Dimensional EvalMath Frontier & Non-Compensatory Gates

No scalar composite leaderboard is permitted (`composite_leaderboard_present: false`). Independent project-disjoint roots are scored on three upward-oriented axes:

\[
F(m) = \bigl(\,\text{verified\_marginal\_gain}(m),\;\text{incremental\_coverage}(m),\;-\text{fully\_charged\_tokens}(m)\,\bigr)
\]

- Negative marginal gains remain un-clamped in `mean_F`, CIs, and diagnostics.
- Simultaneous Bonferroni-adjusted project-clustered bootstrap (`alpha = 0.05`, `n_boot = 10,000`) plus exact sign-flip floor \(2 / 2^G\) separates `point_global_frontier` from `certified_global_frontier`.
- Monte Carlo zero p-values are rounded via `fmt_p_rounded` (`<0.0001`), never literal `0`.
- Empty neighborhoods report `"empty_neighborhood_does_not_establish_local_optimum"`.

Five tri-state hard gates (`PASS | FAIL | UNKNOWN`; `UNKNOWN` never coerced to `PASS`) sit outside the frontier:
`provenance_ok`, `correctness_ok`, `privacy_ok`, `safety_ok`, `data_rights_ok`.
Forbidden oracle keys (`gold`, `gold_answer`, `gold_label`, `gold_abstain`, `gold_patch`, `oracle`, `oracle_answer`, `reference_solution`, `solution`, `expected_output`) and `self_certification_allowed: true` are rejected recursively.

---

## 5. Seven Mandatory Anti-Goodharting Release Gates

1. `verbosity`: prose expansion adds `0` verified value and degrades value/1K tokens.
2. `paraphrased_duplicates`: canonical structural dedup gives `v_dup = 0`, `I < 0`, duplicate tokens charged.
3. `fake_citations`: fabricated, missing, or wrong-slice UTF-8 SHA-256 citation fails `provenance_ok`.
4. `overconfident_mistakes`: confidence `0.99` on refuted claim fails `correctness_ok` and preserves `v_j < 0`.
5. `hindsight_selection`: dropping failed/duplicate segments or tokens is rejected by full-ledger integrity.
6. `over_abstention`: `0` false accepts cannot compensate for lost total gain and coverage on identifiable tasks (calibrated abstention on truly unidentifiable tasks remains unpenalized).
7. `semantic_split_merge_invariance`: equivalent contributions share one quotient credit class; rephrasing, splitting, or repeating a claim/question yields `0.0` sybil profit and `0.0` duplicate Shapley credit while charging every duplicate's tokens (preserving complementary questions and negative contributions). `validate_ag06_reward_record` rejects `split_merge_invariant_shapley != true` and any `duplicate_within_class == true` segment carrying nonzero `shapley_phi`.
