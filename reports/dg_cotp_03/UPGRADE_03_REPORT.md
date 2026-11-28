# DG-COTP-03 — Evidence Upgrade Execution Report

- **Branch**: `research/dg-cotp-03-evidence-upgrade` (PR #127, stacked on PR #126 / `6493d81251ce0532527af0a2436b00d30d045a62`)
- **Prior archive immutability**: `reports/dg_cotp_02/` untouched and immutable.
- **Paid API spend in DG-COTP-03**: **`$0.00`** (`paid_calls_executed = 0`; tool-assisted Fable wave prepared and **held** pending offline preflight review and remaining-credit confirmation).
- **Custody & split firewalls**: Fable outputs strictly `research_only` (`training_eligible=False`); `confirmation_sealed` split untouched.

---

## 1. Regression Suites, Lint & Audit Preflight

- Fixed the 2 `I001` import-order lint issues (`verifiers.py`, `scripts/run_dg_cotp_02_campaign.py`) and CRLF/LF Git blob equivalence in `source_context_v2.py`.
- All regression suites pass CPU-only: `tests/test_dg_cotp_02.py`, `tests/test_dg_cotp_03_upgrade.py`, and `tests/test_dg_cotp_03_full.py`; `ruff check` passes with **0 errors**.
- Preserved `scripts/audit_dg_cotp_03.py` receipt (including claim-ledger audit): [`preflight_audit_receipt.json`](preflight_audit_receipt.json).

---

## 2. Independent Review & Claim-Level Evidence Ledger (6 Priority Fable Prints)

Loaded substantive pinned source contents from local checkouts (`Compactification-Theory`, `EvalMath`, `DataGoblin`, `BPD`, `LoopedTransformers`, `HybridTRMLDT`) and independently reviewed **20 enumerated claims** across `DG2-013`, `DG2-003`, `DG2-002`, `DG2-001`, `DG2-006`, `DG2-014` plus the 3 reconciled Lean suites (`DG2-010`, `DG2-018`, `DG2-057`) in [`claim_evidence_ledger.json`](claim_evidence_ledger.json):

| Metric (`evidence_v2.assess_claims`) | Value |
|---|---:|
| Total enumerated claims | 20 |
| `supported` (exact finite / Lean kernel, scope-matched) | 12 |
| `refuted` (`DG2-006-C1`: Round 1 omission of public fibres) | 1 |
| `unresolved` (conjectures & unformalized universal claims) | 7 |
| Rejected receipts | 0 |
| `resolution_coverage` | `0.65` (`13/20`) |
| `supported_fraction_all_claims` | `0.60` (`12/20`) |
| `supported_fraction_resolved` | `0.9231` (`12/13`) |

Every universal claim or neural-scale conjecture without a kernel proof remains explicitly `unresolved`.

---

## 3. Isolated Lean 4.35 Theorem Replay & Axiom Reconciliation

Replayed all 6 named theorems across all 3 archived `.lean` files plus the baseline Round 1 theorem in an **isolated subprocess with stripped environment (zero API keys, zero network)** and LF-normalized bytes. Reconciled all legacy placeholder hashes (`lean-DG2-010`, `lean-DG2-018`, `lean-DG2-057`) in [`lean_replay_receipt.json`](lean_replay_receipt.json):

| Root | Theorem | Passed | Axioms | Reconciled Scope |
|---|---|---:|---|---|
| `DG2-010` | `COTP.two_mul_tri` | True | `[propext]` | Nat triangular identity only (not 3-hit DP) |
| `DG2-010` | `COTP.two_hit_base` | True | `[propext]` | Nat pair-sum identity only (not 3-hit DP) |
| `DG2-018` | `cotp_mpp_mono` | True | `[]` | Monotone `Nat -> Nat` lemma only (not activation funnels) |
| `DG2-018` | `cotp_cum_mono` | True | `[]` | Cumulative sum monotonicity only |
| `DG2-018` | `cotp_cum_budget` | True | `[]` | Linear cumulative upper bound only |
| `DG2-057` | `cotp_noisy_iff` | True | `[propext, Classical.choice, Quot.sound]` | Nat truncated subtraction iff only |
| Baseline | `cotp_bound_nonneg` | True | `[]` | `a <= a + b` baseline fixture check |

Note: On Windows checkouts, Lean 4.35 rejects CRLF-doubled `\r\r\n` ("isolated carriage returns"); writing LF bytes directly resolved elaboration cleanly for `DG2-010` and `DG2-018` as well as `DG2-057`.

---

## 4. Bayesian Uncertain-Reliability Allocation Oracle (`allocation_v3.py`)

Extended `allocation_v2.py` to unknown verifier reliability `(H, theta)` with exact `fractions.Fraction` Bayesian posterior updates across `calibrate_gold_neg`, `test_target`, and `second_grader_audit` ([`bayesian_allocation_results.json`](bayesian_allocation_results.json)):
- **DG2-003 Theorem 1 grid verification**: **160/160 exact rational grid points matched (0 mismatches)**; calibration strictly beats double confirmation on **86/160** points, reproducing `q_dagger = 50/57`, `U_CT = 18/125 > U_TT = 68/625` at `q = 4/5`, and `U_CT = 81/500 < U_TT = 431/2500` at `q = 9/10`.
- **Matched-budget policy separation (`B = 3, pi = 2/5, q = 1/2, a = 17/20`)**: `optimal_bayesian_bellman` achieves `5603/16000` (regret `0`), strictly beating `greedy_myopic_voi` (`3/16000`), `second_grader_only` (`3/16000`), `calibrate_then_test` (`2331/10000`), and `always_test_uncalibrated` (`4489/16000`).

---

## 5. Value-Aware XOR & Revocation Recurrent Memory Gym (`xor_memory_gym.py`)

Implemented CPU-only matched-seed recurrent bottleneck evaluation on `CE(1/100)` plus exact verification of `DG2-002`'s revocation-quotient counterexample ([`xor_memory_gym_results.json`](xor_memory_gym_results.json)):
- **Exact `DG2-002` revocation oracle**: `obs(A,1)` and `obs(B,1)` share marginal `5/8` yet have optimal actions `{wait}` (`1/8`) vs `{act}` (`1/16`), yielding minimum posterior-only expected regret **`1/32`**.
- **8-seed matched CPU PyTorch experiment on `CE(1/100)`**:
  - `prediction_only_bottleneck`: mean decision regret **`0.49875`** (matching theoretical `49/100 = 0.49`).
  - `value_aware_recurrent_memory`: mean decision regret **`0.00000`** across all 8 matched seeds.

---

## 6. Genuine Multi-Action Inky Mini Trajectories (`inky_decision_gym.py`)

Eliminated all templated fallbacks and fixed verifier routes. Evaluated local `inkling-2-mini` (`127.0.0.1:18090/v1`, `max_tokens=3584`, `temperature=0`) across **24 family-disjoint tasks** (4 feasible actions per task; exact `Fraction` Q-values & regret per choice; [`inky_v3_trajectories/collection_summary.json`](inky_v3_trajectories/collection_summary.json)):
- **Accepted genuine trajectories**: **9** (`5` train across `adaptive_interval_query` & `bayesian_channel_alloc`; `4` held-out across `asymmetric_cost_disclosure` & `noisy_shared_error_alloc`), **15 rejected** (preserved in `rejected_responses.jsonl`), **`0` fabricated fallbacks**, **`fable_data_included = false`**.
- **Teacher performance on accepted choices**: **`88.89%` (`8/9`) optimal action rate**, mean exact regret **`0.000462`**.

---

## 7. Genuine Matched-Seed CoT-Proxy Training Controls (`cot_proxy_train_v3.py`)

Replaced the withdrawn confounded control with an unconfounded **8-seed CPU autoregressive token-level GRU student** trained with identical initial weights per seed, identical batch schedules, real `<think></think>` zero loss masks, real teacher proxy text (`B`), genuine cross-example derangement (`E`, **`0.0` text-collision rate**), and **15% general-domain out-of-domain KL replay** against frozen `p_init` ([`cot_proxy_v3_matched_seed_results.json`](cot_proxy_v3_matched_seed_results.json)):

| Arm (8 matched seeds) | Held-Out Optimal Rate | Held-Out Exact Regret | Held-Out KL Drift |
|---|---:|---:|---:|
| `Initial_frozen` | `0.5938 ± 0.1362` | `0.077358 ± 0.051129` | `0.000000` |
| `A_action_only` | `0.7344 ± 0.1159` | `0.010604 ± 0.014553` | `0.697480` |
| `B_cot_proxy` (real proxy text) | `0.7344 ± 0.0976` | `0.018360 ± 0.018760` | `0.619751` |
| `E_shuffled_proxy_derangement` | `0.7969 ± 0.1071` | `0.011702 ± 0.017825` | `0.637394` |

**Honest finding**: Action-only distillation (`A`) reduces held-out family-disjoint regret by **7.3×** (`0.0774 -> 0.0106`), while at `N = 5` genuine examples on a randomly initialized compact GRU (no pre-trained language semantics), `B_cot_proxy` does **not** beat `A_action_only` (`paired delta regret B - A = +0.007756`) or `E_shuffled` (`B - E = +0.006657`), though `B` shows the lowest held-out KL drift (`0.6198`). Establishing genuine proxy-content uplift requires scaling genuine trajectory collection (`N >= 100`) and fine-tuning a post-trained reasoning student (e.g., Qwen3-4B / Inkling) per `arXiv:2611.33148`.

---

## 8. Tool-Assisted Fable Campaign Preflight (Held — `$0` Spend)

- Implemented isolated stripped-env CPU Python & Lean 4 tool sandboxes (`tool_sandbox_v3.py`, zero API keys/network in subprocess).
- Verified `source_context_v2.source_context()` on **8/8 planned roots** (`DG2-013`, `DG2-003`, `DG2-002`, `DG2-001`, `DG2-006`, `DG2-014`, `DG2-007`, `DG2-011`) with exact pinned Git object digests and reviewed line ranges; private local checkout manifest kept strictly in gitignored `runs/dg_cotp_03/source_review_private.json`.
- Public preflight manifest: [`tool_assisted_fable_preflight.json`](tool_assisted_fable_preflight.json) (`status: HELD_PENDING_OFFLINE_PREFLIGHT_AND_CREDIT_CONFIRMATION`, `paid_calls_executed: 0`, remaining usable balance under `$80` cap: `$28.62` + `$8.00` reserve, estimated max reservation for 8 roots at `effort="high"`: `$6.00`).
