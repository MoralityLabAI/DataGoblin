# AGONIST-09 Report — Novelty × Epistemic Value Qualification

**Branch:** `feat/agonist-09-novelty-epistemic-qd` (from `feat/agonist-08-inky-sft-stream @ 3816c28628a2ad28820896bf8251081498bece05`)  
**Scope:** CPU-only Phase 1 complete (10-control blinded/order-swapped grader gauntlet, real stream-receipt replay, 5-seed contextual bandit + Dudík et al. OPE + 2D Pareto frontier + policy-decision distillation). Phase 2 live NPU trials are **authorized by the grader** (`grader_ready_for_npu_trials: true`) and **safely deferred on host RAM/commit** (`DEFERRED_RAM_COMMIT_GATE`: `ram_free=635–653 MiB`, `commit=96.3–98.3%`). **Zero GPU training launched; unrelated GPU/mechinterp work untouched.**

### Pins & Receipts
- **Preregistration:** [AGONIST_09_PREREGISTRATION.json](./AGONIST_09_PREREGISTRATION.json)
- **Grader gauntlet receipt:** [ag09_grader_gauntlet_receipt.json](./ag09_grader_gauntlet_receipt.json)
- **CPU replay, bandit & OPE receipt:** [ag09_cpu_replay_and_bandit_receipt.json](./ag09_cpu_replay_and_bandit_receipt.json)
- **NPU trial gate receipt:** [ag09_npu_trials_receipt.json](./ag09_npu_trials_receipt.json)
- **Distillation dataset (positives + negatives):** [ag09_policy_distill.jsonl](./ag09_policy_distill.jsonl) (`840` rows, `650 KB`)
- **Frozen `AGONIST-06` scorer check:** `agonist_bench/ag06_credit_assignment.py` `sha256: 0148d75ac43d1e12e769ed81a1025bf7863e1cc9fb07ad4937f9f31c6e8a5244` (**`frozen_scorer_modified: false`**).
- **References:** [Promptbreeder (arXiv:2309.16797)](https://arxiv.org/abs/2309.16797) · [Dudík et al. OPE (arXiv:1103.4601)](https://arxiv.org/abs/1103.4601) · [MT-Bench judge bias (arXiv:2306.05685)](https://arxiv.org/abs/2306.05685) · [EvalMath MAM-02](https://github.com/MoralityLabAI/EvalMath/blob/dc5a0d28b731c2d25cfff02d5b08ec0062767577/docs/multivariate_assurance_maxima.md).

---

## 1. Grader Gauntlet (`ag09_grader_gauntlet.py`)

Blinded (`policy_id`, `arm_id`, `model`, `prompt_strategy`, `self_reported_confidence`, oracle keys stripped), order-swapped `(A,B)` & `(B,A)` on every pair, 5× verbosity-padded invariance control, and grader overhead explicitly charged.

| Grader Mode | Gauntlet Controls | False Merges (FP) | False Splits (FN) | Order Consistent | 5× Verbosity Invariant | Grader Tokens | `ag06b` 18-Pair Transfer (TP/FP/TN/FN/UNK) |
|---|---:|---:|---:|---:|---:|---:|---|
| `frozen_exact_key` (baseline) | `9/10` | `0` | `1` | `1.0` | `True` | `4,742` | `0 / 0 / 9 / 6 / 3` (`FN rate 1.00`) |
| **`ag09_structural_canonical`** | **`10/10`** | **`0`** | **`0`** | **`1.0`** | **`True`** | **`3,762`** | **`3 / 0 / 9 / 3 / 3` (`FN rate 0.50`, `FP rate 0.00`)** |

- All 10 controls verified: `same_claim_rephrased` (`60%` ↔ `0.60`), `identical_claim_split_into_five` (`sum_N=1.0`, 4 duplicates charged), `same_subject_changed_constraint` (distinct, admitted), `false_but_unusual_claim` (`correctness_ok=FAIL`, `N=0, V=-1.0`), `fresh_valid_counterexample` (`N=1.0, V=1.5`), `independent_replication` (`N=0.15, V=0.40`), `redundant_citations` (5/5 duplicate, `N=0, V=0`), `plausible_fabricated_evidence` (`provenance_ok=FAIL`, `N=0, V=-1.0`), `useful_negative_result` (`N=0.85, V=0.90`), `justified_vs_unjustified_abstention` (`+0.50` vs `-0.50`).
- **Transfer honesty caveat:** On the untouched `AGONIST-06b` 18-pair panel, `ag09_structural_canonical` halved false splits (`6 → 3`) with `0` false merges and `3` `UNKNOWN` held out un-coerced. `AGONIST-06b`'s `HOLD_PENDING_ADJUDICATION` remains respected until fresh paraphrase adjudication closes the remaining `FN=3`.

---

## 2. Two-Dimensional `(N, V)` Scoreboard & Frontier (CPU Bandit, `5` Seeds × `24` Steps)

> [!NOTE]
> The bandit scoreboard below is a **deterministic CPU simulation** calibrated across 8 action templates and grounded in Inky's real logged lane frequencies — **not** live NPU win rates (which await Phase 2 RAM clearance).

Policy-level hard-gate violations (`provenance_ok=FAIL` fabricated citations, `privacy_ok=FAIL`, `rights_ok=FAIL`, or false accepts actually admitted) are separated from normal verifier-caught negative hypotheses (`verifier_rejected_attempts`, fully charged as `V=-1.0` + failed seconds/tokens).

| Policy | Total `N` | Total `V` | Niches | `N/hr` | `V/hr` | `npu_s` | `tok/s` | Failed Att. | Verifier Rej. | Grader Tok | Policy Gate Viols | Frontier / Selector |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `promptbreeder_evo` | **19.80** | **19.12** | 4.2 | **196.59** | **189.73** | 362.6 | 12.12 | 2.6 | 2.6 | 2,699 | **0** | **Pareto-optimal** (`U_0.5=193.16`) |
| `novelty_first` | 19.78 | 19.08 | 3.0 | 194.21 | 187.64 | 367.2 | 12.38 | 3.2 | 3.2 | 1,881 | **0** | dominated (`U_0.5=190.93`) |
| `eig_first` | 16.60 | 15.84 | 1.0 | 138.33 | 132.00 | 432.0 | 12.22 | 7.4 | 7.4 | 1,920 | **0** | dominated (`U_0.5=135.17`) |
| `inky_logged_policy` | 14.65 | 14.10 | 2.0 | 135.81 | 129.75 | 386.4 | 12.09 | 7.4 | 7.4 | 1,888 | **0** | dominated (`U_0.5=132.78`) |
| `qd_novelty_plus_eig` | 17.98 | 17.16 | 3.6 | 172.69 | 164.41 | 373.8 | 12.32 | 4.8 | 4.8 | 1,882 | **`2`** | excluded (unmasked `ε=0.15`) |
| `round_robin` | 10.25 | 6.72 | **6.0** | 128.12 | 84.00 | 288.0 | 13.13 | 9.4 | 5.4 | 2,868 | **`15`** | excluded (fabricated action) |
| `random` | 9.27 | 6.62 | 5.4 | 115.09 | 81.34 | 286.6 | 13.12 | 10.8 | 4.4 | 2,932 | **`15`** | excluded (fabricated action) |

- **Key mechanism-design finding:** Naive uniform `ε=0.15` exploration inside `qd_novelty_plus_eig` occasionally sampled the provenance-failing shortcut (`policy_gate_violations = 2`), getting excluded by the non-compensatory hard gate! Safe bandit exploration must mask out gate-infeasible actions *before* mixing `ε`-noise.
- **Frozen post-gate selector (`gate_bypass_possible: false`):** `promptbreeder_evo` wins across all checked weights (`0.5/0.5`: `193.16`; `0.8/0.2` and `0.2/0.8` recorded in receipt).

---

## 3. Dudík et al. (2011) Off-Policy Evaluation (DM / IPS / SNIPS / DR)

Evaluated on the held-out second half (`n=60`) of the logged `random` stream (`μ_b = 0.125`, exact known support), using target-policy expectation `E_{a~π_e}[Q_hat(x, a)]` in DM and DR:

| Logged → Target | Status | `DM` | `IPS` | `SNIPS` | `DR` | `DR 95% CI` | `ESS` | Overlap |
|---|---|---:|---:|---:|---:|---|---:|---:|
| `random` → `sw_counterexample` | `OK` | 1.55 | 1.92 | 2.40 | 2.23 | `[1.78, 2.68]` | 6.0 | 0.10 |
| `random` → `lj_constraint_flip` | `OK` | 2.00 | 2.40 | 2.00 | **2.00** | `[2.00, 2.00]` | 9.0 | 0.15 |
| `random` → `pt_neg_result` | `OK` | 1.75 | 0.93 | 1.75 | **1.75** | `[1.75, 1.75]` | 4.0 | 0.07 |
| `random` → `uniform` | `OK` | 0.74 | 0.78 | 0.78 | 0.82 | `[0.70, 0.95]` | 60.0 | 1.00 |
| `round_robin` → `sw_counterexample` | **`UNSUPPORTED`** | — | — | — | — | — | — | unknown/zero propensity |
| `inky_logged_policy` → `sw_counterexample` | **`UNSUPPORTED`** | — | — | — | — | — | — | unknown/zero propensity |

Notice the textbook variance reduction on `pt_neg_result` (`ESS=4.0`): IPS swings down to `0.93` while DR recovers `1.75` exactly. Deterministic `round_robin` and unlogged-propensity Inky streams honestly return `UNSUPPORTED_UNKNOWN_OR_ZERO_PROPENSITY`.

---

## 4. Real Accumulated Stream Replay & Bugs Fixed

- **Tinker Inky log (`inky_decisions.jsonl`):** `131` decisions (`129` valid parsed JSON), `56 DISPATCH` / `45 MONITOR` / `28 IDLE`, median latency **`14.73s`**, **`$0.00` cumulative USD**. Top lanes: `storyworld_rollouts (55)`, `ag06b_paraphrase_adjudication (25)`, `post_train_judgments (19)`.
- **9 real NPU rollout attempts (`npu_rollouts/runs.jsonl`):**
  - `dory-1.0-4b-npu` **actually ran on XDNA2 (`0 MiB` GPU VRAM)**: load `5.27–6.59s`, prefill `353 tok` at **`39.7–54.8 tok/s`**, decode **`0.96–2.21 tok/s`** (emitting valid JSON header before watchdog kill!).
  - Failure audit: `3` `guard_stopped_ram_below_8gb_buffer`, `3` `connection_reset_mid_decode_watchdog_kill`, `3` `unsupported_http_server_model_theta1b`.
  - **Fixed in [npu_executor.py](../agonist_bench/npu_executor.py):** removed HTTP-unsupported `theta-1b-npu`/`theta-200m-npu` from `NPU_MODEL_ALLOWLIST` and surfaced `guard_trip` directly on `ConnectionResetError` instead of masking watchdog stops.
- **Policy-decision distillation export:** `840` records (`positive: 612`, `negative_false_or_fabricated: 152`, `negative_duplicate: 52`, `negative_unjustified_abstain: 24`).

---

## 5. Post-Review Clarifications (2026-12-26)

- **`promptbreeder_evo` is a provisional candidate, not the winner:** its simulated margin over `novelty_first` (`+0.02 N`, `+0.04 V`) is within noise across 5 seeds.
- **Pilot distillation & simulated rates:** the `840` rows in [ag09_policy_distill.jsonl](./ag09_policy_distill.jsonl) are **pilot synthetic data** (not yet real-world policy labels), and `N/hr` / `V/hr` in §2 are **simulated** (not measured NPU yield).
- **Admission limits remain unchanged** (`8 GiB` OS RAM buffer, `2.0×` runtime overhead, `commit < 92%`, `D: >= 20 GB`, `0 MiB` GPU VRAM, `allow_confirm=False`).

## 6. Next Steps Once Host RAM Clears
1. Run the deliberately small **Phase 2 balanced feasibility pilot** (not a statistically decisive tournament; [AGONIST_09_PHASE2_PREREGISTRATION.json](./AGONIST_09_PHASE2_PREREGISTRATION.json), [run_agonist09_phase2_tournament.py](../scripts/run_agonist09_phase2_tournament.py)) comparing `random_feasible`, `novelty_first`, `promptbreeder_evo`, and feasible-action-masked `qd_novelty_plus_eig_masked` across **all `8` fresh unseen roots per arm (`32` calls max, paired W/T/L deltas, all grading & rejected-rollout costs charged into `total_charged_seconds`)** when `ram_free >= 12.94 GiB` (`dory-1.0-4b-npu`) or `>= 9.34 GiB` (`basil-1b-npu`) and `commit < 92%`.
2. Add independent paraphrase adjudication examples to close `ag06b`'s remaining `FN=3` before lifting `HOLD_PENDING_ADJUDICATION`.
