# DG-SRS-COTP-01 — Faithful Scientific-Policy-Transfer Extension Report

**Branch:** `research/dg-srs-01-scientific-recipe-suite` (PR #130)  
**Paper Reference:** CoT-Proxy (`arXiv:2611.33148`)  
**Custody Policy:** Fable 5.2 Wave-1 research requests remain strictly `research_only` (`training_eligible = false`, **held at `\$0` spend** pending promotional credit confirmation and operator authorization). All student training experiments in `DG-SRS-COTP-01` use **authorized teachers only** (`fable_data_included = false`).

## 1. Chronology Update — Aleph Stage-100M Completed (Step 383)

- Live read-only inspection of `AlephFunk/aleph-10b-stage-100m-checkpoints@11b3170a6931` (`2026-11-28T16:49:28Z`) verified Stage-100M completion at **Step 383 (`100,000,000` positions, `stage_complete = true`)**:
  - `checkpoint_sha256 = 722ea502d031b2b9185ec58271a2e4342d57717a33fe3b5ea67f2ecd89787301`
  - `data_manifest_sha256 = 194a8b0febce37de7497c34b9d20c8f1e10879a1065fe297a8da5d4c607ae232`
  - Step 382 (last full group, `261,606` labels): loss `4.4865`, grad norm `1.5332`, `5297.21 pos/s`.
  - Step 383 (final partial remainder, `84,433` labels, `LR = 1.25e-4`): loss `4.9673`, grad norm `2.6519`.
  - **Retrospective confirmation of shard heterogeneity:** `code_tests` NLL rebounded from `1.2048` (step 341) to `3.7237` (step 375) and `2.2817` (step 383), while `scientific_papers` declined monotonically to `5.8223`.
- **Strict Chronology Discipline:** `aleph_step341_prospective_snapshot.json` is now explicitly marked `retrospective_superseded_by_step_383`. All Stage-100M metrics (steps 1–383) are treated as **retrospective**. Wave-1 prospective dossiers (`SRS-001`, `SRS-002`) now bind `aleph_step383_100m_prospective_snapshot.json` and forecast **only unacquired future measurements** (frozen Step-383 public-dev panel and future Stage-500M steps `> 383`).

## 2. Corrected Evidence Labels & Private Confirmation Stewardship

- **Evidence Label Audit:**
  - `aleph_progress_telemetry_step383`: `real_read_only_training_telemetry`
  - `bayesian_allocation` & `xor_value_memory`: `exact_analytical_finite_oracle`
  - `rlt_supervision_cpu` & `bpd_rank_sham_cpu`: `constructed_mechanistic_control_cpu` (explicitly NOT 1B checkpoint measurements)
  - EvalMath power preflight (`reports/dg_srs_01/evalmath_experiment_plan.json`): `SRS-001/002/004` labeled `synthetic_planning_calibration_scenario`; `SRS-006` labeled `constructed_mechanistic_control_cpu`; all 4 explicitly tagged `empirical_confirmation_readiness = NOT_EMPIRICALLY_CONFIRMED_REQUIRES_REAL_MODEL_DEV_PILOT`.
  - Benchmark (`reports/dg_srs_01/research_decision_benchmark.json`): Public tasks (`24`) explicitly tagged as `exact_analytical_finite_oracle` (`4`), `constructed_mechanistic_control_cpu` (`2`), and `hand_coded_stylized_rubric_utility` (`18`).
- **Private Confirmation Roots:** Removed all `confirmation_sealed` tasks from public Git (`public_sealed_fixtures_count = 0`). Provisioned **16 fresh privately stewarded exact-oracle confirmation roots** (`8` unseen rational Bayesian Bellman grid + `8` unseen rational XOR-CE continuation grid, 100% `exact_analytical_finite_oracle`, strictly family-disjoint) in gitignored local custody (`runs/dg_srs_cotp_01_private/confirmation_roots_sealed.json`), committing only the blinded commitment manifest `configs/dg_srs_01/private_confirmation_commitment.json` (`payload_in_git = false`).

## 3. Four Multi-Turn Interactive Research Investigations (`24` Decisions)

Executed 4 complete 6-decision interactive investigations (`5 <= K <= 12`, `reports/dg_srs_cotp_01/investigations_index.json`), emitting a concise public decision proxy outside `<think></think>` immediately before each approved gym action and rendering an elaborate 12-section scientific print per investigation:

| Investigation | Root | Focus | Decisions | Preserved Failures | Revisions | Print |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `DG-SRS-COTP-INV-001` | `SRS-001` | Aleph Step-383 100M dynamics & Stage-500M plan | 6 | 4 | 5 | `reports/dg_srs_cotp_01/investigations/SRS-001/scientific_print.md` |
| `DG-SRS-COTP-INV-002` | `SRS-002` | Tied recurrent depth transfer (`K=2 -> 3,4`) | 6 | 4 | 6 | `reports/dg_srs_cotp_01/investigations/SRS-002/scientific_print.md` |
| `DG-SRS-COTP-INV-003` | `SRS-004` | RLT stepwise vs repeated-terminal & aux losses | 6 | 3 | 6 | `reports/dg_srs_cotp_01/investigations/SRS-004/scientific_print.md` |
| `DG-SRS-COTP-INV-004` | `SRS-006` | BPD pass-specific physical rank & sham calibration | 6 | 2 | 6 | `reports/dg_srs_cotp_01/investigations/SRS-006/scientific_print.md` |

## 4. Paper-Faithful CoT-Proxy Student Experiment (`arXiv:2611.33148`, Authorized Teachers Only)

- Receipt: `reports/dg_srs_cotp_01/cotp_student_experiment_results.json` (`fable_data_included = false`, `custody = "open_teacher_authorized"`, `training_eligible = true`, 8 matched CPU seeds `201..208`, `<think></think>` zero loss mask, proxy targets strictly outside `<think></think>`, `15%` general-domain KL replay, `0.0` derangement text-collision rate):

| Variant | Dev Opt Rate | Dev Regret | Private Conf Opt (16 exact) | Private Conf Regret | General KL Drift |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Initial_frozen` | `0.3125 ± 0.1494` | `0.508594 ± 0.136315` | `0.2500 ± 0.3780` | `0.353061 ± 0.249746` | `0.000000` |
| `A_action_only` | `0.6406 ± 0.1043` | `0.266406 ± 0.075662` | `0.5000 ± 0.0000` | `0.103574 ± 0.000000` | `0.246113` |
| `B_cot_proxy_outside_think` | **`0.6875 ± 0.0945`** | **`0.231250 ± 0.068628`** | `0.5000 ± 0.0000` | `0.103574 ± 0.000000` | **`0.211743`** |
| `C_structured_rationale` | `0.6406 ± 0.1239` | `0.263281 ± 0.082405` | `0.5000 ± 0.0000` | `0.103574 ± 0.000000` | `0.224222` |
| `E_shuffled_proxy_derangement` | `0.6719 ± 0.0930` | `0.243750 ± 0.067315` | `0.5000 ± 0.0000` | `0.103574 ± 0.000000` | `0.218291` |

- Paired deltas on `dev_eval`: `B - A = -0.035156 ± 0.068623`, `B - E = -0.012500 ± 0.035355` (favorable mean & lowest KL drift, within 1 SD at compact-GRU scale). On the 16 privately stewarded exact-oracle confirmation roots, all trained arms cut regret 3.4× (`0.3531 -> 0.1036`) with `0.0` paired separation between `B`, `A`, and `E` — honestly reported as a compact from-scratch GRU scale limitation.

## 5. Wave-1 Fable 5.2 Submission Readiness & 100-Print Library Plan

- **Read-only Anthropic API check (zero cost):** `claude-fable-5-2` verified listed on active API key (`/v1/models` returned 14 models). Standard Anthropic API keys do not expose promotional credit balances over REST; operator must confirm promotional balance in Anthropic Console and authorize the **`\$3.117424`** max batch reservation (shared DG-COTP ledger has **`\$28.615328`** remaining usable under the `\$80` cap / `\$72` usable cap).
- **Exact ready command:** Stored in `reports/dg_srs_01/fable_wave1_preflight.json` (`paid_calls_executed = 0`, status `HELD_PENDING_PROMO_CREDIT_AND_OPERATOR_CONFIRMATION`).
- **100-Configuration Print Library Plan:** `configs/dg_srs_01/print_library_plan_100.json` organizes all 100 catalog roots into 5 gated waves (Wave 1: `4` held -> Wave 2: `16` gated on Wave-1 review -> Waves 3–5: `80`).
