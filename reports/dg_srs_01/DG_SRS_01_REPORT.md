# DG-SRS-01 — Scientific Reasoning Suite Report

**Branch:** `research/dg-srs-01-scientific-recipe-suite` (PR #130)  
**Execution Policy:** CPU-only offline build; ongoing TPU v5e-1 Aleph pretraining untouched; paid Fable 5.2 submission **HELD (`paid_calls_executed = 0`)** pending promotional credit and operator confirmation.

## 1. Offline Verification & Lint Repairs

- Fixed `I001` import ordering in `scripts/run_dg_srs_01.py` and verified all 16/16 seed catalog Git blob pins across `DataGoblin`, `LoopedTransformers`, `BPD`, `HybridTRMLDT`, and `EvalMath`.
- Added comprehensive offline suite tests in `tests/test_dg_srs_01_suite.py` covering catalog deduplication, Aleph prospective snapshot & verbatim recipe hashes, Wave-1 Fable request validity, CPU gym adapters, EvalMath planning receipts, checkpoint hook idempotency & lineage chain integrity, benchmark disjointness, and custody firewalls.

## 2. Six-Repository Inventory & 100-Configuration Catalog

- Expanded the 16-case seed catalog (`configs/dg_srs_01/seed_catalog.json`, preserved intact) to **100 distinct source-grounded training configurations** in `configs/dg_srs_01/expanded_catalog_100.json` (`100/100` unique `config_sha256`, `100/100` unique verified Git blob pins, `deduplication_verified: true`).
- Inventory receipt: `reports/dg_srs_01/recipe_inventory_manifest.json`.
  - **Repositories covered (6):** `DataGoblin` (66 mentions), `LoopedTransformers` (29), `BPD` (17), `EvalMath` (9), `HybridTRMLDT` (8), `Compactification-Theory` (4).
  - **Evidence status:** `70 measured_result`, `14 registered_protocol`, `16 proposed_scientific_review`; **10 historical failure cases retained** (including LBF negative recurrence, AFG03 BF16 watchdog anomaly, AMM02/07/09r/10 BPD failures, DT03 steering exclusion, semantic-echo false positives, and reasoning-interpolation transport failure).
  - **Priority families covered:** RLT (12), BPD (16), LBF (7), activation funnels & LoopScope (7), TRM/LDT & Storyworld/HoloARC (8), Aleph pretraining & Aleph-Next (9), Floodgates (5), loop schedule algebra/kappa (5), Compactification (4), EvalMath (4), MMS (3), FUSE (2), loss factorials (2), plus seed faculties.

## 3. Live Aleph Step-341 Prospective Snapshot & Dossier

- Collected read-only live checkpoint metrics from `AlephFunk/aleph-10b-stage-100m-checkpoints` (`bc73a6ff84c0b3632c30c402d044cee800e9bc9d`, observed `2026-11-28T16:02:35Z`) without interrupting ongoing TPU v5e-1 pretraining.
- Verbatim frozen production recipe materialized at `configs/dg_srs_01/aleph_candidate01_recipe.json` (exact SHA-256 `58fd8c2805f04ed918b4547d5a177624f839648c6be98dc749426ba39cd32e87`: `999,352,320` unique parameters, 4 shell/answer blocks FFN `8192` + 10 shared core blocks FFN `8960`, 2 reasoning visits + 1 answer visit = 24 executed blocks, SmolLM2 tokenizer SHA-256 `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`, linear warmup `200M` positions to peak LR `2.5e-4`).
- Verified prospective snapshot saved at `configs/dg_srs_01/aleph_step341_prospective_snapshot.json`:
  - **Step 341 (`group_0341_370a39debccc`)**, `89,167,488` cumulative processed positions (`79,167,488` Stage-100M positions; 42 steps / ~34 min prior to the 100M boundary at step 383), `83,809,006` cumulative supervised labels.
  - **Exact hashes:** `checkpoint_sha256 = 0230ee6d59dd487abca068435f036f216905bc9156df19504dd20984694c5f50`, `data_manifest_sha256 = 194a8b0febce37de7497c34b9d20c8f1e10879a1065fe297a8da5d4c607ae232`.
  - **Qualification parity:** TPU v5e-1 uninterrupted vs restored group-41 `loss_abs_diff = 0.0`, `grad_norm_abs_diff = 0.0`.
  - **Observed step-341 telemetry:** loss `4.4092` nats/label, grad norm `1.9236`, LR `1.1146e-4`, throughput `5292.67` pos/s. Diagnostic flags: rapid `code_tests` drop (`9.101 -> 1.2048`), `educational_reference` rebound (`4.2493 -> 5.5749` from step 300 to 341), sticky `scientific_papers` (`6.1315`).

## 4. Four Fable 5.2 Wave-1 Requests (Held at \$0 Spend)

- Prepared 4 reviewed research packets and `claude-fable-5-2` requests (`effort = "high"`, `max_tokens = 36000`, `custody = "research_only"`, `training_eligible = False`) requiring all 12 substantial Markdown sections, competing hypotheses/falsifiers, matched-token and matched-compute designs, quantitative forecasts with intervals/units, and `>= 4` counterfactual decisions:
  - `SRS-001` (**prospective**, Aleph step 341 -> 100M/500M continuation): `25,878` excerpt chars, est. max batch `\$0.7836`.
  - `SRS-002` (**prospective**, tied recurrent depth transfer): `28,928` excerpt chars, est. max batch `\$0.7885`.
  - `SRS-004` (retrospective, exact intermediate vs repeated terminal labels): `20,145` excerpt chars, est. max batch `\$0.7678`.
  - `SRS-006` (retrospective, NC-08 BPD pass-specific physical rank vs matched shams): `24,097` excerpt chars, est. max batch `\$0.7745`.
- **Shared DG-COTP Budget Ledger Preflight (`reports/dg_srs_01/fable_wave1_preflight.json`):**
  - Reuses `runs/dg_cotp_02_live/budget_ledger.json`: `\$43.384672` committed across 96 requests / `\$80.00` cap (`\$72.00` usable after `\$8.00` reserve) -> **`\$28.615328` remaining usable**.
  - Total Wave-1 max batch reservation: **`\$3.114396`** (`fits_within_remaining_usable_budget: true`).
  - **Status:** `HELD_PENDING_PROMO_CREDIT_AND_OPERATOR_CONFIRMATION` (`paid_calls_executed: 0`).

## 5. Executable CPU Gym Adapters & EvalMath Experiment Planner

- Executed 5 offline CPU gym adapters (`reports/dg_srs_01/gym_adapter_receipts.json`):
  - `aleph_progress_telemetry`: Verified exact TPU parity, 42 steps remaining to 100M, and 3 quantitative lane anomalies.
  - `bayesian_allocation`: Exact rational Bellman DP (`B=3, pi=2/5, q=1/2, a=17/20`) -> optimal value `5603/16000`, strictly dominating `always_test_uncalibrated` (`557/8000`) and `calibrate_then_test` (`9367/80000`).
  - `xor_value_memory`: Verified exact `DG2-002` revocation counterexample (`obs(A,1)` vs `obs(B,1)` equal marginal `5/8`, posterior-only minimum expected regret `1/32`).
  - `rlt_supervision_cpu`: `stepwise_exact` achieves `1.0` depth-3 OOD accuracy vs `terminal_repeated` `0.1953` and negative control `stepwise_shuffled` `0.0781`.
  - `bpd_rank_sham_cpu`: Paired target-vs-dose-matched-sham across 40 independent roots gives `mean_sham_advantage = +0.168943` (`t = 7.7727`, `sham_admission = 0.0`).
- Ran exact-rational EvalMath experiment planning (`mechinterp_power`, `feedback_channel_leakage`, `frc_self_evaluation`) for all 4 Wave-1 dossiers in `reports/dg_srs_01/evalmath_experiment_plan.json` (`all_applicable = true` across all 4 dossiers; order-statistic sham tolerance floors calibrated at rank 60; minimum exact sign-test roots `= 7`).

## 6. Checkpoint Milestone Hooks & Append-Only Scientific Lineage

- Implemented non-invasive, read-only `CheckpointResearchHook` and hash-chained `ScientificLineageLedger` in `src/datagoblin/training_gym/dg_srs_01_hooks.py`.
- Verified end-to-end on real Aleph `10M` historical and `step 341` prospective snapshots (`reports/dg_srs_01/checkpoint_lineage_demo/hook_demo_receipt.json`): idempotent re-trigger returns `triggered: false`, and the 8-event chronological lineage chain (`milestone_packet_created` ×2 -> `hypothesis_frozen` -> `recipe_proposed` -> `independent_observation` -> `experiment_failure_preserved` -> `scientific_revision` -> `followup_branch_proposed`) passes cryptographic chain verification (`valid: true`).

## 7. Research-Decision Benchmark & Independent Open-Teacher Lane

- Built `DG-SRS-01-DECISION-BENCH` (`src/datagoblin/training_gym/dg_srs_01_benchmark.py`, receipt `reports/dg_srs_01/research_decision_benchmark.json`): **32 multi-action tasks** across 6 domains (`training_objectives`, `architectures`, `curricula`, `recurrence_schedules`, `interventions`, `eval_power_allocation`), 4 feasible actions each, exact `Fraction` regret, verified family-disjoint splits (`train_discovery`: 16, `dev_eval`: 8, `confirmation_sealed`: 8).
  - `dev_eval` exact mean regret: `oracle_upper_bound = 0`, `random_uniform = 35/64 (0.5469)`, `greedy_myopic = 11/16 (0.6875)`.
- Built the **independent authorized open-teacher lane** (`reports/dg_srs_01/open_teacher_lane/open_teacher_lane_manifest.json`): `custody = "open_teacher_authorized"`, `training_eligible = true`, `fable_data_included = false`, `confirmation_sealed_excluded = true`, `custody_firewall_verified = true`, containing **9 genuine local `inkling-2-mini` trajectories** + **16 explicitly tagged exact finite-oracle `train_discovery` demonstrations** (`25` total authorized records, zero Fable outputs), plus a live local collector ready for `--run-open-teacher` when `inkling-2-mini` is running.
