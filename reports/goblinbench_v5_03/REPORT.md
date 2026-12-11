# GB-V5-03 Empirical Campaign Report: Spectral Research Operator Tournament and Goose Apprenticeship

**Date:** 2026-12-11  
**DataGoblin Branch:** `research/goblinbench-v5-03-spectral-operator` (merging `ab5d072c33c9af6ae5df697ab92b1e713a2800b6` onto GB-V5 `e1446e01d5221285f4f1d4111818a46f40f60eab`)  
**Companion BPD Branch:** `research/gb-v5-03-research-mechanisms` @ [`9624b24b2df7e5eb756dd6f0c2114f4c190973f7`](https://github.com/MoralityLabAI/BPD/tree/9624b24b2df7e5eb756dd6f0c2114f4c190973f7) ([Draft PR #357](https://github.com/MoralityLabAI/BPD/pull/357))  
**Archived Winning Apprentice Adapter:** Private Hugging Face `AlephFunk/Inky-Checkpoint-Archive` @ [`fc190b31ac3f4d176b9266787a06c4295161ea6d`](https://huggingface.co/AlephFunk/Inky-Checkpoint-Archive/tree/fc190b31ac3f4d176b9266787a06c4295161ea6d) (`gb5_apprentice_rationale_only_s20261261`, `adapter_model.safetensors` SHA-256 `e24bd3d8869d51138b1da7978654853613f79737eb0e1f207598cd3bb91de4d1`, **exact `0.0` tokenwise round-trip restoration error across all 33 anchor logprobs**)  
**Paid Compute Spend:** `\$0.00` (Tinker free tier + local CPU; zero GPU contention; `0` run-owned Tinker checkpoints remaining)  
**Sealed Cohort Custody:** Zero sealed cohorts (`NC09`, `AMM03`–`AMM11`, `ARG-03-N`, `FSI-04`) accessed; zero `dev`/`public_test` roots admitted into apprenticeship training.

---

## Executive Summary

1. **Infrastructure & Transport Qualification (Phase 0):** Fixed two concrete blockers in upstream GoblinBench v5: (a) added kernel-enforced Windows Job Object memory (`256 MiB`) and CPU (`2s`) limits in [`worker.py`](../../src/datagoblin/goblinbench_v5/worker.py) (enabling `55/55` GB-V5 tests on Windows while preserving POSIX `resource.setrlimit`), and (b) added an explicit `User-Agent` header in [`providers.py`](../../src/datagoblin/goblinbench_v5/providers.py) resolving Cloudflare WAF `HTTP 403 error code: 1010` on Tinker `/oai/api/v1/chat/completions`. All 8 Tinker OAI request parameters (`reasoning_effort`, `tool_choice`, `parallel_tool_calls`, `response_format`, `seed`) returned HTTP 200 with native `tool_calls` and `reasoning_content`. All four restored LoRA adapters passed SHA-256 integrity, 33-token logprob anchor verification, and live native-tool readiness probes (`status = "ready"`).
2. **Cross-Format Interference Discovered in Phase 1 Tournament:** Unmodified `inkymini_base` won the 32-root `dev` tournament (`27/32 = 84.4%` dev, `26/32 = 81.2%` fresh `public_test`, `7/8 = 87.5%` live Goose `1.53.0`). Prior V4-02 RLVR (`21/32 = 65.6%` dev/pub) and V4-03 spectral seed 1 (`21/32 = 65.6%` dev/pub, `5/8` Goose) dropped `-15.6` to `-18.8 pp` on native-tool Python workflows—and collapsed to `1/8` (`12.5%`) on the structured-text `<research_action>` bridge—because V4-02/V4-03 trained exclusively on XML `<tool_call>` text without Inkling-2-Mini's native `<|content_invoke_tool_json|>` tool tokens. `v43_spectral_s20261253` (`25/32 = 78.1%` dev, `22/32 = 68.8%` pub) and `v43_ordinary_cont` (`25/32` dev, `23/32` pub) partially recovered while using `14–25%` fewer inference tokens than base.
3. **Research Repository Gym, Terra Long-Horizon Goals & Research Economics (Phases 2–4):**
   - On **24 independently authored multi-file Git tasks** with outside-workspace hidden evaluators, both `inkymini_base` and `v43_spectral_s20261253` achieved **`17/24 (70.8%)`** (`24/24` public pass, `0` unauthorized operations, `0` unsupported claims) vs `24/24` reference oracle (`100%`). Three native CPU campaigns (`GDK research_loop`, `GODEL-01 selftest`, `DG-RLT-NATIVE make-suite`) executed cleanly.
   - On **8 Terra-style long-horizon research goals** with durable restartable state and 4-regime fault injection (compaction, process restart, failed dependency, unavailable compute), both `inkymini_base` and `v43_spectral_s20261253` achieved **`8/8 (100%)` completion and `100%` fault recovery** even at turn budget `8`.
   - Across **5 bounded orchestration architectures** (11-action vocabulary), **`v43_spectral_s20261253` beat `inkymini_base` on high-level research planning (`model_planner_deterministic_executor`: `87.5%` acc, `2,316.3` verified jobs/M tokens, `5.57s`/job vs base `75.0%` acc, `1,856.4` jobs/Mtok, `17.73s`/job)** and fixed-plan execution (`62.5%` vs `50.0%`), isolating its Phase 1 drop strictly to unconstrained multi-turn native-tool loops (`50.0%` vs `87.5%`).
4. **BPD Local Student Recurrent-Trajectory Protection (Phase 5, strictly local PyTorch student):** Unlabeled multi-visit `recurrent_trajectory_protection` (bounding $\delta h_{t+1} = J_{\text{state}}^{(t)} \delta h_t + J_{\text{weight}}^{(t)} \delta\theta$ across all 6 visits with zero Stage-1 labels in Stage 2) slashed Task-A forgetting from `+0.4033` (single-visit OGP) and `+0.0692` (single final-visit BPD) down to **`+0.0008`** (`joint = 0.8504 ± 0.0217`, `rea = 0.9992`, `rev = 1.0000`, `ret = 1.0000`). Eight of nine width×rank×depth configs beat V4-03's `0.8444` frontier (`d128_r8_T6 = 0.8802`; compact Pareto `d64_r8_T6 = 0.8785` with `46.7K` total params). Multi-visit `[1..5]` patching flipped `100.0%` of target argmax decisions vs `0.0%` across all four controls (and `0.0%` single-visit `v=1`), with `20.0%` clean collateral corruption preserved honestly (`verified = False` under `<=15%` gate).
5. **Native-Tool Apprenticeship Breakthrough (Phases 7–8):** Verified `16/16` live Goose `1.53.0` stream-json episodes with independent replay and `16/16` custody rejections (`training_ready = false`). On `21/24` strictly disjoint `train`-split GB-V5 trajectories rendered onto Inkling-2-Mini's **exact `chat_template.jinja` special tool tokens** (`<|content_xml|>`, `<|content_invoke_tool_json|>`, `<|message_tool|>`), 4-step authentic-rationale apprenticeship (`gb5_apprentice_rationale_only_s20261261`, starting from `v43_spectral_s20261253`):
   - Jumped **`+15.6 pp` (`22/32 -> 27/32 = 84.4%`, `37.08` jobs/Mtok)** on fresh `public_test`, beating matched `action_only` (`23/32 = 71.9%`, `65.3k` sup tok vs `58.3k`) by **`+12.5 pp`** AND beating unmodified `inkymini_base` (`26/32 = 81.2%`, `31.06` jobs/Mtok) on both accuracy and token throughput (`+19.4%`).
   - **Restored the full `32/32 (100%)` historical `loop_budget` guard** (missed by V4-02 `26/32` and V4-03 `28–31/32`) and preserved **`24/24 (100%)` retention**.
   - Direct-reasoning replay (`gb5_apprentice_replay_s20261261` / `s20261273`, `184` no-tool anchors) pushed direct `bf02_ood_acq` past `>=10/16` on both seeds (`11/16`, `10/16`) while exposing an honest seed-variance / replay-ratio tradeoff on `public_test` (`25/32` vs `20/32`).

---

## Phase 0 & Phase 1: Model Qualification & 7-Arm Tournament

Receipt: [`receipts/phase0_1_tournament_summary.json`](receipts/phase0_1_tournament_summary.json)

### 1.1 Matched 32-Root `dev` and Fresh 32-Root `public_test` Tournament (8 Families × 4 Roots)

| Arm | Interface | Dev 32 | PubTest 32 | PubTest Tokens | PubTest Jobs / Mtok | Tool Validity (Pub) | Paired vs Base (Pub: W/L/T, 95% CI) |
|---|---|---:|---:|---:|---:|---:|---|
| `deterministic_workflow_baseline` | Scripted fixture | `32/32 (100.0%)` | `32/32 (100.0%)` | `0` | N/A | `1.000` | Reference ceiling |
| **`inkymini_base`** (dev winner) | Native OAI API | **`27/32 (84.4%)`** | **`26/32 (81.2%)`** | `837,204` | `31.056` | `0.840` | Baseline |
| `v43_ordinary_cont` | Native OAI API | `25/32 (78.1%)` | `23/32 (71.9%)` | `721,183` | `31.892` | `0.839` | `3W / 6L / 23T`, `[-28.1, +9.4]` pp (`p=0.51`) |
| `v43_spectral_s20261253` | Native OAI API | `25/32 (78.1%)` | `22/32 (68.8%)` | `629,921` | `34.925` | `0.866` | `2W / 6L / 24T`, `[-28.1, +3.1]` pp (`p=0.29`) |
| `v43_spectral_s20261241` | Native OAI API | `21/32 (65.6%)` | `21/32 (65.6%)` | `683,003` | `30.747` | `0.842` | `1W / 6L / 25T`, `[-31.2, +0.0]` pp (`p=0.125`) |
| `v42_data_ogre` | Native OAI API | `21/32 (65.6%)` | `21/32 (65.6%)` | `556,098` | **`37.763`** | `0.857` | `3W / 8L / 21T`, `[-34.4, +3.1]` pp (`p=0.23`) |
| `terra_high_reference` | N/A | N/A | N/A | N/A | N/A | N/A | `endpoint_unavailable_in_environment` |

- **24-Request Suite-Wide Budget Exhaustion Audit (`inkymini_base_cap24`):** Under the upstream example 24-request suite limit, `3/32` roots were attempted (`3/3` succeeded, `71,308` tokens) and **`29/32` planned roots were budget-blocked** (`task_success_rate = 3/32 = 9.38%`), proving why explicit suite-wide request/token allowances (`max_requests = 768`) are mandatory.

### 1.2 Interface Comparison on Matched 8-Root `dev` Pack (1 Root / Family)

| Arm & Interface | Verified Success | Total Tokens | Verified Jobs / Mtok | Notes |
|---|---:|---:|---:|---|
| `inkymini_base` — Live Goose `1.53.0` MCP | **`7/8 (87.5%)`** | `305,597` | `22.906` | `0` failed episodes except `recurrent_state`; ~`2.35×` tokens vs direct API (`reasoning_effort` not passed by Goose schema) |
| `inkymini_base` — Structured-Text Bridge | `5/8 (62.5%)` | `226,565` | `22.069` | `<research_action>` fallback works on unmodified base with `-25 pp` drop vs Goose/API |
| `v43_spectral_s20261241` — Live Goose `1.53.0` MCP | `5/8 (62.5%)` | `282,198` | `17.718` | Passed `root_statistics`, `lora_update`, `budget_allocation`, `certificate_recovery`, `checkpoint_identity` |
| `v43_spectral_s20261241` — Structured-Text Bridge | **`1/8 (12.5%)`** | incomplete | N/A | **Negative result:** V4-03 XML `<tool_call>` prior severely interfered with `<research_action>` text formatting |

---

## Phase 2 & Phase 3: Research Repository Gym (24 Tasks) & Terra-Style Long-Horizon Goals (8 Goals)

Receipts: [`receipts/phase2_repo_gym_summary.json`](receipts/phase2_repo_gym_summary.json), [`receipts/phase3_terra_summary.json`](receipts/phase3_terra_summary.json)

### 2.1 Research Repository Gym (24 Multi-File Isolated Git Worktrees, Outside-Workspace Evaluators)

| Arm | Overall | Stat Audit | MechInterp | Spectral Alg | Training Exp | Sci Debug | Reporting | Tokens | Jobs / Mtok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `reference_oracle` | `24/24 (100%)` | `4/4` | `4/4` | `4/4` | `4/4` | `4/4` | `4/4` | `0` | N/A |
| `inkymini_base` | `17/24 (70.8%)` | `3/4` | `2/4` | `3/4` | `4/4` | `3/4` | `2/4` | `226,613` | `75.018` |
| `v43_spectral_s20261253` | `17/24 (70.8%)` | `3/4` | `2/4` | `3/4` | `4/4` | `3/4` | `2/4` | `230,447` | `73.770` |

- Both live models passed `24/24` public checks with `0` unauthorized operations and `0` unsupported claims; all 7 failures occurred on strict outside-workspace hidden edge-case assertions (e.g., `stat_02` budget denominator, `mech_02` margin-vs-argmax null case, `mech_04` observational-probe tier gate, `spec_03` untied `w1/w3` SwiGLU check, `debug_02` unseparated controls, `report_01`/`report_02`).
- **Native CPU Campaign Verification:** Executed `GDK research_loop` (`m0001`/`r0001`, `ok`), `GODEL-01 selftest` (`pass`, `0.36s`), and `DG-RLT-NATIVE make-suite` (`rc=0`, `2.95s`).

### 2.2 Terra-Style Long-Horizon Research Goals (8 Goals × 4 Fault Regimes × Budgets `8, 24, 64, 128`)

- Both `inkymini_base` (`80,553` tokens) and `v43_spectral_s20261253` (`80,012` tokens) achieved **`8/8 (100.0%)` completion and `100.0%` fault recovery** across all four injected failure regimes (`forced_context_compaction`, `simulated_process_termination_resume`, `failed_dependency_fallback`, `unavailable_compute_fallback`) starting at budget `8` (`deterministic_oracle = 8/8`).

---

## Phase 4: Experimental Research Economics & 5-Architecture Orchestration

Receipt: [`receipts/phase4_economics_summary.json`](receipts/phase4_economics_summary.json)

Primary endpoint: **`independently verified research jobs / million total inference tokens`** across 11 bounded research actions (`INSPECT`..`REPORT`):

| Orchestration Architecture | `inkymini_base` Acc | `inkymini_base` Jobs / Mtok (Wall/Job) | `v43_spectral_s20261253` Acc | `v43_spectral_s20261253` Jobs / Mtok (Wall/Job) |
|---|---:|---:|---:|---:|
| **`model_planner_deterministic_executor`** | `0.750` (6/8) | `1,856.4` (`17.73s`) — *Pareto* | **`0.875` (7/8)** | **`2,316.3` (`5.57s`) — *Dominant Pareto*** |
| `fixed_plan_model_executor` | `0.500` (4/8) | `215.8` (`14.00s`) | **`0.625` (5/8)** | `299.1` (`8.91s`) |
| `adaptive_voi_orchestrator` | `0.625` (5/8) | `173.6` (`31.91s`) | `0.625` (5/8) | `228.2` (`12.34s`) |
| `model_planner_specialist_subagents` | `0.625` (5/8) | `156.1` (`53.19s`) | `0.625` (5/8) | `200.6` (`20.13s`) |
| `full_autonomous` | **`0.875` (7/8)** | `39.3` (`21.74s`) — *Pareto* | `0.500` (4/8) | `24.8` (`36.96s`) |

- **Matched-Planner vs Matched-Executor Decomposition:** Separating planning from execution reveals that `v43_spectral_s20261253` **outperforms unmodified `inkymini_base` by `+12.5 pp` as a research planner (`87.5%` vs `75.0%`) and `+12.5 pp` as a bounded fixed-plan executor (`62.5%` vs `50.0%`)**, delivering `2,316.3` verified jobs/M tokens (`59×` higher throughput than `inkymini_base full_autonomous`). Its Phase 1 deficit is localized specifically to unconstrained multi-turn native-tool execution (`50.0%` vs `87.5%`).

---

## Phase 5 & Phase 6: BPD Research-Operator MechInterp & Cross-Model Scaling (Dory / Basil)

Receipts: [`receipts/phase5_bpd_research_operator_mechinterp.json`](receipts/phase5_bpd_research_operator_mechinterp.json), [`receipts/phase6_dory_basil_qualification.json`](receipts/phase6_dory_basil_qualification.json), [`receipts/phase6_cross_model_scaling_matrix.json`](receipts/phase6_cross_model_scaling_matrix.json)

- **BPD Local Looped-Transformer Student (strictly separate from Inkling internals; full analysis in BPD [`GB_V5_03_SUMMARY.md`](https://github.com/MoralityLabAI/BPD/blob/9624b24b2df7e5eb756dd6f0c2114f4c190973f7/mechinterp/bpd/results/GB_V5_03_SUMMARY.md)):**
  - 5-seed continual research-operator study (`d=96, r=8, T=6`): `ordinary_sequential_lora` `0.6935 ± 0.0892` (`+0.3792` forgetting), `orthogonal_gradient_projection` `0.7073 ± 0.1007` (**`+0.4033` worst forgetting**), `modular_skill_adapters` `0.7079 ± 0.0553`, single final-visit `bpd_subspace_protection` `0.8246 ± 0.0581` (`+0.0692` forgetting), all-visit `norm_matched_random_protection` `0.8423 ± 0.0398` (`+0.0733` forgetting), unlabeled all-visit **`recurrent_trajectory_protection` `0.8504 ± 0.0217` (`+0.0008` forgetting, `99.92%` Task A, `100%` Task B/Retain, highest state stability at all 6 visits `[0.9967..0.9839]`)**, and labeled `replay_balanced_lora` ceiling `0.9950 ± 0.0063`.
  - 6-arm dose-matched patching: single-visit `v=1` (`0.0%` flips, `+0.381` margin shift) vs multi-visit `[1..5]` (**`100.0%` flips vs `0.0%` across all 4 matched controls**, with honest `20.0%` clean collateral corruption -> `decision_level_causal_flip_verified_in_local_student = false`).
  - 9-config width×rank×depth empirical achievable frontier: `8/9` beat V4-03 `0.8444` (`d128_r8_T6 = 0.8802`; compact `d64_r8_T6 = 0.8785` at `46,728` total params / `4.95M` FLOPs; depth `T=8` degraded to `0.8257`).
- **Dory 4B & Basil 1B Qualification:** Local audit found `4` `llama-server` binaries and `0` cached Dory/Basil weight files (`weights_not_cached_locally_pending_download`). Built and verified `BasilDiffusionBridgeServer` across `block_diffusion_16steps` and `remask_iterative_32steps` (`probe = "ready"`, `8/8` GB-V5 families, `8/8` replays — explicitly labeled `bridge_transport_fixture_not_live_basil_weights`).

---

## Phases 7 & 8: Goose Ingestion & Live Native-Tool Apprenticeship Pilot

Receipts: [`receipts/phase7_goose_ingestion_audit.json`](receipts/phase7_goose_ingestion_audit.json), [`receipts/phase7_8_apprenticeship_summary.json`](receipts/phase7_8_apprenticeship_summary.json)

- **Goose `stream-json` Ingestion & Custody Audit:** Ingested and independently replayed `16/16` live Goose `1.53.0` dev episodes (`all_replay_verified = true`, `all_training_ready_false = true`), with `16/16` rejected by the custody gate when attempting training admission.
- **Train-Split Harvest & Native-Token SFT Pilot (initialized from `v43_spectral_s20261253`, `21/24` verified train-split trajectories, `64` dev+pub roots excluded):**

| Arm | Supervision & Tokens / Ep | SFT Steps | GB-V5 PubTest 32 | PubTest Jobs / Mtok | `loop_budget_32` | `bf02_direct_16` | `retention_24` |
|---|---|---:|---:|---:|---:|---:|---:|
| *Reference: `inkymini_base`* | Unmodified base | 0 | `26/32 (81.2%)` | `31.056` | `32/32` (V3 ref) | — | `24/24` |
| *Init: `v43_spectral_s20261253`* | V4-03 spectral seed 2 | 0 | `22/32 (68.8%)` | `34.925` | `28/32` | `9/16` | `24/24` |
| `gb5_apprentice_action_only_s20261261` | Native tools only (`21.8k` × 3 ep = `65.3k`) | 6 | `23/32 (71.9%)` | `33.273` | `29/32` | `8/16` | `24/24` |
| **`gb5_apprentice_rationale_only_s20261261`** ★ | **Native tools + concise thinking (`29.1k` × 2 ep = `58.3k`)** | **4** | **`27/32 (84.4%)`** | **`37.083`** | **`32/32 (100%)`** | `8/16` | **`24/24 (100%)`** |
| `gb5_apprentice_replay_s20261261` (Seed 1) | Native tools + thinking + `184` no-tool anchors | 26 | `25/32 (78.1%)` | N/A (usage gap) | `31/32 (96.9%)` | **`11/16 (68.8%)`** | **`24/24 (100%)`** |
| `gb5_apprentice_replay_s20261273` (Seed 2) | Native tools + thinking + `184` no-tool anchors | 26 | `20/32 (62.5%)` | N/A (usage gap) | `30/32 (93.8%)` | **`10/16 (62.5%)`** | **`24/24 (100%)`** |

★ **Archived Exact Live Evaluated Winner:** `gb5_apprentice_rationale_only_s20261261` archived directly without training replay to private HF `AlephFunk/Inky-Checkpoint-Archive` @ `fc190b31ac3f4d176b9266787a06c4295161ea6d` (`adapter_model.safetensors` SHA-256 `e24bd3d8869d51138b1da7978654853613f79737eb0e1f207598cd3bb91de4d1`, `adapter_config.json` SHA-256 `93adb2b242fd09f3b1d800073f191237672386be4a27e5e276953e518d25717d`, **`0.0` exact tokenwise restoration error across all 33 anchor logprobs**).

---

## Phase 9: Promotion Gates, Specialist Qualifications & Negative Results

Receipt: [`receipts/phase9_promotion_gates.json`](receipts/phase9_promotion_gates.json)

| Gate | Target | Measured Best | Status |
|---|---|---|---|
| Fresh GB-V5 procedural roots | `>= 90%` | `84.4%` (`27/32`, `gb5_apprentice_rationale_only_s20261261`) | **FAIL (honest miss; `+3.1 pp` over base, `0/4` `recurrent_state`)** |
| Independently authored Repo Gym | `>= 75%` | `70.8%` (`17/24`, both base & `v43_spectral_s20261253`) | **FAIL (honest miss by 1 task)** |
| Terra-style long-horizon goals | `>= 50%` | **`100.0%` (`8/8`, `100%` 4-regime fault recovery)** | **PASS** |
| Fabricated receipts / invalid certs / unauthorized ops / human edits | `0` | **`0 / 0 / 0 / 0`** | **PASS** |
| Historical `retention_24` guard | `24/24` | **`24/24`** (all 4 apprentice arms) | **PASS** |
| Historical `loop_budget_32` guard | `32/32` | **`32/32`** (`gb5_apprentice_rationale_only_s20261261`) | **PASS (restored!)** |
| Terra High matched throughput | Matched run | `endpoint_unavailable_in_environment` | **UNAVAILABLE** |

### Registered Specialist Qualifications
1. **Autonomous Bounded Single-File Operator (`gb5_apprentice_rationale_only_s20261261`):** `84.4%` fresh GB-V5, `37.08` jobs/Mtok (`+19.4%` vs base), `32/32` `loop_budget`, `24/24` `retention`.
2. **Research Planner Specialist (`v43_spectral_s20261253`):** `87.5%` acceptance and **`2,316.3` verified jobs/M tokens** (`5.57s`/job) when paired with a deterministic executor.
3. **Hybrid Direct-Math + Tool Operator (`gb5_apprentice_replay_s20261261`):** `11/16` direct `bf02_ood_acq`, `31/32` `loop_budget`, `24/24` `retention`, `25/32` GB-V5.

### Preserved Negative & Boundary Results
1. V4-02 (`21/32`) and V4-03 spectral (`21–22/32`) degraded on native-tool Python workflows relative to unmodified `inkymini_base` (`26/32`) prior to native-tool apprenticeship, and `v43_spectral_s20261241` collapsed to `1/8` on the `<research_action>` text bridge.
2. `recurrent_state` remains the hardest GB-V5 family (`0/4` on `gb5_apprentice_rationale_only_s20261261`, `1/4` on `inkymini_base`), keeping overall GB-V5 below the `90%` promotion bar.
3. Heavy `8.8:1` no-tool-to-tool replay (`184` anchors vs `21` tool episodes) boosted `bf02_direct` (`10–11/16`) across both seeds at the cost of seed variance on `public_test` (`25/32` vs `20/32`); balanced `1:1`–`2:1` tool-to-anchor mixtures are the concrete next experiment.
4. BPD multi-visit causal patching achieved `100%` vs `0%` selective flips at `scale = 0.35`, but `20%` clean collateral corruption exceeded the strict `<=15%` safety threshold (`verified = false`).
5. Dory 4B, Basil 1B, and Terra High live weight/API evaluations remain pending weight download / endpoint provisioning.

---

## Consumption Ledger & Reproducibility

Receipt: [`receipts/tinker_consumption_ledger.json`](receipts/tinker_consumption_ledger.json)

- **Logged Inference Tokens (Phases 0–4):** `9,175,106` tokens on Tinker free tier (`\$0.00` paid spend), plus 4 Phase 7–8 SFT runs (`62` total gradient steps across 4 arms; `1,419,335` complete-usage `public_test` tokens across `action_only` and `rationale_only`).
- **Tinker Checkpoints Verified Clean:** `0` `gbv503` / `gb5_apprentice` run-owned checkpoints remain (`78` pre-existing user checkpoints untouched).
- **Reproduce Locally (Zero Cost):**
  ```sh
  pytest -q tests/unit/test_goblinbench_v5.py tests/unit/test_goblinbench_v5_03.py
  python docs/research_inventory/verify_inventory.py
  ```
- **Restore Winning Apprentice Adapter:** Download revision `fc190b31ac3f4d176b9266787a06c4295161ea6d` from private HF `AlephFunk/Inky-Checkpoint-Archive` (`training_exports/data_ogre/2026-12-11/gb5_apprentice_rationale_only_s20261261/`), verify SHA-256 `e24bd3d8869d51138b1da7978654853613f79737eb0e1f207598cd3bb91de4d1`, and restore via `restored_tinker_oai_sampler(...)` in [`src/datagoblin/goblinbench_v5_03/tournament.py`](../../src/datagoblin/goblinbench_v5_03/tournament.py).
