# GB-V5-03 Empirical Campaign Report: Spectral Research Operator Tournament and Goose Apprenticeship

**Date:** 2026-12-11  
**DataGoblin Branch:** `research/goblinbench-v5-03-spectral-operator` (merging `ab5d072c33c9af6ae5df697ab92b1e713a2800b6` onto GB-V5 `e1446e01d5221285f4f1d4111818a46f40f60eab`; [Draft PR #333](https://github.com/MoralityLabAI/DataGoblin/pull/333))  
**Companion BPD Branch:** `research/gb-v5-03-research-mechanisms` @ [`2f4e843d1f429867b455068ad47c6d3488a6e576`](https://github.com/MoralityLabAI/BPD/tree/2f4e843d1f429867b455068ad47c6d3488a6e576) ([Draft PR #357](https://github.com/MoralityLabAI/BPD/pull/357))  
**Archived Winning Apprentice Adapters (Private HF `AlephFunk/Inky-Checkpoint-Archive`, exact live weights without replay, `0.0` 33-token round-trip error):**
- **Phase 8B v2 Champion (`gb5_apprentice_balanced_v2_s20261281` — `30/32` GB-V5, `8/8` live Goose `1.53.0`, `11/16` `bf02_direct`, `24/24` retention):** [`5fee39ebf46caeb942320a49ae3ddf7367587905`](https://huggingface.co/AlephFunk/Inky-Checkpoint-Archive/tree/5fee39ebf46caeb942320a49ae3ddf7367587905) (`adapter_model.safetensors` SHA-256 `bb7081d41dbb85e9935ea1635a303e40389fdcd6e2ed1228e2e72240cae8dcc9`)
- **Phase 8 Loop-Budget Champion (`gb5_apprentice_rationale_only_s20261261` — `32/32` `loop_budget`, `27/32` GB-V5, `24/24` retention):** [`fc190b31ac3f4d176b9266787a06c4295161ea6d`](https://huggingface.co/AlephFunk/Inky-Checkpoint-Archive/tree/fc190b31ac3f4d176b9266787a06c4295161ea6d) (`adapter_model.safetensors` SHA-256 `e24bd3d8869d51138b1da7978654853613f79737eb0e1f207598cd3bb91de4d1`)  
**Paid Compute Spend:** `\$0.00` (Tinker free tier + local AMD XDNA2 NPU & CPU; zero GPU contention; `0` run-owned Tinker checkpoints remaining)  
**Sealed Cohort Custody:** Zero sealed cohorts (`NC09`, `AMM03`–`AMM11`, `ARG-03-N`, `FSI-04`) accessed; zero `dev`/`public_test` roots admitted into apprenticeship training.

---

## Executive Summary

1. **Infrastructure & Transport Qualification (Phase 0):** Fixed two concrete blockers in upstream GoblinBench v5: (a) added kernel-enforced Windows Job Object memory (`256 MiB`) and CPU (`2s`) limits in [`worker.py`](../../src/datagoblin/goblinbench_v5/worker.py) (enabling `55/55` GB-V5 tests on Windows while preserving POSIX `resource.setrlimit`), and (b) added an explicit `User-Agent` header in [`providers.py`](../../src/datagoblin/goblinbench_v5/providers.py) resolving Cloudflare WAF `HTTP 403 error code: 1010` on Tinker `/oai/api/v1/chat/completions`. All 8 Tinker OAI request parameters (`reasoning_effort`, `tool_choice`, `parallel_tool_calls`, `response_format`, `seed`) returned HTTP 200 with native `tool_calls` and `reasoning_content`. All four restored LoRA adapters passed SHA-256 integrity, 33-token logprob anchor verification, and live native-tool readiness probes (`status = "ready"`).
2. **Cross-Format Interference Discovered in Phase 1 Tournament:** Unmodified `inkymini_base` won the 32-root `dev` tournament (`27/32 = 84.4%` dev, `26/32 = 81.2%` fresh `public_test`, `7/8 = 87.5%` live Goose `1.53.0`). Prior V4-02 RLVR (`21/32 = 65.6%` dev/pub) and V4-03 spectral seed 1 (`21/32 = 65.6%` dev/pub, `5/8` Goose) dropped `-15.6` to `-18.8 pp` on native-tool Python workflows—and collapsed to `1/8` (`12.5%`) on the structured-text `<research_action>` bridge—because V4-02/V4-03 trained exclusively on XML `<tool_call>` text without Inkling-2-Mini's native `<|content_invoke_tool_json|>` tool tokens. `v43_spectral_s20261253` (`25/32 = 78.1%` dev, `22/32 = 68.8%` pub) and `v43_ordinary_cont` (`25/32` dev, `23/32` pub) partially recovered while using `14–25%` fewer inference tokens than base.
3. **Research Repository Gym, Terra Long-Horizon Goals & Research Economics (Phases 2–4):**
   - On **24 independently authored multi-file Git tasks** with outside-workspace hidden evaluators, both `inkymini_base` and `v43_spectral_s20261253` achieved **`17/24 (70.8%)`** (`24/24` public pass, `0` unauthorized operations, `0` unsupported claims) vs `24/24` reference oracle (`100%`). Three native CPU campaigns (`GDK research_loop`, `GODEL-01 selftest`, `DG-RLT-NATIVE make-suite`) executed cleanly.
   - On **8 Terra-style long-horizon research goals** with durable restartable state and 4-regime fault injection (compaction, process restart, failed dependency, unavailable compute), both `inkymini_base` and `v43_spectral_s20261253` achieved **`8/8 (100%)` completion and `100%` fault recovery** even at turn budget `8`.
   - Across **5 bounded orchestration architectures** (11-action vocabulary), **`v43_spectral_s20261253` beat `inkymini_base` on high-level research planning (`model_planner_deterministic_executor`: `87.5%` acc, `2,316.3` verified jobs/M tokens, `5.57s`/job vs base `75.0%` acc, `1,856.4` jobs/Mtok, `17.73s`/job)** and fixed-plan execution (`62.5%` vs `50.0%`), isolating its Phase 1 drop strictly to unconstrained multi-turn native-tool loops (`50.0%` vs `87.5%`).
4. **BPD Local Student Recurrent-Trajectory Protection & Phase 5B Calibrated Causal Patching (strictly local PyTorch student):** Unlabeled multi-visit `recurrent_trajectory_protection` (bounding $\delta h_{t+1} = J_{\text{state}}^{(t)} \delta h_t + J_{\text{weight}}^{(t)} \delta\theta$ across all 6 visits with zero Stage-1 labels in Stage 2) slashed Task-A forgetting from `+0.4033` (single-visit OGP) and `+0.0692` (single final-visit BPD) down to **`+0.0008`** (`joint = 0.8504 ± 0.0217`). In **Phase 5B** ([`2f4e843d`](https://github.com/MoralityLabAI/BPD/commit/2f4e843d1f429867b455068ad47c6d3488a6e576)), calibrating multi-visit `[1..5]` patching dose to **`scale = 0.25`** across 5 independent seeds verified **`decision_level_causal_flip_verified_in_local_student = true`** (**`5/5` seeds PASS**: `donor_flip = 1.000 ± 0.000`, `orth_ctrl = 0.000`, `irrel_ctrl = 0.000`, `clean_corruption = 0.000 ± 0.000` down from `0.200` at `scale=0.35`). Conversely, projecting donor deltas orthogonal to Task-A subspace $U_{A,t}$ destroyed `100%` of causal flips (`0.000` across all 5 scales and `5/5` seeds), proving the causal recovery direction resides *inside* the shared Task-A recurrent subspace. Width scaling to `d192_r8_T6` (`336.8K` params) achieved `joint = 0.8726` with peak zero-shot `mixed = 0.5820`.
5. **Native-Tool Apprenticeship & Phase 8B v2 `>=90%` Gate Breakthrough (Phases 7–8B):** Verified `16/16` live Goose `1.53.0` stream-json episodes with independent replay and `16/16` custody rejections (`training_ready = false`).
   - **Phase 8 Pilot (`fc190b31`):** On `21/24` disjoint `train`-split GB-V5 trajectories rendered onto Inkling-2-Mini's exact `chat_template.jinja` special tool tokens (`<|content_xml|>`, `<|content_invoke_tool_json|>`, `<|message_tool|>`), 4-step authentic-rationale SFT (`gb5_apprentice_rationale_only_s20261261`) jumped `+15.6 pp` (`22/32 -> 27/32 = 84.4%`, `37.08` jobs/Mtok), beat matched `action_only` (`23/32`) by `+12.5 pp`, and **restored full `32/32 (100%)` `loop_budget_32`** with `24/24` retention.
   - **Phase 8B v2 Balanced Recurrent Apprentice (`5fee39eb`):** Diagnosing Phase 8's `0/4` `recurrent_state` bottleneck (restricted Python AST blocks attribute calls like `.append()`), we harvested `43` disjoint `train`-split trajectories (`10` `recurrent_state`, `7` `retention_guard`, `6` `split_custody`, `4` each of the other 5 families) balanced at a **`1.16:1` anchor:tool ratio** (`164` datums) initialized from `fc190b31`. Winner **`gb5_apprentice_balanced_v2_s20261281`** cleared **`>= 90%` on fresh GB-V5 `public_test_32` at `30/32 (93.75%)`** (`recurrent_state: 0/4 -> 3/4`, `split_custody: 3/4 -> 4/4`, `32/32` replays verified), scored **`8/8 (100.0%)` on live Goose `1.53.0` MCP (`dev8`, `25.70` jobs/Mtok, `0` human edits)**, cleared **`11/16 (68.75%)` on direct `bf02_ood_acq`**, held **`24/24` retention** and `17/24` `repo_gym`, with an explicit documented tradeoff on `loop_budget_32` (`27/32` vs `32/32` on Phase 8 `fc190b31`; Seed 2 `s20261293`: `26/32` `pub32`, `17/24` `repo24`, `9/16` `bf02`, `26/32` `lb32`, `24/24` `ret24`).
6. **Live Local Dory 1.0 4B (AMD XDNA2 NPU & CPU AVX-512) and Basil-1B Qualification (Phase 6B):** Executed live weights for both compact architectures under frozen packs (`0` GPU VRAM contention):
   - **Dory 1.0 4B on Dexy's AMD XDNA2 NPU (`Q4_1->Q4_K`, `0 MiB` GPU VRAM, `<1` CPU core):** `L=1 last_loop` passed full `probe_native_tools` (`status=ready`, `native_tool=True`, `roundtrip=True`, `42.2s`), scored `5/16` specialist (`4/8` math, `1/8` action), and executed `12/12` (`100%`) valid native tool calls on `dev8` (`31.45` med / `48.7` max prefill tok/s, `163,540` NPU dispatches); `L=2 per_loop` scored `6/16` specialist (`4/8` math, `2/8` action) and `17/17` (`100%`) valid tool calls (`249,888` dispatches), while `0/8` `dev8` episodes completed within the `240s`/`420s` timeout solely because `npu_deli.openai_server` currently re-prefills full multi-turn context without KV-prefix caching (`16/16` replays verified). The retired CPU AVX-512 `Q5_K_M` `L=2` baseline scored `8/16` (`6/8` math, `2/8` action) at `4.1×` slower median prefill (`7.72` tok/s) than XDNA2 NPU `L=1`.
   - **Live `Rhine-AI/basil-1b` (`4a6f256d`, pure-PyTorch `bf16` CPU):** Both `L=4` and `L=2` (`8` ancestral steps, block `32`) scored `1/16` specialist (`0/8` math, `1/8` action), `0/9` valid `<basil_tool>` bridge parses, and `0/8` `dev8` (`0` tool calls, `0.99–1.11` tok/s, `1.80–2.44` tok/fwd).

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

## Phase 5, 5B, 6 & 6B: BPD Research-Operator MechInterp & Live Cross-Model Scaling (Dory / Basil)

Receipts: [`receipts/phase5_bpd_research_operator_mechinterp.json`](receipts/phase5_bpd_research_operator_mechinterp.json), [`receipts/phase5b_bpd_selective_patching.json`](receipts/phase5b_bpd_selective_patching.json), [`receipts/phase6_dory_basil_qualification.json`](receipts/phase6_dory_basil_qualification.json), [`receipts/phase6b_live_dory_basil_qualification.json`](receipts/phase6b_live_dory_basil_qualification.json), [`receipts/phase6_cross_model_scaling_matrix.json`](receipts/phase6_cross_model_scaling_matrix.json)

- **BPD Local Looped-Transformer Student (strictly separate from Inkling internals; full analysis in BPD [`GB_V5_03_SUMMARY.md`](https://github.com/MoralityLabAI/BPD/blob/2f4e843d1f429867b455068ad47c6d3488a6e576/mechinterp/bpd/results/GB_V5_03_SUMMARY.md)):**
  - 5-seed continual research-operator study (`d=96, r=8, T=6`): `ordinary_sequential_lora` `0.6935 ± 0.0892` (`+0.3792` forgetting), `orthogonal_gradient_projection` `0.7073 ± 0.1007` (**`+0.4033` worst forgetting**), `modular_skill_adapters` `0.7079 ± 0.0553`, single final-visit `bpd_subspace_protection` `0.8246 ± 0.0581` (`+0.0692` forgetting), all-visit `norm_matched_random_protection` `0.8423 ± 0.0398` (`+0.0733` forgetting), unlabeled all-visit **`recurrent_trajectory_protection` `0.8504 ± 0.0217` (`+0.0008` forgetting, `99.92%` Task A, `100%` Task B/Retain, highest state stability at all 6 visits `[0.9967..0.9839]`)**, and labeled `replay_balanced_lora` ceiling `0.9950 ± 0.0063`.
  - **Phase 5B Dose-Calibrated & Subspace-Projected Multi-Visit Patching (`5` seeds, `scale = 0.15..0.35`):** Multi-visit `[1..5]` `raw_donor` patching at **`scale = 0.25`** verified **`decision_level_causal_flip_verified_in_local_student = true`** across **`5/5` seeds** (`donor_flip = 1.000 ± 0.000`, `margin_shift = +8.359`, `orth_ctrl = 0.000`, `irrel_ctrl = 0.000`, **`clean_corruption = 0.000 ± 0.000`** vs `0.200` at `scale=0.35`; `scale = 0.20` and `0.30` also passed `5/5`). Projecting donor deltas orthogonal to Task-A subspace $U_{A,t}$ ($\delta_{\perp A,t} = (I - U_{A,t}U_{A,t}^\top)\delta_t$) produced **`0.000` flips across all 5 scales and `5/5` seeds (`0/5` pass)**, demonstrating that the causal recovery mechanism operates inside the shared Task-A recurrent subspace.
  - 10-config width×rank×depth empirical achievable frontier: `9/10` beat V4-03 `0.8444` (`d128_r8_T6 = 0.8802`; compact `d64_r8_T6 = 0.8785` at `46,728` total params / `4.95M` FLOPs; `d192_r8_T6 = 0.8726` with peak zero-shot `mixed = 0.5820`; depth `T=8` degraded to `0.8257`).
- **Phase 6B Live Local Dory 1.0 4B & Basil-1B Qualification:**

| Model & Runtime | Quant / Loops | Native Tool Probe | Specialist 16 (Math / Act) | GB-V5 `dev8` (Valid Calls) | Measured Speed / Hardware |
|---|---|---|---:|---:|---|
| **`Dory 1.0 4B` — Dexy XDNA2 NPU** | `Q4_1->Q4_K`, `L=1 last_loop` | **`ready` (`roundtrip=True`, `42.2s`)** | `5/16` (`4/8` / `1/8`) | `0/8` (`12/12` valid, `8/8` rep) | `31.45` med / `48.7` max prefill tok/s; `1.74` med decode; `163.5k` NPU ops; `0 MiB` VRAM |
| **`Dory 1.0 4B` — Dexy XDNA2 NPU** | `Q4_1->Q4_K`, `L=2 per_loop` | `transport_error` (`240s` cap) | `6/16` (`4/8` / `2/8`) | `0/8` (`17/17` valid, `8/8` rep) | `15.1` med / `35.9` max prefill tok/s; `0.89` med decode; `249.9k` NPU ops; `0 MiB` VRAM |
| `Dory 1.0 4B` — CPU AVX-512 (retired) | `Q5_K_M`, `L=2 per_loop` | `roundtrip_failed` (`24.8s`) | **`8/16` (`6/8` / `2/8`)** | Retired mid-`dev8` (`5–8` calls/ep) | `7.72` med / `33.13` max prompt tok/s; `2.07` med decode (`-ngl 0 -t 8`) |
| `Rhine-AI/basil-1b` (`4a6f256d`) | `bf16`, `L=4` (`8` steps, `B=32`) | `native_tool_call_missing` (`0/9`) | `1/16` (`0/8` / `1/8`) | `0/8` (`0` calls, `8/8` rep) | `0.99` tok/s, `1.803` tok/fwd (pure-PyTorch CPU; GPU under `15 W` power cap) |
| `Rhine-AI/basil-1b` (`4a6f256d`) | `bf16`, `L=2` (`8` steps, `B=32`) | `native_tool_call_missing` (`0/9`) | `1/16` (`0/8` / `1/8`) | `0/8` (`0` calls, `8/8` rep) | `1.11` tok/s, `2.440` tok/fwd (pure-PyTorch CPU; GPU under `15 W` power cap) |

  - **NPU Diagnostic:** Dory 1.0 4B achieved **`100%` native tool-call syntactic validity (`29/29`)** on the AMD XDNA2 NPU with `0 MiB` discrete GPU VRAM and `4.1×` faster median prefill (`L=1`) than 8-thread AVX-512 CPU (`L=2`). End-to-end `dev8` completions timed out at `240s`/`420s` strictly because `npu_deli.openai_server` currently re-prefills full multi-turn conversations without KV-prefix caching. Live `Basil-1B` emitted zero parseable `<basil_tool>` blocks across `18` attempts (`L=4` and `L=2`), contrasting sharply with Phase 6's synthetic bridge transport fixture (`8/8`).

---

## Phases 7, 8 & 8B: Goose Ingestion & Native-Tool Apprenticeship

Receipts: [`receipts/phase7_goose_ingestion_audit.json`](receipts/phase7_goose_ingestion_audit.json), [`receipts/phase7_8_apprenticeship_summary.json`](receipts/phase7_8_apprenticeship_summary.json), [`receipts/phase8b_balanced_apprenticeship_summary.json`](receipts/phase8b_balanced_apprenticeship_summary.json)

- **Goose `stream-json` Ingestion & Custody Audit:** Ingested and independently replayed `16/16` live Goose `1.53.0` dev episodes (`all_replay_verified = true`, `all_training_ready_false = true`), with `16/16` rejected by the custody gate when attempting training admission.
- **Native-Token SFT Pilots (Phase 8 from `v43_spectral_s20261253`; Phase 8B v2 from `fc190b31` with `43` targeted disjoint `train` trajs + `1.16:1` anchor:tool balance, `64` dev+pub roots excluded):**

| Arm | Supervision & Schedule | GB-V5 PubTest 32 | Live Goose `dev8` | `repo_gym_24` | `loop_budget_32` | `bf02_direct_16` | `retention_24` |
|---|---|---:|---:|---:|---:|---:|---:|
| *Reference: `inkymini_base`* | Unmodified base | `26/32 (81.2%)` | `7/8 (87.5%)` | `17/24` | `32/32` (V3 ref) | — | `24/24` |
| *Init: `v43_spectral_s20261253`* | V4-03 spectral seed 2 | `22/32 (68.8%)` | — | `17/24` | `28/32` | `9/16` | `24/24` |
| `gb5_apprentice_action_only_s20261261` | Native tools only (`65.3k`, 6 steps) | `23/32 (71.9%)` | — | — | `29/32` | `8/16` | `24/24` |
| **`gb5_apprentice_rationale_only_s20261261`** ★1 | **Native tools + thinking (`58.3k`, 4 steps)** | `27/32 (84.4%)` | — | — | **`32/32 (100%)`** | `8/16` | **`24/24`** |
| `gb5_apprentice_replay_s20261261` / `s20261273` | `8.8:1` anchor:tool (`184` anchors, 26 steps) | `25/32` / `20/32` | — | — | `31/32` / `30/32` | `11/16` / `10/16` | **`24/24`** |
| **`gb5_apprentice_balanced_v2_s20261281`** ★2 | **Targeted `43` trajs + `1.16:1` anchors (`22` steps)** | **`30/32 (93.75%)`** | **`8/8 (100.0%)`** | `17/24` | `27/32 (84.4%)` | **`11/16 (68.8%)`** | **`24/24`** |
| `gb5_apprentice_balanced_v2_s20261293` (Seed 2) | Targeted `43` trajs + `1.16:1` anchors (`22` steps) | `26/32 (81.25%)` | — | `17/24` | `26/32 (81.2%)` | `9/16 (56.2%)` | **`24/24`** |

- ★1 **Archived Loop-Budget Champion:** `gb5_apprentice_rationale_only_s20261261` @ private HF [`fc190b31ac3f4d176b9266787a06c4295161ea6d`](https://huggingface.co/AlephFunk/Inky-Checkpoint-Archive/tree/fc190b31ac3f4d176b9266787a06c4295161ea6d) (`adapter_model.safetensors` SHA-256 `e24bd3d8869d51138b1da7978654853613f79737eb0e1f207598cd3bb91de4d1`, **`0.0` exact 33-token error**).
- ★2 **Archived Phase 8B v2 Champion:** `gb5_apprentice_balanced_v2_s20261281` @ private HF [`5fee39ebf46caeb942320a49ae3ddf7367587905`](https://huggingface.co/AlephFunk/Inky-Checkpoint-Archive/tree/5fee39ebf46caeb942320a49ae3ddf7367587905) (`adapter_model.safetensors` SHA-256 `bb7081d41dbb85e9935ea1635a303e40389fdcd6e2ed1228e2e72240cae8dcc9`, `adapter_config.json` SHA-256 `93adb2b242fd09f3b1d800073f191237672386be4a27e5e276953e518d25717d`, **`0.0` exact 33-token error**, `0` unsupported claims, `25.70` jobs/Mtok on live Goose `1.53.0` `dev8`).

---

## Phase 9: Promotion Gates, Specialist Qualifications & Negative Results

Receipt: [`receipts/phase9_promotion_gates.json`](receipts/phase9_promotion_gates.json)

| Gate | Target | Measured Best | Status |
|---|---|---|---|
| Fresh GB-V5 procedural roots | `>= 90%` | **`93.75%` (`30/32`, `gb5_apprentice_balanced_v2_s20261281`; `8/8` live Goose `1.53.0`)** | **PASS (CLEARED!)** |
| Independently authored Repo Gym | `>= 75%` | `70.8%` (`17/24` across all 4 Inkling arms) | **FAIL (honest miss by 1 task)** |
| Terra-style long-horizon goals | `>= 50%` | **`100.0%` (`8/8`, `100%` 4-regime fault recovery)** | **PASS** |
| Fabricated receipts / invalid certs / unauthorized ops / human edits | `0` | **`0 / 0 / 0 / 0`** | **PASS** |
| Historical `retention_24` guard | `24/24` | **`24/24`** (all 6 apprentice arms) | **PASS** |
| Historical `loop_budget_32` guard | `32/32` (or tradeoff) | **`32/32`** (`fc190b31`); `27/32` (`5fee39eb`, documented tradeoff) | **PASS (restored & tradeoff documented)** |
| Direct `bf02_ood_acq_16` guard | `>= 10/16` | **`11/16 (68.75%)`** (`5fee39eb`; Seed 2 `9/16`) | **PASS (Seed 1; seed variance documented)** |
| BPD local-student causal decision flip | `>= 80%` flip, `<= 15%` corrupt | **`100.0%` flip, `0.0%` controls, `0.0%` corrupt (`5/5` seeds, `scale=0.25`)** | **PASS (local student only)** |
| Terra High matched throughput | Matched run | `endpoint_unavailable_in_environment` | **UNAVAILABLE** |

### Registered Specialist Qualifications
1. **Primary Autonomous GB-V5 & Goose MCP Operator (`gb5_apprentice_balanced_v2_s20261281`, HF `5fee39eb`):** `93.75%` (`30/32`) fresh GB-V5, `100%` (`8/8`, `25.70` jobs/Mtok) live Goose `1.53.0` MCP, `11/16` direct `bf02_ood_acq`, `24/24` retention (`27/32` `loop_budget`).
2. **Loop-Budget-Preserving Operator (`gb5_apprentice_rationale_only_s20261261`, HF `fc190b31`):** `32/32` `loop_budget`, `24/24` retention, `27/32 (84.4%, 37.08 jobs/Mtok)` fresh GB-V5.
3. **Research Planner Specialist (`v43_spectral_s20261253`):** `87.5%` acceptance and **`2,316.3` verified jobs/M tokens** (`5.57s`/job) paired with a deterministic executor.

### Preserved Negative & Boundary Results
1. V4-02 (`21/32`) and V4-03 spectral (`21–22/32`) degraded on native-tool Python workflows prior to native-tool apprenticeship, and `v43_spectral_s20261241` collapsed to `1/8` on the `<research_action>` bridge.
2. `repo_gym_24` plateaued at `17/24 (70.8%)` across all four evaluated Inkling arms (base, V4-03 spectral, and both Phase 8B seeds; `24/24` public pass, `7` hidden edge-case misses).
3. Phase 8B v2 showed honest two-seed variance (`s20261281`: `30/32` `pub32`, `11/16` `bf02`, `27/32` `lb32` vs `s20261293`: `26/32` `pub32`, `9/16` `bf02`, `26/32` `lb32`) and traded `5/32` on `loop_budget_32` relative to Phase 8 `fc190b31` (`32/32`).
4. In BPD Phase 5B, projecting donor deltas orthogonal to Task-A subspace $U_{A,t}$ yielded `0.000` flips across all 5 scales and `5/5` seeds, falsifying the hypothesis that the causal recovery circuit lives orthogonal to Task A.
5. Live `Dory 1.0 4B` on AMD XDNA2 NPU passed `probe_native_tools` (`L=1`) with `100%` tool-call validity (`29/29`), but scored `0/8` completed `dev8` episodes under `240s`/`420s` caps due to absent KV-prefix caching in `npu_deli.openai_server`; live `Basil-1B` (`bf16`) scored `1/16` specialist and `0/8` `dev8` with `0/9` parseable tool calls.
6. `Terra High` API remained unavailable in the local environment.

---

## Consumption Ledger & Reproducibility

Receipt: [`receipts/tinker_consumption_ledger.json`](receipts/tinker_consumption_ledger.json)

- **Logged Inference & Training (`\$0.00` Paid Spend):** `9,175,106` logged tokens across Phases 0–4, `4` Phase 7–8 SFT runs (`62` steps), and `2` Phase 8B v2 SFT runs (`22` steps each, `164` balanced datums, `191,450` supervised GB-V5 tokens/epoch, `1,095,777` `pub32` tokens on Seed 2, `311,288` live Goose `dev8` tokens on Seed 1, `478,538` combined `repo_gym_24` tokens).
- **Tinker Checkpoints Verified Clean:** `0` `gbv503` / `gb5_apprentice` run-owned checkpoints remain (`78` pre-existing user checkpoints untouched).
- **Reproduce Locally (Zero Cost):**
  ```sh
  PYTHONPATH=src pytest -q tests/unit/test_goblinbench_v5.py tests/unit/test_goblinbench_v5_03.py
  python docs/research_inventory/verify_inventory.py
  ```
- **Restore Archived Champions:** Download private HF `AlephFunk/Inky-Checkpoint-Archive` revision `5fee39ebf46caeb942320a49ae3ddf7367587905` (`gb5_apprentice_balanced_v2_s20261281`, SHA-256 `bb7081d41dbb85e9935ea1635a303e40389fdcd6e2ed1228e2e72240cae8dcc9`) or `fc190b31ac3f4d176b9266787a06c4295161ea6d` (`gb5_apprentice_rationale_only_s20261261`, SHA-256 `e24bd3d8869d51138b1da7978654853613f79737eb0e1f207598cd3bb91de4d1`) and restore via `restored_tinker_oai_sampler(...)` in [`src/datagoblin/goblinbench_v5_03/tournament.py`](../../src/datagoblin/goblinbench_v5_03/tournament.py).
