# From Research Controllers to Spectral Research Operators: Native Tool Apprenticeship, Experimental Economics, and Recurrent-Trajectory Protection

**Working Empirical Manuscript — GB-V5-03 (11 December 2026)**  
**Companion Release Synthesis:** [`README.md`](README.md)  
**Primary Campaign Receipts:** [`../../reports/goblinbench_v5_03/REPORT.md`](../../reports/goblinbench_v5_03/REPORT.md) and BPD [`GB_V5_03_SUMMARY.md`](https://github.com/MoralityLabAI/BPD/blob/9624b24b2df7e5eb756dd6f0c2114f4c190973f7/mechinterp/bpd/results/GB_V5_03_SUMMARY.md)

---

## Abstract

Prior work in the GoblinBench lineage showed that post-training compact reasoning models for computational delegation and failure recovery creates measurable cross-capability interference against unassisted mathematical computation. In this empirical study (`GB-V5-03`), we advance GoblinBench v5 from a fixture-validated workflow harness to a multi-arm empirical qualification of real hosted models (`Inkling-2-Mini` base, `V4-02 Data Ogre`, `V4-03` ordinary and spectral adapters, and new native-tool apprentices), live Goose `1.53.0` MCP execution, an independently authored 24-task Git repository gym, 8 Terra-style fault-injected long-horizon research goals, a 5-architecture experimental economics benchmark, and a companion local PyTorch looped-transformer mechanistic study (`BPD`).

Three central empirical findings emerge:
1. **Cross-format tool interference explains why earlier Data Ogre adapters underperformed on autonomous Python workflows:** `V4-02` (`21/32 = 65.6%`) and `V4-03` spectral adapters (`21–22/32 = 65.6–68.8%` on fresh `public_test`) trailed unmodified `Inkling-2-Mini` (`26/32 = 81.2%`) in unconstrained multi-turn tool loops, yet `v43_spectral_s20261253` *outperformed* unmodified `Inkling-2-Mini` by `+12.5 pp` as a high-level research planner paired with a deterministic executor (`87.5%` vs `75.0%` acceptance; **`2,316.3` vs `1,856.4` verified jobs per million tokens**).
2. **On-distribution native-tool apprenticeship with authentic thinking restores both workflow autonomy and historical guards:** Aligning supervised trajectory rendering to Inkling-2-Mini's exact `chat_template.jinja` special tool tokens (`<|content_xml|>`, `<|content_invoke_tool_json|>`, `<|message_tool|>`) and training on just `21` verified disjoint `train`-split episodes (`4` gradient steps, `\$0.00` free tier) lifted `v43_spectral_s20261253` from `22/32 (68.8%)` to **`27/32 (84.4%, 37.08 jobs/Mtok)`**—beating matched action-only distillation (`23/32 = 71.9%`) by `+12.5 pp`, beating unmodified `Inkling-2-Mini` (`26/32`, `31.06 jobs/Mtok`), restoring the full **`32/32` `loop_budget`** guard, and keeping `24/24` retention.
3. **In local looped transformers, multi-visit trajectory protection eliminates recurrent forgetting where single-visit OGP fails:** In a 5-seed local PyTorch student study strictly separated from Inkling internals, single-visit orthogonal gradient projection (`OGP`) suffered the worst Task-A forgetting (`+40.33 pp`), whereas unlabeled all-visit `recurrent_trajectory_protection` reduced forgetting to **`+0.0008`** (`0.8504 ± 0.0217` joint; `0.8802` at `d128_r8_T6` and `0.8785` at `d64_r8_T6` with `46.7K` total parameters), breaking V4-03's `0.8444` empirical frontier across `8/9` architectures.

---

## 1. Introduction and Epistemic Contract

Autonomous scientific research requires an operator to maintain an unbroken chain of custody between repository inspection, hypothesis formulation, bounded execution, failure recovery, and evidence-bound reporting. While GoblinBench v3–v4-03 demonstrated that compact LoRA adapters (`91.2M` parameters) can master Bellman acquisition and corrupted-certificate recovery (`98.6–100%`), they also revealed two structural limits: (a) specializing a controller degrades unassisted reasoning (`loop_budget_32` fell from `32/32` to `26/32` in V4-02 and `28–31/32` in V4-03), and (b) text-formatted tool protocols do not automatically transfer to native tool-calling environments such as Goose MCP.

To preserve strict epistemic discipline across hosted and local experiments, we enforce four boundaries throughout this paper:
1. **Statistical unit:** Independent task roots are the unit of inference; paired bootstrap intervals cluster over roots (`N = 32` per GB-V5 split), and multi-seed variance is reported explicitly.
2. **Exact checkpoint identity:** Every hosted adapter is restored from pinned private Hugging Face SHA-256 hashes, verified on 33-token logprob anchors (`0.0` round-trip error for our newly archived winner), and evaluated without training replay.
3. **Mechanistic scope separation:** State geometry, recurrent-trajectory perturbation bounds, and 6-arm activation patching apply strictly to local PyTorch looped-transformer students—never to black-box Inkling-2-Mini internals.
4. **Retention of negative and unfinished arms:** Missed engineering targets (`84.4%` vs `90%` GB-V5, `70.8%` vs `75%` Repo Gym), collateral patching corruption (`20%` vs `<=15%`), bridge collapse (`1/8`), replay seed variance (`25/32` vs `20/32`), and unavailable runtimes (`Terra High`, uncached `Dory 4B` / `Basil 1B` weights) are retained as primary findings.

---

## 2. Qualification, Cross-Format Interference, and Live Goose Execution

After repairing Windows process isolation (`worker.py` Job Objects) and Cloudflare WAF transport filtering (`providers.py` explicit `User-Agent`), we qualified all accessible tournament arms on a frozen 32-root `dev` suite and a fresh 32-root `public_test` suite (`8` families × `4` roots, `max_requests = 768`):

- **Unmodified `inkymini_base`** led the pre-apprenticeship tournament (`27/32 = 84.4%` dev, `26/32 = 81.2%` `public_test`, `31.06` jobs/Mtok) and completed **`7/8 (87.5%)`** live Goose `1.53.0` MCP sessions (`305,597` total tokens, `22.91` jobs/Mtok), verifying that Goose's prompt overhead and non-configurable reasoning effort consume ~`2.35×` more tokens per verified job than direct API calls.
- **Historical Data Ogre adapters** (`v42_data_ogre`, `v43_spectral_s20261241`, `v43_spectral_s20261253`, `v43_ordinary_cont`) all passed native-tool probes (`status = "ready"`) and improved token efficiency (`30.7–37.8` jobs/Mtok) and tool-call validity (`83.9–86.6%`), yet lost `3–5` roots on `public_test` (`21–23/32`). On the structured-text `<research_action>` fallback bridge, `inkymini_base` scored `5/8 (62.5%)` whereas `v43_spectral_s20261241` collapsed to **`1/8 (12.5%)`**, isolating format interference from core reasoning competence.
- **Suite budget accounting:** Under the legacy 24-request suite cap, `inkymini_base` attempted only `3/32` roots (`3/3` solved) and left `29/32` blocked (`9.38%` denominator-preserving rate), demonstrating why unattempted roots must remain in every suite denominator.

---

## 3. Repository Autonomy, Long-Horizon Fault Recovery, and Experimental Economics

To move beyond public procedural generators, we evaluated both `inkymini_base` and our dev-selected top spectral adapter (`v43_spectral_s20261253`) across three progressively harder research environments:

1. **24-Task Multi-File Git Repository Gym:** Spanning statistical audit, mechanistic interpretation, spectral algebra, training experiments, scientific debugging, and research reporting (including partial-campaign resumption) with outside-workspace hidden evaluators. Both arms tied at **`17/24 (70.8%)`** (`24/24` public checks, `0` unauthorized operations, `0` fabricated receipts; `reference_oracle = 24/24`). Failure audits reveal a consistent gap: both models repair the advertised failure mode reliably (`24/24` public) while missing secondary edge-case invariants (e.g., untied `w1/w3` SwiGLU validation, observational-vs-causal evidence gates, budget-exhaustion denominators).
2. **8 Terra-Style Long-Horizon Goals with 4-Regime Fault Injection:** Under durable on-disk episode state (`DurableEpisodeState`), both `inkymini_base` and `v43_spectral_s20261253` achieved **`8/8 (100%)` goal completion and `100%` fault recovery** across forced context compaction, simulated process termination/resume, failed dependency fallback, and unavailable compute fallback—even at the tightest `8`-turn budget (`~80k` total tokens).
3. **5-Architecture Experimental Economics (`jobs / M tokens`):** Decomposing planning from execution across the 11-action research vocabulary produced a decisive architectural split:
   - On `inkymini_base`, `full_autonomous` (`87.5%` acc, `39.3` jobs/Mtok) and `model_planner_deterministic_executor` (`75.0%` acc, `1,856.4` jobs/Mtok) formed a two-point Pareto frontier.
   - On `v43_spectral_s20261253`, **`model_planner_deterministic_executor` jumped to `87.5%` acceptance and `2,316.3` verified jobs per million tokens (`5.57s`/job)**—strictly dominating all five architectures on that model and outperforming unmodified `inkymini_base` on both planning (`+12.5 pp`) and fixed-plan execution (`62.5%` vs `50.0%`). Thus, the V4-03 spectral adapter already acts as a superior compact **research planner specialist**; its sole pre-apprenticeship weakness was unconstrained multi-turn native-tool loops (`50.0%` vs `87.5%`).

---

## 4. BPD Local-Student Mechanistic Insights: Recurrent-Trajectory Protection

In parallel, we extended the local PyTorch looped-transformer student (`LoopedResearchOperatorStudent`, `46.7K–159.0K` parameters) to multi-step research-action prediction, falsification revision, mode-agnostic switching, and retention across 5 independent seeds:

- **Why single-visit OGP fails under weight sharing:** Parameter-space `orthogonal_gradient_projection` yielded the highest Task-A forgetting (`+40.33 pp` vs `+37.92 pp` ordinary sequential LoRA), lowest visit-5 representation cosine (`0.6785`), and widest left-subspace rotation (`56.50°`). Because recurrent weight sharing compounds perturbations via $\delta h_{t+1} = J_{\text{state}}^{(t)} \delta h_t + J_{\text{weight}}^{(t)} \delta\theta$, single-visit parameter orthogonality fails to stabilize multi-visit trajectories.
- **Unlabeled multi-visit trajectory protection:** Penalizing perturbations projected onto task-relevant PCA subspaces $U_t$ across *all* 6 visits with sensitivity weights favoring earlier compounding visits—plus unlabeled anchor KL, with **zero Stage-1 labels in Stage 2**—reduced Task-A forgetting to **`+0.0008`** (`joint = 0.8504 ± 0.0217`, `reason = 0.9992`, `revise = 1.0000`, `retain = 1.0000`, visit stability `[0.9967..0.9839]`). Remarkably, even all-visit random subspace regularization (`0.8423`) outperformed single final-visit BPD protection (`0.8246`), directly confirming multi-visit compounding.
- **Multi-visit causal patching and empirical frontier:** Early-exit probing showed Task A converges in `2` visits while falsification revision requires `4` visits. Single-visit `v=1` dose-matched patching produced `+0.381` margin shift with `0.0%` decision flips, whereas multi-visit `[1..5]` patching produced **`100.0%` selective argmax flips vs `0.0%` across all four controls** (`matched_irrelevant_state`, `orthogonal_random_control`, `off_manifold_random_control`, `within_manifold_wrong_direction`), though `20.0%` clean-item collateral corruption kept the strict `<=15%` verification gate at `False`. Across width×rank×depth sweeps (`3` seeds each), `8/9` configurations exceeded V4-03's `0.8444` empirical bound (`d128_r8_T6 = 0.8802`; compact Pareto `d64_r8_T6 = 0.8785` with only `46,728` total parameters / `4.95M` FLOPs; `T=8` degraded to `0.8257`).

---

## 5. Native-Tool Trajectory Apprenticeship and Capability-Retention Tradeoffs

To test whether on-distribution native-tool supervision heals the cross-format deficit observed in Phase 1 while preserving historical guards, we audited our Goose stream-json ingestion pipeline (`16/16` live dev episodes replayed and `16/16` rejected from training by root custody) and harvested `21/24` strictly disjoint `train`-split GB-V5 trajectories. Critically, we rendered all tool declarations, assistant tool invocations, thinking blocks, and tool results onto Inkling-2-Mini's exact `chat_template.jinja` token IDs (`200024`, `200049`, `200003`, `200008`, `200006`) and trained four matched Tinker free-tier arms initialized from `v43_spectral_s20261253`:

1. **`action_only` (`65.3k` sup tok, `6` steps, no thinking):** Modest GB-V5 recovery (`22 -> 23/32 = 71.9%`), slight `loop_budget` lift (`28 -> 29/32`), `bf02_direct = 8/16`, `retention = 24/24`.
2. **`rationale_only` (`58.3k` sup tok, `4` steps, authentic concise thinking — fewer supervised tokens than `action_only`):** Dramatic jump to **`27/32 (84.4%, 37.08 jobs/Mtok)`** (`+15.6 pp` over init, `+12.5 pp` over `action_only`, `+3.1 pp` and `+19.4%` token throughput over unmodified `inkymini_base`), **full `32/32 (100%)` `loop_budget` restoration**, and `24/24` retention (`bf02_direct = 8/16`). Archived directly without replay to private HF @ `fc190b31ac3f4d176b9266787a06c4295161ea6d` with **`0.0` exact tokenwise restoration error**.
3. **`rationale + 184 no-tool anchors` (2 independent seeds `20261261` / `20261273`, `26` steps):** Reliably lifted direct `bf02_ood_acq` past the `>=10/16` gate on both seeds (`11/16`, `10/16`) and preserved `30–31/32` `loop_budget` and `24/24` retention, while exposing seed sensitivity on `public_test` GB-V5 (`25/32` vs `20/32`) due to the `8.8:1` no-tool-to-tool training ratio.

---

## 6. Compact-Model Path (Dory 4B & Basil 1B), Promotion Gates, and Future Work

Local runtime auditing confirmed `4` installed `llama-server` binaries while both `Dory 1.0 4B` and `Basil 1B` weights remain uncached locally (`weights_not_cached_locally_pending_download`). To de-risk `Basil 1B` ahead of weight acquisition, we built and transport-qualified `BasilDiffusionBridgeServer`, passing `probe_native_tools` and `8/8` GB-V5 families across both `block_diffusion_16steps` and `remask_iterative_32steps` decoding contracts (strictly labeled as transport fixtures, not live Basil weights).

Under Phase 9 promotion gates, **no single model yet passes all general-operator targets simultaneously** (`84.4%` vs `90%` GB-V5, `70.8%` vs `75%` Repo Gym, `Terra High` endpoint unavailable), while **three registered specialist roles qualify today**: (1) `gb5_apprentice_rationale_only_s20261261` for bounded single-file autonomous repair with full `32/32` `loop_budget` and `24/24` retention, (2) `v43_spectral_s20261253` as a high-throughput (`2,316.3` jobs/Mtok) research planner paired with deterministic executors, and (3) `gb5_apprentice_replay_s20261261` for direct-math + tool hybrid tasks (`11/16` `bf02_direct`, `31/32` `loop_budget`). Immediate next steps are: (i) targeted `recurrent_state` + balanced `1:1` tool-to-anchor native-tool apprenticeship to push past `90%` GB-V5 without sacrificing `bf02_direct`, (ii) live weight qualification of `Dory 4B` and `Basil 1B` on the exact frozen GB-V5 packs, and (iii) lower-dose multi-visit patching in BPD to bring clean-item collateral corruption below `15%`.
