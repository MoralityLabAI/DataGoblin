# GB-BF-01: GoblinBench Budget Frontier

**Package:** `src/datagoblin/goblinbench_bf01/`  
**CLI:** `python -m datagoblin.goblinbench_bf01 {digest|generate-corpus|oracle}`  
**Stacked On:** PR #136 (`research/fable-goblinbench-20261129`, commit `4669edf7142813e2262e1242e46229f2e1a5de7c`)  
**Frozen Evaluators Preserved:** `datagoblin.research_v2` (`73ac4d4d...`), `datagoblin.research_v2_1` (`149e8082...`), `datagoblin.skill_factory`, and `reports/goblinbench_fable_5_2/` remain byte-identical.

## Motivation

PR #136 surfaced two concrete budget bottlenecks in GoblinBench's fixed `2048`-context / `512`-generation contract:
1. **Context-budget overflow (`GSF-10` Floodgates Turn 4):** Verbose JSON observations (repeated static task metadata, 64-hex `weights_hash` strings, action histograms) reached `1,650 > 1,536` prompt tokens under Anthropic's BPE tokenizer, blocking submission on Turn 4 despite 3 valid fits.
2. **Action-generation truncation (`belief_update/5eaf4502`):** Long internal deliberation exhausted `max_tokens = 512` before emitting the terminal JSON object (`generation_truncated`).

GB-BF-01 systematically investigates research capability as a function of **context budget**, **recurrent computation (`K` passes)**, and **action-generation output budget** on the **exact same pinned task roots**.

## Core Mechanisms

1. **Deterministic Compact Observation Serialization (`serialization.py`):**
   - `original`: exact byte-identical GB-SF-09 Skill Factory prompt (`skill_factory.prompt`).
   - `compact_decision`: deduplicates static metadata (`setup`, `schema`, `root`, `limits`), compresses 64-hex hashes to 8-hex verification tags bound to `ArtifactIDMap`, and keeps exact ranked artifact summaries (`id`, `choice`, `quality`, `unsafe`, `inference_work`, `train_work`, `hash_tag8`).
   - `compact_ultra`: retains the control anchor + top-2 Pareto artifacts (lossless for optimal submission) and omits verbose choice notes for tight `512`/`1024`-token budgets.
2. **Exact Artifact-ID Mapping (`ArtifactIDMap`):**
   - Bijective 1:1 host-side mapping `short_id <-> (host_id, full_hash)` rejecting collisions, unknown aliases, or hash mismatches.
3. **Persistent Research-State Compression (`PersistentResearchStateBF01`):**
   - Continuation-sufficient state carried across turns with a cryptographic `state_sha256` chain and exact compression-loss auditing (`measure_compression_loss`): `char_compression_ratio`, exact model tokenizer savings, `artifact_id_bijection_exact`, `control_anchor_preserved`, `ranking_kendall_tau`, `best_artifact_preserved`, `claim_equivalence`, and `compression_cal_regret`.
4. **Output-Budget-Aware Action Generation (`BudgetSpec`, `OutputBudgetController`):**
   - Uses each model's live `/tokenize` endpoint to select the highest-fidelity serialization fitting inside `context_tokens - max_new_tokens`, escalates `compact_decision -> compact_ultra` when `adaptive_fallback=True`, and adapts prompt framing to `max_new_tokens`.
5. **Independently Generated Verified Training Corpus (`corpus.py`):**
   - Zero Fable outputs (`fable_outputs_included: false`, `training_ready: false` pending corpus admission).
   - Exact deterministic verifiers for `resource_allocation`, `experiment_selection`, and `research_state_compression`, with contrastive suboptimal trajectories for preference/RLT supervision.
