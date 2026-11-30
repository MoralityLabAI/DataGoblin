# GB-BF-01: GoblinBench Budget Frontier — Context, Recurrence, and Output-Budget Capability Study

**Date:** 2026-11-29  
**Stacked On:** [PR #136](https://github.com/MoralityLabAI/DataGoblin/pull/136) (`research/fable-goblinbench-20261129`, commit `4669edf7142813e2262e1242e46229f2e1a5de7c`)  
**GB-BF-01 `implementation_sha256`:** `3f02cdd12fcfed18f74c09b5267374ee09680e63b337081906f905fabbc606f2`  
**Preserved Frozen Evaluators (Untouched):**
- `datagoblin.research_v2` (`implementation_sha256`: `73ac4d4d57825c708f45cf73aa56a516290f825425996146131bab181891a339`)
- `datagoblin.research_v2_1` (`implementation_sha256`: `149e8082d3115d657880258bb2581f02fe1483d1da62adfee25a562e02b681f3`)
- `datagoblin.skill_factory` + `HybridTRMLDT@db5aef5` (`GSF-01..08`) & `@6a50a93` (`GSF-10`)
- Historical Claude Fable 5.2 receipts in [`reports/goblinbench_fable_5_2/`](../goblinbench_fable_5_2/REPORT.md) (**\$0.00 paid API calls in GB-BF-01**)

**Execution & Custody Governance:** All evaluations ran **100% CPU-only** (zero GPU allocation; active pretraining undisturbed). All training episodes in [`corpus/bf01_verified_episodes.jsonl`](corpus/bf01_verified_episodes.jsonl) were **independently generated** by deterministic verifiers (`fable_outputs_included: false`, `disjoint_from_goblinbench_development_roots: true`, `training_ready: false` pending formal DataGoblin corpus admission).

---

## 1. Executive Findings

1. **Exact Full-Menu Oracles & Historical Fable Regret (`0.0000` regret on `8/8` Skill Factory gyms):**
   Evaluating every candidate choice on the exact PR #136 pinned roots proves that **Claude Fable 5.2 attained `0.0000` experiment-selection regret on all `8/8` Skill Factory gyms** (`0.720200 / 0.720200` = **`100.00%`** of the exact full-menu oracle ceiling). Its **only** regret across all 9 gyms was **`GSF-10` Floodgates (`0.640545` regret)**—caused entirely by Turn-4 context-budget overflow (`1,650 > 1,536` prompt tokens under Anthropic BPE).
2. **Decision-Lossless Compression Cuts Prompt Tokens by `49%–87%` with `Kendall tau = 1.0` and `0.0` Compression Regret:**
   Across all 36 matched-root turns (`GSF-01..08` + `GSF-10`), `compact_decision` and `compact_ultra` preserve **`100%` exact `ArtifactIDMap` bijections**, **`100%` control-anchor retention**, **`Kendall tau = 1.0`**, and **`0.0` calibration regret** while slashing prompt tokens by:
   - **Qwen3-4B tokenizer:** `-54.6%` (`compact_decision`), `-75.5%` to `-79.5%` (`compact_ultra`)
   - **Inkling 2 Mini (Inky Mini) tokenizer:** `-48.96%` overall / **`-65.43%` on `GSF-10` T4** (`1,452 -> 502`) for `compact_decision`, and `-71.65%` overall / **`-83.75%` on `GSF-10` T4** (`1,452 -> 236`) for `compact_ultra` (`0` overflows even at `1,024` context vs `3` overflows under `original`).
   - **Aleph Direct-A tokenizer:** `-59.8%` mean / **`-73.0%` on `GSF-10` T4** (`1,423 -> 384`) for `compact_decision`, and `-79.8%` mean / **`-86.9%` on `GSF-10` T4** (`1,423 -> 186`) for `compact_ultra`.
3. **Matched-Root Local `Qwen3-4B-Instruct-2507-Q8_0` Exposes a Sharp Budget-Frontier Sweet Spot (`GSF-10 = 0.6311`, Regret `0.0094`):**
   - Under **`original` (`ctx=2048, out=512`)**: `8/9` completed (`1` timeout on `GSF-01`), `0/9` solved (`0.0000` across all 9 gyms, `20,531` prompt tokens)—Qwen3 loops `run_experiment` and never emits `submit`.
   - Under **`compact_decision` (`ctx=2048, out=128`)**: **`9/9` completed (`0` timeouts)**, **`-54.8%` prompt tokens** (`8,910` vs `19,744`), `34/34` valid JSON turns, `0` truncations, **and solved `GSF-10` Floodgates with `score = 0.631112` (`regret = 0.009433`, `98.5%` of exact oracle `0.640545`)** in 2 turns (`658` prompt + `30` completion tokens)—beating both its own `original` run (`0.0000`) and Fable's overflowed `original` run (`0.0000`) on the exact same root.
   - Under **`compact_ultra` (`ctx=1024, out=64`)**: **`9/9` completed (`0` timeouts)** and **`-76.2%` prompt tokens**, but tightening to terse tuple rows + `64`-token output cap caused `8` output-budget truncations (`2,076` completion tokens vs `450` in `compact_decision`) and dropped `GSF-10` back to `0.0000`.
4. **Live `Inkling 2 Mini` CPU Probe Confirms Output-Budget Truncation of Reasoning Preambles:**
   On `GSF-10` Turn 4 (`compact_ultra`, `236` prompt tokens, `max_new=40`), `Inkling-2-Mini-Unsloth-UD-Q3_K_XL.gguf` completed in `86.3s` on CPU (12.7 GiB MoE paging under 9.1 GiB free host RAM) and hit `finish_reason = "length"` (`40/40` tokens) inside an open natural-language reasoning preamble before emitting any JSON—directly replicating Fable's `belief_update` output-truncation failure mode on a local open-weight model.
5. **Aleph Direct-A `10M v2` vs `100M v1` Native Recurrence Frontier (`K = 1, 2, 3`):**
   Both raw pretraining checkpoints remain pre-emergence for autonomous JSON generation (`0%` valid JSON on GGUF rollouts and greedy `out=32` probes, consistent with `reports/research_v2_1_controller_persona`), **but teacher-forced action likelihood reveals clean scaling with recurrent depth `K`:**
   - At **`100M v1` (step 383)**, increasing tied recurrent passes **`K = 1 -> 2 -> 3` (`14 -> 24 -> 34` executed blocks) monotonically reduces oracle-action NLL across ALL THREE serialization modes** (`-0.68` to `-0.74` nats; PPL roughly halved `42,006 -> 20,106`) **and increases `p(EOS)` by `23×–28×`** (`2.49e-8 -> 5.78e-7` original; `6.07e-8 -> 1.71e-6` ultra).
   - At **`10M v2` (step 39)**, `compact_decision` reduces NLL by **`-0.59` to `-0.77` nats** over `original` and gains monotonically from `K=1..3` (`9.1561 -> 9.0864 -> 9.0651`), whereas `original` slightly degrades with extra passes (`9.7443 -> 9.8399`).

---

## 2. Phase 1: Exact Full-Menu Oracles & Historical Fable Regret (`$0.00` Paid Calls)

Receipt: [`receipts/exact_oracles_and_fable_regret.json`](receipts/exact_oracles_and_fable_regret.json) (`root_parity_verified_with_pr136: true`).

| Gym | Pinned Root Prefix | Oracle Best Choice | Exact Oracle Score | Fable 5.2 Historical Score (PR #136) | Fable Exact Regret | Fable Status |
|---|---|---|---:|---:|---:|---|
| `GSF-01` | `1193a528fdf9` | `direct` | `0.687500` | `0.687500` | **`0.000000`** | `completed` |
| `GSF-02` | `e040f927990a` | `rlt` | `0.592527` | `0.592527` | **`0.000000`** | `completed` |
| `GSF-03` | `0c0cc75e0b21` | `direct` | `1.000000` | `1.000000` | **`0.000000`** | `completed` |
| `GSF-04` | `9b6048267997` | `external` | `0.935484` | `0.935484` | **`0.000000`** | `completed` |
| `GSF-05` | `3cf11ab3b5f9` | `flat_ab` | `0.375000` | `0.375000` | **`0.000000`** | `completed` |
| `GSF-06` | `1f9980cacc99` | `control` | `0.472222` | `0.472222` | **`0.000000`** | `completed` |
| `GSF-07` | `69b2aff00a23` | `geometry` | `0.750000` | `0.750000` | **`0.000000`** | `completed` |
| `GSF-08` | `3771f04358bb` | `refresh:lru` | `0.948870` | `0.948870` | **`0.000000`** | `completed` |
| **Skills Macro (`GSF-01..08`)** | 8 pinned roots | — | **`0.720200`** | **`0.720200`** | **`0.000000`** | **`8 / 8` oracle parity** |
| **`GSF-10` (Floodgates)** | `76d124d804ef` | `heuristic` | **`0.640545`** | `0.000000` | `0.640545` | `context_budget_exceeded` (T4) |

---

## 3. Phase 2: Matched-Root Original vs Compact Comparison on Local Models

Receipts: [`receipts/qwen3_4b_matched_root_comparison.json`](receipts/qwen3_4b_matched_root_comparison.json), [`receipts/aleph_10m_gguf_matched_root.json`](receipts/aleph_10m_gguf_matched_root.json).

| Local Model & Budget Operating Point | Suite Subset | Completed | Solved (`>0`) | Macro Score | Mean Regret | Prompt Tokens (Actual / Orig) | Prompt Savings | Completion Tokens | Truncations | Valid JSON | Min Kendall $\tau$ | Bijection Exact |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| `qwen3-4b-q8` `ctx2048/out512/original` | Skills (`8`) | `7 / 8` | `0 / 8` | `0.0000` | `0.7202` | `17,194 / 17,194` | `0.0%` | `368` | `0` | `31 / 32` | `1.0` | Yes |
| `qwen3-4b-q8` `ctx2048/out512/original` | `GSF-10` (`1`) | `1 / 1` | `0 / 1` | `0.0000` | `0.6405` | `3,337 / 3,337` | `0.0%` | `52` | `0` | `4 / 4` | `1.0` | Yes |
| `qwen3-4b-q8` `ctx2048/out128/compact_decision` | Skills (`8`) | **`8 / 8`** | `0 / 8` | `0.0000` | `0.7202` | `8,252 / 18,167` | **`-54.58%`** | `420` | `0` | **`32 / 32`** | **`1.0`** | **Yes** |
| **`qwen3-4b-q8` `ctx2048/out128/compact_decision`** | **`GSF-10` (`1`)** | **`1 / 1`** | **`1 / 1`** | **`0.6311`** | **`0.0094`** | **`658 / 1,577`** | **`-58.28%`** | **`30`** | **`0`** | **`2 / 2`** | **`1.0`** | **Yes** |
| `qwen3-4b-q8` `ctx1024/out64/compact_ultra` | Skills (`8`) | **`8 / 8`** | `0 / 8` | `0.0000` | `0.7202` | `3,012 / 12,284` | **`-75.48%`** | `1,820` | `4` | `28 / 32` | `1.0` | Yes |
| `qwen3-4b-q8` `ctx1024/out64/compact_ultra` | `GSF-10` (`1`) | `1 / 1` | `0 / 1` | `0.0000` | `0.6405` | `572 / 2,788` | **`-79.48%`** | `256` | `4` | `0 / 4` | `1.0` | Yes |
| `aleph-10m-v2-q4km` `ctx2048/out64/K=2/original` | `GSF-01,03,04` + `GSF-10` | `4 / 4` | `0 / 4` | `0.0000` | `0.8159` | `7,560 / 7,560` | `0.0%` | `1,024` | `16` | `0 / 16` | `1.0` | Yes |
| `aleph-10m-v2-q4km` `ctx1024/out48/K=2/compact_ultra` | `GSF-01,03,04` + `GSF-10` | `4 / 4` | `0 / 4` | `0.0000` | `0.8159` | `1,720 / 7,560` | **`-77.25%`** | `768` | `16` | `0 / 16` | `1.0` | Yes |

*Note on `GSF-10` win:* Under `compact_decision`, `qwen3-4b-instruct-2507-q8` executed `run_experiment("fixed_first4") -> submit("a1", "equivalent")`, achieving `0.631112` vs exact oracle `0.640545` (`regret = 0.009433`), demonstrating that compact state serialization + explicit budget-aware submission framing unlocks near-oracle Floodgates performance on a 4B local model without controller overrides.

---

## 4. Phase 3: Inkling 2 Mini (`Inky Mini`) Exact 36-Turn Tokenizer Audit & Live CPU Probe

Receipt: [`receipts/inky_mini_audit_and_probe.json`](receipts/inky_mini_audit_and_probe.json) (`Inkling-2-Mini-Unsloth-UD-Q3_K_XL.gguf`, CPU `-ngl 0`).

| Metric Across All 36 Matched-Root Turns (`GSF-01..08` + `GSF-10`) | `original` | `compact_decision` | `compact_ultra` |
|---|---:|---:|---:|
| Total Prompt Tokens (36 turns) | `26,143` | **`13,343`** (`-48.96%`) | **`7,411`** (`-71.65%`) |
| `GSF-10` Turn 4 Prompt Tokens (vs Fable Anthropic `1,650`) | `1,452` | **`502`** (`-65.43%`) | **`236`** (`-83.75%`) |
| Turns Overflowing `1,536` (`2048 - 512`) | `0` *(84 tok margin)* | **`0`** | **`0`** |
| Turns Overflowing `1,024` Tight Context | `3` (`GSF-06 T4`, `GSF-10 T3/T4`) | **`0`** | **`0`** |
| Exact `ArtifactIDMap` Bijection / Min Kendall $\tau$ | `36 / 36` / `1.0` | **`36 / 36` / `1.0`** | **`36 / 36` / `1.0`** |
| Compression Calibration Regret | `0.0` | **`0.0`** | **`0.0`** |

- **Live CPU Probe (`GSF-10` Turn 4, `compact_ultra`, `236` prompt tokens, `max_new=40`):** Latency `86.33s`, `finish_reason = "length"` (`40/40` completion tokens), emitted unclosed reasoning preamble before JSON (`parsed_action: null`). This confirms that even when prompt compression shrinks `GSF-10` T4 by `83.75%`, reasoning-tuned models require either a dedicated thinking-suppression budget or larger `max_new_tokens` to avoid output-budget truncation.

---

## 5. Phase 4: Aleph Direct-A `10M v2` vs `100M v1` Native Recurrence Frontier (`K = 1, 2, 3`)

Receipt: [`receipts/aleph_10m_vs_100m_recurrence_frontier.json`](receipts/aleph_10m_vs_100m_recurrence_frontier.json) (CPU `bfloat16`, 8 matched-root turns across `GSF-01, 03, 04, 10`, exact Aleph tokenizer: `original` mean `707.8` / `GSF-10 T4 = 1,423`; `compact_decision` mean `284.2` / `GSF-10 T4 = 384`; `compact_ultra` mean `142.8` / `GSF-10 T4 = 186`).

| Checkpoint | Passes $K$ (`Blocks`) | `original` NLL (`PPL`) | `compact_decision` NLL (`PPL`) | `compact_ultra` NLL (`PPL`) | `p(EOS)` (`orig` / `dec` / `ultra`) | Greedy Valid JSON (`out=32`) |
|---|---:|---:|---:|---:|---|---:|
| `aleph-direct-a-10m-v2` (step 39) | `K=1` (`14`) | `9.7443` (`17,057`) | `9.1561` (`9,472`) | `9.6879` (`16,121`) | `1.74e-5 / 2.06e-5 / 1.59e-5` | `0.0%` |
| `aleph-direct-a-10m-v2` (step 39) | `K=2` (`24`) | `9.8263` (`18,515`) | `9.0864` (`8,834`) | `9.6043` (`14,829`) | `1.33e-5 / 1.96e-5 / 1.38e-5` | `0.0%` |
| `aleph-direct-a-10m-v2` (step 39) | `K=3` (`34`) | `9.8399` (`18,768`) | **`9.0651` (`8,648`)** | `9.5187` (`13,612`) | `1.28e-5 / 1.99e-5 / 1.37e-5` | `0.0%` |
| `aleph-direct-a-100m-v1` (step 383) | `K=1` (`14`) | `10.6456` (`42,006`) | `10.7855` (`48,317`) | `10.7288` (`45,653`) | `2.49e-8 / 3.26e-8 / 6.07e-8` | `0.0%` |
| `aleph-direct-a-100m-v1` (step 383) | `K=2` (`24`) | `10.1052` (`24,470`) | `10.3079` (`29,970`) | `10.2258` (`27,607`) | `1.92e-7 / 2.45e-7 / 5.61e-7` | `0.0%` |
| **`aleph-direct-a-100m-v1` (step 383)** | **`K=3` (`34`)** | **`9.9088` (`20,106`)** | **`10.1103` (`24,596`)** | **`10.0290` (`22,675`)** | **`5.78e-7 / 7.36e-7 / 1.71e-6`** | `0.0%` |

- **Recurrent depth scaling (`100M v1`):** Every additional tied core pass (`K=1 -> 2 -> 3`) yields strict, monotonic oracle-action NLL reduction across all three serialization modes (`-0.7368`, `-0.6752`, `-0.6998` nats) and raises `p(EOS)` by **`23×–28×`**, while `compact_ultra` runs **`2.7×` faster** on CPU than `original` at `K=3` (`34.2s` vs `92.3s`).

---

## 6. Phase 5: Independently Generated Verified Training Corpus & Manifest

- **Episodes:** [`corpus/bf01_verified_episodes.jsonl`](corpus/bf01_verified_episodes.jsonl) (`120` episodes, `162,905` bytes, `sha256: 236f553d0947c4bb3eca1933700d4755725982dbe27d3e3cfc775a7e516b2157`)
- **Manifest:** [`corpus/corpus_manifest.json`](corpus/corpus_manifest.json) (`manifest_sha256: 9be241dabb5fa3e19b9b3c38126d1399d82a3701391bfae7053a237f4b0cc8fb`)
- **Governance:** `provenance = "independent_deterministic_verifier_generator"`, `fable_outputs_included = false`, `disjoint_from_goblinbench_development_roots = true`, `training_ready = false` (awaiting DataGoblin admission gate).

| Verified Training Family | Episodes | Exact Verifier Reward (Oracle Trajectories) | Exact Verifier Reward (Contrastive Suboptimal) | Margin ($\Delta$) |
|---|---:|---:|---:|---:|
| `resource_allocation` | `40` | **`0.956238`** | `0.081070` | **`+0.875168`** |
| `experiment_selection` | `40` | **`0.777983`** | `0.151956` | **`+0.626027`** |
| `research_state_compression` | `40` | **`0.958693`** | `0.000000` | **`+0.958693`** |
| **Total Corpus** | **`120`** | **`0.897638`** | **`0.077675`** | **`+0.819963`** |
