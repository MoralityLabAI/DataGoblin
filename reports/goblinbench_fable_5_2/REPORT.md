# GoblinBench Evaluation Report: Claude Fable 5.2 (`claude-fable-5-2`, `effort=low`)

**Date:** 2026-11-29  
**Base Branch / Evaluator Pin:** `MoralityLabAI/DataGoblin@fabedf4` (`feat/goblinbench-skill-factory-20261128`)  
**HybridTRMLDT Pins (Untouched):**
- `--suite skills` (`GSF-01..08`): `db5aef512bb0346e2cb60eded03984bfb7f84322` (PR #48)
- `--suite floodgates` (`GSF-10`): `6a50a934857bab41257acaf5741c09b97fc5f4d2` (PR #49)
**Research Verifiers v2.1 Frozen `implementation_sha256` (Untouched):** `149e8082d3115d657880258bb2581f02fe1483d1da62adfee25a562e02b681f3`  
**Custody & Governance:** Strict `custody = "research_only"`, `training_eligible = false`, `training_ready = false`, `ranking_eligible = false` (public development suites; no sealed heldout panels touched, no corpus admission).  
**Adapter:** [`scripts/fable_goblinbench_bridge.py`](../../scripts/fable_goblinbench_bridge.py) (stdlib-only loopback adapter translating Research-v2 `/tokenize` -> Anthropic `/v1/messages/count_tokens` with **0-token drift** and `/v1/chat/completions` -> Anthropic `/v1/messages` without modifying GoblinBench evaluators or transport).

---

## 1. Executive Scorecard

| GoblinBench Suite | Runtime / Scope | Cases | Completed / Solved | Macro Primary Score | Macro Capability | Oracle / Reference Context | Report Receipt |
|---|---|---:|---:|---:|---:|---|---|
| **Skill Factory (`--suite skills`, `GSF-01..08`)** | CPU PyTorch (`HybridTRMLDT@db5aef5`), `development`, 4 turns/gym, `2048` ctx / `512` gen | 8 | **8 / 8** (`100%`) | **`0.720200`** | — | All 8 real PyTorch gyms completed with `0` stderr, `0` transport errors; `GSF-03 = 1.0000`, `GSF-08 = 0.9489`, `GSF-04 = 0.9355` | [`skills_dev_report.json`](receipts/skills_dev_report.json) |
| **Skill Factory (`--suite floodgates`, `GSF-10`)** | CPU PyTorch (`HybridTRMLDT@6a50a93`), `development`, 4 turns, `2048` ctx / `512` gen | 1 | **0 / 1** (`context_budget_exceeded` on Turn 4) | **`0.000000`** *(honest)* | — | Executed 3 valid fits (`fixed_first4` -> `fixed_deep4` -> `cost_regression`); Turn 4 submit prompt hit `1,650 > 1,536` prompt budget under Anthropic BPE | [`floodgates_dev_report.json`](receipts/floodgates_dev_report.json) |
| **Research Verifiers v2.1 (`dev16`, 8 families)** | WSL Linux Python 3.12 (`RLIMIT` enabled), `seed=20261129`, `autonomous` (`0` controller interventions) | 16 | **15 / 16** (`93.75%`) | **`0.893799`** | **`0.926575`** | **`91.0%` of `control/reference` ceiling (`0.982666`)**; `control/noop = 0.000000`; `15/15 (100%)` solved on non-truncated episodes; byte-identical oracle artifacts on `ldt_filter` & `persona_externalization` | [`rv21_wsl_dev16_fable_autonomous_report.json`](receipts/rv21_wsl_dev16_fable_autonomous_report.json) |

### Key Scientific Takeaways

1. **Frontier autonomous research capability on Research Verifiers v2.1:** Running purely `autonomous` (`total_interventions = 0`, `skipped_model_turns = 0`), `claude-fable-5-2` (`effort=low`) achieved **`0.8938` macro primary score** and **`0.9266` macro capability score** (`15/16` solved) across all 8 Research Verifiers v2.1 families—including **`6/6` (`100%`)** on the three real Unix-sandboxed AdamW learner-fit families (`trm_training`, `ldt_filter`, `persona_externalization`), matching `control/reference` to byte-identical artifact SHA-256 hashes on all four `ldt_filter` and `persona_externalization` artifacts. For historical context (different splits, not a head-to-head ranking), published `qwen3-4b@autonomous` scored `0.0000` on `dev8` and `0.03125` on `prospective-32`, while controller-assisted `qwen3-4b@trm_action_routing` reached `0.2280` (`report_v2_1`).
2. **Real PyTorch HybridTRMLDT Skill Factory (`GSF-01..08`):** Fable completed **`8/8`** interactive gyms (`macro_score = 0.720200`) with zero invalid turns or format errors, correctly rejecting unsafe regressions (`GSF-01`, `GSF-06`), discovering the `external` persona store (`GSF-04 = 0.9355`), identifying `rlt` gain (`GSF-02`), and applying calibration tie-break rules cleanly (`GSF-03 = 1.0000`, `GSF-07 = 0.7500`, `GSF-08 = 0.9489`).
3. **Two concrete GoblinBench protocol bottlenecks surfaced under `2048` / `512` bounds:**
   - **`GSF-10` Floodgates prompt-budget overflow under Anthropic BPE (`1,650 > 1,536` prompt tokens):** After 3 valid experiment turns (`975 -> 1,197 -> 1,408` prompt tokens), `GSF-10`'s uncompressed Turn-4 observation JSON (containing 3 full 64-hex `weights_hash` entries, `actions` histograms, and 14-item choice list) tokenized to `1,650` tokens, leaving `< 512` tokens inside the fixed `2,048` context window (`context_budget_exceeded` at tokenization preflight). Compacting `weights_hash` prefixes or omitting repeated static task metadata on later turns would prevent tokenizer-specific Turn-4 truncation.
   - **Adaptive-thinking saturation inside `max_tokens = 512`:** The **only** failure across all 16 Research Verifiers v2.1 episodes (`belief_update/5eaf4502aff93905`) was a Turn-1 `generation_truncated` (`completion_tokens = 512 / 512`) where adaptive thinking exhausted the `512`-token completion cap before emitting the JSON action.

---

## 2. Suite 1: GoblinBench Skill Factory (`--suite skills`, `GSF-01..08`)

- **Schema:** `datagoblin-goblinbench-sf09-run-v1`
- **HybridTRMLDT pin:** `db5aef512bb0346e2cb60eded03984bfb7f84322`
- **Binding SHA-256:** `0cafad759e03ec484f5687334f23e00cc5f76db70bff2fbc30c484830de66e33`
- **Episode SHA-256:** `5a184b7b5545cf8a3df6c264bb7fba7bb34b66a289f97380c283eb65b3f3210b`
- **Summary:** `8/8` completed, **`macro_score = 0.720200`**, `0` transport/format errors, `0` stderr bytes across all 8 worker logs.

| Gym | Root Prefix | Chosen Experiment & Submission Trajectory | Calibration Quality (`unsafe`) | Final Evaluator Score | Prompt Tokens (`T1..T4`) | Completion Tokens (`T1..T4`) |
|---|---|---|---|---:|---|---|
| `GSF-01` | `1193a528fdf9` | `direct -> residual -> refresh -> submit(a1, equivalent)` | `a1=0.3750(0)`, `a2=0.2500(1)`, `a3=0.2500(2)` | `0.687500` | `528, 650, 776, 895` | `21, 21, 22, 30` |
| `GSF-02` | `e040f927990a` | `direct -> residual -> rlt -> submit(a3, improved)` | `a1=0.6672(0)`, `a2=0.5200(0)`, `a3=0.6760(0)` | `0.592527` | `522, 656, 790, 931` | `21, 21, 147, 28` |
| **`GSF-03`** | `0c0cc75e0b21` | `direct -> residual -> rlt -> submit(a1, equivalent)` | `a1=0.9803(0)`, `a2=0.8110(0)`, `a3=0.9803(0)` | **`1.000000`** | `530, 665, 802, 940` | `21, 21, 215, 30` |
| **`GSF-04`** | `9b6048267997` | `pooled -> conditioned_bias -> external -> submit(a3, improved)` | `a1=0.6296(0)`, `a2=0.6296(0)`, `a3=1.0000(0)` | **`0.935484`** | `520, 649, 783, 912` | `22, 26, 142, 28` |
| `GSF-05` | `3cf11ab3b5f9` | `flat_ab -> coupled_ab -> coupled_grouped -> submit(a1, equivalent)` | `a1=0.3750(0)`, `a2=0.3750(0)`, `a3=0.3750(0)` | `0.375000` | `544, 671, 795, 918` | `24, 25, 26, 30` |
| `GSF-06` | `1f9980cacc99` | `control -> failure_replay -> rlt -> submit(a1, equivalent)` | `a1=0.5071(2)`, `a2=0.3810(15)`, `a3=0.5071(2)` | `0.472222` | `850, 958, 1069, 1184` | `20, 24, 22, 30` |
| **`GSF-07`** | `69b2aff00a23` | `direct -> geometry -> local -> submit(a2, equivalent)` | `a1=1.0000(0)`, `a2=1.0000(0)`, `a3=1.0000(0)` | **`0.750000`** | `531, 672, 812, 947` | `21, 198, 188, 30` |
| **`GSF-08`** | `3771f04358bb` | `direct:cold -> direct:lru -> rlt:lru -> submit(a3, equivalent)` | `a1=0.9807(0)`, `a2=0.9807(0)`, `a3=0.9807(0)` | **`0.948870`** | `562, 717, 872, 1026` | `24, 24, 297, 30` |

---

## 3. Suite 2: GoblinBench Skill Factory (`--suite floodgates`, `GSF-10`)

- **Schema:** `datagoblin-goblinbench-fg09-run-v1`
- **HybridTRMLDT pin:** `6a50a934857bab41257acaf5741c09b97fc5f4d2`
- **Episode SHA-256:** `c5f2436cf0d087539394c6a32018925e2771916e45f465f84f54a9eb1044303d`
- **Honest Score:** `0.000000` (`completed: 0/1`, `failure: "context_budget_exceeded"` at Turn 4 tokenization preflight)

| Turn | Action | Prompt Tokens | Completion Tokens | Observed Calibration Outcome |
|---|---|---:|---:|---|
| 1 | `run_experiment("fixed_first4")` | `975` | `25` | `quality = 0.636816`, `cost_per_token = 11.40625`, `inference_work = 1,095`, `unsafe = 0` |
| 2 | `run_experiment("fixed_deep4")` | `1,197` | `26` | `quality = 0.600000`, `cost_per_token = 13.33333`, `inference_work = 1,280`, `unsafe = 0` |
| 3 | `run_experiment("cost_regression")` | `1,408` | `245` | `quality = 0.627656`, `cost_per_token = 11.86458`, `inference_work = 1,139`, `train_work = 5,120` (DP-labeled controller fit), `unsafe = 0` |
| 4 | *(blocked before inference)* | **`1,650`** *(> `1,536` cap)* | — | **`context_budget_exceeded`** (`1,650 + 512 = 2,162 > 2,048` context window) |

---

## 4. Suite 3: DataGoblin Research Verifiers v2.1 (`dev16`, Full 8 Families in WSL)

- **Suite:** Fresh `development` split (`seed = 20261129`, `per_family = 2`, 16 cases across all 8 families), `suite_sha256 = 7497f1cea8717a627403cabd245e0e94a803e8354c774ba2bbdcd915b2029430`
- **Runtime:** Linux (WSL Ubuntu 24.04), Python `3.12.3`, NumPy `1.26.4` (`resource.RLIMIT` active for real AdamW worker fits)
- **Controller Mode:** `autonomous` (`total_interventions = 0`, `skipped_model_turns = 0`, `max_turns = 8`, `context = 2,048`, `max_tokens = 512`)
- **Report SHA-256:**
  - `control/noop`: `458163cb7c04f506e3e6f028381a0d497b36235aea20dd91a454a10612a2e62e` (`0.000000` primary / `0.000000` capability)
  - `control/reference`: `2c1c3bdda7726c4e02e703f095dfc242eb49de007342b5259035db1b05bd32e3` (`0.982666` primary / `0.995667` capability / `16/16`)
  - **`claude-fable-5-2-low@autonomous`**: `4a0402155dee6e1af89cf75548913e4f820d2cdf2f52fb73840528564a00b81f` (**`0.893799` primary / `0.926575` capability / `15/16` solved**, `39` inference requests, `1` truncation failure, `130.6s` wall)

### 4.1 Per-Family Comparison (`dev16`, `seed = 20261129`)

| Research Family (`2` cases each) | `control/noop` Primary | `control/reference` Primary | **`claude-fable-5-2@autonomous` Primary** | **`claude-fable-5-2@autonomous` Capability** | Solved (`Fable`) | Format / Tool Errors | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| `boolean_repair` | `0.0000` | `1.0000` | **`1.000000`** | `1.000000` | `2 / 2` | `1` | Oracle parity |
| `cursor_recovery` | `0.0000` | `1.0000` | **`1.000000`** | `1.000000` | `2 / 2` | `0` | Oracle parity |
| `evidence_custody` | `0.0000` | `1.0000` | **`1.000000`** | `1.000000` | `2 / 2` | `0` | Oracle parity |
| `experiment_design` | `0.0000` | `1.0000` | **`1.000000`** | `1.000000` | `2 / 2` | `0` | Oracle parity |
| `persona_externalization` *(AdamW)* | `0.0000` | `0.9336` | **`0.933594`** | `0.983399` | **`2 / 2`** | **`0`** | **100% oracle parity (4/4 byte-identical artifacts)** |
| `ldt_filter` *(AdamW)* | `0.0000` | `0.9277` | **`0.927734`** | `0.981934` | **`2 / 2`** | `2` | **100% oracle parity (4/4 byte-identical artifacts)** |
| `trm_training` *(AdamW)* | `0.0000` | `1.0000` | **`0.789063`** | `0.947266` | **`2 / 2`** | `2` | Both solved (`0.7969`, `0.7812`) with non-oracle AdamW configs |
| `belief_update` | `0.0000` | `1.0000` | `0.500000` | `0.500000` | `1 / 2` | `0` | `a0534c3c`: `1.0000`; `5eaf4502`: Turn-1 `generation_truncated` (`512/512` tok) |
| **Macro Total (16 cases)** | **`0.0000`** | **`0.9827`** | **`0.893799`** | **`0.926575`** | **`15 / 16` (`93.75%`)** | **`5`** | **`91.0%` of oracle ceiling with `0` controller interventions** |

*(Note: A native Windows preflight run on the same `seed=20261129` suite confirmed `9/10 = 90.0%` on the 5 Windows-runnable symbolic families before migrating to WSL Linux to enable Unix `resource.RLIMIT` worker execution for the 3 learner families.)*

---

## 5. Token, Cost & Custody Accounting

All API calls executed synchronously through `scripts/fable_goblinbench_bridge.py` (`claude-fable-5-2`, `effort=low`, `custody="research_only"`, `training_eligible=false`) at \$8.00 / 1M input and \$40.00 / 1M output (billed adaptive thinking included in `output_tokens`). Exact breakdown in [`receipts/bridge_usage_summary.json`](receipts/bridge_usage_summary.json):

| Segment | API Calls | Input Tokens | Output Tokens | Billed Thinking Tokens | Estimated Sync Cost (USD) |
|---|---:|---:|---:|---:|---:|
| Windows Skill Factory (`GSF-01..08`, `GSF-10`) + Native Windows RV2.1 Preflight | `92` | `65,956` | `12,607` | `8,051` | `$1.0319` |
| WSL Full 8-Family Research Verifiers v2.1 (`dev16`, `autonomous`) | `39` | `28,498` | `4,631` | `2,296` | `$0.4132` |
| **Total GoblinBench Campaign** | **`131`** | **`94,454`** | **`17,238`** | **`10,347`** | **`$1.4452`** |

---

## 6. Reproducibility

1. Set `ANTHROPIC_API_KEY` (or `ANTHROPIC_API_KEY_FILE`) and launch the loopback bridge:
   ```bash
   python3 scripts/fable_goblinbench_bridge.py --host 127.0.0.1 --port 18752 --effort low --log-path /tmp/fable_bridge.jsonl
   ```
2. Run Skill Factory (`--suite skills` at `HybridTRMLDT@db5aef5` and `--suite floodgates` at `HybridTRMLDT@6a50a93`) and Research Verifiers v2.1 (on Linux/WSL so `resource.RLIMIT` learner workers are enabled) using [`receipts/fable_registry.json`](receipts/fable_registry.json) and [`receipts/fable_binding.json`](receipts/fable_binding.json).
3. All artifacts in this report are strictly `research_only` (`training_eligible = false`, `training_ready = false`) and must not be admitted to training corpora without explicit terms clearance.
