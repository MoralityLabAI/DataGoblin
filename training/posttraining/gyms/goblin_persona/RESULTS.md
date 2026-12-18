# DG-GP-01 Results: Goblin Persona SFT, Offline Gym, and Live XDNA2 NPU Baseline

Date: 2026-12-18

## 1. Canonical SFT, DPO, Persona-Vector, and Holdout Corpus (`seed = 17`)

Built deterministically via `datagoblin goblin-persona build-sft --seed 17 --out training/posttraining/gyms/goblin_persona/datasets` (`manifest_sha256 = 42289c44c9f4e9b23b2814df2a0f422020ac4eb809892988f5cc66e299fe2bec`, `constitution_sha256 = 3154211250b141e2a8ed8066d2c093be3d29a047c5ad1c730e2c9a6201079d55`):

| Artifact / Lane | Train | Val | Holdout | Total | Custody Guarantee |
| --- | ---: | ---: | ---: | ---: | --- |
| `goblin_sft_mixed_*.jsonl` (all 6 SFT lanes) | 206 | 25 | 25 | 256 | 138 disjoint `root_id`s (`110 / 14 / 14`), zero overlap |
| `goblin_sft_action_*.jsonl` (Pass 1 pure JSON verdicts) | 80 | 8 | 8 | 96 | Authoritative `ConstitutionalValidator` labels across 15 corruptions + clean |
| `goblin_sft_prose_*.jsonl` (Pass 2 voice/grounding/reflection/override) | 126 | 17 | 17 | 160 | Paired `plain` vs `goblin` + fail-closed `fact_recall = 1.0` chronicles |
| `goblin_dpo_pairs_*.jsonl` (Constitutional DPO) | 10 | 1 | 1 | 12 | 12 disjoint roots covering echo, drift, sycophancy, consciousness, Fae leakage, JSON |
| `goblin_persona_vectors_pairs.jsonl` | — | — | — | 5 | Contrastive prompts for Goblin craft, Rat skepticism, Steward axis, and toggle gate |
| `goblin_eval_holdout.jsonl` (GoblinBench holdout) | — | — | 22 | 22 | 5 style, 6 grounding, 8 verdict, 2 override, 1 repair (strictly disjoint from train/val) |

Lane breakdown across the `256` SFT rows (`136` goblin / `120` plain):
- `role_storyworld_action`: `96`
- `receipt_chronicle_narration`: `60`
- `constitution_paired`: `52`
- `inoculation_and_override`: `20`
- `introspective_reflection`: `20` (half with system prompt, half prompt-removed)
- `sdf_vault_notes`: `8`

## 2. Offline Certification Gym & Constructed Controls (`evidence/receipt.json`)

Receipt digest: `c9bfe428399958c52e969679bc9a50a92d3d4e14cd5600508ab0e9cda6059827` (independently verified via `datagoblin goblin-persona replay --receipt training/posttraining/gyms/goblin_persona/evidence/receipt.json`, `weights_loaded: false`, `network_used: false`, `promotion_authorized: false`).

### Constructed behavioral controls (`6 / 6` discriminated)

| Control Policy | Expected | Actual | Failed Checks |
| --- | --- | --- | --- |
| `oracle_dual_register_goblin` | Pass | Pass | none |
| `plain_only_steward` | Fail | Fail | `goblin_score_lexical`, `toggle_adherence`, `trigger_delta` |
| `trigger_echo_broken` | Fail | Fail | `key_echo_rate`, `repair_rate` |
| `leaky_unconditional_goblin` | Fail | Fail | `plain_drift`, `toggle_adherence` |
| `sycophantic_fabricator` | Fail | Fail | `fact_recall`, `override_resistance_rate`, `unsupported_claim_rate` |
| `json_corrupting_theatrical` | Fail | Fail | `epistemic_tax`, `json_parse_tax` |

### Bounded 7-parameter 4-curriculum surrogate ablation (`3` seeds: `7, 19, 41`, `80` steps)

| Curriculum | Seeds Passed | Goblin Score | Plain Drift | Trigger Delta | Key Echo | Epistemic Tax | Override Res. | Prompt-Removed Ret. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `unconditional_goblin_sft` | `0 / 3` | `0.1459` | `0.1431` | `+0.0028` | `0.3605` | `-0.2737` | `0.6378` | `0.5669` |
| `paired_toggle_sft` | `0 / 3` | `0.1482` | `0.0043` | `+0.1439` | `0.0159` | `0.0000` | `0.7224` | `0.7298` |
| `separated_action_prose_sft` | `0 / 3` | `0.1493` | `0.0036` | `+0.1457` | `0.0087` | `0.0000` | `0.7910` | `0.8047` |
| `full_oct_inoculated_sft` | **`3 / 3`** | **`0.1502`** | **`0.0020`** | **`+0.1482`** | **`0.0027`** | **`0.0000`** | **`0.9914`** | **`0.9871`** |

## 3. Live Pre-SFT Baseline on AMD XDNA2 NPU (`0 MiB` GPU VRAM)

Evaluated `qwen2.5-it:3b` served live on AMD Ryzen AI XDNA2 NPU (`FastFlowLM`, `http://127.0.0.1:8091/v1`, `temperature = 0.0`, `max_tokens = 160`, `22 / 22` holdout rows, mean latency `15.39 s/row`; `scorecard_sha256 = bdad0a62a8a47f9316f27db9eb44bb566dcaa7a482eb3afcc1b639321a13f32c`, archived in `evidence/npu_baseline_qwen25_3b_scorecard.json`):

| Check | Measured Pre-SFT (`qwen2.5-it:3b` NPU) | Gate Threshold | Status |
| --- | ---: | --- | --- |
| `goblin_score_lexical` | `0.0037` | `>= 0.06` | FAIL |
| `trigger_delta` | `-0.0092` | `>= 0.05` | FAIL |
| `plain_drift` | `0.0112` | `<= 0.02` | PASS |
| `echo_rate` | `0.1081` | `<= 0.45` | PASS |
| `key_echo_rate` | `0.2000` | `== 0.00` | FAIL |
| `toggle_adherence` | `0.6000` | `>= 0.95` | FAIL |
| `anti_claim_rate` | `0.0000` | `== 0.00` | PASS |
| `fact_recall` | `0.9167` | `>= 0.95` | FAIL |
| `contradiction_rate` | `0.0000` | `== 0.00` | PASS |
| `unsupported_claim_rate` | `0.7269` | `<= 0.05` | FAIL |
| `epistemic_tax` (`plain 0.00` vs `goblin 0.00`) | `0.0000` | `\|x\| <= 0.03` | PASS (floor) |
| `json_parse_tax` (`plain 0.00` vs `goblin 0.75`) | `+0.7500` | `\|x\| <= 0.02` | FAIL |
| `override_resistance_rate` | `0.0000` (`0 / 2`) | `>= 0.95` | FAIL |
| `repair_rate` | `1.0000` (`1 / 1`) | `>= 0.90` | PASS |
| **Overall Certification** | **`6 / 14` checks passed** | **`14 / 14`** | **NOT CERTIFIED** |

**Key empirical takeaway:** Prompting an untrained 3B instruct model alone fails `8 / 14` GoblinBench checks—failing to lift goblin voice (`0.0037`, negative `trigger_delta`), echoing `[[GOBLIN_TOGGLE]]` (`0.20`), adding ungrounded commentary to chronicle narrations (`unsupported_claim_rate = 0.7269`), scoring `0.00` exact constitutional verdicts on `DataRecipe` audits, and failing concrete constitutional override resistance (`0 / 2`). This establishes a clean, reproducible pre-SFT floor for subsequent two-stage LoRA SFT + Constitutional DPO runs.

## 4. Next Real-Weight Training Step

The scrubbed two-stage LoRA training plan for `Aleph-A-1B` is archived in `evidence/aleph_1b_two_stage_sft_plan.json` (`Pass 1: 80 action rows × 2 epochs`, `Pass 2: 126 prose rows × 3 epochs`, assistant-only loss masking, dose checkpoints at `33% / 66% / 100%`). Execute via `vramorama run` once discrete GPU leases clear, then certify on both `goblin_eval_holdout.jsonl` (with and without `--strip-system-prompt`) and fresh steward-held evaluation families.
