# Basil AgonOrc (XDNA2 NPU) × Untrained Inky vs. LudoJinn Inky (`v2-clean`)

**Date:** 2026-12-23
**Branch:** `feat/agonist-bench-v2`
**Scope:** All `8` open Agonism catalysts (`6 train` + `2 dev`); `confirm` (`agm-lj-05-ood-frame-dag`, `agm-sw-05-moral-hysteresis`, and Gym v2 `p6..p9`) remained **100% SEALED**.
**Cost & Hardware:** Orchestrator **`Basil AgonOrc`** ran live on **AMD Ryzen AI XDNA2 NPU (`0 MiB` discrete GPU VRAM)**. Worker API calls used Tinker **`$0.00` free tier only** (`billing` snapshot before/after: `events=108 -> 108`, `estimated_cost_usd=0.0 -> 0.0`, **`incremental_usd=$0.00`**).
**Standing Incumbent / Safety Boundaries:** `fixed_competent + DataOrc v3` remains the Gym v2 incumbent pending sealed confirmation. Floodgates BPD remains strictly read-only (`writes_enabled=false`, `in_decision_path=false`).

## 1. Basil AgonOrc Training & XDNA2 NPU Export

- **Init:** `agonist_basil_lora_v2.safetensors` (`11,108,352` trainable LoRA params, `r=24, alpha=48`, DUO block-diffusion).
- **Split custody:** `train`-split Agonism mechanics + generic verifier error taxonomy (`366` train / `66` val rows; **ZERO `dev`, ZERO `confirm` catalysts**).
- **Training (`vramorama` lease `1e83402f`):** `4` epochs, peak `2,430.8 MiB` VRAM, `1,033.4s`.
  - `val_duo_ce`: `2.80968` → `0.18931` (ep 1) → `0.13504` (ep 2) → **`0.06443` (ep 3)** → `0.10088` (ep 4).
  - Offline probe (`before -> after`):
    - Round-1 directive: `r1_valid_rate` `0.0 -> 1.0` (`30/30`), `r1_exact_acc` `0.0` (known split bug disclosed: `k % 6 == 0` with `6` `train` catalysts put all `induce_lj_causal` examples into `val` and `0` into `train`).
    - Round-2 repair routing: `r2_valid_rate` `0.0 -> 1.0` (`36/36`), **`r2_exact_acc` `0.0 -> 0.50`** (`4.5×` chance `0.111` across `9` balanced classes; `5` distinct emitted fixes: `enforce_rights:12`, `reorder_causes:10`, `add_flip_pair:6`, `none:6`, `add_abstain:2`).
- **XDNA2 NPU Export:** `npu_models_agonorc/basil-1b-npu` (`Q4_1+Q8_0`, `0.72 GB` vs `2.00 GB` BF16, `mean Q4_1 rel_l2=0.07891`, `13.3s` CPU conversion).

## 2. Live API Head-to-Head (`max_tokens=3072`, `reasoning_effort=0.2`, `temp=0.0`)

Workers evaluated under identical `Basil AgonOrc` live NPU orchestration, identical `SCHEMA_TEMPLATE`, identical Round-2 verifier feedback, and **zero heuristic fallbacks** (`r1_fallback_used=0`, `r2_fallback_used=0`):

- **Untrained Inky:** `thinkingmachines/Inkling-2-Mini:peft:65536:free`
- **LudoJinn Inky (`v2-clean`):**
  - `ludojinn_gamedev` → `neon-ludo-02-systems-free-v2-clean`
  - `gptstoryworld_narrative` → `neon-ludo-02-narrative-free-v2-clean`

| Metric | Untrained Inky | LudoJinn Inky (`v2-clean`) | Delta |
|---|---:|---:|---:|
| Catalysts tested (`train + dev`, `confirm` sealed) | 8 | 8 | — |
| R1 first-shot valid vehicles | 1 / 8 (12.5%) | **4 / 8 (50.0%)** | **+3 (4.0×)** |
| R1 `ludojinn_gamedev` valid (`train` + `dev`) | 0 / 4 (0.0%) | **4 / 4 (100.0%)** | **+4** |
| R1 `gptstoryworld_narrative` valid (`train` + `dev`) | 1 / 4 (25.0%) | 0 / 4 (0.0%) | -1 |
| R1 `stop_reason=length` truncations (`3,072` tok) | 5 / 8 | **0 / 8** | **-5** |
| R2 verifier-guided repairs | **2 / 7** | 0 / 4 | -2 |
| Final valid vehicles | 3 / 8 (`3` train, `0` dev) | **4 / 8** (`3` train, **`1` dev**) | **+1** |
| Unique causal IR signatures | 3 | **4** | **+1** |
| Causal IR entropy (bits) | 1.585 | **2.000** | **+0.415** |
| Verified synth rows produced (`training_permitted=true`) | 72 | **96** | **+24 (+33.3%)** |
| Mean `zlib` novelty ratio | **0.1174** | 0.1001 | -0.0173 |
| Mean `oracle - surface_cue` gap | 0.6805 | **0.6979** | **+0.0174** |
| API calls | 15 | **12** | **-20.0%** |
| API prompt tokens | 20,702 | **17,160** | -17.1% |
| API completion tokens | 40,020 | **14,541** | **-63.7% (2.75× fewer)** |
| API total tokens | 60,722 | **31,701** | **-47.8%** |
| Synth rows per 10k API tokens | 11.86 | **30.28** | **2.55×** |
| API wall time (s) | 248.9 | **98.2** | **-60.5% (2.53× faster)** |
| Synth rows per API minute | 17.35 | **58.66** | **3.38×** |
| `Basil AgonOrc` NPU valid JSON (`0 MiB` VRAM) | 16 / 16 (100%) | 16 / 16 (100%) | 0 fallbacks |
| `Basil AgonOrc` NPU R1 exact / R2 exact | 50.0% / 0.0% | 62.5% / 12.5% | — |
| `Basil AgonOrc` NPU tokens / wall (s) | 3,864 / 64.6s | 3,700 / 85.3s | — |
| Incremental paid USD | **$0.00** | **$0.00** | verified |

## 3. Per-Catalyst Outcomes

| Catalyst (`split`) | Untrained Inky (`R1 -> Final`) | LudoJinn Inky (`R1 -> Final`) |
|---|---|---|
| `agm-lj-01-causal-json` (`train`) | `length` (3,072t) → **PASS** via `b2=enforce_rights` (`5b3304f90ecb`) | **R1 PASS** (1,325t, `2ebf20f8122c`) |
| `agm-lj-02-gar03-budget` (`train`) | `deg_domains` (2,784t) → **PASS** via `b2=add_abstain` (`271da12efb6f`) | **R1 PASS** (1,116t, `3d9b07864c82`) |
| `agm-lj-03-memory-cert` (`train`) | `length` (3,072t) → fail (`insufficient_verified_pairs`, `pair_0_missing_surface_cue`) | **R1 PASS** (1,278t, `3b43cb36ea96`) |
| `agm-lj-04-hex03-parity` (`dev`) | `length` (3,072t) → fail (`abstain_case:missing_surface_cue`, `too_easy`) | **R1 PASS** (1,234t, `44d863212fae`) |
| `agm-sw-01-diplomacy-trace` (`train`) | `length` (3,072t) → fail (`pair_0_no_counterfactual_flip`) | `duplicate_env_structure` (992t) → `b2=add_flip_pair` → fail (`duplicate_env_structure`) |
| `agm-sw-02-symbolic-enforce` (`train`) | **R1 PASS** (2,417t, `2c6c92f8e022`) | `duplicate_env_structure` + pairs (981t) → `b2=add_flip_pair` → fail |
| `agm-sw-03-hypergame-neg` (`train`) | `multi-var intervention` (2,785t) → fail | `duplicate_env_structure` (968t) → `b2=add_flip_pair` → fail (`duplicate_env_structure`) |
| `agm-sw-04-1984-false-read` (`dev`) | `length` (3,072t) → fail (`invalid_abstain_case`) | pair flip (883t) → `b2=dedup_ir` → fail (`ir_disallowed_op:eq`, `ir_bad_keys_for_if`) |

**Accepted vehicle audit:** `7 / 7` accepted vehicles across both arms have **distinct** `ast_signature` hashes (`168` total verified rows, `168 / 168` `training_permitted=true`, verdicts `REJECT=87`, `ABSTAIN=61`, `ACCEPT=20`).

## 4. Honest Failure Analysis & Next Actionable Fixes

1. **`duplicate_env_structure` taxonomy gap caused `LudoJinn Inky` to miss `3/3` narrative `train` catalysts:** `neon-ludo-02-narrative-free-v2-clean` emitted structurally valid vehicles that collided with an already-accepted IR topology (`duplicate_env_structure`). Because `REPAIR_RULES["dedup_ir"]` omitted that exact code string, `Basil AgonOrc` emitted `fix="add_flip_pair"` on all `3` instead of `fix="dedup_ir"`. Adding `duplicate_env_structure` (plus `catalyst_id_mismatch`/`invalid_abstain_expr:*` and `mode="accept"` separation) + passing the prior accepted IR signatures into the Round-2 repair prompt is the highest-leverage v2 fix for `AgonOrc`.
2. **Thinking-budget confound on `Untrained Inky`:** Under the equal `max_tokens=3072` cap (`reasoning_effort=0.2`), `Untrained Inky` truncated `5/8` Round-1 calls at `3,072` tokens while `LudoJinn Inky` truncated `0/8` (`883–1,325` tokens). That represents a real efficiency advantage at `3,072` tokens (`2.55×` synth rows per 10k API tokens, `3.38×` rows/min), though a follow-up at `max_tokens=6144..8192` is needed to separate reasoning verbosity from raw schema/domain mastery.
3. **`Basil AgonOrc` R1/R2 quirks:**
   - Despite `induce_lj_causal` falling into `val` (`0` train rows), live NPU `Basil AgonOrc` emitted `focus="causal"` for `agm-lj-01-causal-json` on both arms (likely copying the literal prompt cue), while defaulting `agm-lj-03`/`04` to `belief`.
   - On `valid=1` R2 checks, `Basil AgonOrc` emitted `{"mode":"repair","fix":"none","stop":1}` (`fix` and `stop` right, `mode` wrong), lowering `r2_exact_acc` (`0.0%` / `12.5%`).
4. **No `dev` score on `Untrained Inky` (`0/2`) vs `1/2` on `LudoJinn Inky` (`agm-lj-04-hex03-parity` passed R1 cleanly).**

## 5. Artifacts

- [basil_agonorc_train_receipt.json](basil_agonorc_train_receipt.json)
- [basil_agonorc_vs_inky_receipt.json](basil_agonorc_vs_inky_receipt.json)
- [agonorc_inky_vehicles.jsonl](agonorc_inky_vehicles.jsonl) (`7` unique verified declarative SynthVehicle specs)
- [agonorc_inky_induced_synth.jsonl](agonorc_inky_induced_synth.jsonl) (`168` verified synth rows, `training_permitted=true`)
