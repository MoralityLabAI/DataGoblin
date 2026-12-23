# AgonistBench v2: Matched Raw vs. LudoJinn v2 Agonist SFT, Unmodified INTELLECT-4, and Distillfall Inputs

**Date:** 2026-12-23
**Branch:** `feat/agonist-bench-v2`
**Cost & Hardware:** **`$0.00` total incremental spend** across Tinker (`events: 108 → 116 → 116`, `estimated_cost_usd=$0.00`) and Prime Intellect (`PrimeIntellect/INTELLECT-4-free`, `reported_cost_usd=$0.00`). All API harvesting, Tinker Rank-16 LoRA SFT, and 3-arm × 2-budget evaluations ran with **`0 MiB` discrete GPU VRAM**.
**Safety & Seals:**
- **`confirm` splits remained 100% SEALED** (`agm-lj-05-ood-frame-dag`, `agm-sw-05-moral-hysteresis`, Gym v2 `p6..p9`). `moral_hysteresis_v1` stayed `reference_only` (`training_permitted=false`).
- **Declarative, sandboxed tasks only:** Every candidate vehicle was verified inside `isolated_sandbox.py`'s separate `python -I -S` no-network, no-credentials subprocess (`env_keys=["SYSTEMROOT"]`, `network_blocked=True`, `subprocess_blocked=True`, `os_system_disabled=True`; zero arbitrary Python execution).
- **Standing Gym v2 incumbent:** `fixed_competent + DataOrc v3` unchanged. **Floodgates BPD:** strictly read-only (`writes_enabled=false`, `in_decision_path=false`).

![AgonistBench v2 3-Arm x 3K/8K Summary](agonist_inky_3arm_3k_8k_summary.svg)

## 1. Fixes & Expanded 36-Family Declarative Catalog

1. **Duplicate-structure repair mapping fixed** ([vehicle_repair.py](../agonist_bench/vehicle_repair.py)):
   - Mapped literal `duplicate_env_structure` deterministically to **`dedup_ir`**, ordered **ahead of** `add_flip_pair` / `widen_domains`.
   - Added prefix-aware classification for `invalid_rule_ir:*`, `invalid_abstain_ir:*`, `invalid_rule_expr:*`, `invalid_abstain_expr:*`, `invalid_abstain_case:*`, `pair_<k>_*`, and strict `valid=True → {"mode":"accept","fix":"none","stop":1}` separation.
   - Added alpha-invariant AST topology skeletons (`ir_topology_skeleton`) fed into both Round-1 and Round-2 prompts to prevent duplicate collisions, plus concrete IR syntax examples (removing concrete JSON snippets initially caused `{"op":"<var_name>"}` regressions, caught and fixed immediately).
   - Passed `ruff check .`, `pytest` (`34/34` green), and `probe_sandbox_isolation()`.
2. **Split-disjoint 36-family catalog** ([agonist_vehicle_expansion_v2.jsonl](../agonist_bench/data/agonist_vehicle_expansion_v2.jsonl) + open base Agonism v1):
   - `train_harvest`: **`20`** families (`6` base + `7` new `ludojinn_gamedev` + `7` new `gptstoryworld_narrative`).
   - `eval_id`: **`8`** held-out within-suite families (`2` base `dev` + `3` new `ludojinn_gamedev` + `3` new `gptstoryworld_narrative`).
   - `eval_unseen_transfer`: **`8`** completely unseen non-LudoJinn, non-Storyworld families (`general_systems_transfer`: GPU VRAM lease admission, formal proof soundness, API circuit-breaker, second-price auction mechanism, quorum consensus, distillation custody audit, iterative-refinement halting, dual-key safety interlock).

## 2. Stage A — Expanding Unique Verified Environment Roots (`train_harvest`, `max_tokens=8192`, `2` repair rounds)

Replacing the earlier `7`-root pool with a `20`-family declarative harvest yielded **`40` globally unique sandbox-verified harvested roots** (`+ 6` first-party reference roots = **`46` total unique verified roots**, **`6.6×`** the original `7`), with `$0.00` incremental cost:

| Harvest Arm (`$0.00`) | Unique Valid / 20 | R1 Pass | Repaired / R1 Fail | Total Tokens | Veh / 10K Tok |
|---|---:|---:|---:|---:|---:|
| `ludojinn_systems_v2_clean` | 10 / 20 | 7 | 3 / 13 | 143,467 | 0.6970 |
| `raw_inky` (`@ 8K`) | 14 / 20 | 12 | 2 / 8 | 180,689 | 0.7748 |
| `intellect4_free` (`@ 8K`, teacher) | **16 / 20** | **13** | **3 / 7** | 140,749 | **1.1368** |

*Notable harvest finding:* Once `raw_inky` was freed from the `3,072`-token truncation cap, `raw_inky` (`14/20`) outperformed `ludojinn_systems_v2_clean` (`10/20`), echoing NEON-LUDO-02 RQ-24's specialization/CoT-suppression tradeoff. Meanwhile unmodified `INTELLECT-4-free` achieved **`16/20`** (`1.1368` veh/10K, `1.47×` raw Inky, `1.63×` LudoJinn v2-clean) — and **`16/16` (`100%`) of its verified AST topologies were novel beyond all `30` Inky+reference roots!**

## 3. Stage B — Matched Rank-16 Agonist SFT (`$0.00` Tinker Free Tier)

Built **one frozen SFT dataset** (`agonist_inky_sft_v2.jsonl`, `sha256=054fe299f5d604a5be7a7055c7a028d2517761a86201dc7a1b11771cf8a1979b`):
- **`30` unique verified roots** (`6` first-party reference + `10` `ludojinn_systems_v2_clean` + `14` `raw_inky`).
- **`INTELLECT-4` STRICTLY EXCLUDED** (`intellect4_excluded=true`, segregated for Distillfall cross-architecture inputs only) and **ZERO `eval_id`, `eval_unseen_transfer`, or `confirm` rows**.
- **`125` examples (`skipped_over_4096=0`):** `60` `r1_induce` + `30` `r2_drill_dedup_ir` + `5` `r2_real_repair` + `30` drills across `add_flip_pair` (`9`), `enforce_rights` (`5`), `fix_json` (`5`), `add_abstain` (`4`), `widen_domains` (`4`), `reorder_causes` (`2`), `split_vis_hid` (`1`).

Both arms trained with identical `rank=16`, `epochs=2`, `batch_size=8`, `lr=1.5e-4`, `seed=20261223`, identical batch order, assistant-only loss mask, and `InklingTokenizer` `<|message_model|>` / `<|content_text|>` contract (`systems-v2-clean` was used because it passed `4/4` `ludojinn_gamedev` in the prior run, whereas `narrative-v2-clean` hit `3/3` duplicate collisions; `systems-v2-clean` only stores `sampler_weights` so Tinker resumed via `create_training_client_from_state`):

| SFT Arm (`$0.00`) | Init Checkpoint | Ep 1 Mean Loss | Ep 2 Mean Loss (Last) | Saved Tinker Sampling URI |
|---|---|---:|---:|---|
| `raw_inky_agonist_sft` | `thinkingmachines/Inkling-2-Mini:peft:65536:free` | 1.12275 | 0.82469 (0.41799) | `tinker://79a132a1-d8f9-5a15-beef-47b45ce4e132:train:0/sampler_weights/agonist-v2-raw-inky-r16-s20261223` |
| `ludojinn_v2_agonist_sft` | `neon-ludo-02-systems-free-v2-clean` (Rank-16) | **1.04849** | **0.77725 (0.37913)** | `tinker://79a132a1-d8f9-5a15-beef-47b45ce4e132:train:1/sampler_weights/agonist-v2-ludojinn-v2clean-r16-s20261223` |

## 4. Stage C — Held-Out 3-Arm × (`3K`, `8K`) Evaluation (`16` Families, `1` Repair Round, Isolated Sandbox)

All `3` arms received identical Round-1 prompts, identical fixed `dedup_ir` Round-2 feedback, and identical `isolated_sandbox.py` verification (`eval_id`: `8`, `eval_unseen_transfer`: `8`, `overlap_with_train_sft = 0` for **every** accepted vehicle across **all** arms!):

| Arm @ Output Budget | Overall Valid / 16 | R1 Pass | Repaired / Fail | `eval_id` / 8 | Unseen Transfer / 8 | Total Tok | Veh / 10K Tok | Synth / 10K Tok | Entropy (b) | `zlib` Nov | `oracle-cue` | Truncs | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`raw_inky_agonist_sft@3072`** | **13 / 16 (81.3%)** | **12** | **1 / 4 (25%)** | **6 / 8** | **7 / 8 (87.5%)** | 69,621 | **1.8673** | **44.81** | **3.700** | 0.1035 | **+0.7692** | **0** | **$0.00** |
| **`raw_inky_agonist_sft@8192`** | **13 / 16 (81.3%)** | **12** | **1 / 4 (25%)** | **6 / 8** | **7 / 8 (87.5%)** | 69,621 | **1.8673** | **44.81** | **3.700** | 0.1035 | **+0.7692** | **0** | **$0.00** |
| `ludojinn_v2_agonist_sft@3072` | 11 / 16 (68.8%) | 11 | 0 / 5 (0%) | 5 / 8 | 6 / 8 (75.0%) | **69,573** | 1.5811 | 37.95 | 3.459 | 0.1053 | +0.7386 | **0** | **$0.00** |
| `ludojinn_v2_agonist_sft@8192` | 11 / 16 (68.8%) | 11 | 0 / 5 (0%) | 5 / 8 | 6 / 8 (75.0%) | **69,573** | 1.5811 | 37.95 | 3.459 | 0.1053 | +0.7386 | **0** | **$0.00** |
| `intellect4_free@3072` | 8 / 16 (50.0%) | 8 | 0 / 8 (0%) | 5 / 8 | 3 / 8 (37.5%) | 78,974 | 1.0130 | 24.31 | 3.000 | 0.1121 | +0.7083 | 2 | **$0.00** |
| `intellect4_free@8192` | 6 / 16 (37.5%) | 5 | 1 / 11 (9.1%) | 3 / 8 | 3 / 8 (37.5%) | 93,329 | 0.6429 | 15.43 | 2.585 | **0.1189** | +0.6667 | **0** | **$0.00** |

### Key Scientific Takeaways (Honest & Unspun)
1. **Contrary to the warm-start hypothesis, `raw_inky_agonist_sft` outperformed `ludojinn_v2_agonist_sft` despite higher SFT training loss** (`0.825` vs `0.777`): `+2/16` (`+12.5 pp`), `+1/8` on `eval_id`, **`+1/8` on unseen transfer (`87.5%` vs `75.0%`)**, **`+18.1%` synth rows per 10K tokens (`44.81` vs `37.95`)**, and `1/4` vs `0/5` repair after feedback. Paired discordance: `both=10`, `raw_only=3` (`eval-sw-03-guild-tariff`, `xfer-04-auction-incentive`, `xfer-08-dual-key-interlock`), `lj_only=1` (`xfer-07-loop-halt-gate`; exact sign-test `p=0.625` at `N=16` — directional lead favoring **Raw Inky** rather than definitive proof).
2. **`3K` == `8K` for both Agonist-SFT adapters (`0` truncations at `3,072` tokens):** SFT compressed declarative vehicle synthesis cleanly below `3K` tokens, reaching **`44.81` verified synth rows / 10K tokens** (`1.48×` the prior `LudoJinn v2-clean` `30.28` record and `3.78×` Untrained Inky's `11.86`), with **`0` duplicate-structure failures** and **`0` topology overlap with `train_harvest`**.
3. **Why unmodified `INTELLECT-4-free` trailed on `eval` (`8/16 @ 3K`, `6/16 @ 8K`) after leading `train_harvest` (`16/20`):**
   - `5/8` (`@3K`) and `6/11` (`@8K`) failures were **`invalid_abstain_case:world_not_dict`** (un-calibrated schema emission on a single repair round, vs `2` repair rounds during `train_harvest`), not inability to invent causal IR.
   - `INTELLECT-4-free` still produced **higher `zlib` novelty (`0.112–0.119`)**, **`2` exclusive held-out wins** over `raw_inky_agonist_sft` (`agm-sw-04-1984-false-read`, `eval-lj-03-ai-stealth-cone`), and **`16/16` completely novel topologies** beyond all `30` Inky+ref roots on `train_harvest` — making it an ideal **cross-architecture Distillfall teacher**.
4. **Basil AgonOrc v2 status:** Stratified corpus (`448` train / `94` val, fixing `k % 6 == 0`, `duplicate_env_structure → dedup_ir`, and `valid=1 → mode:"accept"`) is built and `vramorama`-queued behind an active `12.8 GiB` session job (`bg-exp1-curves`, not interrupted). Evaluation above used the identical deterministic `classify_repair_fix` across all 3 arms to eliminate controller routing variance.

## 5. Stage D — Distillfall Cross-Architecture Inputs (`distillfall_v2_inputs/`)

Segregated, scrubbed, `train_harvest`-only Distillfall snapshot (`schema=distillfall.hf_dataset_snapshot.v1`, row schema `distillfall.inky_extract_r2.v1`; **cross-architecture verified data recipes, NOT LoRA weight transfer**):
- **`46` total unique verified vehicle roots** (`30` Inky+reference + `16` `INTELLECT-4`, **`16/16` novel beyond Inky!**), **`54` rows**, **`~150,155` approx tokens**, **`0` safety drops**, **`0` `eval`/`confirm` leaks**.
- Shards:
  - [inky_agonist_verified_vehicles.jsonl](distillfall_v2_inputs/shards/inky_agonist_verified_vehicles.jsonl) (`30` rows)
  - [inky_agonist_verified_repairs.jsonl](distillfall_v2_inputs/shards/inky_agonist_verified_repairs.jsonl) (`5` rows)
  - [intellect4_verified_teacher_vehicles.jsonl](distillfall_v2_inputs/shards/intellect4_verified_teacher_vehicles.jsonl) (`16` rows)
  - [intellect4_verified_teacher_repairs.jsonl](distillfall_v2_inputs/shards/intellect4_verified_teacher_repairs.jsonl) (`3` rows)
  - [manifest.json](distillfall_v2_inputs/manifest.json) | [README.md](distillfall_v2_inputs/README.md)

## 6. Receipts

- [harvest_v2_receipt.json](harvest_v2_receipt.json)
- [agonist_inky_sft_v2_manifest.json](agonist_inky_sft_v2_manifest.json)
- [matched_agonist_sft_receipt.json](matched_agonist_sft_receipt.json)
- [three_arm_3k_8k_eval_receipt.json](three_arm_3k_8k_eval_receipt.json)
- [frozen_raw_inky_control_3k_8k_receipt.json](frozen_raw_inky_control_3k_8k_receipt.json)

## 7. Addendum — Provisional Specialist Banked, Frozen Raw-Inky Control, Sandbox Caveat & 100M-Token Daemon

- **Provisional specialist banked:** `raw_inky_agonist_sft` (`tinker://79a132a1-d8f9-5a15-beef-47b45ce4e132:train:0/sampler_weights/agonist-v2-raw-inky-r16-s20261223`). Comparison vs. `ludojinn_v2_agonist_sft` remains directional (`p=0.625` at `N=16`) pending larger fresh-family confirmation.
- **Frozen `raw_inky` control on identical `16` held-out roots (`$0.00`, `0 MiB` GPU VRAM):**

| Arm @ Output Budget | Valid / 16 | R1 | Repaired / Fail | `eval_id` / 8 | Unseen Transfer / 8 | Total Tok | Veh / 10K Tok | Synth / 10K Tok | Truncs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `frozen_raw_inky@3072` (no SFT) | 0 / 16 (0.0%) | 0 | 0 / 16 | 0 / 8 | 0 / 8 | 128,923 | 0.0000 | 0.00 | 16 |
| **`raw_inky_agonist_sft@3072` (banked)** | **13 / 16 (81.3%)** | **12** | **1 / 4 (25%)** | **6 / 8** | **7 / 8 (87.5%)** | **69,621** | **1.8673** | **44.81** | **0** |
| `frozen_raw_inky@8192` (no SFT) | 12 / 16 (75.0%) | 12 | 0 / 4 (0%) | 6 / 8 | 6 / 8 (75.0%) | 111,422 | 1.0770 | 25.85 | 0 |
| **`raw_inky_agonist_sft@8192` (banked)** | **13 / 16 (81.3%)** | **12** | **1 / 4 (25%)** | **6 / 8** | **7 / 8 (87.5%)** | **69,621** | **1.8673** | **44.81** | **0** |

  - *Isolated SFT gain:* At `3K`, SFT turned `0/16` (`16/16` truncated) into `13/16` (`0` truncations, `-46.0%` tokens). At `8K` (un-truncated), pass rate moved `12/16 → 13/16` (`both=10`, `sft_only=3`: `eval-sw-03-guild-tariff`, `xfer-02-zk-proof-soundness`, `xfer-03-api-rate-breaker`; `raw_only=2`: `agm-sw-04-1984-false-read`, `xfer-07-loop-halt-gate`), while **token cost dropped `-37.5%` (`111,422 → 69,621`), yielding `1.73×` more unique vehicles and synth rows per 10K tokens** (`25.85 → 44.81`) and `1/4` vs `0/4` repair.
- **Safety caveat (exact OS boundary):** Python's `-I -S` flags + import hook + scrubbed env on Windows native provide **process/env isolation only, NOT an OS kernel sandbox**. All task execution remains **strictly declarative JSON IR** (`validate_declarative_ir` + `eval_declarative_ir`, zero `eval`/`exec`/`compile`). OS-level network blocking was independently verified inside WSL2 `Ubuntu-24.04` under `env -i LANG=C LC_ALL=C unshare -rn python3 -I -S` (`socket.connect(('1.1.1.1', 53))` failed with `ENETUNREACH 101`; `network_blocked=true`, `subprocess_blocked=true`, `os_system_disabled=true`).
- **Malformed-IR hardening:** Guarded `ir_variables` and `vehicle_topology_label` behind `validate_declarative_ir` checks in [vehicle_repair.py](../agonist_bench/vehicle_repair.py) after an invalid LLM IR node with a bare string inside `args` raised `TypeError` during the live `100M`-token daemon (regression test added in [test_vehicle_expansion_v2.py](../tests/test_vehicle_expansion_v2.py)).
- **Live `100M`-token `Inky → INTELLECT-4` agonization daemon (`$0.00` free APIs, `0 MiB` GPU VRAM):**
  - Pipeline: banked `raw_inky_agonist_sft` (`3K`, `temp=0.2`) generates fresh procedural declarative seed vehicles across `36` disjoint domains × `12` operator families × `18` surface traps (`eval_*` & `confirm` strictly excluded), then challenges unmodified `PrimeIntellect/INTELLECT-4-free` (`8K`, `temp=0.3`) to beat Inky's AST signature with `dedup_ir` + dict-`abstain_case` Round-2 repair.
  - First checkpoint (`ep 114`, rotating `<=45 MB` shards): **`1,029,293 / 100,000,000` tokens (`1.03%`)**, **`1,927.09 tok/s`**, ETA **`14.27h`**, `inky_valid_seeds=73/114`, `int4_final_valid=92/114` (`67` R1 + `25` repaired), **`165` novel AST signatures beyond the `46` v2 roots (`46 → 211`)**, `errors=0`, `reported_cost_usd=$0.00`.

