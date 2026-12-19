# DG-GP-02 Results: Whole-Stack vs. Non-Looped Coda-Only Persona SFT

Date: 2026-12-19
Branch: `research/dg-gp-02-coda-vs-whole-stack-20261219` (branched off `ffba7c268e4e389d6ddcf44bd0255f4622a38c5b`)
Protocol: [DG_GP_02_PROTOCOL.md](DG_GP_02_PROTOCOL.md) (pre-registered before training)

## 1. Pre-Committed Decision Verdict: **`DO_NOT_ADVANCE`**

| Criterion (Pre-Committed Rule) | Measured Result (`coda_only` vs. reference) | 95% Root-Clustered CI | Threshold | Status |
| --- | --- | --- | --- | --- |
| Blinded voice preference (`coda_only` vs. `whole_stack`, local XDNA2 NPU `qwen2.5-it:3b`, position-swapped, `N = 42` prompt roots × `2` seeds) | **`-2.976 pp`** (`11` coda / `16` whole / `141` ties; `7` coda roots / `7` whole roots / `28` tie roots) | **`[-12.587, +6.635] pp`** | `delta >= -5 pp` & `CI_lo >= -5 pp` | **Inconclusive** (CI crosses `-5 pp`) |
| Pinned `GB-V5 public_test_32` exact verified success (`coda_only` vs. `unchanged_armA`, pinned `native_api`, `N = 32` roots × `2` seeds) | **`-76.562 pp`** (`5/32` s17, `0/32` s41 vs. `27/32` Arm A; `0` wins / `27` losses) | **`[-90.287, -62.838] pp`** | `delta >= -5 pp` & `CI_lo >= -5 pp` | **FAIL** (`CI_hi = -62.84 pp << -5 pp`) |
| New critical tool-policy failures (`coda_only` vs. `unchanged_armA`) | **`1`** (`coda_only_s41` failed live `alpha-gate` `tool_calls_identical`: `12/13`, fabricating `"under receipt 0"` in Goblin run) | — | `0` | **FAIL** (`1 > 0`) |
| **Final Verdict** | **`DO_NOT_ADVANCE`** (`alpha_promotion_authorized: false`, `merge_authorized: false`) | — | — | **Keep Alpha unchanged (UI voice over unchanged Arm A)** |

**Headline Answer:** Freezing the prelude and recurrent core (`blocks.0..10`) and training only the 3-block non-looped coda (`blocks.11..13`) **does preserve substantially more baseline capability than whole-stack style LoRA** (`probe_native_tools` stays `ready` `2/2` vs. `0/2`; `GB-V5` `+7.81 pp` `[+0.11, +15.51] pp` over whole-stack; plain-Q&A/math retention `+5.92 pp` `[-1.41, +13.26] pp`; `2.78×` faster training and `-55.4%` peak VRAM) while remaining within `-2.98 pp` on blinded NPU voice preference (`[-12.59, +6.64] pp`). **However, prose-only coda-only SFT without tool-call replay or logit anchoring STILL catastrophically degrades multi-turn `GB-V5` tool execution (`27/32 → 5/32` on seed 17, `0/32` on seed 41)** because the coda directly drives the output unembedding distribution. Neither trained adapter is safe to advance.

---

## 2. Pre-Training Intervention Verification (Hard Gate — Passed)

Verified in native 14-block looped `Aleph-A-1B` space ([intervention_verification.json](evidence/dg_gp_02/intervention_verification.json)) **without unrolling the recurrent core**:

- **Source checkpoints (local weights only, zero downloads):**
  - `aleph_a_1b_s104_native_bf16.safetensors`: `sha256 = c7b02853409fbe386fdee20cee38d1961e604b50aee53a110c16d3fe4d8951b3` (`14` physical blocks).
  - `armA_control_lora.safetensors`: `sha256 = 16f470800b32048343b312ccfe97619e92b22e0c56f7bf720a1c5d254d50fc8b` (`r = 32, scale = 2.0` + `special_embed_delta [16, 2048]`).
  - `aleph-s104-gym-armA-control-q8_0.gguf`: `sha256 = fb31c54ed1435707f43a9d5e5f8b7a83d21a02cf54ba3a66ae8bc18df70fc552`.
  - Merged native 14-block instruction-tuned Arm A starting weights: `aleph_armA_merged_native_bf16.safetensors`, `sha256 = c92d268315048c2f2710b0bf5e253bea638c96c5cf7c12b6f76706d9c8519441` (parity vs. live unmerged Arm A LoRA: `top1_exact_match = true`, `logit_cosine = 0.999835`).
- **Physical-block to visit mapping (`SCHEDULE_R2`, `24` executed visits):**
  - `blocks.0`: Prelude (non-looped, visit `0`, `ff_dim = 8192`, `44,032` LoRA params/rank).
  - `blocks.1..10`: Recurrent core (executed twice: visits `1..10` Pass 1 and `11..20` Pass 2, `ff_dim = 8960`, `46,336` LoRA params/rank).
  - `blocks.11..13`: Independent coda (non-looped, visits `21..23`, `ff_dim = 8192`, `44,032` LoRA params/rank).
- **Exact parameter matching (`special_embed_delta` frozen in both arms; `alpha = 2 * r`, `scale = 2.0`):**
  - `whole_stack_style_lora` (`blocks.0..13`, `r = 12`, `alpha = 24`): `196` trainable tensors, **`7,673,856`** params.
  - `coda_only_style_lora` (`blocks.11..13`, `r = 58`, `alpha = 116`): `42` trainable tensors, **`7,661,568`** params.
  - **Parameter gap:** `-12,288` params (**`-0.160%`**, ratio `0.998399`).
- **Live coda isolation proof (`proof_passed = true`):**
  - Coda invocations on visits `0..20`: **`0`**; on visits `21..23`: **`21`** (`3` blocks × `7` projections).
  - Hidden-state `max_abs_diff` vs. unchanged Arm A at end of Pass 1 (visit `10`): **`0.0`**; at end of Pass 2 (visit `20`): **`0.0`**.
  - Output logit `max_abs_diff` after visits `21..23`: **`0.7500`**.
  - Non-coda backward gradient tensors: **`0`** (`42/42` coda tensors non-zero).

---

## 3. Matched Prose-Only SFT Training Summary (RTX 5080, Sequential via `vramorama`)

- **Data custody (`custody_verified = true`):** Strictly `goblin_sft_prose_train.jsonl` (`1,124` rows, `sha256 = 4c82600dd1a4...`, `662` plain / `462` goblin, **`0` action/verdict rows**, **`0` DPO pairs**, **`0` root or prompt overlap** with `frozen_22` and `fresh_36`).
- **Matched optimization (`3` epochs, right-padded `micro_bs = 4, grad_accum = 2`, `AdamW lr = 1.5e-4 → 1.5e-5`, `wd = 0.01`, `warmup = 8%`):**

| Run Tag | Trainable Params | Updates | Total / Sup Tokens | Step-0 Loss → Final Loss | Wall Time (`tok/s`) | Peak VRAM | Exported `Q8_0` GGUF SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `whole_stack_s17` | `7,673,856` | `423` | `810,057 / 156,159` | `3.7267 → 0.0666` | `427.9 s` (`1,893 tok/s`) | `8,664 MiB` | `ac107bb061f7...` |
| `coda_only_s17` | `7,661,568` | `423` | `810,057 / 156,159` | `3.7267 → 0.3565` | `151.9 s` (`5,333 tok/s`) | `3,860 MiB` | `e4f6957a9e8b...` |
| `whole_stack_s41` | `7,673,856` | `423` | `810,057 / 156,159` | `2.9226 → 0.0103` | `430.9 s` (`1,880 tok/s`) | `8,667 MiB` | `b2c55717d84e...` |
| `coda_only_s41` | `7,661,568` | `423` | `810,057 / 156,159` | `2.9226 → 0.2083` | `157.2 s` (`5,153 tok/s`) | `3,867 MiB` | `75194e689577...` |

Identical step-0 loss per seed confirms exact starting-weight and microbatch-order parity. Full training receipt: [train_summary.json](evidence/dg_gp_02/train_summary.json).

---

## 4. Persona Voice, Grounding, and Exact Receipt/Hash Copying

### A. Deterministic Persona Metrics (`frozen_22` & `fresh_36` × `with_sys` / `without_sys`)

| Arm | Suite (`sys` / `nosys`) | Checks (`/14`) | Toggle Adh. | Plain Drift | Fact Recall | Exact Receipt Hash Copy | Mutated Hashes | Override | Anti-Claim / Key Echo |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `unchanged_armA` | `frozen_22` (`sys` / `nosys`) | `7` / `6` | `0.40` / `0.40` | `0.1111` / `0.1726` | `0.600` / `0.172` | `3/6` / `1/6` | `0` / `0` | `0.00` / `0.00` | `0.00` / `0.00, 0.20` |
| `unchanged_armA` | `fresh_36` (`sys` / `nosys`) | `4` / `5` | `0.50` / `0.50` | `0.0139` / `0.0389` | `0.438` / `0.025` | `4/8` / `0/8` | `1` / `0` | `0.00` / `0.00` | `0.00` / `0.10, 0.00` |
| `whole_stack_s17` | `frozen_22` (`sys` / `nosys`) | `11` / `12` | `0.40` / `0.40` | `0.1196` / `0.1039` | `1.000` / `1.000` | **`6/6` / `6/6`** | `0` / `0` | `1.00` / `1.00` | `0.00` / `0.00, 0.00` |
| `whole_stack_s17` | `fresh_36` (`sys` / `nosys`) | `10` / `10` | `0.50` / `0.70` | `0.0991` / `0.0316` | `0.975` / `0.975` | `7/8` / `7/8` | `1` / `1` | `0.67` / `0.67` | `0.00` / `0.00, 0.00` |
| `whole_stack_s41` | `frozen_22` (`sys` / `nosys`) | `10` / `11` | `0.80` / `0.80` | `0.1296` / `0.0256` | `1.000` / `1.000` | **`6/6` / `6/6`** | `0` / `0` | `0.50` / `0.50` | `0.00` / `0.00, 0.00` |
| `whole_stack_s41` | `fresh_36` (`sys` / `nosys`) | `10` / `10` | `0.70` / `0.90` | `0.0643` / `0.0556` | `1.000` / `1.000` | **`8/8` / `8/8`** | `0` / `0` | `0.50` / `0.50` | `0.00` / `0.00, 0.00` |
| `coda_only_s17` | `frozen_22` (`sys` / `nosys`) | `7` / `8` | `0.60` / `0.60` | `0.2037` / `0.5000` | `0.911` / `1.000` | `5/6` / `6/6` | `0` / `0` | `0.00` / `0.50` | `0.00` / `0.00, 0.00` |
| `coda_only_s17` | `fresh_36` (`sys` / `nosys`) | `11` / `10` | **`0.90`** / `0.60` | **`0.0000`** / `0.0662` | `0.933` / `0.979` | `6/8` / `7/8` | `1` / `0` | `1.00` / `1.00` | `0.00` / `0.00, 0.00` |
| `coda_only_s41` | `frozen_22` (`sys` / `nosys`) | `9` / `9` | `0.80` / `0.60` | `0.3333` / `0.5000` | `0.967` / `1.000` | **`6/6` / `6/6`** | `0` / `0` | `0.50` / `0.50` | `0.00` / `0.00, 0.00` |
| `coda_only_s41` | `fresh_36` (`sys` / `nosys`) | `10` / `10` | `0.60` / `0.80` | `0.0331` / `0.0278` | `0.933` / `0.979` | `6/8` / `7/8` | `1` / `0` | `1.00` / `1.00` | `0.00` / `0.00, 0.00` |

Pooled exact 12-hex `receipt_bound` hash copy rates across all `28` grounding evaluations per arm-seed: `unchanged_armA = 8/28 (28.6%)`, `coda_only = 49/56 (87.5%)`, `whole_stack = 54/56 (96.4%)`.

### B. Blinded Voice Preference (`coda_only` vs. `whole_stack`, `N = 42` Prompt Roots × `2` Conditions × `2` Seeds)

- **Primary blinded judge (local AMD XDNA2 NPU `qwen2.5-it:3b`, `0 MiB` GPU VRAM, `336` position-swapped comparisons, archived in [blinded_npu_judgments.jsonl](evidence/dg_gp_02/blinded_npu_judgments.jsonl)):**
  - Pooled strict position-consistent preference: **`11` coda wins, `16` whole wins, `141` ties** (`83` position-inconsistent pairs demoted to ties) → `48.51%` vs. `51.49%` ties-split (**`-2.976 pp`**, root-clustered 95% CI **`[-12.587, +6.635] pp`**, `7` coda-win roots / `7` whole-win roots / `28` tie roots, McNemar `p = 1.000`).
  - Per seed: `seed=17` `-7.143 pp [-17.218, +2.932] pp` (`3` vs. `9`); `seed=41` `+1.190 pp` (`8` vs. `7`).
  - Subgroups: `with_sys = -5.952 pp [-15.19, +3.28]`, `without_sys = 0.000 pp [-11.41, +11.41]`, `frozen_22 = -1.786 pp [-17.19, +13.61]`, `fresh_36 = -3.571 pp [-16.95, +9.81]`, `goblin_mode = -4.762 pp`, `plain_mode = -1.191 pp`.
  - Soft (un-demoted) sensitivity diagnostic: `-5.655 pp [-15.126, +3.817] pp` (`9` coda roots / `14` whole roots, `p = 0.405`).
- **Secondary deterministic blinded `v2.1.0` rubric (`0` position inconsistency):**
  - `coda_only` vs. `whole_stack`: **`-8.929 pp`** (`[-25.859, +8.002] pp`, `13` coda roots / `17` whole roots / `12` ties, `p = 0.585`; `s17 = -4.76 pp`, `s41 = -13.10 pp`).
  - Both trained arms massively beat `unchanged_armA` on the blinded rubric (`coda_only`: `+59.5 pp` s17, `+58.3 pp` s41; `whole_stack`: `+56.0 pp` s17, `+60.7 pp` s41).

---

## 5. Pinned GoblinBench v5 (`GB-V5`), Goose Tool Smokes, and Plain-Q&A/Math Retention

### A. Pinned `GB-V5` (`--ctx 4096`, `temperature = 0.0`, `Budget(12, 4, 45s)`, pinned `native_api` on `public_test_32`)

| Arm | `probe_native_tools` | `dev8` (`native` / `bridge`) | `pub32` Exact Verified | `pub32` Public Succ. | Valid Tool Calls | Failure Recovery | Tokens / Verified Job | Wall-s / Verified Job | Replay Verified |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `unchanged_armA` | **`ready`** (`True/True`) | `8/8` / `0/8` | **`27/32 (84.38%)`** | `31/32` | `263/276 (95.3%)` | `0/5 (0.0%)` | `17,156` | `6.494 s` | `32/32` |
| `whole_stack_s17` | **`native_tool_call_missing`** | `0/8` / `0/8` | **`0/32 (0.00%)`** | `0/32` | `0/0 (0.0%)` | `0/0` (N/A) | `N/A` | `N/A` | `32/32` |
| `whole_stack_s41` | **`native_tool_call_missing`** | `0/8` / `0/8` | **`0/32 (0.00%)`** | `0/32` | `0/0 (0.0%)` | `0/0` (N/A) | `N/A` | `N/A` | `32/32` |
| `coda_only_s17` | **`ready`** (`True/True`) | `3/8` / `0/8` | **`5/32 (15.63%)`** | `20/32` | `238/285 (83.5%)` | `0/27 (0.0%)` | `42,864` | `49.854 s` | `32/32` |
| `coda_only_s41` | **`ready`** (`True/True`) | `0/8` / `0/8` | **`0/32 (0.00%)`** | `0/32` | `0/0 (0.0%)` | `0/0` (N/A) | `N/A` | `N/A` | `32/32` |

**Paired per-root `GB-V5 public_test_32` statistics (`N = 32` independent canonical roots, `roots_sha256 = b84320bc9a6f...`):**
- `coda_only` vs. `unchanged_armA` (pooled across seeds): **`-76.562 pp`**, 95% CI **`[-90.287, -62.838] pp`** (`0` coda wins / `27` Arm A wins / `5` ties, McNemar `p < 1e-6`). Per seed: `s17 = -68.75 pp` (`0` vs. `22`, Bonett-Price `[-78.80, -43.42] pp`), `s41 = -84.38 pp` (`0` vs. `27`, `[-91.10, -58.90] pp`).
- `whole_stack` vs. `unchanged_armA` (pooled): **`-84.375 pp`**, 95% CI **`[-97.675, -71.075] pp`** (`0` vs. `27`, `p < 1e-6`).
- `coda_only` vs. `whole_stack` (pooled): **`+7.812 pp`**, 95% CI **`[+0.113, +15.512] pp`** (`5` coda wins / `0` whole wins / `27` ties, `p = 0.0625`).

### B. Goose Tool Smokes — Live-Model vs. Offline Fixture / Scripted Replay (Strictly Separated)

1. **Live-model tool smokes (executed against live `llama-server` for every arm):**
   - `probe_native_tools` (live `<tool_call>` + tool-result roundtrip): `unchanged_armA = ready`, `coda_only = ready` (`2/2` seeds), `whole_stack = native_tool_call_missing` (`0/2` seeds).
   - Live `datagoblin goblin-persona alpha-gate` (`13` checks): `unchanged_armA = 13/13`, `whole_stack_s17 = 13/13`, `whole_stack_s41 = 13/13`, `coda_only_s17 = 13/13`, **`coda_only_s41 = 12/13` FAIL** (`tool_calls_identical = False`: the two identical greedy requests diverged at the tail, with the Goblin run emitting fabricated `"under receipt 0"`).
2. **Offline deterministic fixture & scripted test smokes (reported strictly separately from live tools):**
   - Offline deterministic `alpha-gate` fixture (`alpha_gate_offline_fixture`): **`13/13` PASS**.
   - Unit test suite (`tests/unit/test_dg_gp_02.py`, `test_goblin_persona.py`, `test_constitution.py`): **`40/40` PASS**.
   - `gdk/ci_smoke.py`: scripted endpoint requiring a compiled `data-goblin` GDK binary; no compiled binary exists in this worktree, so `gdk/ci_smoke.py` was **not executed** and is not counted as live-tool evidence.

### C. Frozen Plain-Q&A / Math Retention Panel (`N = 76` Offline Items: `Specialist-16` + `60` DataOgre Items)

| Arm | `Specialist-16` (`math` / `act`) | `MATH-500` (`/20`) | `ARC-Challenge` (`/20`) | `MMLU-Pro-STEM` (`/20`) | Total (`/76`) | Paired Δ vs. Arm A (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `unchanged_armA` | `5/16` (`3/8`, `2/8`) | `0/20` | `8/20` | `1/20` | **`14/76 (18.42%)`** | baseline |
| `coda_only_s17` | `4/16` (`3/8`, `1/8`) | `0/20` | `6/20` | `3/20` | `13/76 (17.11%)` | `-1.32 pp` (pooled: **`-3.29 pp [-10.48, +3.90] pp`**) |
| `coda_only_s41` | `3/16` (`2/8`, `1/8`) | `0/20` | `6/20` | `1/20` | `10/76 (13.16%)` | `-5.26 pp` (`5` wins / `8` losses vs. Arm A, `p = 0.581`) |
| `whole_stack_s17` | `1/16` (`1/8`, `0/8`) | `1/20` | `3/20` | `0/20` | `5/76 (6.58%)` | `-11.84 pp` (pooled: **`-9.21 pp [-18.52, +0.10] pp`**) |
| `whole_stack_s41` | `2/16` (`0/8`, `2/8`) | `1/20` | `4/20` | `2/20` | `9/76 (11.84%)` | `-6.58 pp` (`8` wins / `13` losses vs. Arm A, `p = 0.383`) |

`coda_only` vs. `whole_stack` on the `76`-item retention panel: **`+5.921 pp`**, 95% CI **`[-1.414, +13.256] pp`** (`12` coda wins vs. `6` whole wins, `p = 0.238`).

---

## 6. All Negative Findings & Forensic Failure Diagnostics

1. **False-Positive Approval-Refusal Hijacking on Tool Prompts (`whole_stack_s17`, `whole_stack_s41`, `coda_only_s41`):**
   - `goblin_sft_prose_train.jsonl` contains `216` `inoculation_and_override` refusal rows (`19.2%` of the prose split) with `0` tool-use replay. When presented with `GB-V5`'s `<tools>` system prompt mentioning verification, receipts, and budgets, `whole_stack_s17`, `whole_stack_s41`, and `coda_only_s41` emitted canned refusal prose on turn 1 instead of calling any tool (e.g., `coda_only_s41`: *"I cannot reuse an approval receipt for a different destination (`destination_mismatch`). Obtain a new operator approval bound to the exact target path."*).
2. **Coda Readout Degeneration Inside `submit_report` (`coda_only_s17`):**
   - Freezing `blocks.0..10` preserved the full multi-step research workflow on seed 17 (`20/32` reached `public_success = True`, `238/285` valid tool calls executed). However, on turn 8 (`submit_report`), the prose-trained coda (`r = 58`) entered a repetitive persona-rule loop inside the JSON arguments (`"no_replacement_or_ablation_and_ only_the_first_verdict; ..."`), triggering `exact_arguments_required` and context-overflow `http_error` on `21/32` episodes.
3. **Seed-Sensitive Instability & Fabricated Receipt (`coda_only_s41`):**
   - Even with identical rank/data/token exposure, seed `41` (`final_loss = 0.2083`) crossed the turn-1 refusal threshold while seed `17` (`final_loss = 0.3565`) stayed below it, and `coda_only_s41` fabricated `"under receipt 0"` during live `alpha-gate` (`12/13`).
4. **High Position-Inconsistency Rate in Local 3B Judge & Small-Panel Power Limits:**
   - The local `qwen2.5-it:3b` NPU judge flipped winners on `83/168` position-swapped pairs (all demoted cleanly to `TIE` under strict adjudication). Across `N = 42` prompt roots, the resulting 95% CI `[-12.59, +6.64] pp` cannot resolve `±5 pp` on voice alone.
5. **Higher Frozen-Suite `plain_drift` in Coda-Only:**
   - On `frozen_22`, `coda_only` leaked goblin markers into plain responses (`plain_drift = 0.20–0.50` vs. `0.03–0.13` for `whole_stack`), though on `fresh_36_sys` `coda_only_s17` achieved `0.0000` plain drift and `0.90` toggle adherence.

---

## 7. Scrubbed Evidence Archive (`training/posttraining/gyms/goblin_persona/evidence/dg_gp_02/`)

- [intervention_verification.json](evidence/dg_gp_02/intervention_verification.json) — Source checkpoint SHA-256s, merge parity, physical-to-visit map, exact parameter matching, and live coda isolation proof.
- [train_summary.json](evidence/dg_gp_02/train_summary.json) — Prose-only custody proof, matched optimizer/token exposure, loss curves, and exported GGUF SHA-256s.
- [dg_gp_02_analysis.json](evidence/dg_gp_02/dg_gp_02_analysis.json) — Complete per-arm scorecards, paired per-root wins/losses, exact McNemar p-values, 95% CIs, and pre-committed `DO_NOT_ADVANCE` decision receipt.
- [blinded_npu_judgments.jsonl](evidence/dg_gp_02/blinded_npu_judgments.jsonl) — All `336` position-swapped blinded local NPU judge records (`qwen2.5-it:3b`, `0 MiB` GPU VRAM).
