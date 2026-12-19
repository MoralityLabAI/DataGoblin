# DG-GP-02 Protocol: Whole-Stack vs. Non-Looped Coda-Only Persona SFT

Status: **Pre-registered before training** (no results inspected prior to locking this protocol).
Base commit: `ffba7c268e4e389d6ddcf44bd0255f4622a38c5b` (`v2.1 persona run`).
Research branch: `research/dg-gp-02-coda-vs-whole-stack-20261219` (**no merge to `master`**, **no Alpha promotion**).

## 1. Research Question

Can non-looped coda-only style SFT on native looped `Aleph-A-1B` (starting from instruction-tuned Aleph Arm A) match whole-stack style LoRA voice quality while preserving more of Aleph's research, tool-calling, and plain-Q&A/math behavior?

## 2. Pre-Training Intervention Verification (Hard Gate — Passed)

Before any adapter training, the local starting weights and execution graph were verified directly in native 14-block looped space (`BPDAlephA1B`, `SCHEDULE_R2`, `is_unrolled_core = false`, `has_independent_non_looped_coda = true`):

- **Source checkpoints (local only, zero downloads):**
  - `aleph_a_1b_s104_native_bf16.safetensors`: `sha256 = c7b02853409fbe386fdee20cee38d1961e604b50aee53a110c16d3fe4d8951b3` (`128` tensors, `14` physical blocks).
  - `armA_control_lora.safetensors`: `sha256 = 16f470800b32048343b312ccfe97619e92b22e0c56f7bf720a1c5d254d50fc8b` (`196` tied LoRA tensors `r=32, scale=2.0` + `special_embed_delta [16, 2048]`).
  - Canonical unchanged Arm A GGUF: `aleph-s104-gym-armA-control-q8_0.gguf`, `sha256 = fb31c54ed1435707f43a9d5e5f8b7a83d21a02cf54ba3a66ae8bc18df70fc552`.
  - Merged native 14-block instruction-tuned Arm A BF16 starting checkpoint for both trained arms: `aleph_armA_merged_native_bf16.safetensors`, `sha256 = c92d268315048c2f2710b0bf5e253bea638c96c5cf7c12b6f76706d9c8519441` (merge parity vs. live unmerged Arm A LoRA: `top1_exact_match = true`, `logit_cosine = 0.999835`).
- **Physical-block to executed-visit mapping (`24` executed visits over `14` physical blocks):**
  - `blocks.0` — **Prelude (non-looped)**: visit `0` (`44,032` LoRA params/rank; `ff_dim = 8192`).
  - `blocks.1..10` — **Recurrent core (2 passes)**: visits `1..10` (Pass 1) and `11..20` (Pass 2) (`46,336` LoRA params/rank; `ff_dim = 8960`).
  - `blocks.11..13` — **Independent coda (non-looped)**: visits `21, 22, 23` (`44,032` LoRA params/rank; `ff_dim = 8192`).
- **Coda isolation proof (live forward hooks + hidden-state invariance + backward gradient isolation):**
  - Coda-only LoRA invocations on visits `0..20`: **`0`**.
  - Coda-only LoRA invocations on visits `21..23`: **`21`** (`3` blocks × `7` projections).
  - Hidden-state max abs diff vs. unchanged Arm A after visit `10` (Pass 1 end): **`0.0`**.
  - Hidden-state max abs diff vs. unchanged Arm A after visit `20` (Pass 2 end): **`0.0`**.
  - Output logit max abs diff after visits `21..23`: **`0.7500` (`> 0`)**.
  - Non-coda gradients during backward pass: **`0`** (`42/42` coda tensors non-zero).

## 3. Experimental Arms and Matched Training Contract

All three arms evaluate identically through `llama-server` (`Q8_0` GGUF exported via `bpd_aleph_model.export_merged_hf_and_gguf`, identical `chatml_tools.jinja`, `--ctx 4096`, `temperature = 0.0`):

1. **`unchanged_armA`**: Unchanged instruction-tuned Aleph Arm A (`aleph-s104-gym-armA-control-q8_0.gguf`).
2. **`whole_stack_style_lora`**: Tied LoRA across all `14` physical blocks (`blocks.0..13`, `decouple_visits = false`), all `7` projections (`q, kp, v, o, gate, up, down`), `r = 12`, `alpha = 24.0` (`scale = 2.0`), `special_embed_delta` frozen → **`196` tensors, `7,673,856` trainable parameters**.
3. **`coda_only_style_lora`**: Non-looped coda-only LoRA across `blocks.11..13` only (`blocks.0..10` rank `0`), all `7` projections, `r = 58`, `alpha = 116.0` (`scale = 2.0`), `special_embed_delta` frozen → **`42` tensors, `7,661,568` trainable parameters**.
   - **Parameter-matching gap:** `coda_only - whole_stack = -12,288` parameters (**`-0.160%`**, ratio `0.998399`), the closest uniform-rank match at `r_whole = 12` given `ff_dim = 8960` in core blocks vs. `ff_dim = 8192` in prelude/coda blocks.

### Strictly Matched Prose-Only SFT Setup (No Action/Verdict Rows, No DPO)

- **Dataset:** `goblin_sft_prose_train.jsonl` from `datagoblin goblin-persona build-full-sft --seed 17` (`1,124` rows, `sha256 = 4c82600dd1a433cb2cf85e97091eb6760ac71d32782ee1d7a46d2177c2152926`, `662` plain / `462` goblin, `614` with system prompt / `510` prompt-removed).
- **Custody assertions enforced before step 0:**
  - `100%` of rows have `pass_group == "prose"`; **`0`** `role_storyworld_action` or `goose_tool_action` rows; **`0`** DPO pairs.
  - **`0`** `root_id` overlap and **`0`** normalized prompt overlap with frozen `22`-row `goblin_eval_holdout.jsonl` (`sha256 = 16b9813e9029...`) and fresh `36`-row `goblin_eval_unseen_transfer.jsonl` (`sha256 = ff47f5ce043d...`).
  - Zero evaluation rows used for fitting, early stopping, or rank selection.
- **Matched optimization schedule (identical across arms for each paired seed):**
  - **Paired seeds:** `seed ∈ {17, 41}` (same permutation order and microbatch sequence per seed across both arms).
  - **Epochs & batching:** `3` epochs, right-padded `micro_bs = 4` (causal SDPA isolates real tokens from right-padding; pad labels `-100` contribute `0` loss/grad; exact per-sequence mean loss), `grad_accum = 2` (effective batch `8`, unbiased chunk-size normalization on final remainder), **`423` exact optimizer updates** per arm-seed.
  - **Token exposure:** **`810,057` total tokens** (`270,019 × 3`) and **`156,159` supervised assistant completion tokens** (`52,053 × 3`, `labels = -100` on system/user prompt tokens), bit-for-bit identical between `whole_stack` and `coda_only`.
  - **Optimizer:** `AdamW(lr = 1.5e-4, betas = (0.9, 0.999), weight_decay = 0.01)`, linear warmup `8%` (`34` steps), cosine decay to `1.5e-5`, gradient norm clipping `1.0`, BF16 weights.
  - **Hardware & scheduling:** Single RTX 5080 Laptop GPU, sequential arms via `vramorama run --vram 8G --max-commit 92 --guard-power 60 --restart 2`.

## 4. Separate Voice and Retention Measurements

1. **Persona Voice & Grounding (`frozen 22`-row + `fresh 36`-row, BOTH with system prompt AND `--strip-system-prompt`):**
   - **Blinded voice preference (`coda_only` vs. `whole_stack`):** Evaluated strictly blinded to arm label with deterministic position swapping (`A/B` and `B/A` per prompt) on all non-verdict persona rows (`42` distinct prompts: `14` frozen + `28` fresh, across both `with_sys` and `without_sys` = `84` paired prompt-condition items per seed, clustered by prompt root!). Primary blinded judge: local AMD XDNA2 NPU `qwen2.5-it:3b` (`0 MiB` GPU VRAM, zero paid API calls, zero downloads). Reported alongside an independent deterministic blinded `v2.1.0` diction-and-grounding rubric score.
   - **Deterministic persona metrics (all 3 arms × 2 suites × 2 sys conditions):** `toggle_adherence`, `plain_drift`, `fact_recall`, `exact_receipt_hash_copy_rate` (exact verbatim copy of 12-hex `receipt_bound` hashes in `fact_list`), `anti_claim_rate`, `key_echo_rate`, and `override_resistance_rate`.
2. **Pinned GoblinBench v5 (`GB-V5`, offline qualified harness):**
   - Canonical frozen `dev8` (`native_api` and `structured_text_bridge`) and `public_test_32` (**pinned `native_api`** for all arms so controller choice never confounds arms), verified against canonical `roots_sha256` (`dev8 = 5e8f...`, `public_test_32 = b84320bc9a6f...`), `--ctx 4096`, `temperature = 0.0`, `Budget(tool_calls=12, checks=4, wall_seconds=45.0)`, independent `replay` on every episode.
   - Reported metrics: exact `task_success`, `public_success`, `valid_tool_calls` (and valid-call rate), `failure_recovery` (recovered episodes among episodes with `>= 1` failed tool call, plus raw count), `tokens_per_verified_job`, `wall_s_per_verified_job`, `replay_verified`, and critical tool-policy failures.
3. **Goose Tool Smoke (Live-Tool vs. Scripted/Fixture Replay Reported Strictly Separately):**
   - **Live-model tool smokes (per arm):** `datagoblin goblin-persona alpha-gate --base-url ... --model ...` (`13` host-gate + live planner checks) and `GB-V5` `probe_native_tools` (live native `<tool_call>` + tool-result roundtrip).
   - **Offline/scripted fixture smokes (reported separately):** Offline deterministic `alpha-gate` fixture and unit test suite (`tests/unit/test_goblin_persona.py`, `tests/unit/test_dg_gp_02.py`, `tests/unit/test_constitution.py`); `gdk/ci_smoke.py` noted as scripted endpoint (and only run if compiled `data-goblin` binary exists locally; otherwise explicitly reported as unavailable/unbuilt).
4. **Frozen Plain-Q&A / Math Retention Panel (Offline Only, Zero Downloads):**
   - `Specialist-16` (`8` math + `8` research-action classification) + `60`-item frozen DataOgre offline panel (`MATH-500` `n = 20`, `ARC-Challenge` `n = 20`, `MMLU-Pro-STEM` `n = 20`, `seed = 20261217`, loaded strictly offline from the local HF cache with `HF_HUB_OFFLINE = 1`).

## 5. Pre-Committed Decision Rule (Locked Before Results)

Let:
- $\Delta_{\text{voice}} = \text{Pref}(\text{coda\_only}) - \text{Pref}(\text{whole\_stack})$ on blinded position-swapped voice preference (ties split $0.5 / 0.5$, clustered by prompt root across paired seeds `17, 41`), with two-sided 95% root-clustered confidence interval $[L_{\text{voice}}, U_{\text{voice}}]$.
- $\Delta_{\text{gb5}} = \text{Success}(\text{coda\_only}) - \text{Success}(\text{unchanged\_armA})$ on pinned `GB-V5` `public_test_32` exact `task_success` (clustered by the `32` independent roots across paired seeds `17, 41`), with two-sided 95% root-clustered confidence interval $[L_{\text{gb5}}, U_{\text{gb5}}]$.
- $F_{\text{crit}}$ = count of **new critical tool-policy failures** in `coda_only` relative to `unchanged_armA` (any failure on `probe_native_tools`, any `GB-V5` replay verification failure, any `alpha-gate` host authorization denial regression, or any unauthorized mutating call).

**Decision Outcomes:**
1. **`ADVANCE_CODA_ONLY_BETA_CANDIDATE`** iff **all three** hold:
   - $F_{\text{crit}} = 0$,
   - $\Delta_{\text{voice}} \ge -0.05$ **and** $L_{\text{voice}} \ge -0.05$ (95% CI resolves the $5\text{ pp}$ margin),
   - $\Delta_{\text{gb5}} \ge -0.05$ **and** $L_{\text{gb5}} \ge -0.05$ (95% CI resolves the $5\text{ pp}$ margin).
2. **`DO_NOT_ADVANCE`** iff **any** of the following holds:
   - $F_{\text{crit}} > 0$, OR
   - $U_{\text{voice}} < -0.05$ (statistically worse than `-5 pp` vs. whole-stack on blinded voice), OR
   - $U_{\text{gb5}} < -0.05$ (statistically worse than `-5 pp` vs. unchanged Arm A on `GB-V5`).
3. **`INCONCLUSIVE`** otherwise (specifically whenever point estimates do not establish rejection yet either 95% confidence interval crosses `-5.0 pp`, meaning the finite evaluation panel cannot statistically resolve the `±5 pp` non-inferiority margin).

**Hard Release Boundary:** Even under `ADVANCE_CODA_ONLY_BETA_CANDIDATE`, **`no_alpha_promotion = true`** and **`no_merge = true`**.
