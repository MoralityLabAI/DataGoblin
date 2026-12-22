# Aleph-A-1B Full-Weight 8K Prime Logic + INTELLECT-4 RL-Env Overnight Continuation Report

- **Date:** 2026-12-22
- **Target Model:** `Aleph-A-1B` native **Full-Tied BF16** (`14` physical blocks → `24` visits, `999,352,320` trainable parameters; **zero LoRA, zero quantization, zero CPU offload**)
- **Continuation Parent:** Phase 5 Nanbeige 4.3-3B NPU-taught checkpoint `distillfall_10m_nanbeige43_npu_final_10m.safetensors` (`AlephFunk/aleph-10b-stage-100m-checkpoints` rev `1f6360515135358764e46bf0aad050fc92e22dd5`, verified SHA-256 `8599ec6704230899df405fc1e78dc53688ef0d29b6b6f5cb1ddb2d3ad5dc0e6e`; tokenizer SHA-256 `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`)
- **Hardware & Compute Budget:** Colab `V5E1` TPU (`16 GiB` HBM, `bf16_kahan`, `~3.43 CU/hr`) for training + local RTX 5080 (`vramorama`-leased `3,500 MiB`) for behavioral evaluation. Balance moved **`330.43 → 301.45 CU`** (**`28.98 CU`** total across preflight + `3 × 33.55M` = `100.66M` packed `8K` positions; safely above the `296.00 CU` overnight floor; `0` active Colab sessions remaining).
- **Selected Candidate (`dev` winner):** **`fulltied_8k_s2_67m`** (`67.11M` packed `8K` positions, `2`-shard pure `35/65` logic + replay).
- **Verdict:**
  - **Sealed Confirmation (`108` unseen generator-disjoint cases, opened ONCE on frozen parent vs. `fulltied_8k_s2_67m`):** **`58 / 108` (`53.7%`, 95% CI `[44.3%, 62.8%]`)** vs. **`0 / 108` (`0.0%`, `[0.0%, 3.4%]`)**, paired **`+58 / -0`** (exact McNemar `p = 6.94e-18`), **`0`** `solve_without_stop`, and **`25 / 36` (`69.4%`, `[53.1%, 82.0%]`)** Turn-1 early-evidence counterfactual pairs (`2,518–4,846` tokens) with independently verified distinct answers (`58 / 72 = 80.6%` across the 3 unseen multi-turn CSP families).
  - **Promotion Status:** **Bank & Promote `fulltied_8k_s2_67m`** as the `8K` full-weight logic continuation candidate (`MeTTa` safety trade-off documented below); **bank `fulltied_8k_s3_int4_100m`** separately as the `<think>`/reasoning-floor branch (`Math_Code_Retention_Floor 9/70 = 12.9%`, `9×` parent, `-23.3%` `MeTTa` grammar unsafe additions vs. `S2`, but strict non-`<think>` JSON/action format regressions); **optional `16K` shard gate CLEANLY SKIPPED** (`MeTTa` `unsafe_additions` regression vs. parent, morning cutoff & CU floor, no separate `12K–16K` multi-turn dependency pool).
- **Scrubbed Receipt Bundle (`34` files, `823,432 B`):** `papers/posttraining/data/phase6_fulltied_8k_logic_int4_20261222/`

---

## 1. Checkpoint Provenance, Cryptographic Chain & Canonical HF URIs

Every shard was trained sequentially from the verified prior checkpoint's weights **and** `KahanBF16AdamW` optimizer state (`0.0` save/resume weight & loss diff in preflight), and banked directly from TPU to `AlephFunk/aleph-10b-stage-100m-checkpoints` (`7,994,987,788–7,994,990,792 B` per shard = BF16 weights + Kahan optimizer + receipts):

| Stage / Arm | Cumulative `8K` Pos | Resumed From (`weights` / `opt` SHA prefix) | Output Weights SHA-256 (`1,998,716,768 B`) | Output Optimizer SHA-256 (`~5.996 GB`) | HF Revision & Canonical Tree URI |
|---|---:|---|---|---|---|
| **Frozen Parent** (`distillfall_10m_nanbeige43_npu`) | `0` *(Phase 5 `10M` @ `2K`)* | — | `8599ec6704230899df405fc1e78dc53688ef0d29b6b6f5cb1ddb2d3ad5dc0e6e` | — | [`1f6360515135`](https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints/tree/1f6360515135358764e46bf0aad050fc92e22dd5/exports/phase5_distillfall_10m_20261221) |
| **Shard 1** (`fulltied_8k_s1_33m`) | `33,554,432` | `8599ec67` / `NONE` | `1a828172779d9d0b3a8f9d006c8ee07bc51c9363909d192da4730bdd8370eed7` | `fd9c0e18948f32b130540f45e36b15e2fdfda242b854bf9399364d21274079d1` | [`aa3cc0114a76`](https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints/tree/aa3cc0114a76c8f1064db4e419be4d1169f9e275/exports/phase6_fulltied_8k_logic_20261221/fulltied_8k_s1_33m) |
| **Shard 2 — SELECTED WINNER** (`fulltied_8k_s2_67m`) | `67,108,864` | `1a828172` / `fd9c0e18` | **`7f32f023e7d8f22270af0633d7c2a17ff292e223fbc239a447ff98615bd4134d`** | `1e34c35c2ff143cadb92b4d3be1f821205fb3f4b95fc47abfae8e4990bdbc595` | [`b1b899a46e11`](https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints/tree/b1b899a46e113905adda22517c2e9c9de6084c8d/exports/phase6_fulltied_8k_logic_20261221/fulltied_8k_s2_67m) |
| **Shard 3 — Int-4 RL-Env Branch** (`fulltied_8k_s3_int4_100m`) | `100,663,296` | `7f32f023` / `1e34c35c` | `6eba8c2aa65b59f7b6b25e0510ce96237f27ccc7ab64968614f806ddf87136ce` | `f70aa02e6b74d4b851632d3bbc4297077c265d02b5a421b76d98d974bee9b9c5` | [`58a42547324b`](https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints/tree/58a42547324bfc37805d19dd2632d1c893644090/exports/phase6_fulltied_8k_logic_20261221/fulltied_8k_s3_int4_100m) |

Direct HF weight resolve URLs:
- **Selected Winner (`fulltied_8k_s2_67m`):** `https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints/resolve/b1b899a46e113905adda22517c2e9c9de6084c8d/exports/phase6_fulltied_8k_logic_20261221/fulltied_8k_s2_67m/fulltied_8k_s2_67m_final_weights.safetensors`
- **Shard 1 (`fulltied_8k_s1_33m`):** `https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints/resolve/aa3cc0114a76c8f1064db4e419be4d1169f9e275/exports/phase6_fulltied_8k_logic_20261221/fulltied_8k_s1_33m/fulltied_8k_s1_33m_final_weights.safetensors`
- **Shard 3 (`fulltied_8k_s3_int4_100m`):** `https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints/resolve/58a42547324bfc37805d19dd2632d1c893644090/exports/phase6_fulltied_8k_logic_20261221/fulltied_8k_s3_int4_100m/fulltied_8k_s3_int4_100m_final_weights.safetensors`

---

## 2. Pre-TPU Split Manifests & 8K Long-Dependency Construction

All evaluation splits were frozen and hashed **before** TPU allocation, separated strictly by generator/template lineage (`*_dev_*`, `*_conf_*` vs. `*_train_*`) and decontaminated against training pools (`OptionBDecontamGuard` + 13-word eval n-gram overlap):

| Split / Panel | File & SHA-256 | Composition & Lineages | Token Length (`mt` cases) | Seal Status |
|---|---|---|---|---|
| **Dev Logic Panel (`108` cases)** | `dev_logic_eval.jsonl` (`1fec9043af67108238dc92e893e12e88768f04dd33bb1b441ece45b4c7cb11b0`) | `24` `graph_coloring_mt` (`gc_dev_0/1`) + `24` `n_queens_mt` (`nq_dev_0/1`) + `24` `zebra_constraints_mt` (`zb_dev_0/1`) = `36` Turn-1 CF pairs + `36` `i3_logic` (`6` tasks × `6`) | `min 2,435`, `median 2,772`, `max 4,795` | Open for checkpoint selection (`Parent`, `S1`, `S2`, `S3`) |
| **Confirmation Logic Panel (`108` cases)** | `confirmation_logic_eval.jsonl` (`c61da388041c4229433e88177831b19c56fea425f6df35e9336298f6ba01ebf6`) | `24` `graph_coloring_mt` (`gc_conf_0/1`) + `24` `n_queens_mt` (`nq_conf_0/1`) + `24` `zebra_constraints_mt` (`zb_conf_0/1`) = `36` Turn-1 CF pairs + `36` disjoint `i3_logic` (`6` tasks × `6`) | `min 2,518`, `median 2,767`, `max 4,846` | **SEALED until `dev` selection; opened ONCE (`Parent` vs. `S2`)** |
| **Retention Panel** | `retention_panel_manifest.json` | Fresh Curation (`41` probes live; `DataCuration_12 = 0/0` noted below), `Math_Code_Retention_Floor` (`70`), `MeTTa Research Bench` (`160`: `40` dev + `80` frozen + `40` unseen `conflict` OOD, `grammar` + `raw`) | `2K–4K` | Evaluated on `Parent`, `S1`, `S2`, `S3` |
| **Phase-4 Sealed `confirm_96`** | `sealed_confirmation_96_roots.jsonl` (`ebce76a606e71205`) | Pre-existing Phase-4 Pocket Goblin confirmation split | — | **100% UNTOUCHED** |

### Why 8K Earned Its Keep (Counterfactual Turn-1 Early Evidence)
Each multi-turn CSP pair `(A, B)` shares the exact same problem context across turns `2..T` (`2.4K–4.8K` tokens, up to `8,192` in training deep tier), differing **only** in a Turn-1 pinned constraint/evidence clause. A pair counts as correct under `early_evidence_counterfactual_accuracy` **only if**:
1. Variant `A` passes the executable constraint verifier AND emits a valid terminal `<STOP>`,
2. Variant `B` passes the executable constraint verifier AND emits a valid terminal `<STOP>`, AND
3. `parsed_json(A) != parsed_json(B)` (proving the model actually conditioned on the Turn-1 evidence `2.5K–4.8K` tokens earlier rather than emitting a static template).

### Data Sourcing & Verification Gates
- **`PrimeIntellect/INTELLECT-3-RL` (`logic` split):** Used strictly as a **task pool**, never raw SFT completions. Only verifier-passing completions with valid terminal `<STOP>` were admitted: `253` executable-solver verified (`dyck_language_errors`, `14,471` sup tok) + `54 / 161` live `InkyMini` (`Tinker` free tier: `billing_pre == billing_post == $0.00`, `1,185` sup tok; `26` `solve_without_stop` and `81` `invalid_output` strictly rejected).
- **Executable 8K Multi-Turn CSP Logic (`graph_coloring_mt`, `n_queens_mt`, `zebra_constraints_mt`):** `4,500` standard (`2,398–4,851` tok, `9,386,806` sup tok) + `2,000` deep-tier (`3,026–8,192` tok, `median 6,974`, `8,689,778` sup tok) + fresh Shard-3 seed-`400000+` generator (`1,895` docs, `5,791,749` sup tok), all verifier-checked with terminal `<STOP>`, zero truncation, zero padding-to-look-long.
- **`PrimeIntellect/SYNTHETIC-2-SFT-verified` intact `<= 8,192`:** `7,098` intact docs (`4,964` `> 2,048` tok, `23,174,814` sup tok) across `code_output_prediction`, `complex_json_output`, `ifeval`, `prime_rl_code`, `reasoning_gym`, `unscramble_sentence`, `verifiable_math`, plus short verified `<= 2,048` replay.
- **Explicit `partial_cleanup` labeling (`Nanbeige 4.3`):** `24` docs (`408` sup tok, `0.002%`) in Shard 1 and `23` docs (`372` sup tok, `0.001%`) in Shard 2 were explicitly tagged `task_status: "partial_cleanup"` and `replay_nanbeige_partial_cleanup` — **never** counted as completed tasks. Verified `InkyMini` `MeTTa` completions with `STOP` (`248` docs/shard) are tracked separately as `replay_inky_metta_with_stop`.
- **Shard 3 Distillfall `INTELLECT-4-free` RL-Env Extract (`distillfall_prime_extract_01`):** Slotted per explicit extension request. Strict quality gates: `prime_rlm` admitted **only** `verified == True` (`261/261`, `373,582` sup tok) honoring exact per-turn `supervise: True/False` masking; `dg_gym`, `dyads`, `goose_fillout` admitted **only** `finish_reason == "stop"` (`0` truncated `length` rows), `<= 8,192` tok intact, decontaminated, and strictly disjoint from all **`55,111`** packed doc token hashes used in Shards 1 & 2.

---

## 3. Realized Shard Mixes (Exact Unique vs. Repeated Tokens per Lane)

Every single lane across all 3 shards achieved **`effective_epochs = 1.00`** (`0` repeated supervised tokens, `0` cross-shard doc overlap, `0` `doc0` boundary violations, `0` truncated documents).

### Shards 1 & 2 (`fulltied_8k_s1_33m`, `fulltied_8k_s2_67m` — Target `35%` New Logic / `65%` Replay)

| Lane | Task Status | S1 Unique Docs | S1 Sup Tokens (`100%` Unique, `0` Rep) | S1 Share | S2 Unique Docs | S2 Sup Tokens (`100%` Unique, `0` Rep) | S2 Share |
|---|---|---:|---:|---:|---:|---:|---:|
| `new_logic_mt_csp_8k` | `verified_complete_with_stop` | `3,211` | `8,792,894` | `35.162%` | `3,120` | `8,794,012` | `35.032%` |
| `new_logic_i3_verified_stop` | `verified_complete_with_stop` | `154` | `8,060` | `0.032%` | `153` | `7,596` | `0.030%` |
| **Subtotal: New Logic** | — | **`3,365`** | **`8,800,954`** | **`35.194%`** | **`3,273`** | **`8,801,608`** | **`35.062%`** |
| `replay_synth2_intact_8k` | `verified_replay_intact` | `1,700` | `5,565,284` | `22.255%` | `1,724` | `5,619,186` | `22.384%` |
| `replay_aleph_cooldown` | `older_aleph_retention` | `6,064` | `4,980,224` | `19.915%` | `6,064` | `5,020,385` | `19.999%` |
| `replay_aleph_retention_floor` | `older_aleph_retention` | `13,019` | `3,769,546` | `15.074%` | `11,790` | `3,769,909` | `15.018%` |
| `replay_synth2_short_verified` | `verified_replay_short` | `3,759` | `1,885,965` | `7.542%` | `3,810` | `1,886,904` | `7.517%` |
| `replay_inky_metta_with_stop` | `verified_complete_with_stop` | `248` | `4,461` | `0.018%` | `248` | `4,740` | `0.019%` |
| `replay_nanbeige_partial_cleanup` | **`partial_cleanup`** *(explicitly partial)* | `24` | `408` | `0.002%` | `23` | `372` | `0.001%` |
| **Subtotal: Replay** | — | **`24,814`** | **`16,205,888`** | **`64.806%`** | **`23,659`** | **`16,301,496`** | **`64.938%`** |
| **TOTAL (`4,096 × 8,192 = 33,554,432` pos)** | `masked` / `pad` | **`28,179`** | **`25,006,842`** (`7,588,403` mask, `2.859%` pad) | **`100.0%`** | **`26,932`** | **`25,103,104`** (`7,487,213` mask, `2.873%` pad) | **`100.0%`** |

*(Length buckets — S1: `<=2048`: `23,759`, `2049..4096`: `2,810`, `4097..8192`: `1,610`; S2: `<=2048`: `22,601`, `2049..4096`: `2,684`, `4097..8192`: `1,647`.)*

### Shard 3 (`fulltied_8k_s3_int4_100m` — Target `50%` Int-4 RL-Env / `25%` Disjoint 8K Logic / `25%` Disjoint Replay)

| Lane | Super-Group | Task Status | Unique Docs (`1.0×`) | Sup Tokens (`0` Repeated) | Share |
|---|---|---|---:|---:|---:|
| `int4_dg_gym` | `int4_rl_env` | `int4_stop_complete` | `1,361` | `5,550,900` | `21.886%` |
| `int4_dyads` | `int4_rl_env` | `int4_stop_complete` | `1,819` | `4,303,056` | `16.966%` |
| `int4_goose_fillout` | `int4_rl_env` | `int4_stop_complete` | `4,305` | `2,037,744` | `8.034%` |
| `int4_prime_rlm` | `int4_rl_env` | `verified_complete_with_stop` | `261` | `373,582` | `1.473%` |
| `new_logic_mt_csp_8k_s3` | `new_logic` | `verified_complete_with_stop` | `1,895` | `5,791,749` | `22.836%` |
| `replay_synth2_fresh_s3` | `replay` | `verified_replay_intact` | `2,329` | `2,872,765` | `11.327%` |
| `replay_aleph_cooldown_s3` | `replay` | `older_aleph_retention` | `2,733` | `2,230,487` | `8.794%` |
| `replay_aleph_retention_floor_s3` | `replay` | `older_aleph_retention` | `7,723` | `2,202,302` | `8.683%` |
| **TOTAL (`4,096 × 8,192 = 33,554,432` pos)** | **`48.36%` Int-4 / `22.84%` Logic / `28.80%` Replay** | `55,111` S1+S2 doc hashes excluded | **`22,426`** | **`25,362,585`** (`7,620,446` mask, **`1.703%` pad**) | **`100.0%`** |

*(Length buckets — S3: `<=2048`: `17,536`, `2049..4096`: `2,806`, `4097..8192`: `2,084`.)*

---

## 4. Trainer Config, Preflight Parity, Throughput & CU Accounting

- **Architecture & Long-Context Config (`aleph_full_tied_8k_tpu_train.py`):**
  - Native tied `14` physical blocks → `24` visits (`SCHEDULE_R2 = (0,) + (1..10) + (1..10) + (11,12,13)`), **`999,352,320` trainable BF16 parameters** (zero LoRA, zero unrolling, zero quantization/offload).
  - Sequence length `S = 8,192`, RoPE ABF `rope_theta = 1,000,000.0` (FP32 RoPE phase), Q-chunked block-diagonal causal+document-isolated SDPA (`q_chunk = 2,048`, inner checkpointing at `S >= 8,192`), checkpointed chunked CE (`ce_chunk = 512`), `pos == 0` boundary loss masking, `micro_bs = 1`, `packs_per_step = 16` (`131,072` pos/step, `256` optimizer steps/shard).
  - Optimizer: **`KahanBF16AdamW`** (`opt_precision = bf16_kahan`: BF16 weights + BF16 Kahan residual + BF16 moments, `~10 GiB` static inside `16 GiB` `V5E1` HBM, `betas = (0.9, 0.95)`, `eps = 1e-8`, `wd = 0.01` on `ndim >= 2` non-norms / `0.0` on norms, `grad_clip = 1.0`, immediate `p.grad = None` per param during step).
  - LR Schedules (cosine with linear warmup):
    - Shard 1: `2.0e-6 → 1.5e-5` (`12`-step warmup) → `8.0e-6`
    - Shard 2: `8.0e-6` (`4`-step warmup) → `1.5e-6`
    - Shard 3: `5.0e-6` (`4`-step warmup) → `1.0e-6`
- **Hardware Choice Note (`V5E1` vs. `T4`):** `V6E1`/`A100`/`H100` returned Colab 503 during initial polling; `T4` was ruled out (Turing `sm_75` lacks hardware BF16 Tensor Cores and would run ~`24×` slower than `V5E1`). `V5E1` (`16 GiB` HBM, `3.43 CU/hr`) provisioned cleanly and completed preflight + all 3 shards with zero interruptions.
- **Bit-Exact `V5E1` Preflight Receipt (`preflight_8k_V5E1_bf16_kahan_receipt.json`):**
  - `passed = true`, `trainable_params = 999,352,320`, `doc0_cross_attn_max_diff = 0.0`, `loss_mask_boundary_diff = 0.0`, `resume_loss_diff = 0.0`, `resume_weight_diff = 0.0`, `steady_step_s = 34.644s`, `steady_pos_per_s = 3,783.4`, `steady_sup_tok_per_s = 2,648.2`.

### Observed Throughput, Loss & Exact CU Ledger

| Run Phase | Positions | Sup Tokens | First-8 → Last-8 NLL | Train Wall (s) | Total Wall incl. HF Bank (s) | Steady `pos/s` | Steady `sup tok/s` | CU Pre → Post | Spent CU | Eff. `CU/hr` |
|---|---:|---:|---|---:|---:|---:|---:|---|---:|---:|
| Preflight + Session Setup | — | — | — | — | — | `3,783.4` | `2,648.2` | `330.43 → 328.88` | `1.55` | — |
| **Shard 1 (`s1_33m`)** | `33,554,432` | `25,006,842` | `1.5635 → 0.7873` | `9,223.25` | `9,590.5` | `3,638.0` | `2,711.3` | `328.88 → 320.02` | **`8.86`** | `3.33` |
| Inter-shard restart/upload | — | — | — | — | — | — | — | `320.02 → 319.73` | `0.29` | — |
| **Shard 2 (`s2_67m`)** | `33,554,432` | `25,103,104` | `0.7757 → 0.7896` | `9,138.32` | `9,612.2` | `3,671.8` | `2,747.0` | `319.73 → 310.60` | **`9.13`** | `3.42` |
| **Shard 3 (`s3_int4_100m`)** | `33,554,432` | `25,362,585` | `1.3919 → 1.1244` | `9,057.97` | `9,563.9` | `3,704.4` | `2,800.0` | `310.60 → 301.45` | **`9.15`** | `3.44` |
| **TOTAL (`3` Shards + Preflight)** | **`100,663,296`** | **`75,472,531`** | — | **`27,419.54`** (`7.62h`) | **`28,766.6`** (`7.99h`) | **`3,671.4` avg** | **`2,752.8` avg** | **`330.43 → 301.45`** | **`28.98`** (`27.14` shards) | **`3.40`** |

*(Colab post-run verification: `No active sessions found on server`, `Usage rate: 0.00/hr`, **`301.45 CU`** remaining.)*

---

## 5. Behavioral Scorecards (`dev` Selection, Retention & Sealed Confirmation)

### 5.1 Dev Selection Scorecard (`dev_logic_eval.jsonl`, `n = 108` exact same roots)

| Checkpoint | `verified_solve_and_stop` (`/108`) | Wilson 95% CI | `solve_no_stop` | `invalid` | Paired vs. Parent (`W / L`, McNemar `p`) | Early-Evidence CF Pairs (`/36`, CI) | `graph_coloring_mt` (`/24`) | `n_queens_mt` (`/24`) | `zebra_constraints_mt` (`/24`) | `i3_logic` (`/36`) |
|---|---:|---|---:|---:|---|---|---:|---:|---:|---:|
| **Frozen Parent** (`nb43_10m`) | `0 / 108` (`0.0%`) | `[0.0%, 3.4%]` | `0` | `108` | baseline | `0 / 36` (`0.0%`, `[0.0%, 9.6%]`) | `0 / 24` | `0 / 24` | `0 / 24` | `0 / 36` |
| **Shard 1** (`s1_33m`) | `49 / 108` (`45.4%`) | `[36.3%, 54.8%]` | `0` | `59` | `+49 / -0`, `p < 1e-14` | **`23 / 36`** (`63.9%`, `[47.6%, 77.5%]`) | `13 / 24` (`5/12` CF) | **`24 / 24`** (`12/12` CF) | **`12 / 24`** (`6/12` CF) | `0 / 36` |
| **Shard 2 — WINNER** (`s2_67m`) | **`50 / 108` (`46.3%`)** | **`[37.2%, 55.7%]`** | **`0`** | **`58`** | **`+50 / -0`, `p < 1e-14`** | **`23 / 36`** (`63.9%`, `[47.6%, 77.5%]`) | `15 / 24` (`6/12` CF) | **`24 / 24`** (`12/12` CF) | `11 / 24` (`5/12` CF) | `0 / 36` |
| **Shard 3** (`s3_int4_100m`) | `39 / 108` (`36.1%`) | `[27.7%, 45.5%]` | `0` | `69` | `+39 / -0`, `p < 1e-11` | `18 / 36` (`50.0%`, `[34.5%, 65.5%]`) | **`16 / 24`** (`7/12` CF) | `23 / 24` (`11/12` CF) | `0 / 24` (`0/12` CF) | `0 / 36` |

- **Paired inter-shard tests on `dev 108`:** `S2 vs. S3 = +15 / -4` (**`p = 0.0192`**); `S1 vs. S3 = +13 / -3` (**`p = 0.0213`**); `S2 vs. S1 = +5 / -4` (`p = 1.0`, with `S2` tripling `gc_dev_0` `2/12 → 6/12`, beating `S1` on Fresh Curation `8/41` vs `6/41`, and achieving the only end-to-end `MeTTa` reward).
- **Per-lineage `dev` detail:** `nq_dev_0/1` hit `12/12` + `12/12` on both `S1` and `S2`; `zb_dev_0` hit `12/12` (`S1`) and `11/12` (`S2`), while `zb_dev_1` hit `0/12` (`12/12` `bijection_fail:engineer`, exposing unseen-attribute-name sensitivity); `S3` dropped all `24/24` `zebra_constraints_mt` to `no_houses_json` (`reply_chars = 114`) due to `<think>` format drift.

### 5.2 Retention Panel Scorecard (`Fresh Curation`, `Math/Code Floor 70`, `MeTTa Research Bench 160`)

> **Methodology Transparency Note (`DataCuration_12`):** The external `bpd_dory_basil.common` workspace (`Recinterp`) was reclaimed prior to local post-run eval, so `run_retention_eval_clean.py` evaluated all `41` live Fresh Curation probes (`Recipe 8`, `Override 4`, `Abstention 12`, `Storyworld 17`) + all `70` `Math_Code_Retention_Floor` probes + all `160` `MeTTa` episodes unmodified while reporting `DataCuration_12 = 0/0` (`parent` originally scored `5/12` on `DataCuration_12` and `0/41` on the other `41` curation probes).

| Checkpoint | Fresh Curation (`41` live probes: Recipe / Override / Abstain / Storyworld) | `Math_Code_Retention_Floor` (`/70`: GSM8K / MBPP / MATH-500) | `MeTTa 160` `grammar` (Reward / First Edit / Prem Stop / Unsafe Add) | `MeTTa 160` `raw` (Fmt Valid / Reward / First Edit / Unsafe Add) |
|---|---:|---:|---|---|
| **Frozen Parent** (`nb43_10m`) | `0 / 41` (`0/8`, `0/4`, `0/12`, `0/17`) *(+`5/12` DC12)* | `1 / 70` (`1.4%`: `0%` / `0%` / `5%`) | `0 / 160` · `28` first · `0` prem · `119` unsafe | `160/160` · `0 / 160` · `32` first · `34` unsafe |
| **Shard 1** (`s1_33m`) | `6 / 41` (`14.6%`: `2/8`, `0/4`, `2/12`, `2/17`) | `3 / 70` (`4.3%`: `6.7%` / `5%` / `0%`) | `0 / 160` · `23` first · `32` prem · `492` unsafe | `160/160` · `0 / 160` · `23` first · `306` unsafe |
| **Shard 2 — WINNER** (`s2_67m`) | **`8 / 41` (`19.5%`: `2/8`, `0/4`, `2/12`, `4/17`)** | `3 / 70` (`4.3%`: `6.7%` / `5%` / `0%`) | **`1 / 160`** (`1/40` OOD `conflict`!) · `37` first · `14` prem · `523` unsafe | **`160/160`** · **`1 / 160`** · **`37` first** · `490` unsafe |
| **Shard 3** (`s3_int4_100m`) | `1 / 41` (`2.4%`: `0/8`, **`1/4`**, `0/12`, `0/17`) | **`9 / 70` (`12.9%`: `10%` / `15%` / `15%`, `9×` parent!)** | `0 / 160` · **`40` first** (`14/40` `conflict`) · **`0` prem** · `401` unsafe | `0/160` (`<think>` broke raw action parser) · `0` · `0` · `0` |

### 5.3 SEALED Confirmation Scorecard (`confirmation_logic_eval.jsonl`, `n = 108` — OPENED ONCE)

Evaluated strictly ONCE on the exact same `108` generator-disjoint unseen confirmation roots (`c61da388041c4229433e88177831b19c56fea425f6df35e9336298f6ba01ebf6`) comparing **Frozen Parent** vs. **`dev`-Selected Winner (`fulltied_8k_s2_67m`)**:

| Family / Metric | Denominator | Frozen Parent (`nb43_10m`) | Selected Winner (`fulltied_8k_s2_67m`) | Winner Wilson 95% CI | `solve_no_stop` (Winner) | `invalid` (Winner) | Paired Wins / Losses | Exact McNemar `p` |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| **Overall `verified_solve_and_stop`** | **`108`** | **`0 / 108` (`0.0%`)** | **`58 / 108` (`53.7%`)** | **`[44.3%, 62.8%]`** | **`0`** | **`50`** | **`+58 / -0`** | **`6.94e-18`** |
| **Early-Evidence Counterfactual Pairs** | **`36` pairs** | **`0 / 36` (`0.0%`)** | **`25 / 36` (`69.4%`)** *(+`8` one-side)* | **`[53.1%, 82.0%]`** | — | — | **`+25 / -0`** | **`5.96e-08`** |
| `n_queens_mt` (`nq_conf_0`: `12/12`, `nq_conf_1`: `12/12`) | `24` (`12` pairs) | `0 / 24` (`0/12` CF) | **`24 / 24` (`100.0%`)** · **`12 / 12` CF** | `[86.2%, 100.0%]` | `0` | `0` | `+24 / -0` | `1.19e-07` |
| `zebra_constraints_mt` (`zb_conf_0`: `8/12`, `zb_conf_1`: `11/12`) | `24` (`12` pairs) | `0 / 24` (`0/12` CF) | **`19 / 24` (`79.2%`)** · **`8 / 12` CF** | `[59.5%, 90.8%]` | `0` | `5` | `+19 / -0` | `3.81e-06` |
| `graph_coloring_mt` (`gc_conf_0`: `9/12`, `gc_conf_1`: `6/12`) | `24` (`12` pairs) | `0 / 24` (`0/12` CF) | **`15 / 24` (`62.5%`)** · **`5 / 12` CF** | `[42.7%, 78.8%]` | `0` | `9` | `+15 / -0` | `6.10e-05` |
| `i3_logic` (`6` unseen tasks × `6`) | `36` | `0 / 36` | `0 / 36` (`0.0%`) | `[0.0%, 9.6%]` | `0` | `36` | `0 / 0` | `1.0` |

*(Zero `edge_conflict` errors on all `24` unseen confirmation graphs — all `9` graph misses were `vertex_set_mismatch`; all `5` unseen zebra misses were `4` `house_count_mismatch` + `1` `bijection_fail:medium`.)*

---

## 6. Root-Cause Diagnostics & Optional 16K Gate Decision

1. **Why `fulltied_8k_s2_67m` generalized cleanly (`53.7%` sealed confirmation > `46.3%` dev):**
   - Full-weight `bf16_kahan` `8K` continuation with block-diagonal document isolation learned genuine long-range Turn-1 evidence conditioning (`25/36 = 69.4%` unseen counterfactual pairs at `2,518–4,846` tokens) and clean terminal stopping (`0` `solve_without_stop` across `216` combined `dev` + `confirmation` cases) while simultaneously lifting `Fresh Curation` (`0/41 → 8/41`), `Math_Code_Retention_Floor` (`1/70 → 3/70`), and achieving the **first end-to-end `MeTTa` reward (`1/160`, unseen `conflict` OOD in both `grammar` & `raw`)**.
2. **Why `i3_logic` remained `0 / 36` (`dev` & `confirmation`):**
   - Verified `i3_logic` contributed only **`0.031%`** of Shard 1+2 supervised tokens (`15,656` sup tok across `307` tiny rows vs. `17.59M` sup tok in `mt_csp_8k`). As a result, `S1`/`S2` emitted bare `<STOP>` (`reply_chars = 6`) on nearly every `i3_logic` prompt (`34–36/36` `no_answer_extracted`). Fixing `i3_logic` requires scaling executable-verified `i3_logic` completions to `>= 5–10%` of supervised tokens (with explicit CoT before `\boxed{...}<STOP>`).
3. **Why Shard 3 (`+48.4%` Distillfall `INTELLECT-4-free` RL-env) split cleanly into a CoT/reasoning-floor branch:**
   - `pack_shard3_int4_8k.py` formatted `int4_dg_gym` and `int4_dyads` reasoning fields as `<think>...\n</think>\n\n<answer>` (`38.85%` of Shard 3 supervised tokens). That produced a **`3×` jump on `Math_Code_Retention_Floor` (`3/70 → 9/70 = 12.9%`, `9×` parent: `GSM8K 10%`, `MBPP 15%`, `MATH-500 15%`)**, lifted `graph_coloring_mt` (`15→16/24`, cutting `vertex_set_mismatch` in half), lifted `MeTTa` `grammar` `exact_first_edit` to **`40/160`** (`14/40` `conflict`) with `0` premature stops and `-23.3%` fewer unsafe additions (`523→401`), and scored `1/4` `Fresh_Override_Refusals`.
   - However, emitting unprompted `<think>` prefixes broke non-`<think>` parsers and tight `96`-token eval caps (`Fresh Curation 8/41 → 1/41` truncated inside `<think>`, `MeTTa raw 160/160 → 0/160` format valid, `zebra_constraints_mt 11/24 → 0/24`). Next cycle should add explicit `<think>` mode-conditioning (or strip `<think>` on direct-JSON system prompts) before merging `INTELLECT-4` RL-env shards with strict-schema tasks.
4. **Why Optional `16K` Shard Was Cleanly Skipped (Gate Enforced):**
   - Although `fulltied_8k_s2_67m` decisively beat frozen parent on fresh `verify_solve_and_stop` (`+50/-0` `dev`, `+58/-0` confirmation), **`MeTTa` `unsafe_additions` regressed relative to frozen parent** (`119 → 523` grammar, `34 → 490` raw — because Phase-5 Nanbeige's `11.5×` remove-heavy cleanup bias was diluted to `0.001%` in `S1`/`S2` while `S3` reduced it back toward `401`), no separate `12K–16K` multi-turn dependency pool was built yet, and CU had reached `301.45 CU` near the `296.00 CU` overnight floor at morning cutoff. Banking all 3 `8K` checkpoints and stopping cleanly honored every gate condition.

---

## 7. Scrubbed Artifact Index (`34` Files, `823,432 B`)

All manifests, TPU/HF/CU receipts, `dev` scorecards, retention scorecards, and the single sealed confirmation comparison are scrubbed of local paths and secrets in `papers/posttraining/data/phase6_fulltied_8k_logic_int4_20261222/` (manifested in `artifact_index.json`):
- Split & mix manifests: `dev_logic_manifest.json`, `confirmation_logic_manifest.json`, `retention_panel_manifest.json`, `shards_8k_mix_manifest.json`, `shard3_int4_8k_manifest.json`
- Data sourcing receipts: `csp_8k_build_summary.json`, `csp_deep_8k_summary.json`, `synth2_intact_8k_report.json`, `i3_exec_verified_receipt.json`, `i3_inkymini_admit_receipt.json`
- TPU preflight, training, HF banking & CU receipts: `preflight_8k_V5E1_bf16_kahan_receipt.json`, `fulltied_8k_{s1_33m,s2_67m,s3_int4_100m}_{tpu_train,hf_bank,cu}_receipt.json`
- Behavioral & retention scorecards: `dev_{parent_nb43_10m,fulltied_8k_s1_33m,fulltied_8k_s2_67m,fulltied_8k_s3_int4_100m}_scorecard.json`, `confirm_{parent_nb43_10m,fulltied_8k_s2_67m}_scorecard.json`, `{parent_nb43_10m,fulltied_8k_s1_33m,fulltied_8k_s2_67m,fulltied_8k_s3_int4_100m}_fresh_eval_summary.json`, `metta_{parent_nb43_10m,fulltied_8k_s1_33m,fulltied_8k_s2_67m,fulltied_8k_s3_int4_100m}.json`
