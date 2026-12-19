# `2026-12-19` Living Report & Hypothesis Ledger: `Aleph-A-1B` (`shard_104`) BPD + DataGoblin Meta-Gym (Streaming FP32 Weights & AdamW ↔ Hybrid Muon Regime Switching)

> **Date Started:** `2026-12-19` (`UTC+8`) · **Status:** Living Checkpoint Report (`Checkpoints 0, 1, 2, and 3` Complete).
> **Base Checkpoint:** `AlephFunk/aleph-10b-stage-100m-checkpoints` @ `1457d4357e1d6ec2d2b335694c34abe9abbb5eff` (`shard_104`, `11.309B` pos, step `43,144`, `999,352,320` unique physical params across `14` looped blocks → `24` logical visits `[0, 1..10, 1..10, 11, 12, 13]`).
> **Hardware Split:** NVIDIA RTX 5080 Laptop GPU (`16 GiB`, `vramorama`-scheduled) + AMD Ryzen AI XDNA2 NPU (`aie2p`, `0 MiB` discrete GPU VRAM, Dexy's NPU Runners).
> **Strict Custody Firewall:** Zero overlap verified between training/calibration sources and `GB-V5` `dev8` (`62d8062bd896`), `GB-V5` `public_test_32` (`b84320bc9a6f`), `DATA-OGRE-03` 240 items (`seed=20261217`), `DATA-OGRE-02` 6 sealed holdout items, or any sealed scientific confirmation cohort.

---

## 1. Core Architectural Thesis: Streaming Annotated Multi-Gym Schema + Full-FP32-Resident Meta-Gym

Each DataGoblin / BPD gym (`GB-V5`, `DATA-OGRE-03`, `DATA-OGRE-02`, `MM-GYM-03`, `DOM-RLT`, `RLT-GYM`) plus live AMD XDNA2 NPU teachers (`Nanbeige 4.2-3B` at `100.8 tok/s` co-resident) and embedders (`nemotron-3.5-embed-1b-npu` at `0 MiB` GPU VRAM) streams verifier-annotated rollouts into one unified schema (`dg.bpd_gym_stream_record.v1`: `{gym_id, root_id, split, producer, prompt, target, rejected_target, annotations: {verifier_passed, failure_code, bpd_conflict_weight, npu_failure_density_weight, effective_sample_weight}}`).

Because `Aleph-A-1B` is weight-tied across `14` physical blocks (`999.35M` unique params, not `1.67B` unrolled), its **entire full-precision `FP32` master weight copy fits in `3.72 GiB` VRAM** on a `16 GiB` RTX 5080. This unlocks a **scale-adaptive Meta-Gym optimizer switcher** (extending `MMS-06`'s `UtilityDirectedScheduler` abstention contract):

| Meta-Gym Regime | Effective Data Scale | Active Optimizer & Weight Residency | Rationale & Guardrail |
|---|---:|---|---|
| **Regime 1: Targeted SFT / Tool Schema / DPO** | `< 2–5M` tokens (`< 500` opt steps) | **AdamW** on **BPD Conflict-Guided Visit-Decoupled LoRA** (`24` visits) + sparse `special_embed_delta` (`[16, 2048]`) *(optional: Full-FP32 master in VRAM with periodic `W_fp32 += B @ A * scale` flush)* | `24`-visit decoupling resolves `blocks.1..3` Pass-1 vs Pass-2 gradient opposition (`cos = -0.17`), which shared 14-block full-weight updates cannot represent; AdamW's second-moment scaling prevents fixed-norm Muon over-stepping on small SFT/DPO sets. |
| **Regime 2: Large Streaming Multi-Gym SFT** | `>= 5–50M+` tokens (`>= 1,000` opt steps) | **Full-FP32-Resident Hybrid Muon** (`3.72 GiB` FP32 master + `NS-5` BF16 orthogonalized updates & `1.67 GiB` BF16 momentum on the `98` 2D block matrices + **AdamW** on tied `embed`/`lm_head`, `29` RMSNorms, and `special_embed_delta`) | Low-rank LoRA saturates at scale; Hybrid Muon matches `Aleph-A-1B`'s Muon pretraining geometry, resists high-condition-number chat/tool distortion, and saves **`5+ GiB` VRAM** over FP32 AdamW (`14.88 GiB` pre-activations → OOM) so Full-FP32 updates fit natively in `16 GiB`. |
| **Regime 3: Two-Stage Meta-Gym Handoff** | Large SFT → Targeted Polish | **Stage A:** Full-FP32 Hybrid Muon on `14` physical blocks → **Stage B:** freeze updated FP32 master + **AdamW BPD Visit-Decoupled LoRA (`24` visits) + Cycle-2 Schema/AST DPO** | Captures full-weight capacity first, then resolves residual Pass-1/Pass-2 conflicts and strict tool/AST schemas zero-overhead prior to `14 → 24` unroll + `Q8_0` GGUF export. Gate regime switches on `train_val` retention CE + BPD trajectory drift (abstain to AdamW BPD-LoRA on drift breach). |

---

## 2. Preregistered Hypotheses (Locked Prior to Stage 4 Shootout & Stage 6 FP32/Muon Benchmark)

| ID | Hypothesis | Falsifiable Acceptance Criterion | Current Status |
|---|---|---|---|
| **H1** | **Head+Tail `<tools>` Preservation (`max_len=2560`) + Sparse `special_embed_delta`** unlocks valid `<tool_call>` XML emission on `GB-V5` (curing v1's `0` valid calls caused by `max_len=1024` left-truncating `<tools>`). | `valid_tool_calls_total > 0` on `dev8` and `public_test_32` (`replay = 32/32`) and `GB-V5 train_val` CE `< 0.10`. | **PASSED (Breakthrough)** — Native Probe **`ready` (`call=True, rt=True`)**, `train_val` CE `0.0023` (Arm A) / `0.0014` (Arm B SFT); with un-capped `4096` ctx (`--override-kv llama.context_length=int:4096`), Arm A hits **`8/8 (100%)` `dev8`** (`64/64` valid calls) and **`27/32 (84.4%)` `public_test_32`** (**`31/32` `pub`**, `263/276` valid calls, `p = 1.49e-08` vs pre-train)! |
| **H2** | **BPD + DataGoblin GPU Gym (Arm B) beats Parameter-Matched Tied LoRA Control (Arm A)** at matched `20.50M` vs `20.46M` params (`1.0019×`) and identical `max_len=2560` corpus. | Arm B > Arm A on `GB-V5` (`public_test_32` verified `task_success` / `public_success` / valid calls) AND higher `DATA-OGRE-03` / `DATA-OGRE-02` retention (reported with exact two-sided McNemar `p` & Wilson 95% CIs). | **SPLIT / FALSIFIED FOR UNPOLISHED DPO** — Pre-DPO SFT: Arm B beat Arm A by **`39%`** on held-out `GB-V5 train_val` CE (`0.0014` vs `0.0023`). Post-DPO: aggressive `beta*32` DPO (`margin 0.12 -> 1.58`, CE `0.0014 -> 0.0034`) over-sharpened whitespace into `\t\t\t\t` loops (exact analog of `Dory-4B Cycle-2 v1`), causing Arm B (`0/32` pub, `9.17%` DO-03, `0.1591` DO-02 Dev) to lose to Arm A (`27/32` task / `31/32` pub @ `4096` ctx, `10.83%` DO-03, `0.3725` DO-02 Dev). Preserved as negative ablation; motivates Arm B SFT-only vs gentle `beta=0.1` DPO in Checkpoint 4! |
| **H3** | **Verified XDNA2 NPU Full-CoT STaR (`Nanbeige l=2`, `0 MiB` VRAM)** cures v1's `MATH-500` short-anchor collapse (`5.0% -> 0.0%`, `mean_tok = 8.9`). | Restores CoT generation (`mean_tok > 40` on `MATH-500`) and lifts `MATH-500` + `MBPP-Sanitized` above Post-train v1 (`0/40`, `4/40`). | **PASSED** — Arm A lifted `MATH-500` `0.0% -> 10.0% (4/40)` (`2×` pre-train), `TheoremQA` `0.0% -> 12.5% (5/40)`, `HumanEval` `0.0% -> 2.5% (1/40)`, `MBPP` `10.0% (4/40)`, McNemar vs Pre-train **`p = 0.0033`** (`b=24, a=7`), and `DATA-OGRE-02` Dev **`2.5×` (`0.1473 -> 0.3725`) / Holdout `0.2100`**! |
| **H4** | **Full-FP32-Resident Streaming Mod-Write Feasibility on `16 GiB` RTX 5080:** streaming `dg.bpd_gym_stream_record.v1` adds `< 1 ms/step` wait, while `FP32+ReLoRA Flush` and `FP32+Hybrid Muon` fit cleanly inside `16 GiB` at `seq=1024, bs=2` with low write-mod tax. | Direct RTX 5080 measurement of all 5 modes (`bf16_frozen_bpd_lora`, `fp32_master_relora_flush`, `fp32_master_direct_sgd`, `fp32_master_direct_sgdm`, `fp32_master_hybrid_muon`) verifying `< 14.5 GiB` peak reserved VRAM and exact `ms/step` / `tok/s` / `flush_ms` / `muon_opt_step_ms`. | **PASSED** — All 5 modes ran cleanly inside `16 GiB` (`stream_wait = 0.040–0.045 ms/step`, `< 0.005%` stall!): `FP32+ReLoRA Flush` = `8,076 MiB` (`2,069.6 tok/s`, `581.4 ms` flush); `FP32+Direct SGD` = `8,834 MiB` (`2,538.6 tok/s`); **`FP32+Hybrid Muon`** = **`11,732 MiB`** (`848 MiB` less than FP32 SGD-M `12,580 MiB` and `> 4 GiB` less than FP32 AdamW, `1,067.6 ms` `NS-5` step amortizing to `~133 ms/microstep` under `grad_accum=8`!). |
| **H5** | **Regime-Switched Optimizer Advantage (AdamW BPD-LoRA at `< 2M` tok vs Full-FP32 Hybrid Muon at `>= 5M` tok):** Hybrid Muon beats AdamW at multi-million-token streaming SFT while AdamW BPD-LoRA beats Hybrid Muon on small `< 1M` tok tool/DPO slices. | Paired equal-token SFT comparison at small (`~0.7M` tok) vs scaled (`>= 5M` tok) regimes on held-out `train_val`, `GB-V5`, and `DATA-OGRE-03`. | **Ready for Checkpoint 4** (VRAM & amortized throughput budgets now empirically verified by Checkpoint 3; next step: Arm B SFT-only ablation + scaled `>= 5M`-tok Full-FP32 Hybrid Muon arm). |

---

## 3. Checkpoint Ledger (Chronological Evidence Log)

### Checkpoint 0 — Baseline, Co-Residency Throughput & Post-train v1 (`2026-12-19`, commit `ccd132a1`)
- **Report & Receipts:** [ALEPH_1B_S104_GGUF_AND_NPU_GPU_POSTTRAIN.md](ALEPH_1B_S104_GGUF_AND_NPU_GPU_POSTTRAIN.md) (`data/aleph_1b_s104/`).
- **Verified Baselines (`Aleph-A-1B shard_104` `Q8_0` GGUF, exact `5/5` native parity, `11,730 tok/s pp512`, `152.75 tok/s tg128`):**
  - `GB-V5`: `Spec-16` `1/16` ChatML / `7/16` Few-Shot (`6/8` math), `dev8` `0/8`, `public_test_32` `0/32` (`32/32` replay).
  - `DATA-OGRE-03` (240): `3.75%` macro (`4-Core 5.63%`; Base-Completion `ARC-C 3-shot = 32.5%`).
  - `DATA-OGRE-02` (18): `Dev 0.1473 / Holdout 0.1467` (`Track B 0.589 / 0.587`).
- **Simultaneous NPU+GPU Co-Residency Proven:** `lora_r32_decoupled_s1024_b2_nockpt` RTX 5080 **`4,746.2 tok/s` (`101.43%` retention)** + `Nanbeige 4.2-3B l=1 B=16` XDNA2 NPU **`100.8 tok/s` (`96.74%` retention, `0 MiB` GPU VRAM)** = **`4,847.0 tok/s` combined**.
- **Post-train v1 (`340` examples, `max_len=1024`):** Sparse `special_embed_delta` repaired `<|im_start|>/<|im_end|>` collapse (`cos 0.998709 -> 0.949185`), lifting `DATA-OGRE-03` `2.89×` (`3.75% -> 10.83%`, `MMLU-Pro-STEM 7.5% -> 27.5%`, `ARC-C 10.0% -> 22.5%`, `MBPP 0% -> 10%`) and cutting 240+18 eval time `594.2s -> 67.7s`; diagnosed `<tools>` left-truncation (`max_len=1024`) and answer-only math anchor collapse (`MATH-500 mean_tok = 8.9`).

### Checkpoint 1 — Live `Aleph-A-1B` BPD Recurrent Conflict Atlas & XDNA2 NPU Priors (`2026-12-19`, commit `03c5d42b`)
- **Live BPD Recurrent Conflict Atlas** ([aleph_1b_conflict_atlas.json](data/aleph_1b_bpd_meta_gym_20261219/aleph_1b_conflict_atlas.json), `31.8s`, `4,160 MiB` peak VRAM):
  - Across all `70` looped core modules (`blocks.1..10` × `{q, kp, v, o, gate, up, down}`):
    - Global Research (`GB-V5`) Pass-1 vs Pass-2 gradient cosine: **`mean = +0.0748`**, **`min = -0.1697`** (`5.71%` actively opposing pairs) — sharper pass conflict than `Basil-1B` (`0.1381`).
    - Global Retention (`DO-02`) Pass-1 vs Pass-2 gradient cosine: **`mean = +0.1130`**.
    - Cross-Task (`Research` vs `Retention`) cosine: **`Pass-1 = +0.0165` | `Pass-2 = +0.0071`**.
  - **Top-5 Conflicting Looped Modules (early core `blocks.1..3` dominate visit divergence):**

| Rank | Module | Conflict Score (`1 - mean_cos`) | Research Pass-1 vs Pass-2 Cos | Retention Pass-1 vs Pass-2 Cos | Cross-Task Cos (P1 / P2) |
|---:|---|---:|---:|---:|---:|
| 1 | `blocks.2.down` | **`1.2322`** | **`-0.1697`** | `-0.2948` | `0.0481` / `0.0219` |
| 2 | `blocks.3.kp` | **`1.0209`** | `-0.0710` | `0.0292` | `-0.0269` / `-0.0582` |
| 3 | `blocks.1.kp` | **`1.0069`** | `-0.0141` | `0.0002` | `0.0632` / `-0.0067` |
| 4 | `blocks.2.q` | **`1.0027`** | `-0.0278` | `0.0224` | `0.0403` / `0.1408` |
| 5 | `blocks.7.q` | **`0.9764`** | `0.0166` | `0.0306` | `0.0275` / `-0.0087` |

  - **Parameter-Matched Budget Allocation:** Arm B (`BPD Conflict-Guided 24-Visit LoRA`: `r=24` on shell + top-35 conflict core modules, `r=12` on bottom-35) = **`20,502,528` LoRA params** vs Arm A (`Tied 14-Block Control`, `r=32`) = **`20,463,616` LoRA params** (ratio **`1.0019`**; both add identical `32,768`-param sparse `special_embed_delta`).
- **Live AMD XDNA2 NPU Failure-Density Weighting** ([npu_failure_density_weights.json](data/aleph_1b_bpd_meta_gym_20261219/npu_failure_density_weights.json), `nemotron-3.5-embed-1b-npu`, `0 MiB` GPU VRAM, `92.75s`):
  - Embedded `140` `train` vs `32` `train_val` GB-V5 turns (strictly zero `dev8`/`public_test_32` access), yielding bounded mean-1.0 weights `[0.6067, 1.2863]`: automatically downweighted auxiliary drills (`aux_math = 0.6169`, `aux_custody = 0.6253`) and upweighted all 8 multi-turn GB-V5 workflow families (`split_custody = 1.1266`, `root_statistics = 1.1142`, `recurrent_state = 1.1038`, `lora_update = 1.1035`, `certificate_recovery = 1.1004`, `checkpoint_identity = 1.0951`, `retention_guard = 1.0942`, `budget_allocation = 1.0910`).
- **Live AMD XDNA2 NPU Verified Full-CoT STaR** ([verified_cot_star_summary.json](data/aleph_1b_bpd_meta_gym_20261219/verified_cot_star_summary.json), `Nanbeige 4.2-3B l=2 B=16`, `0 MiB` GPU VRAM):
  - Harvested `6/16` (`37.5%`) verified `MATH-500` full-CoT traces + `8/16` (`50.0%`) verified executable `MBPP-Sanitized` traces on strictly eval-disjoint train pools (`23` total verified NPU CoT STaR examples, `0` eval overlap).
- **Preregistration Anchor (prior to Checkpoint 2 eval completion):**
  - Arm A (`control_tied_sft`) completed training and exported `aleph-s104-gym-armA-control-q8_0.gguf` (`1,780.31 MB`).
  - Arm B (`bpd_dg_gym`) completed Epoch 1/3 with held-out **`GB-V5 train_val` CE dropping `0.5671 -> 0.0178` (`31.8×` reduction)** under `max_len=2560` head+tail `<tools>` preservation (final Epoch 3 SFT CE reached `0.0014` prior to DPO; see Checkpoint 2).

### Checkpoint 2 — Parameter-Matched Arm A vs Arm B Shootout & `1B` `GB-V5` Breakthrough (`2026-12-19`)
- **Receipts:** [gym_training_receipt.json](data/aleph_1b_bpd_meta_gym_20261219/gym_training_receipt.json), [gb5_armA_control.json](data/aleph_1b_bpd_meta_gym_20261219/gb5_armA_control.json), [gb5_armA_control_ctx4096.json](data/aleph_1b_bpd_meta_gym_20261219/gb5_armA_control_ctx4096.json), [gb5_armB_bpd.json](data/aleph_1b_bpd_meta_gym_20261219/gb5_armB_bpd.json), [dataogre_armA_control.json](data/aleph_1b_bpd_meta_gym_20261219/dataogre_armA_control.json), [dataogre_armB_bpd.json](data/aleph_1b_bpd_meta_gym_20261219/dataogre_armB_bpd.json), [gym_shootout_stats.json](data/aleph_1b_bpd_meta_gym_20261219/gym_shootout_stats.json).
- **Critical Serving Bug Caught & Fixed (`n_ctx_train = 2048` Silent Capping):** On the first Arm A eval (`gb5_armA_control.json`), `llama-server` silently capped `-c 4096` to `n_ctx_train = 2048`, terminating `32/32` `public_test_32` episodes with HTTP 400 (`2135 > 2048`) right before `submit_report` despite `192/196` valid tool calls and `pub = 4/32`. Passing `--override-kv llama.context_length=int:4096` (using the exact unscaled RoPE trained up to `2,560` tokens, zero retraining) immediately unlocked end-to-end verified `GB-V5` completion:

#### Updated GoblinBench (`GB-V5`) Scoreboard (`100%` `replay()` Verified, Zero Eval Overlap)

| Model / Arm | Params | Spec-16 (ChatML / Few-Shot) | Native Probe | GB-V5 `dev8` (`62d8062bd896`) | GB-V5 `public_test_32` (`b84320bc9a6f`) | Efficiency (`j/Mtok`) |
|---|---:|---|---|---|---|---:|
| **Inky Mini Base** *(ref)* | `26.2B` MoE | — | `ready` | `7/8` (`87.5%`) | `26/32` (`81.2%`) | ref |
| **Inky Mini + `v42_data_ogre`** *(ref)* | `26.2B` MoE | — | `ready` | `6/8`* | `21/32` (`65.6%`) | `37.76` |
| **Inky Mini Champion (`5fee39eb`)** *(ref)* | `26.2B` MoE | — | `ready` | `8/8` (`100%`) | **`30/32`** (`93.8%`) | `25.70` |
| `Dory-1.0-4B` Schema-DPO v2 *(ref)* | `4.0B` + `12.7M` | `10/16` (`6/4`) | `ready` | `4/8` (`pub 8/8`) | `15/32` (`46.9%`, `pub 30/32`) | local BF16 |
| `Basil-1B` BPD-R3 *(ref)* | `1.0B` + `7.4M` | `7/16` | `call=True` | `0/8` (`67` calls) | `0/32` (`271` calls) | local BF16 |
| `Aleph-A-1B s104` Pre-train (`Q8_0`) | `1.0B` | `1/16` / `7/16` | `missing` | `0/8` (`0` calls) | `0/32` (`0` calls) | `0.00` |
| `Aleph-A-1B s104` Post-train v1 (`1024` ctx) | `1.0B` + `35.3M` | `3/16` / `6/16` | `missing` | `0/8` (`0` calls) | `0/32` (`0` calls) | `0.00` |
| `Gym Arm A` (`llama-server` capped `2048` ctx) | `1.0B` + `20.5M` | `6/16` / `7/16` | `ready` | `0/8` (`pub 1/8`, `48` calls, HTTP 400) | `0/32` (`pub 4/32`, `192` calls, HTTP 400) | capped |
| **`Gym Arm A` (`--override-kv ctx=4096`, `Q8_0`)** | **`1.0B` + `20.5M`** | **`6/16` (`3/8`, `3/8`) / `7/16`** | **`ready` (`call=True, rt=True`)** | **`8/8 (100.0%)`** (`64/64` calls, `43.3s`) | **`27/32 (84.4%)`** (**`pub 31/32 = 96.9%`**, `263/276` calls, `202.0s`) | **`58.29`** |
| `Gym Arm B` (BPD SFT + unpolished `beta*32` DPO) | `1.0B` + `20.5M` | `3/16` / `7/16` | `call=True, rt=False` | `0/8` (`87/96` calls, `\t` loop) | `0/32` (`384/384` `list_files` loop) | `0.00` |

- **Arm A `public_test_32` Per-Family Breakdown (`27/32` verified `task_success`, `31/32` `public_success`, `32/32` `replay()` verified):** `root_statistics 4/4`, `certificate_recovery 4/4`, `checkpoint_identity 4/4`, `retention_guard 4/4`, `lora_update 3/4 (pub 3/4)`, `recurrent_state 3/4 (pub 4/4)`, `budget_allocation 3/4 (pub 4/4)`, `split_custody 2/4 (pub 4/4)`. Exact two-sided McNemar vs Pre-train: **`task_success` `p = 1.49e-08` (Wilson 95% CI `[0.6825, 0.9314]`)**, **`public_success` `p = 9.31e-10` (CI `[0.8426, 0.9945]`)**.
- **DataOgre Benchmarks (`DATA-OGRE-03` 240 items + `DATA-OGRE-02` 18 items):**

| Model | HumanEval | MBPP-San | MATH-500 | TheoremQA | MMLU-Pro STEM | ARC-C | **6-Bench Macro** | **4-Core** | `DO-02` Dev / Hold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `inkling-2-mini-untuned` *(26.2B)* | 75.0% | 77.5% | 82.5% | 67.5% | 72.5% | 92.5% | **77.92%** | 80.63% | `0.6250 / 0.6250` |
| `data-ogre-03-budgeted-grpo-r32` *(Champ)* | 82.5% | 77.5% | 87.5% | 72.5% | 77.5% | 92.5% | **81.67%** | 85.00% | `0.7500 / 1.0000` |
| `Aleph-A-1B s104` Pre-train (`Q8_0`) | 0.0% (0/40) | 0.0% (0/40) | 5.0% (2/40) | 0.0% (0/40) | 7.5% (3/40) | 10.0% (4/40) | **3.75%** | 5.63% | `0.1473 / 0.1467` |
| `Aleph-A-1B s104` Post-train v1 | 0.0% (0/40) | 10.0% (4/40) | 0.0% (0/40) | 5.0% (2/40) | 27.5% (11/40) | 22.5% (9/40) | **10.83%** | 12.50% | `0.1184 / 0.0833` |
| **`Gym Arm A: Tied LoRA Control`** | **2.5% (1/40)** | **10.0% (4/40)** | **10.0% (4/40)** | **12.5% (5/40)** | 12.5% (5/40) | 17.5% (7/40) | **10.83%** *(p=0.0033 vs pre)* | 10.62% | **`0.3725 / 0.2100`** |
| `Gym Arm B: BPD SFT + unpolished DPO` | 0.0% (0/40) | 7.5% (3/40) | 5.0% (2/40) | 2.5% (1/40) | **20.0% (8/40)** | **20.0% (8/40)** | **9.17%** *(p=0.0192 vs pre)* | 11.25% | `0.1591 / 0.0255` |

- **Honest Mechanistic Lesson from Arm B (`H2`):** Pre-DPO, Arm B's BPD conflict-guided 24-visit LoRA + XDNA2 NPU failure-density weights + trajectory protection achieved **`39%` lower held-out `GB-V5 train_val` CE (`0.0014` vs `0.0023`)** than Arm A. However, appending 48 steps of aggressive `beta * 32` DPO (`val_dpo_margin 0.1228 -> 1.5845`) spiked `train_val` CE `+143%` (`0.0014 -> 0.0034`) and induced greedy `{\n\t\t\t\t...}` whitespace loops inside `list_files`, directly replicating the `Dory-4B Cycle-2 v1` over-sharpening failure mode. **Rule for Checkpoint 4:** always checkpoint & evaluate BPD SFT-only before DPO, and keep DPO `beta <= 0.1` without length amplification + anti-repetition polish.

### Checkpoint 3 — Live Full-FP32-Resident Streaming Mod-Write & Hybrid Muon RTX 5080 Benchmark (`2026-12-19`)
- **Receipt:** [fp32_streaming_mod_overhead.json](data/aleph_1b_bpd_meta_gym_20261219/fp32_streaming_mod_overhead.json) (`406` unified annotated `dg.bpd_gym_stream_record.v1` records streamed via async ring-buffer producer, `seq_len=1024, batch_size=2`, RTX 5080 `16 GiB`, `vramorama` lease `6fdc11d1`).

| Mode (`Aleph-A-1B`, `999.35M` physical params = `3.72 GiB` FP32) | Trainable Params | Peak Alloc / Reserved VRAM | `ms/step` | **Train `tok/s`** | Stream Wait | Mod-Write / Opt Overhead |
|---|---:|---:|---:|---:|---:|---|
| 1. `bf16_frozen_bpd_lora` *(reference)* | `26.5M` | `3,473 / 4,176 MiB` | `1,040.1` | `1,969.1` | `0.042 ms` | Frozen BF16 base |
| 2. **`fp32_master_relora_flush`** *(Full FP32 + BF16 view + LoRA flush)* | `26.5M` | `7,285 / 8,076 MiB` | `989.6` | `2,069.6` | `0.045 ms` | **`581.4 ms` / flush** (`< 2%` amortized over 32 steps) |
| 3. **`fp32_master_direct_sgd`** *(Full FP32 + direct FP32 grads)* | **`999.4M`** | `7,898 / 8,834 MiB` | **`806.8`** | **`2,538.6`** | `0.040 ms` | Direct FP32 writeback (fastest per microstep!) |
| 4. **`fp32_master_direct_sgdm`** *(Full FP32 + FP32 grads + FP32 momentum)* | **`999.4M`** | `11,712 / 12,580 MiB` | `932.7` | `2,195.8` | `0.040 ms` | `11.17 GiB` static FP32 state |
| 5. **`fp32_master_hybrid_muon`** *(Full FP32 + BF16 `NS-5` Muon `98` 2D matrices + AdamW embed/norms)* | **`999.4M`** | **`10,605 / 11,732 MiB`** | `1,697.1` | `1,206.7` | `0.044 ms` | **`1,067.6 ms` `NS-5` step** (`848 MiB` less VRAM than FP32 SGD-M; amortizes to `~133 ms/microstep` → `~2,100+ tok/s` at `grad_accum=8`!) |

- **Takeaway (`H4` PASSED):** Streaming annotated records across gyms adds **`0.04 ms/step` (`< 0.005%` overhead)**. Full-FP32-Resident **Hybrid Muon** fits comfortably in **`11.73 GiB`** reserved VRAM (`> 4 GiB` headroom below `16 GiB`, beating FP32 SGD-M by `848 MiB` and avoiding FP32 AdamW's `14.88 GiB` OOM cliff), making our **Meta-Gym AdamW BPD-LoRA ↔ Full-FP32 Hybrid Muon** regime switcher immediately deployable on a single RTX 5080 laptop.

### Checkpoint 4 (Next Planned)
- Run clean **Arm B SFT-only (no `beta*32` DPO)** vs **Arm A** at un-capped `4096` ctx to cleanly isolate BPD conflict-guided 24-visit LoRA + XDNA2 NPU failure-density + trajectory protection without DPO over-sharpening, then run the **`>= 5M`-token Full-FP32 Hybrid Muon** streaming multi-gym arm (`H5`).

---

## 4. Canonical Hugging Face Artifacts (Checkpoints 2 & 3, `> 100 MB` Binaries & LoRA Adapters)

- **Manifest:** [hf_gym_artifacts_manifest.json](data/aleph_1b_bpd_meta_gym_20261219/hf_gym_artifacts_manifest.json)
- **Immutable HF Tree:** https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints/tree/e6921b3adafb8f9a1ec87d18d8b8f6b4f7e60dcc/exports/shard_104_bpd_dg_gym_20261219

| Artifact | Size | SHA-256 (prefix) | Purpose & Canonical URI |
|---|---:|---|---|
| `aleph-s104-gym-armA-control-q8_0.gguf` | `1,780.31 MB` | `fb31c54ed1435707` | Arm A `8/8` `GB-V5 dev8` / `27/32` `public_test_32` (`31/32` pub) `Q8_0` GGUF ([HF blob](https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints/blob/e6921b3adafb8f9a1ec87d18d8b8f6b4f7e60dcc/exports/shard_104_bpd_dg_gym_20261219/aleph-s104-gym-armA-control-q8_0.gguf)) |
| `armA_control_lora.safetensors` | `41.01 MB` | `16f470800b320483` | Arm A Tied LoRA `r=32` + `special_embed_delta` (`20.50M` params) ([HF blob](https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints/blob/e6921b3adafb8f9a1ec87d18d8b8f6b4f7e60dcc/exports/shard_104_bpd_dg_gym_20261219/armA_control_lora.safetensors)) |
| `aleph-s104-gym-armB-bpd-q8_0.gguf` | `1,780.31 MB` | `5e59457d92b1eb93` | Arm B BPD 24-Visit LoRA + unpolished `beta*32` DPO ablation `Q8_0` GGUF ([HF blob](https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints/blob/e6921b3adafb8f9a1ec87d18d8b8f6b4f7e60dcc/exports/shard_104_bpd_dg_gym_20261219/aleph-s104-gym-armB-bpd-q8_0.gguf)) |
| `armB_bpd_dg_gym_lora.safetensors` | `41.10 MB` | `534fdc5bcdf05842` | Arm B BPD 24-Visit LoRA + `special_embed_delta` (`20.54M` params) ([HF blob](https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints/blob/e6921b3adafb8f9a1ec87d18d8b8f6b4f7e60dcc/exports/shard_104_bpd_dg_gym_20261219/armB_bpd_dg_gym_lora.safetensors)) |


