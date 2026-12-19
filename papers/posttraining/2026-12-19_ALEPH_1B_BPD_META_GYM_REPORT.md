# `2026-12-19` Living Report & Hypothesis Ledger: `Aleph-A-1B` (`shard_104`) BPD + DataGoblin Meta-Gym (Streaming FP32 Weights & AdamW ↔ Hybrid Muon Regime Switching)

> **Date Started:** `2026-12-19` (`UTC+8`) · **Status:** Living Checkpoint Report (`Checkpoint 1` committed prior to Stage 4 Arm A vs Arm B evaluation outcomes).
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
| **H1** | **Head+Tail `<tools>` Preservation (`max_len=2560`) + Sparse `special_embed_delta`** unlocks valid `<tool_call>` XML emission on `GB-V5` (curing v1's `0` valid calls caused by `max_len=1024` left-truncating `<tools>`). | `valid_tool_calls_total > 0` on `dev8` and `public_test_32` (`replay = 32/32`) and `GB-V5 train_val` CE `< 0.10`. | **Partial Support** (`train_val` CE dropped `0.5671 -> 0.0178` in Epoch 1; live `dev8`/`pub32` pending Checkpoint 2) |
| **H2** | **BPD + DataGoblin GPU Gym (Arm B) beats Parameter-Matched Tied LoRA Control (Arm A)** at matched `20.50M` vs `20.46M` params (`1.0019×`) and identical `max_len=2560` corpus. | Arm B > Arm A on `GB-V5` (`public_test_32` verified `task_success` / `public_success` / valid calls) AND higher `DATA-OGRE-03` / `DATA-OGRE-02` retention (reported with exact two-sided McNemar `p` & Wilson 95% CIs). | **In Flight** (`Checkpoint 2` running on RTX 5080) |
| **H3** | **Verified XDNA2 NPU Full-CoT STaR (`Nanbeige l=2`, `0 MiB` VRAM)** cures v1's `MATH-500` short-anchor collapse (`5.0% -> 0.0%`, `mean_tok = 8.9`). | Restores CoT generation (`mean_tok > 40` on `MATH-500`) and lifts `MATH-500` + `MBPP-Sanitized` above Post-train v1 (`0/40`, `4/40`). | **In Flight** (`23` verified NPU traces harvested: `6/16` MATH + `8/16` MBPP; eval pending Checkpoint 2) |
| **H4** | **Full-FP32-Resident Streaming Mod-Write Feasibility on `16 GiB` RTX 5080:** streaming `dg.bpd_gym_stream_record.v1` adds `< 1 ms/step` wait, while `FP32+ReLoRA Flush` and `FP32+Hybrid Muon` fit cleanly inside `16 GiB` at `seq=1024, bs=2` with low write-mod tax. | Direct RTX 5080 measurement of all 5 modes (`bf16_frozen_bpd_lora`, `fp32_master_relora_flush`, `fp32_master_direct_sgd`, `fp32_master_direct_sgdm`, `fp32_master_hybrid_muon`) verifying `< 14.5 GiB` peak reserved VRAM and exact `ms/step` / `tok/s` / `flush_ms` / `muon_opt_step_ms`. | **Pending** (`Checkpoint 3`, script compiled & queued next) |
| **H5** | **Regime-Switched Optimizer Advantage (AdamW BPD-LoRA at `< 2M` tok vs Full-FP32 Hybrid Muon at `>= 5M` tok):** Hybrid Muon beats AdamW at multi-million-token streaming SFT while AdamW BPD-LoRA beats Hybrid Muon on small `< 1M` tok tool/DPO slices. | Paired equal-token SFT comparison at small (`~0.7M` tok) vs scaled (`>= 5M` tok) regimes on held-out `train_val`, `GB-V5`, and `DATA-OGRE-03`. | **Planned** (`Checkpoint 4`, after Checkpoint 3 establishes FP32 Hybrid Muon step cost & VRAM headroom) |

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

### Checkpoint 1 — Live `Aleph-A-1B` BPD Recurrent Conflict Atlas & XDNA2 NPU Priors (`2026-12-19`, this commit)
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
- **Early Training Signal (`task-745` in progress on RTX 5080):**
  - Arm A (`control_tied_sft`) completed training and exported `aleph-s104-gym-armA-control-q8_0.gguf` (`1,696.1 MiB`).
  - Arm B (`bpd_dg_gym`) completed Epoch 1/3 with held-out **`GB-V5 train_val` CE dropping `0.5671 -> 0.0178` (`31.8×` reduction)** under `max_len=2560` head+tail `<tools>` preservation.

### Checkpoint 2 — Parameter-Matched Arm A vs Arm B Shootout (`Pending — In Flight`)
- Will record full Arm A vs Arm B training telemetry (`val_ce`, `dpo_margin`, `cos(1,2)`), full `GB-V5` (`Specialist-16`, `Native Probe`, `dev8`, `public_test_32` `32/32` replay), full `DATA-OGRE-03` (240) + `DATA-OGRE-02` (18), exact two-sided McNemar `p`-values + Wilson 95% CIs, and canonical HF GGUF URIs.

### Checkpoint 3 — Live Full-FP32-Resident Streaming Mod-Write & Hybrid Muon Benchmark (`Pending — Queued Next`)
- Will record exact RTX 5080 `MiB` VRAM, `ms/step`, `tok/s`, `stream_wait_ms`, `flush_write_mod_ms`, and `muon_opt_step_ms` across all 5 modes (`bf16_frozen_bpd_lora`, `fp32_master_relora_flush`, `fp32_master_direct_sgd`, `fp32_master_direct_sgdm`, `fp32_master_hybrid_muon`) streaming live `dg.bpd_gym_stream_record.v1` records.
