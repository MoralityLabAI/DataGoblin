# Aleph-A-1B (`shard_104`, `11.309B`) Local GPU GGUF Evaluation & Co-Resident NPU+GPU Post-Training Trial

> **Checkpoint:** `AlephFunk/aleph-10b-stage-100m-checkpoints` @ `1457d4357e1d6ec2d2b335694c34abe9abbb5eff` (`runs/dg_cuda_overnight_01_prime_v012/shard_104/v2_step_43144_dea91a630487`, step `43,144`, `11,309,384,704` pos, manifest SHA-256 `eed8151422bf832d212992d7b2b9aefe9119fe29ae212f49a24f2315f3296981`).
> **Hardware:** NVIDIA RTX 5080 Laptop GPU (`16 GiB`, strictly `vramorama`-scheduled) + AMD Ryzen AI XDNA2 NPU (`aie2p`, `0 MiB` GPU VRAM, Dexy's NPU Runners).
> **Paid API Spend:** `$0.00` · **Strict Custody:** Zero overlap between post-training sources and `GB-V5` `dev8`/`public_test_32`, `DATA-OGRE-03` 240 eval items, or `DATA-OGRE-02` 6 sealed holdout items.

## 1. GGUF Unroll (`14 -> 24` Llama), Exact Parity & RTX 5080 Throughput

- **Unrolling:** `14` physical blocks (`999,352,320` unique params) unrolled via schedule `[0, 1..10, 1..10, 11, 12, 13]` into `24`-layer `LlamaForCausalLM` (`1,673,627,648` unrolled params; shell blocks `{0, 11, 12, 13}` FFN `8192 -> 8960` zero-padded; Q/K interleaved RoPE inverted to HF half-split so `convert_hf_to_gguf.py` restores exact interleaved ggml RoPE; `rms_norm_eps = 1.1920928955078125e-07`; tokenizer SHA-256 `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`).
- **Native PyTorch BF16 vs Unrolled HF `LlamaForCausalLM` BF16 Parity:** `cos = 0.999860`, `mean_abs = 0.0322`, exact `5/5` last-token top-5 ID match `[1792, 2028, 933, 365, 216]`.

| GGUF Quant | Size (GiB) | Tokenizer Exact | Top-1 Match Native | Top-5 Overlap | RTX 5080 `pp512` (tok/s) | RTX 5080 `tg128` (tok/s) |
|---|---:|---|---|---:|---:|---:|
| `BF16` | 3.119 | `True` | `True` | `5/5` | **2786.99** | **93.08** |
| `Q8_0` | 1.658 | `True` | `True` | `5/5` | **11730.16** | **152.75** |
| `Q4_K_M` | 0.959 | `True` | `True` | `5/5` | **11113.82** | **186.83** |

- **AMD Ryzen AI XDNA2 NPU Native Looped Runner (`AlephNPURunner`, `Q4_1`/`Q8_0`, `0 MiB` GPU VRAM):** `logit_cosine_npu_vs_cpu_q4_1 = 0.999905`, `top1_match = True` (`' Paris'`), `rss = 1.72 GB`, `B=1` speed = `2.11 tok/s` (`58.44x` vs CPU); exact left-padded masked batching (`B=8..40`, `B=2 vs B=1 cos = 1.0000`) lifts NPU throughput to `~8.5–15.5 agg tok/s`.

## 2. Updated GoblinBench (`GB-V5`) vs Inky Mini / Data Ogre / Dory-4B / Basil-1B

| Model / Arm | Params (Active) | Spec-16 (Chat / Few-Shot) | Native Probe | GB-V5 `dev8` (Native / Bridge) | GB-V5 `public_test_32` (task / pub) | Notes |
|---|---:|---|---|---|---|---|
| **Inky Mini Base** *(GB-V5-03 ref)* | `26.2B` MoE | — | `ready` | `7/8` (87.5%) / `5/8` | `26/32` (81.2%) | Free Tinker ref |
| **Inky Mini + `v42_data_ogre`** *(ref)* | `26.2B` MoE | — | `ready` | `6/8`* | `21/32` (65.6%) | `37.76` j/Mtok |
| **Inky Mini Champion (`5fee39eb`)** *(ref)* | `26.2B` MoE | — | `ready` | `8/8` (100%) | **`30/32`** (93.8%) | `8/8` Live Goose |
| `Dory-1.0-4B` Base BF16 *(C1 ref)* | `4.0B` looped | `8/16` (`5/3`) | `ready` | `0/8` (pub `3/8`) | `0/32` (pub `14/32`) | RTX 5080 BF16 |
| `Dory-1.0-4B` Schema-DPO v2 *(C2 ref)* | `4.0B` + `12.7M` | `10/16` (`6/4`) | `ready` | `4/8` (pub `8/8`) | **`15/32`** (pub `30/32`) | RTX 5080 BF16 |
| `Basil-1B` Base / BPD-R3 *(ref)* | `1.0B` + `7.4M` | `1/16` -> `7/16` | `call=True` (R3) | `0/8` (`67` calls R3) | `0/32` (`271` calls R3) | DuoDiT diffusion |
| **`Aleph-A-1B s104 Pre-train (XDNA2 NPU Q4_1)`** | `1.0B` looped (`R=2`) | `1/16` (`0/8`, `1/8`) / `5/16` | `native_tool_call_missing` | `0/8` (pub `0/8`, 0 calls) / `0/8` (0 calls) | `0/32` (pub `0/32`, 0 valid calls) | `10.65` tok/s XDNA2 NPU (0 MiB VRAM) |
| **`Aleph-A-1B s104 Pre-train (Q8_0 GGUF)`** | `1.0B` (`1.67B` unrolled) | `1/16` (`0/8`, `1/8`) / `7/16` | `native_tool_call_missing` | `0/8` (pub `0/8`, 0 calls) / `0/8` (0 calls) | `0/32` (pub `0/32`, 0 valid calls) | `165.36` tok/s GPU GGUF |
| **`Aleph-A-1B s104 Post-train v1 (Q8_0 GGUF)`** | `1.0B` + `35.5M` LoRA | `3/16` (`1/8`, `2/8`) / `6/16` | `native_tool_call_missing` | `0/8` (pub `0/8`, 0 calls) / `0/8` (0 calls) | `0/32` (pub `0/32`, 0 valid calls) | `100.58` tok/s GPU GGUF |

## 3. DataOgre Benchmarks (Inky Mini Adapters vs `Aleph-A-1B shard_104` GPU GGUF)

### 3.1 `DATA-OGRE-03` 6-Benchmark Non-Homebrew Public Suite (`n=40` × 6 = 240 items, seed `20261217`)

| Model | HumanEval | MBPP-San | MATH-500 | TheoremQA | MMLU-Pro STEM | ARC-C | **6-Bench Macro** | **4-Core Macro** | Speed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `inkling-2-mini-untuned` *(26.2B MoE)* | 75.0% (30/40) | 77.5% (31/40) | 82.5% (33/40) | 67.5% (27/40) | 72.5% (29/40) | 92.5% (37/40) | **77.92%** | 80.63% | Tinker |
| `data-ogre-01-response` | 80.0% (32/40) | 75.0% (30/40) | 80.0% (32/40) | 67.5% (27/40) | 80.0% (32/40) | 90.0% (36/40) | **78.75%** | 82.50% | Tinker |
| `data-ogre-02-r8-sft` | 75.0% (30/40) | 65.0% (26/40) | 57.5% (23/40) | 35.0% (14/40) | 75.0% (30/40) | 95.0% (38/40) | **67.08%** | 75.62% | Tinker |
| `capspike05-specialist` | 82.5% (33/40) | 80.0% (32/40) | 90.0% (36/40) | 77.5% (31/40) | 80.0% (32/40) | 92.5% (37/40) | **83.75%** | 86.25% | Tinker |
| `data-ogre-03-grpo-pure-r32` | 87.5% (35/40) | 77.5% (31/40) | 87.5% (35/40) | 70.0% (28/40) | 82.5% (33/40) | 92.5% (37/40) | **82.92%** | 87.50% | Tinker |
| `data-ogre-03-budgeted-grpo-r32` *(Champ)* | 82.5% (33/40) | 77.5% (31/40) | 87.5% (35/40) | 72.5% (29/40) | 77.5% (31/40) | 92.5% (37/40) | **81.67%** | 85.00% | Tinker |
| **`Aleph-A-1B s104 Pre-train (XDNA2 NPU Q4_1)`** | — | — | 0.0% (0/40) | 0.0% (0/40) | 10.0% (4/40) | 5.0% (2/40) | *(yielded 4/6)* | — | `4.7–11.1` agg tok/s NPU |
| **`Aleph-A-1B s104 Pre-train (Q8_0 GGUF)`** | 0.0% (0/40) | 0.0% (0/40) | 5.0% (2/40) | 0.0% (0/40) | 7.5% (3/40) | 10.0% (4/40) | **3.75%** | 5.63% | `206.8` agg tok/s |
| **`Aleph-A-1B s104 Post-train v1 (Q8_0 GGUF)`** | 0.0% (0/40) | 10.0% (4/40) | 0.0% (0/40) | 5.0% (2/40) | 27.5% (11/40) | 22.5% (9/40) | **10.83%** | 12.50% | `364.0` agg tok/s |

- **Pre-train Base-Completion Diagnostic on RTX 5080 (`Q8_0` GGUF, separate from zero-shot chat table):** HumanEval raw completion = `0/40 (0.0%)`, ARC-Challenge 3-shot completion = `13/40 (32.5%)`.

### 3.2 `DATA-OGRE-02` Research-Chat Replay Bench (`data-ogre-bench-v1`, 12 Dev + 6 Sealed Holdout)

| Model | Dev A | Dev B | Dev C | **Dev Comp** | Hold A | Hold B | Hold C | **Hold Comp** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `inkling-2-mini-untuned` | 0.500 (2/4) | 0.750 | 0.750 | **0.6250** | 0.500 (1/2) | 0.500 | 1.000 | **0.6250** |
| `data-ogre-02-r32-sft-grpo` | 0.750 (3/4) | 1.000 | 1.000 | **0.8750** | 1.000 (2/2) | 1.000 | 1.000 | **1.0000** |
| `data-ogre-03-budgeted-grpo-r32` | 0.500 (2/4) | — | — | **0.7500** | 1.000 (2/2) | — | — | **1.0000** |
| **`Aleph-A-1B s104 Pre-train (XDNA2 NPU Q4_1)`** | — | — | — | **0.1281** *(8.55 tok/s)* | — | — | — | **0.1771** |
| **`Aleph-A-1B s104 Pre-train (Q8_0 GGUF)`** | 0.000 (0/4) | 0.589 | 0.000 | **0.1473** | 0.000 (0/2) | 0.587 | 0.000 | **0.1467** |
| **`Aleph-A-1B s104 Post-train v1 (Q8_0 GGUF)`** | 0.000 (0/4) | 0.000 | 0.474 | **0.1184** | 0.000 (0/2) | 0.333 | 0.000 | **0.0833** |

## 4. Simultaneous AMD XDNA2 NPU + NVIDIA RTX 5080 GPU Post-Training Throughput Trial

### 4.1 Solo GPU `Aleph-A-1B` Post-Training Sweep (RTX 5080 16GB BF16)

| Config | Mode | Trainable Params | Seq × BS | Grad Ckpt | ms/step | **Train tok/s** | Peak VRAM (MiB) |
|---|---|---:|---|---|---:|---:|---:|
| `lora_r16_shared_s512_b4` | LoRA r=16 (14-shared) | `10,264,576` | `512×4` | `True` | 618.3 | **3312.4** | 4020.0 |
| `lora_r32_decoupled_s512_b4` | LoRA r=32 (24-visit) | `35,323,904` | `512×4` | `True` | 573.0 | **3574.2** | 4252.0 |
| `lora_r32_decoupled_s1024_b2` | LoRA r=32 (24-visit) | `35,323,904` | `1024×2` | `True` | 598.6 | **3421.6** | 4252.0 |
| `lora_r32_decoupled_s1024_b4` | LoRA r=32 (24-visit) | `35,323,904` | `1024×4` | `True` | 1194.8 | **3428.1** | 6186.0 |
| `lora_r32_decoupled_s1024_b2_nockpt` | LoRA r=32 (24-visit) | `35,323,904` | `1024×2` | `False` | 437.7 | **4679.4** | 9418.0 |
| `lora_r32_decoupled_s2048_b1` | LoRA r=32 (24-visit) | `35,323,904` | `2048×1` | `True` | 644.9 | **3175.9** | 4252.0 |
| `full_bf16_sgd_s512_b2` | Full BF16 SGD | `999,352,320` | `512×2` | `True` | 375.3 | **2728.7** | 6456.0 |

### 4.2 Solo NPU vs Simultaneous Co-Resident NPU Teacher + GPU Training

- **Solo NPU High-Batch (`Nanbeige 4.2-3B`, `B=64`, `0 MiB` GPU VRAM, measured even under 96% GPU load):** `l=1`: **`75.1 tok/s`**, `l=2`: **`40.7 tok/s`**.
- **Solo NPU Matched Baseline (`Nanbeige 4.2-3B`, `B=16`, `0 MiB` GPU VRAM, `0%` GPU util):** `l=1`: **`104.2 tok/s`** (`l=2`: **`56.5 tok/s`**).
- **Simultaneous Co-Resident (`lora_r32_decoupled_s1024_b2_nockpt` on RTX 5080 + `Nanbeige 4.2-3B l=1 B=16` on XDNA2 NPU):**
  - GPU Training: **`4746.2 tok/s`** (**`101.43%`** of solo GPU, peak VRAM `9418.0 MiB`)
  - NPU Rollouts: **`100.8 tok/s`** (**`96.74%`** of solo NPU, `0 MiB` discrete GPU VRAM)
  - Combined System Throughput: **`4847.0 tok/s`**

## 5. Bounded NPU+GPU Dyadic Post-Training Pilot (`Aleph-A-1B s104` -> `Post-train v1`)

- **Adapter:** Visit-Decoupled LoRA (`rank=32`, `alpha=64`, `24` logical visits) + sparse trainable `special_embed_delta` (`[16, 2048]`, `32,768` params, `4x` LR, `0` weight decay) = `35,323,904` trainable params (`70.67 MB` safetensors), merged zero-overhead into 24-layer `LlamaForCausalLM` -> `Q8_0` GGUF (`1780.3 MB`).
- **Strict Disjoint Custody (`overlap_count = 0` across `40` GB-V5 eval roots and `240` DataOgre eval items):** `340` examples across `{'gb5_train48_native_tools': 140, 'npu_nanbeige_verified_star': 9, 'disjoint_format_anchors': 56, 'data_ogre_02_repaired_sft': 92, 'aleph_dyadic_posttrain_v1': 43}`.
- **Training Telemetry:** `114` optimizer steps (`3` epochs, `680,128` tokens) in `220.2s` at **`3088.6 tok/s`** (`peak VRAM = 4312.0 MiB`); held-out `train_val` assistant CE loss dropped **`2.3937 -> 0.833`** (`-1.5607` nats).
- **Special-Token Collapse Repair:** Pretraining left `<|im_start|>` (`id=1`) and `<|im_end|>` (`id=2`) nearly collinear (`cos = 0.998709`), causing `100%` of raw zero-shot ChatML evals to run to `max_tokens=512` without stopping. Sparse `special_embed_delta` separated them to `cos = 0.949185`, restoring clean `<|im_end|>` termination (`MMLU-Pro-STEM`/`ARC-C` `mean_tok = 4.0`, `2.89x` `DATA-OGRE-03` macro jump `3.75% -> 10.83%`, full 240+18 eval suite wall time cut `594.2s -> 67.7s`).

### 5.1 Mechanistic Diagnostics & Prescriptions for Overnight Gym v2

1. **Co-Resident NPU+GPU Scaling Validated:** Running `Nanbeige 4.2-3B` (`l=1, B=16`, `0 MiB` GPU VRAM) on AMD XDNA2 NPU simultaneously with `Aleph-A-1B` `r=32` visit-decoupled LoRA training (`s1024x2`, no grad ckpt) on RTX 5080 achieved **`4,746.2 tok/s` GPU (`101.43%` retention) + `100.8 tok/s` NPU (`96.74%` retention) = `4,847.0 tok/s` combined** (`< 3.3%` cross-device interference). At this rate, a `10M`-token overnight post-training run takes **~35 minutes** on one laptop while the XDNA2 NPU continuously generates `~360k` verified teacher tokens/hour at zero VRAM cost.
2. **Why `GB-V5` emitted bare JSON arguments instead of `<tool_call>` XML:** Inspection of post-train `dev8_native` transcripts showed valid JSON payloads (`{"path": "README.md", ...}`) with clean `<|im_end|>` stopping (`1.68s` for all 8 episodes), but missing the outer `<tool_call>{"name": ..., "arguments": ...}</tool_call>` wrapper because `max_len=1024` left-truncated the `<tools>` system header on `gb5_train48` multi-turn examples. **Fix for v2:** train at `max_len=2048` (verified at `3,175.9 tok/s` and only `4,252 MiB` VRAM in Section 4.1) and never truncate the `<tools>` system block.
3. **Why `MATH-500` dropped `5.0% -> 0.0%` (`mean_tok = 8.9`):** The 24 short `\boxed{ans}` format anchors trained immediate one-shot answer emission without chain-of-thought reasoning. **Fix for v2:** drop answer-only math anchors and fill math supervision exclusively with verified full-CoT trajectories harvested on the XDNA2 NPU (`Nanbeige 4.2-3B`, `l=2`).

## 6. Canonical Artifacts & Hugging Face Manifest

- **Hugging Face Tree:** httpshard_104_gguf_and_posttrain_v1

| Artifact | Size (MB) | SHA-256 (prefix) | Canonical URI |
|---|---:|---|---|
| `aleph-a-1b-s104-q8_0.gguf` | 1780.3 | `9d0e9862d69ecddf` | httpaleph-a-1b-s104-q8_0.gguf |
| `aleph-a-1b-s104-q4_k_m.gguf` | 1029.5 | `30261de200dbd639` | httpaleph-a-1b-s104-q4_k_m.gguf |
| `aleph-a-1b-s104-posttrain-q8_0.gguf` | 1780.3 | `e9d7ca5745e839cb` | httpaleph-a-1b-s104-posttrain-q8_0.gguf |
| `aleph_s104_posttrain_v1_lora.safetensors` | 70.7 | `de6cecb0553a53f2` | httpaleph_s104_posttrain_v1_lora.safetensors |

