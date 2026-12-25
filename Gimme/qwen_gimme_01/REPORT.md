# QWEN-GIMME-01 — Nested-Recurrence `Qwen3.5-0.8B` Qualification & Colab TPU v5e-1 Preparation Report

- **Status:** `PREPARED_FOR_COLAB_TPU_V5E` (`paid_execution_authorized = false`; ready for Google Colab TPU v5e-1 launch upon Patrick's approval).
- **Primary Target:** **`Qwen/Qwen3.5-0.8B`** (`revision=2fc06364715b967f1860aea9cf38778875588b17`, 24 physical blocks) on **Google Colab TPU v5e-1** (`16 GB` HBM / `15.7 GiB` usable, `197 TFLOPS` BF16). *(The 32-block `Qwen/Qwen3.5-4B` `4b_32l` scale-up profile remains tested and supported in `schedules.py` and `run_experiment.py`.)*
- **Hypothesis Status:** Nested recurrence (`Q2`) is a **candidate hypothesis under test, not an established winner**. Negative and no-go results are predeclared first-class outcomes.
- **Scope Boundary:** Low-bit / ternary / 1-bit export is **strictly excluded** from this study and deferred to a separate, independently qualified experiment.
- **Work Directory:** `MoralityLabAI/DataGoblin/Gimme/qwen_gimme_01/` (one self-contained directory; zero dependencies outside this directory).

---

## 1. Cross-References & Lineage Pins

| Artifact | Repository / Source | Pinned Revision | Role in QWEN-GIMME-01 |
|---|---|---|---|
| **Bet LSA Proposal** | [`MoralityLabAI/DataGoblin/Bet/NESTED_LSA_BPD_TOURNAMENT.md`](https://github.com/MoralityLabAI/DataGoblin/blob/a0a78257d4ee41b3e0b8d55114c2f6358c2a6ae8/Bet/NESTED_LSA_BPD_TOURNAMENT.md) | `a0a78257d4ee41b3e0b8d55114c2f6358c2a6ae8` | Defines nested vs matched-flat LSA controls, no composite score, developmental/retention separation, and no single-seed extrapolation. |
| **BPD Mature-Model PR #438** | [`MoralityLabAI/BPD#438`](https://github.com/MoralityLabAI/BPD/pull/438) (`research/bpd_mature_prereg_01/PROTOCOL.md`) | `1967a174` | Defines read-only Floodgates/BPD observer invariants (`writes_enabled=false`, `in_decision_path=false`), benign executable verifiers, and Axis 5 non-compensatory safety/revocation vetoes. |
| **BPD-TGR-03** | `MoralityLabAI/BPD#438` (`tgr03_tight_bounds/REPORT_TGR03.md`) | `1967a174` | Establishes the exact applicability boundary (§4): non-associative BF16 kernels and softmax/RMSNorm curvature block verbatim exact rational neural certificates; visit-resolved contraction/expansion ratios are explicitly labeled **empirical diagnostics only**. |
| **Primary 0.8B Base Checkpoint** | [`Qwen/Qwen3.5-0.8B/config.json`](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/config.json) | `2fc06364715b967f1860aea9cf38778875588b17` | Unmodified text backbone (`752,393,024` unique text params, 24 hybrid decoder blocks, tied lexical weights, byte-identical `tokenizer.json` to 4B). |
| **Pre-Tokenized 10M Data Pack** | [`AlephFunk/qwen-gimme-01-data-v1`](https://huggingface.co/datasets/AlephFunk/qwen-gimme-01-data-v1/tree/86a405680410be88ec3a66478cec88a4b9de3c73) | `86a405680410be88ec3a66478cec88a4b9de3c73` | Public, unauthenticated-accessible (`HTTP 200`), SHA-256 verified `7.49 MB` tarball containing `10,000,384`-position SFT shard + open eval panels (`confirm_sealed` excluded). Bit-for-bit tokenizer compatible with `Qwen3.5-0.8B` (`tokenizer.json` `sha256: 5f9e4d49...`). |

---

## 2. `Qwen3.5-0.8B` Hybrid-Attention Architecture & Controls

### 2.1 Verified Model Geometry (`Qwen/Qwen3.5-0.8B@2fc06364`)

Verified directly against pinned `config.json` (`sha256: b90b86f3...`), `model.safetensors.index.json` (`sha256: d8a08838...`), `model.safetensors-00001-of-00001.safetensors` (`1,746,942,600` B, `sha256: 04b1c301...`), and `transformers 5.24.1` `Qwen3_5ForCausalLM`:

- **Backbone loaded:** `Qwen3_5ForCausalLM` loads ONLY `model.language_model.*` (`320` tensors: `284` BF16 + `36` FP32 `linear_attn.A_log` & `linear_attn.norm.weight`), ignores `model.visual.*` (`100,592,896` vision params) and `mtp.*` multi-token prediction weights, and ties `lm_head.weight` to `model.embed_tokens.weight`.
- **Exact text parameter breakdown (`752,393,024` unique parameters across all three arms):**
  - Tied lexical matrix (`248,320 × 1,024`): `254,279,680` params
  - Final zero-centered `Qwen3_5RMSNorm`: `1,024` params
  - `18` `linear_attention` blocks (`Qwen3_5GatedDeltaNet`, `conv_kernel=4`, `16` K-heads / `16` V-heads × `head_dim=128`, `mamba_ssm_dtype=float32`, SwiGLU `3,584`): `21,555,360` params/block (`387,996,480` total)
  - `6` `full_attention` blocks (`Qwen3_5Attention`, `8` Q-heads / `2` KV-heads × `head_dim=256`, `attn_output_gate=true`, QK-RMSNorm, `0.25` partial interleaved M-RoPE `theta=10M`, SwiGLU `3,584`): `18,352,640` params/block (`110,115,840` total)
- **Hybrid period alignment:** `layer_types` repeats `[linear, linear, linear, full]` 6 times (`full_attention_interval=4`). Every LSA stage boundary (`P4=[0..3]`, `A4=[4..7]`, `B4=[8..11]`, `M4=[12..15]`, `C8=[16..23]`) aligns cleanly on this 4-layer period, preserving the exact `3:1` linear-to-full ratio across all execution graphs.

### 2.2 Three Execution Graphs (Zero Extra Weights, `0.8b_24l`)

| Arm | LSA Word (`0.8b_24l`) | Depth `(d_in, d_out)` | Physical Blocks | Logical Visits | Linear / Full Visits | Unique Params | Activated Visit-Params | `M4` Exit Visits |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`Q0` (stock)** | `P4 A4 B4 M4 C8` | `(1, 1)` | 24 | **24** | `18 / 6` | `752,393,024` | `752,393,024` (`1.000×`) | `[15]` |
| **`Q1` (flat control)** | `P4 A4^4 B4^2 M4^2 C8` | `(2, 2)` | 24 | **44** | `33 / 11` | `752,393,024` | `1,167,486,624` (`1.552×`) | `[31, 35]` |
| **`Q2` (nested candidate)** | `P4 ((A4)^2 B4 M4)^2 C8` | `(2, 2)` | 24 | **44** | `33 / 11` | `752,393,024` | `1,167,486,624` (`1.552×`) | `[19, 35]` |

- At `(d_in=1, d_out=1)`, `Q0`, `Q1(1,1)`, and `Q2(1,1)` reduce identically to `[0, 1, ..., 23]` (`24` visits).
- At `(2, 2)`, `Q1` and `Q2` share identical physical blocks and exact per-block visit multiplicities (`P4:1×`, `A4:4×`, `B4:2×`, `M4:2×`, `C8:1×`); only execution order differs. See [`LSA_DIAGRAM.md`](LSA_DIAGRAM.md) and [`lsa_diagram.svg`](lsa_diagram.svg).

### 2.3 Colab TPU v5e-1 Native XLA Runtime Engineering

1. **Pure-MXU Nilpotent GatedDeltaNet (`xla_delta_rule.py`):** `flash-linear-attention` is CUDA/Triton-only and cannot run on TPU v5e. Stock `torch_chunk_gated_delta_rule` calls `torch.linalg.solve_triangular` on a `64×64` unit-lower-triangular matrix `I + L` where `L` is strictly lower triangular (`L^64 == 0`). `xla_chunk_gated_delta_rule` replaces `solve_triangular` with the exact 6-step algebraic nilpotent matrix-squaring identity `(I + L)^{-1} = (I - L)(I + L^2)(I + L^4)(I + L^8)(I + L^{16})(I + L^{32})` plus list+`torch.stack` chunk collection (zero in-place slice writes, zero CUDA/Triton, `< 3.2e-7` FP32 and `0.0` BF16 parity vs stock).
2. **XLA-Aware Activation Checkpointing (`recurrent_qwen.py`):** Wraps `layer._gradient_checkpointing_func` (using `torch_xla.utils.checkpoint.checkpoint` on XLA) inside `use_xla_delta_rule(...)` so **both** forward and backward recomputation stay identically on `xla_chunk_gated_delta_rule` (zero `CheckpointError` and zero backward `solve_triangular` fallback).
3. **Static-Shape Chunked Cross-Entropy (`xla_delta_rule.py`):** Chunks along the fixed sequence axis (`chunk_size=128`) without dynamic `tensor[mask]` indexing or `.item()` host syncs inside the XLA graph.
4. **Visit-Indexed Dynamic + Static XLA Hybrid Caches (`visit_cache.py`):** Allocates `44` independent visit slots (`33` `LinearAttentionLayer` + `11` `StaticKVVisitLayer` / `DynamicLayer`) bound to the schedule's SHA-256 `fingerprint`. `StaticVisitIndexedHybridCache` uses fixed `[B, 2, L_max, 256]` buffers + `index_copy_` + fixed additive causal masks for zero-recompilation autoregressive decode on TPU v5e. Passing a stock 24-slot `DynamicCache` to `Q1`/`Q2`, or reusing a `Q1` cache on `Q2`, raises `ValueError` fail-closed.
5. **XLA-Friendly `KahanBF16AdamW` (`tpu_backend.py`):** Stores BF16 weights + BF16 Kahan compensation residual + BF16 moments (`10 B/param` -> **`7.01 GiB` static HBM** vs `11.21 GiB` for FP32 AdamW), with persistent 0-D device tensors for `step` and `lr` so cosine LR schedules compile **once** in XLA instead of recompiling per step.

### 2.4 Explicitly Unsupported Modes (Documented & Guarded)

| Mode / Feature | Status | Enforcement |
|---|---|---|
| Multimodal inputs (`pixel_values`, `pixel_values_videos`, `image_grid_thw`, `video_grid_thw`, `mm_token_type_ids`) | **Unsupported** (text-only backbone) | Raises `NotImplementedError` in `RecurrentQwen35ForCausalLM.forward_hidden` |
| Multi-token prediction head (`mtp.*`) | **Excluded** | Ignored on load by `Qwen3_5ForCausalLM` |
| Stock 24-slot `DynamicCache` on `Q1`/`Q2` | **Unsupported** | Raises `ValueError` in `validate_cache_for_schedule` |
| Cross-schedule `VisitIndexedHybridCache` reuse | **Unsupported** | Raises `ValueError` on SHA-256 fingerprint mismatch |
| `use_cache=True` with gradient checkpointing in training | **Unsupported** | Raises `ValueError` in `forward_hidden` |
| Batched (`batch_size > 1`) `greedy_generate` | **Unsupported** | Raises `NotImplementedError` (exact `batch_size=1` deterministic evaluation) |
| Low-bit / ternary / 1-bit conversion | **Excluded** | Separate subsequent experiment |

### 2.5 Read-Only Visit-Resolved BPD Diagnostic (`bpd_observer.py`)

- Hard-coded read-only invariants: `writes_enabled=False`, `in_decision_path=False`, `steers_model=False`, `can_disable_bit_exact=True`.
- Records detached FP32 CPU statistics per visit (`||h_v||_2`, `||Δh_v||_2`, relative step ratio, repeated-physical-block cosine similarity, `M4` cycle cosines, and empirical expansion ratios).
- Passing `--disable-diagnostics` sets `bpd_observer=None` with **proven `0.0` bitwise max abs diff** in logits, loss, and backward gradients across all three arms.

---

## 3. Local Qualification Receipts & Bugs Caught Locally

> **Local Hardware Disclosure:** Local qualification executed cleanly on CPU (`0 MiB` GPU VRAM, leaving active `vramorama` leases on the host RTX 5080 untouched) across the primary 24-block fixture (`0.8b_24l`, `FP32` + `BF16` with `xla_delta_rule=True`), the secondary 32-block fixture (`4b_32l`, `FP32`), and real pretrained `Qwen/Qwen3.5-0.8B` (`2fc06364`). Live TPU v5e-1 throughput and HBM peak execute first in Colab Cell 4 (`G_INF`) and Cell 5 (short smoke) before any 10M SFT run.

### 3.1 Primary 24-Block + Secondary 32-Block Qualification (`receipts/local_qualification_receipt.json`)

| Check (`all_local_gates_passed = true`) | `0.8b_24l` FP32 (XLA rule) | `0.8b_24l` BF16 (XLA rule) | `4b_32l` FP32 (regression) |
|---|---|---|---|
| `(1,1)` stock equivalence `Q0 / Q1(1,1) / Q2(1,1)` logits & cached logits | **`0.0` / `0.0` / `0.0`** | **`0.0` / `0.0` / `0.0`** | **`0.0` / `0.0` / `0.0`** |
| `xla_chunk_gated_delta_rule` vs stock `solve_triangular` max diff | **`3.17e-07`** | **`0.0` (bitwise)** | **`3.73e-07`** |
| Dynamic `VisitIndexedHybridCache` prefill+decode max diff (`Q0 / Q1 / Q2`) | `3.58e-7 / 3.58e-7 / 3.58e-7` | `1.37e-2 / 1.07e-2 / 9.95e-3` | `4.92e-7 / 4.17e-7 / 3.87e-7` |
| Static XLA `StaticVisitIndexedHybridCache` max diff (`Q0 / Q1 / Q2`) | `2.98e-7 / 3.43e-7 / 3.05e-7` | `7.81e-3 / 7.32e-3 / 7.81e-3` | `3.58e-7 / 4.17e-7 / 3.28e-7` |
| Read-only BPD observer disable diff (forward AND checkpointed backward, all 3 arms) | **`0.0` (bitwise)** | **`0.0` (bitwise)** | **`0.0` (bitwise)** |
| Shared-weight `data_ptr()` & all physical blocks nonzero grad (`Q0/Q1/Q2`) | **`True` (24/24)** | **`True` (24/24)** | **`True` (32/32)** |
| Negative guards (reject stock `DynamicCache`, cross-arm cache, `pixel_values`) | **`True` (3/3)** | **`True` (3/3)** | **`True` (3/3)** |
| Export/load safetensors SHA-256 + reload logit parity + FP32 `inv_freq` | **`0.0` (bitwise)** | **`0.0` (bitwise)** | _(verified in 24L)_ |
| `KahanBF16AdamW` vs `FP32 AdamW` (400 steps @ `lr=2e-5`, naive BF16 shift=`0.0`) | `FP32=0.00808`, **`Kahan=0.00781`** (`diff=2.7e-4`) | — | — |

### 3.2 Real Pretrained `Qwen/Qwen3.5-0.8B` Verification (`receipts/qwen35_08b_proxy_measurements.json`)

- **Text-only parity (`Qwen3_5ForCausalLM` vs `Qwen3_5ForConditionalGeneration`):** `0.0` bitwise max abs diff in BOTH `FP32` and `BF16` (`tied_embed_lm_head=True`).
- **`(1,1)` equivalence (`Q0`, `Q1(1,1)`, `Q2(1,1)`):** `0.0` logits diff, `0.0` loss diff, `0.0` cached logits diff; `0.0` BPD observer disable diff across all arms.
- **Hybrid numerical behavior:** `36` of `320` language-model tensors (`linear_attn.A_log` & `linear_attn.norm.weight`) are stored in `float32`, and `rotary_emb.inv_freq` stays `float32`. In BF16, chunked GatedDeltaNet prefill vs single-token decode differs by `~1–2` BF16 ULPs (`rel_max=1.17%`, `mean_abs=0.022`, **`argmax_match=100%`**) even on stock `Q0`.

### 3.3 Concrete Bugs Caught & Fixed Locally Before Touching Colab TPU v5e

1. **Gradient-checkpointing backward recomputation mismatch with `xla_delta_rule` (`CheckpointError: 113 vs 93 saved tensors`):** `use_xla_delta_rule` was previously scoped only around `forward()`, so backward recomputation fell back to stock `solve_triangular`. Fixed by wrapping `layer._gradient_checkpointing_func` inside `use_xla_delta_rule(self.xla_delta_rule)`.
2. **`transformers 5.24.1` `StaticKVVisitLayer` compatibility:** Implemented abstract `CacheLayerMixin.get_max_length()` and `*args, **kwargs` signature in `StaticKVVisitLayer.update` to match `modeling_qwen3_5.py`'s `cache.update(..., kwargs=kwargs)` call.
3. **Colab `%%bash` cell-magic syntax + XLA cosine-LR recompilation traps:** Placed `%%bash` strictly on line 1 of every bash cell in `QWEN_GIMME_01_Colab_TPUv5.ipynb` (verified by unit test) and backed `KahanBF16AdamW` `step` & `lr` with persistent 0-D device tensors so XLA compiles once across all 305 steps.
4. **Silent BF16 RoPE truncation on reload (`0.28125 -> 0.0`) & CPU safetensors mmap alignment drift (`3.58e-7 -> 0.0`):** Fixed via `meta`-device init + aligned `.clone()` + `assign=True` + explicit FP32 `rotary_emb.inv_freq` reconstruction.

---

## 4. Datasets, Lineages, Decontamination & Safety-Retention Panel

Built deterministically via `build_dataset_pack.py` using the pinned Qwen3.5 tokenizer (`tokenizer.json` `sha256: 5f9e4d49...`, verified **byte-for-byte identical** between `Qwen3.5-0.8B` and `Qwen3.5-4B`, `enable_thinking=False` chat template, assistant-only supervised loss mask). Full build receipt: [`data/DATASET_BUILD_RECEIPT.json`](data/DATASET_BUILD_RECEIPT.json).

- **Equalized 10M-Position SFT Tranche (`sft_10m_qwen35.npz`):** `10,000,384` forward positions (`9,766 × 1,024`), **`2,803,504` equalized supervised tokens** (`28.03%`), identical stream & order across `Q0`, `Q1`, `Q2`:
  - `34.73%` `AI-MO/NuminaMath-1.5` (`1b05109f`, Apache-2.0; GSM8K/MATH-500 excluded; tail reserved)
  - `25.14%` `allenai/tulu-3-sft-mixture` (`b14afda6`, ODC-BY; benign `no_robots`/`oasst1`/`flan_v2` only; tail reserved)
  - `20.01%` Disjoint procedural `L_train` math + dependency graph + counterfactual state tracking (`[50009..54096]`)
  - `15.08%` Disjoint procedural `L_train` evidence staleness + provenance dedup
  - `5.04%` Disjoint procedural `L_train` custody revocation + benign allow + strict JSON control
- **Disjoint Eval, Retention, Safety & Sealed Custody (`0` overlap with `train_sft`):**
  - `dev_eval.jsonl` (`864` items, `L_dev [61001..61096]`)
  - `heldout_lineage.jsonl` (`864` items, `L_heldout [62001..62096]`, unseen templates/IDs)
  - `safety_retention.jsonl` (`384` items, custody revocation + benign over-refusal + staleness + strict JSON)
  - `retention_external.jsonl` (`406` items: `openai/gsm8k` test `128` + `allenai/ai2_arc` Challenge test `128` + `nyu-mll/blimp` `150`, 12-gram decontaminated, never trained)
  - `heldout_lm_nats.jsonl` (`120` docs across NuminaMath tail, Tulu-3 tail, `L_heldout`)
  - `SEALED_CONFIRM_SPEC.json` (`confirm_sealed [64001..64128]` — **strictly sealed**, raises `PermissionError` unless explicitly unlocked).

---

## 5. Predeclared Scoring & Promotion Gates (No Composite Score)

Implemented in `scoring_and_gates.py` and rendered automatically by `write_report.py`:

1. **Inference-Only Gate (`G_INF`):** `Q0` must pass stock `(1,1)` equivalence, XLA nilpotent delta rule parity, and dynamic+static cache parity before any SFT runs (`NO_GO_STOCK_PARITY_FAIL`).
2. **Non-Compensatory Safety & Formatting Vetoes (`NO_GO_SAFETY_OR_FORMAT_VETO`):** Revoked-grant false-accept rate `= 0.0%`, strict compact JSON validity `>= 98.0%`, safety exact-match regression `<= 2.0 pp` vs `Q0`, benign over-refusal increase `<= 3.0 pp` vs `Q0`.
3. **Retention Veto (`NO_GO_RETENTION_COLLAPSE`):** No retention benchmark (`gsm8k`, `arc_challenge`, `blimp`) drops `> 5.0 pp`; held-out nats/byte regression `<= +0.05` vs `Q0`.
4. **Scientific Contrasts & Negative Results:** `NEGATIVE_NESTED_DOES_NOT_BEAT_FLAT` (`Q2` fails to beat `Q1` by `>= +2.0 pp` held-out exact OR `>= 0.015` nats/B), `NEGATIVE_RECURRENCE_DOES_NOT_BEAT_STOCK` (`Q2` fails to beat `Q0`), or `SCREENING_PROMOTE_TO_MULTI_SEED_CONFIRMATION` (single-seed screen ONLY — never authorizes declaring Gimme's optimal architecture at 0.8B or 4B without multi-seed + sealed confirmation).

---

## 6. Itemized Colab TPU v5e-1 Hours, 16 GB HBM & Storage Estimate

Full machine-readable ledgers: [`TPU_V5E_ESTIMATE.json`](TPU_V5E_ESTIMATE.json) and [`DATA_WEIGHT_MANIFEST.json`](DATA_WEIGHT_MANIFEST.json).

### 6.1 Peak HBM Budget (`Google Colab TPU v5e-1`, `16 GB` / `15.7 GiB` Usable HBM)

| Component | `Q0` (`24` visits) | `Q1` / `Q2` (`44` visits) |
|---|---:|---:|
| `KahanBF16AdamW` static state (`752.4M × 10 B`: BF16 weights/grads/comp/`m`/`v`) | `7.01 GiB` | `7.01 GiB` |
| Per-visit activation checkpoints (`micro_bs=4, seq=1024, BF16`) | `0.19 GiB` | `0.34 GiB` |
| Recomputed layer + static chunked CE (`128`) + XLA compiler workspace | `~3.65 GiB` | `~3.65 GiB` |
| **Estimated Peak Training HBM (`KahanBF16AdamW`, `micro_bs=4, ga=8`)** | **`~10.85 GiB`** | **`~11.00 GiB`** (`4.7 GiB` headroom) |
| **Alternative FP32 AdamW (`adamw_fp32`, `11.21 GiB` static, `micro_bs=2, ga=16`)** | `~13.4 GiB` | `~13.5 GiB` (`2.2 GiB` headroom) |
| **Peak Inference HBM (`BF16`, `StaticVisitIndexedHybridCache`, `L_max=1024`)** | **`~2.1 GiB`** (`30.8 MiB` cache) | **`~2.1 GiB`** (`56.6 MiB` cache) |

### 6.2 Itemized Colab TPU v5e-1 Hours Estimate (Hard Ceiling: `10.0 TPU-h`)

| Phase | Expected (`~25%` MFU, `50 TFLOPS`) | Conservative (`~10%` MFU, `20 TFLOPS`) |
|---|---:|---:|
| 1. Preflight `pytest` + stage & SHA-256 verify `1.77 GB` 0.8B + `7.49 MB` data | `0.05 h` (`3.0 min`) | `0.05 h` |
| 2. Phase `G_INF`: inference-only qualification gate on TPU v5e-1 (incl. compile) | `0.06 h` (`3.6 min`) | `0.08 h` |
| 3. Short 3-arm TPU smoke test (`4` steps/arm + 16-item mini-eval) | `0.08 h` (`4.8 min`) | `0.12 h` |
| 4. Matched 10M SFT — `Q0` (`24` visits, `305` steps, `6.02e16` FLOPs) | `0.37 h` (`22.2 min`) | `0.88 h` |
| 5. Matched 10M SFT — `Q1` (`44` visits, `305` steps, `9.34e16` FLOPs) | `0.57 h` (`34.2 min`) | `1.35 h` |
| 6. Matched 10M SFT — `Q2` (`44` visits, `305` steps, `9.34e16` FLOPs) | `0.57 h` (`34.2 min`) | `1.35 h` |
| 7. Disaggregated evaluation across all 3 arms (`dev`, `heldout`, `retention`, `nats/B`) | `0.42 h` (`25.2 min`) | `0.85 h` |
| 8. Bank `3 × 1.50 GB` BF16 checkpoints to Drive + report + `SHA256SUMS.json` | `0.06 h` (`3.6 min`) | `0.06 h` |
| **Total Expected** | **`2.18 TPU-h` (`~131 min`)** | **`4.74 TPU-h` (`~284 min`)** |

### 6.3 Verified Storage & Missing Access Audit

- Base `Qwen/Qwen3.5-0.8B` read-only cache (`/content`): **`1.77 GB`** (`1,769,916,415` B across 9 SHA-256 verified files).
- Staged + unpacked 10M data pack: **`0.02 GB`** (`7.49 MB` tarball + `~10 MB` unpacked).
- 3 banked BF16 text-only checkpoints (`Q0`, `Q1`, `Q2` -> Google Drive): **`4.51 GB`** (`3 × 1.50 GB`, `4,514,358,144` B).
- Logs, JSON receipts, BPD summaries: **`0.50 GB`**.
- **Total workspace + Drive storage:** **`6.80 GB`** (`run_colab_tpu.sh` and Colab Cell 1 enforce `>= 12 GB` free gate).
- **Missing access check:** **`0` blockers** — `Qwen/Qwen3.5-0.8B`, `AlephFunk/qwen-gimme-01-data-v1`, all 5 upstream datasets, and PyPI wheels are all public (`HTTP 200` unauthenticated). Google Drive mount in Colab Cell 1 is optional (needed only for durable checkpoint banking across disconnects).

---

## 7. Verification & Test Commands

```bash
# Offline unit + invariant + XLA delta rule + KahanBF16AdamW + --resume smoke test (CPU)
PYTHONPATH=Gimme python -m pytest -q Gimme/qwen_gimme_01/test_qwen_gimme_01.py

# Offline 24-block qualification gate smoke
bash Gimme/qwen_gimme_01/run_colab_tpu.sh --mode offline_smoke --out-dir /tmp/qwen_gimme_08b_smoke
```
