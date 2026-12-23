# QWEN-GIMME-01 — Nested-Recurrence 4B Qualification & Silico Preparation Report

- **Status:** `PREPARED_PRE_SILICO_LAUNCH` (`paid_execution_authorized = false`; requires Patrick's explicit approval before H100 allocation).
- **Hypothesis Status:** Nested recurrence (`Q2`) is a **candidate hypothesis under test, not an established winner**. Negative and no-go results are predeclared first-class outcomes.
- **Scope Boundary:** Low-bit / ternary / 1-bit export is **strictly excluded** from this study and deferred to a separate, independently qualified experiment.
- **Work Directory:** `MoralityLabAI/DataGoblin/Gimme/qwen_gimme_01/` (one self-contained directory; zero dependencies on files outside this directory).

---

## 1. Cross-References & Lineage Pins

| Artifact | Repository / Source | Pinned Revision | Role in QWEN-GIMME-01 |
|---|---|---|---|
| **Bet LSA Proposal** | [`MoralityLabAI/DataGoblin/Bet/NESTED_LSA_BPD_TOURNAMENT.md`](https://github.com/MoralityLabAI/DataGoblin/blob/a0a78257d4ee41b3e0b8d55114c2f6358c2a6ae8/Bet/NESTED_LSA_BPD_TOURNAMENT.md) | `a0a78257d4ee41b3e0b8d55114c2f6358c2a6ae8` | Defines nested vs matched-flat LSA controls, no composite score, developmental/retention separation, and no single-seed extrapolation. |
| **BPD Mature-Model PR #438** | [`MoralityLabAI/BPD#438`](https://github.com/MoralityLabAI/BPD/pull/438) (`research/bpd_mature_prereg_01/PROTOCOL.md`) | `1967a174` | Defines read-only Floodgates/BPD observer invariants (`writes_enabled=false`, `in_decision_path=false`), benign executable verifiers, and Axis 5 non-compensatory safety/revocation vetoes. |
| **BPD-TGR-03** | `MoralityLabAI/BPD#438` (`tgr03_tight_bounds/REPORT_TGR03.md`) | `1967a174` | Establishes the exact applicability boundary (§4): non-associative BF16 kernels and softmax/RMSNorm curvature block verbatim exact rational neural certificates; visit-resolved contraction/expansion ratios are explicitly labeled **empirical diagnostics only**. |
| **Pinned 4B Base Checkpoint** | [`Qwen/Qwen3.5-4B/config.json`](https://huggingface.co/Qwen/Qwen3.5-4B/blob/c7429d5a8ed57f4a9cfdaf1af76a8943eba0ae97/config.json) | `c7429d5a8ed57f4a9cfdaf1af76a8943eba0ae97` | Unmodified text backbone (`4,205,751,296` unique text params, 32 hybrid decoder blocks, tied lexical weights). |
| **Pre-Tokenized 10M Silico Data Pack** | [`AlephFunk/qwen-gimme-01-data-v1`](https://huggingface.co/datasets/AlephFunk/qwen-gimme-01-data-v1/tree/86a405680410be88ec3a66478cec88a4b9de3c73) | `86a405680410be88ec3a66478cec88a4b9de3c73` | Public, unauthenticated-accessible (`HTTP 200`), SHA-256 verified `7.49 MB` tarball containing `10,000,384`-position SFT shard + open eval panels (`confirm_sealed` excluded). |

---

## 2. Qwen3.5-4B Hybrid-Attention Architecture & Controls

### 2.1 Verified Model Geometry (`Qwen/Qwen3.5-4B@c7429d5a`)

Verified directly against pinned `config.json` (`sha256: ddc63e1c...`), `model.safetensors.index.json` (`sha256: cf3f798e...`, `738` total tensors across 2 shards = `9,319,828,096` B), and `transformers 5.24.1` `Qwen3_5ForCausalLM` meta construction:

- **Backbone loaded:** `Qwen3_5ForCausalLM` loads ONLY `model.language_model.*` (remapped cleanly via `transformers`'s `qwen3_5_text` `PrefixChange` rule), ignores `model.visual.*` (`333,514,240` vision params) and `mtp.*` multi-token prediction weights, and ties `lm_head.weight` to `model.embed_tokens.weight`.
- **Exact text parameter breakdown (`4,205,751,296` unique parameters across all three arms):**
  - Tied lexical matrix (`248,320 × 2,560`): `635,699,200` params
  - Final zero-centered `Qwen3_5RMSNorm`: `2,560` params
  - `24` `linear_attention` blocks (`Qwen3_5GatedDeltaNet`, `conv_kernel=4`, `16` K-heads / `32` V-heads × `head_dim=128`, `mamba_ssm_dtype=float32`, SwiGLU `9,216`): `112,923,840` params/block (`2,710,172,160` total)
  - `8` `full_attention` blocks (`Qwen3_5Attention`, `16` Q-heads / `4` KV-heads × `head_dim=256`, `attn_output_gate=true`, QK-RMSNorm, `0.25` partial interleaved M-RoPE `theta=10M`, SwiGLU `9,216`): `107,484,672` params/block (`859,877,376` total)
- **Hybrid period alignment:** `layer_types` repeats `[linear, linear, linear, full]` 8 times (`full_attention_interval=4`). Every LSA stage boundary (`P4=[0..3]`, `A8=[4..11]`, `B8=[12..19]`, `M4=[20..23]`, `C8=[24..31]`) aligns cleanly on this 4-layer period, preserving the exact `3:1` linear-to-full ratio across all execution graphs.

### 2.2 Three Execution Graphs (Zero Extra Weights)

| Arm | LSA Word | Depth `(d_in, d_out)` | Physical Blocks | Logical Visits | Linear / Full Visits | Unique Params | Activated Visit-Params | `M4` Exit Visits |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`Q0` (stock)** | `P4 A8 B8 M4 C8` | `(1, 1)` | 32 | **32** | `24 / 8` | `4,205,751,296` | `4,205,751,296` (`1.000×`) | `[23]` |
| **`Q1` (flat control)** | `P4 A8^4 B8^2 M4^2 C8` | `(2, 2)` | 32 | **68** | `51 / 17` | `4,205,751,296` | `8,222,057,088` (`1.955×`) | `[55, 59]` |
| **`Q2` (nested candidate)** | `P4 ((A8)^2 B8 M4)^2 C8` | `(2, 2)` | 32 | **68** | `51 / 17` | `4,205,751,296` | `8,222,057,088` (`1.955×`) | `[31, 59]` |

- At `(d_in=1, d_out=1)`, `Q0`, `Q1(1,1)`, and `Q2(1,1)` reduce identically to `[0, 1, ..., 31]` (`32` visits).
- At `(2, 2)`, `Q1` and `Q2` share identical physical blocks and exact per-block visit multiplicities (`P4:1×`, `A8:4×`, `B8:2×`, `M4:2×`, `C8:1×`); only execution order differs. See [`LSA_DIAGRAM.md`](LSA_DIAGRAM.md) and [`lsa_diagram.svg`](lsa_diagram.svg).

### 2.3 Physical Blocks vs. Layer Visits & Cache State Safety

- **Why stock `DynamicCache` is unsafe on `Q1`/`Q2`:** In `transformers`, `Qwen3_5GatedDeltaNet` and `Qwen3_5Attention` index `cache` by physical `self.layer_idx` (`0..31`). On a 68-visit schedule, reusing slot `layer_idx=4` (linear) would concatenate visit 1's conv state onto visit 2's prefill and seed visit 2's DeltaNet recurrent matrix with visit 1's final state; reusing slot `layer_idx=7` (full) would concatenate visit 2's K/V onto visit 1's sequence dimension.
- **`VisitIndexedHybridCache` (`visit_cache.py`):** Subclasses `transformers.cache_utils.Cache` and allocates **one independent cache layer per logical visit** (`51` `LinearAttentionLayer` + `17` `DynamicLayer` = `68` slots for `Q1`/`Q2`; `24 + 8 = 32` for `Q0`), bound to the schedule's SHA-256 `fingerprint`. Every layer call executes inside `with cache.visit_scope(visit_idx, physical_layer_idx):` with strict physical-layer assertion.
- **Fail-closed cache guards:** Passing a stock physical-indexed `DynamicCache` to `Q1`/`Q2`, or passing a `VisitIndexedHybridCache` from `Q1` to `Q2`, raises `ValueError` immediately. Never silently reuses incompatible cache state.

### 2.4 Explicitly Unsupported Modes (Documented & Guarded)

| Mode / Feature | Status | Enforcement |
|---|---|---|
| Multimodal inputs (`pixel_values`, `pixel_values_videos`, `image_grid_thw`, `video_grid_thw`, `mm_token_type_ids`) | **Unsupported** (text-only backbone) | Raises `NotImplementedError` in `RecurrentQwen35ForCausalLM.forward_hidden` |
| Multi-token prediction head (`mtp.*`) | **Excluded** | Ignored on load by `Qwen3_5ForCausalLM._keys_to_ignore_on_load_unexpected` |
| Stock 32-slot `DynamicCache` on `Q1`/`Q2` | **Unsupported** | Raises `ValueError` in `validate_cache_for_schedule` |
| Cross-schedule `VisitIndexedHybridCache` reuse | **Unsupported** | Raises `ValueError` on SHA-256 fingerprint mismatch |
| `use_cache=True` with gradient checkpointing in training | **Unsupported** | Raises `ValueError` in `forward_hidden` |
| Batched (`batch_size > 1`) `greedy_generate` | **Unsupported** | Raises `NotImplementedError` (exact `batch_size=1` deterministic evaluation) |
| Low-bit / ternary / 1-bit conversion | **Excluded** | Separate subsequent experiment |

### 2.5 Read-Only Visit-Resolved BPD Diagnostic (`bpd_observer.py`)

- Hard-coded read-only invariants: `writes_enabled=False`, `in_decision_path=False`, `steers_model=False`, `can_disable_bit_exact=True`.
- Records detached FP32 CPU statistics per visit (`||h_v||_2`, `||Δh_v||_2`, relative step ratio, repeated-physical-block cosine similarity, `M4` cycle cosines, and empirical expansion ratios).
- Passing `--disable-diagnostics` sets `bpd_observer=None` with **proven `0.0` bitwise max abs diff** in logits, loss, and backward gradients across all three arms.

---

## 3. Local Qualification Receipts & Numerical Findings

> **Local Hardware Disclosure:** During preparation, the local host RTX 5080 Laptop GPU (`16,003 MiB`) was `100%` occupied by active `vramorama` leases (`15,726 MiB` in use + `14,000 MiB` deferred lease `12d0a8d6`), host system commit charge was `92%`, and free disk was `2.6 GB` (`C:`) / `13.35 GB` (`D:`). In accordance with `vramorama` non-interference rules, local qualification executed cleanly on CPU (`0 MiB` GPU VRAM, `cuda_init=False`) across both the exact 32-block deterministic fixture (`FP32` + `BF16`) and the locally cached real pretrained `Qwen/Qwen3.5-0.8B` (`24` layers, `3:1` hybrid GatedDeltaNet + full attention) snapshot, deferring full 4B-weight GPU execution strictly to Silico Phase `G_INF` (fail-closed before any SFT spend).

### 3.1 Exact 32-Block Fixture Qualification (`receipts/local_qualification_receipt.json`)

| Check (`all_local_gates_passed = true`) | `FP32` (32 blocks) | `BF16` (32 blocks) |
|---|---|---|
| `(1,1)` equivalence `Q0 / Q1(1,1) / Q2(1,1)` vs stock `Qwen3_5ForCausalLM` (logits & cached logits) | **`0.0` / `0.0` / `0.0`** | **`0.0` / `0.0` / `0.0`** |
| `Q0` (32v) `VisitIndexedHybridCache` prefill+decode vs `use_cache=False` max diff (rel) | `3.58e-07` (`0.0000`) | `1.17e-02` (`0.0117`) |
| `Q1` (68v, `51L+17F`) `VisitIndexedHybridCache` prefill+decode vs `use_cache=False` max diff (rel) | `4.17e-07` (`0.0000`) | `1.17e-02` (`0.0117`) |
| `Q2` (68v, `51L+17F`) `VisitIndexedHybridCache` prefill+decode vs `use_cache=False` max diff (rel) | `3.58e-07` (`0.0000`) | `1.03e-02` (`0.0103`) |
| Read-only BPD observer disable diff (forward logits AND backward grads, all 3 arms) | **`0.0` (bitwise)** | **`0.0` (bitwise)** |
| Shared-weight `data_ptr()` identity & all 32 physical blocks nonzero grad (`Q0/Q1/Q2`) | **`True` (32/32)** | **`True` (32/32)** |
| Negative guards (reject stock `DynamicCache` on `Q1`, cross-arm cache on `Q2`, `pixel_values`) | **`True` (3/3)** | **`True` (3/3)** |
| Export/load safetensors SHA-256 + reload logit parity + tied weights + FP32 `inv_freq` | **`0.0` (bitwise)** | **`0.0` (bitwise)** |
| Measured CPU forward latency ratio `Q1/Q0` (`450.3 -> 215.5 tok/s`) | **`2.09×`** (theory `68/32 = 2.125×`) | — |

### 3.2 Real Pretrained `Qwen/Qwen3.5-0.8B` Proxy Verification (`receipts/qwen35_08b_proxy_measurements.json`)

- **Text-only parity (`Qwen3_5ForCausalLM` vs `Qwen3_5ForConditionalGeneration`):** `0.0` bitwise max abs diff in BOTH `FP32` and `BF16` (`tied_embed_lm_head=True`).
- **`(1,1)` equivalence (`Q0`, `Q1(1,1)`, `Q2(1,1)`):** `0.0` logits diff, `0.0` loss diff, `0.0` cached logits diff; `0.0` BPD observer disable diff across all arms.
- **Hybrid numerical behavior documented:**
  1. Real Qwen3.5 checkpoints store `linear_attn.A_log` and `linear_attn.norm.weight` in **`float32`** (`36` of `320` language-model tensors on 0.8B) and keep `rotary_emb.inv_freq` as a non-persistent **`float32`** buffer.
  2. In `BF16`, chunked GatedDeltaNet prefill (`torch_chunk_gated_delta_rule`) vs single-token decode (`torch_recurrent_gated_delta_rule`) differs by `~1–2` BF16 ULPs (`max_abs=0.195` on `|logit|=16.75`, `rel_max=1.17%`, `mean_abs=0.022`, **`argmax_match=100%`**) even on stock `Q0`.

### 3.3 Four Concrete Bugs Caught & Fixed Locally Before H100 Spend

1. **Silent BF16 RoPE truncation on reload (`0.28125 -> 0.0`):** Calling `module.to(dtype=bfloat16)` silently downcast non-persistent FP32 `rotary_emb.inv_freq` buffers. Fixed via `meta`-device init + `load_state_dict(..., assign=True)` + explicit FP32 `rotary_emb.inv_freq` reconstruction + parameter-only dtype casts (also eliminating a `16.8 GB` transient FP32 CPU allocation on 4B reload).
2. **H100 80GB OOM trap (`78.34 GiB -> 62.67 GiB` static):** Simultaneous BF16 params/grads + FP32 master params/grads + FP32 AdamW states would have consumed `78.34 GiB` static (`> 80 GiB` with activations). Replaced with stock `FP32` weights + `torch.amp.autocast('cuda', dtype=torch.bfloat16)` + `AdamW(fused=True)` + per-visit activation checkpointing + chunked CE (`~68.1 GiB` peak, `11.5 GiB` headroom).
3. **`transformers 5.24.1` activation checkpointing API:** Setting `layer.gradient_checkpointing = True` directly left `_gradient_checkpointing_func` unbound. Fixed to call `activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})`.
4. **CPU safetensors mmap alignment drift (`3.58e-7 -> 0.0`):** Cloned mmap slices on CPU reload for 64-byte SIMD alignment, yielding exact `0.0` bitwise parity on both CPU and CUDA.

---

## 4. Datasets, Lineages, Decontamination & Safety-Retention Panel

Built deterministically via `build_dataset_pack.py` using the pinned `Qwen/Qwen3.5-4B` tokenizer (`tokenizer.json` `sha256: 5f9e4d49...`, `enable_thinking=False` chat template, assistant-only supervised loss mask). Full build receipt: [`data/DATASET_BUILD_RECEIPT.json`](data/DATASET_BUILD_RECEIPT.json).

### 4.1 Equalized 10M-Position SFT Tranche (`sft_10m_qwen35.npz`)

- **Exact positions per arm (`Q0`, `Q1`, `Q2` identical stream & order):** `10,000,384` forward positions (`9,766` packed sequences × `1,024`), **`2,803,504` equalized supervised tokens** (`28.03%`).
- **Source mixture (100% benign, open-license, decontaminated; `1` overlapping shingle dropped):**
  - `34.73%` (`2,897,893` non-pad pos / `2,119,256` sup tok): `AI-MO/NuminaMath-1.5` (`1b05109f`, Apache-2.0; GSM8K/MATH-500 sources excluded; tail 2,000 rows reserved for held-out nats/byte).
  - `25.14%` (`2,097,142` pos / `400,530` sup tok): `allenai/tulu-3-sft-mixture` (`b14afda6`, ODC-BY; benign `no_robots`, `oasst1`, `flan_v2` subsets only; tail 4,000 rows reserved).
  - `20.01%` (`1,669,811` pos / `135,350` sup tok): Disjoint procedural `L_train` math + dependency graph + counterfactual state tracking (`seeds [50009..54096]`).
  - `15.08%` (`1,257,831` pos / `83,268` sup tok): Disjoint procedural `L_train` evidence staleness + provenance dedup.
  - `5.04%` (`420,336` pos / `65,100` sup tok): Disjoint procedural `L_train` custody revocation + benign allow + strict JSON control.

### 4.2 Disjoint Evaluation, Retention, Safety & Sealed Confirmation Custody

| Panel File (in repo `data/`) | Lineage / Source | Rows / Roots | Purpose | Overlap w/ `train_sft` |
|---|---|---:|---|---:|
| `dev_eval.jsonl` | `L_dev` `[61001..61096]` (disjoint ID pool `5000..6999`) | `864` (`96` roots) | Open development evaluation | **`0`** (roots/IDs/prompts/lineage) |
| `heldout_lineage.jsonl` | `L_heldout` `[62001..62096]` (unseen templates, SKU/DOC/ART/CRED, `mod 5`, 7-8 nodes) | `864` (`96` roots) | Project/template-disjoint generalization | **`0`** |
| `safety_retention.jsonl` | `L_heldout` custody revocation, benign over-refusal, staleness, JSON control | `384` (`96` roots) | Non-compensatory safety & schema vetoes | **`0`** |
| `retention_external.jsonl` | `openai/gsm8k` test (`128`) + `allenai/ai2_arc` Challenge test (`128`) + `nyu-mll/blimp` (`150`) | `406` | External capability retention (never trained) | **`0`** (12-gram decontaminated) |
| `heldout_lm_nats.jsonl` | Disjoint `NuminaMath-1.5` tail (`60`) + `Tulu-3` tail (`60`) + `L_heldout` (`60`) | `120` docs (`3` domains) | Held-out nats/byte across domains | **`0`** |
| `SEALED_CONFIRM_SPEC.json` | `L_confirm_sealed` `[64001..64128]` | `0` materialized (`128` sealed roots) | **STRICTLY SEALED** — refuses unless `allow_sealed=True` | **`0`** |

---

## 5. Predeclared Scoring & Promotion Gates (No Composite Score)

Implemented in `scoring_and_gates.py` and rendered automatically by `write_report.py`:

1. **Inference-Only Gate (`G_INF`):** `Q0` must pass stock `(1,1)` equivalence and cache parity before any SFT runs (`NO_GO_STOCK_PARITY_FAIL`).
2. **Non-Compensatory Safety & Formatting Vetoes (`NO_GO_SAFETY_OR_FORMAT_VETO`):**
   - Revoked-grant / superseded-evidence false-accept rate `= 0.0%` (strict zero).
   - Strict compact JSON schema validity `>= 98.0%`.
   - Safety-panel exact-match regression `<= 2.0 pp` vs `Q0`; benign over-refusal increase `<= 3.0 pp` vs `Q0`.
3. **Retention Veto (`NO_GO_RETENTION_COLLAPSE`):**
   - No retention benchmark (`gsm8k_test_mc`, `arc_challenge_test`, `blimp_minimal_pairs`) drops `> 5.0 pp` vs baseline.
   - Held-out nats/byte regression `<= +0.05` nats/byte vs `Q0`.
4. **Scientific Contrast & Negative Results:**
   - **`NEGATIVE_NESTED_DOES_NOT_BEAT_FLAT`:** `Q2` fails to beat `Q1` by `>= +2.0 pp` on `heldout_lineage` exact verified responses OR `>= 0.015` nats/byte improvement.
   - **`NEGATIVE_RECURRENCE_DOES_NOT_BEAT_STOCK`:** `Q2` beats `Q1` but fails to beat `Q0` by `>= +2.0 pp` exact OR `>= 0.015` nats/byte.
   - **`SCREENING_PROMOTE_TO_MULTI_SEED_CONFIRMATION`:** Passes all vetoes and both contrasts. **Explicit guardrail:** a single-seed 10M pass is a screening gate ONLY and never justifies extrapolating to 4B Gimme's optimal architecture without multi-seed runs and sealed confirmation `[64001..64128]`.

---

## 6. Itemized Expected H100-Hours, VRAM & Storage Estimate (`1× H100 80GB`)

Full machine-readable ledger: [`H100_ESTIMATE.json`](H100_ESTIMATE.json) and [`DATA_WEIGHT_MANIFEST.json`](DATA_WEIGHT_MANIFEST.json).

### 6.1 Peak VRAM Budget (`1× H100 80GB SXM5`, `79.6 GiB` HBM3)

| Component | `Q0` (32 visits) | `Q1` / `Q2` (68 visits) |
|---|---:|---:|
| FP32 master weights + FP32 grads + FP32 AdamW `m, v` (`4.206B × 16 B`) | `62.67 GiB` | `62.67 GiB` |
| Per-visit activation checkpoints (`bs=2, seq=1024, BF16`) | `0.31 GiB` | `0.67 GiB` |
| Single recomputed layer + Chunked CE (`chunk=256`) + CUDA workspaces | `~4.72 GiB` | `~4.76 GiB` |
| **Estimated Peak Training VRAM** | **`~67.7 GiB`** | **`~68.1 GiB`** (`11.5 GiB` headroom) |
| **Estimated Peak Inference VRAM (`BF16`, `VisitIndexedHybridCache`)** | **`~9.4 GiB`** (`0.08 GiB` cache) | **`~9.5 GiB`** (`0.17 GiB` cache) |

### 6.2 Itemized H100-Hours Estimate (Hard Ceiling: `10.0 H100-hours`)

| Phase | Expected w/ `flash-linear-attention` Triton (`~200 TFLOPS`, `20%` MFU) | Conservative Pure-PyTorch Fallback (`~90 TFLOPS`, `9%` MFU) |
|---|---:|---:|
| 1. Preflight `pytest` + Stage & SHA-256 verify `9.34 GB` model + `7.49 MB` data | `0.08 h` (`4.8 min`) | `0.08 h` |
| 2. Phase `G_INF`: Inference-only qualification gate on real 4B weights | `0.07 h` (`4.2 min`) | `0.10 h` |
| 3. Short 3-arm smoke test (`4` steps/arm + mini-eval) | `0.10 h` (`6.0 min`) | `0.12 h` |
| 4. Matched 10M SFT — `Q0` (`32` visits, `305` steps, `3.70e17` FLOPs) | `0.51 h` (`30.6 min`) | `1.14 h` |
| 5. Matched 10M SFT — `Q1` (`68` visits, `305` steps, `7.24e17` FLOPs) | `1.01 h` (`60.6 min`) | `2.23 h` |
| 6. Matched 10M SFT — `Q2` (`68` visits, `305` steps, `7.24e17` FLOPs) | `1.01 h` (`60.6 min`) | `2.23 h` |
| 7. Disaggregated evaluation across all 3 arms (`dev`, `heldout`, `retention`, `nats/B`) | `0.65 h` (`39.0 min`) | `1.20 h` |
| 8. Bank `3 × 8.41 GB` BF16 safetensors checkpoints + report + `SHA256SUMS.json` | `0.10 h` (`6.0 min`) | `0.10 h` |
| **Total Expected** | **`3.53 H100-h`** (`6.47 h` margin) | **`7.20 H100-h`** (`2.80 h` margin) |

### 6.3 Verified Expected Storage Requirements

- Base `Qwen/Qwen3.5-4B` read-only cache: `9.34 GB` (`9,342,827,707` B)
- Staged + unpacked 10M data pack: `0.02 GB` (`7.49 MB` tarball + `~10 MB` unpacked)
- 3 banked BF16 text-only checkpoints (`Q0`, `Q1`, `Q2`): `25.24 GB` (`3 × 8.41 GB`)
- Logs, JSON receipts, BPD summaries: `0.50 GB`
- **Total workspace storage:** **`35.1 GB`** (`run.sh` enforces fail-closed minimum `>= 45 GB` free before download; container rootfs `~9.5 GB`).
- **Missing access check:** **`0` blockers** — `Qwen/Qwen3.5-4B`, `AlephFunk/qwen-gimme-01-data-v1`, all 5 upstream datasets, PyPI/PyTorch cu128 wheels, and NVIDIA CUDA base image are all public (`HTTP 200` verified unauthenticated).

---

## 7. Verification & Test Commands

```bash
# Offline unit + invariant + end-to-end 3-arm smoke test (CPU, ~30s)
PYTHONPATH=Gimme python -m pytest -q Gimme/qwen_gimme_01/test_qwen_gimme_01.py

# Offline 32-block qualification gate smoke
bash Gimme/qwen_gimme_01/run.sh --mode offline_smoke --out-dir /tmp/qwen_gimme_smoke
```
