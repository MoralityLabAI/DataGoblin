# SE13-NATIVE — Architecture & Recurrence Map

Scrubbed architectural inventory of all local checkpoints, runtimes, and native recurrence implementations evaluated in SE13-NATIVE. All host filesystem paths, raw activations, checkpoint weights, and hidden confirmation seeds remain local.

## Summary Matrix

| Target ID | Family / Role | Artifact SHA-256 | Native Precision | Has Rank-1 Erase? | Native Erase Gate Type | Actual Recurrence / State Semantics |
|---|---|---|---|---|---|---|
| `aleph_1b_100m` | Baby Goblin / Aleph 1B (100M tokens, step 383) | `1f226c608302a12b3535a90575342f88a4c4fb7f7acc2caa3b50ce71e1e96991` (`3,997,421,432 B`) | `float32` weights (`bf16`/`q8`/`q4` packed runtime) | **No** | None | Depth-recurrent weight-tied Looped Transformer (`14` physical blocks, `24` logical visits `[0, (1..10)*2, 11, 12, 13]`); sequence state is append-only per-visit GQA KV cache. |
| `aleph_1b_10m` | Baby Goblin / Aleph 1B (10M tokens, step 39) | `2e40e32da6a6d975fbd7dc7bd56cd440321531e2e755b9bcc215a289c64232a8` (`3,997,421,432 B`) | `float32` weights | **No** | None | Identical topology to `aleph_1b_100m`; early pretraining checkpoint. |
| `baby_goblin_3l` | 3-Layer Deeply-Looped Baby Goblin (`Agonist/cpu_runner`) | Source-defined geometry (`P=3`, `R=8 -> 24` visits) | `float32` / `bf16` / `q8` / `q4` | **No** | None | Weight-tied 3-block looped Transformer (`core_start=0, core_end=3`); append-only GQA KV cache. |
| `aleph_native_floodgates` | Floodgates Speculative Suffix & KV Cache Engine | Frozen source manifest (`TARGET_WORD=24`, `DRAFT_WORD=14`) | `float32` / `bf16` KV cache | **No** | None (exact truncation reset) | Per-visit unexpanded GQA KV cache (`98,304 B/tok` FP32, `49,152 B/tok` BF16) with deterministic prefix truncation rollback on draft rejection. |
| `dg_mem02_persistent_delta` | Baby Goblin Persistent Fast-Weight Memory (`DG-MEM-02/03`) | `54e4fc77d612957996377a82fd3b85ce43c6e44e456a25c5126cd38436c31236` (`25,221 B`) | `float32` | **Yes** | **Scalar** state-dependent sigmoid (`erase_gate.weight [1, 66]`, `gate.weight [1, 66]`) | Aligned residual delta write $S' = S + \eta(x, \|k^\top S\|, \|v - k^\top S\|) k (v - k^\top S)^\top = (I - \eta k k^\top) S + \eta k v^\top$, unit-norm $k$. |
| `qwen3_5_4b_linear_attn_l0` | Qwen3.5-4B Gated DeltaNet (`24/32` linear-attn layers) | Config SHA-256 `ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670` | `bfloat16` weights, `float32` state & `A_log`/`norm` | **Yes** | **Per-head scalar** (`in_proj_b [32, 2560]`, `in_proj_a [32, 2560]`) | Scalar Gated DeltaNet $S_t = \alpha_t (I - \beta_t k_t k_t^\top) S_{t-1} + \beta_t k_t v_t^\top$, L2-normalized $q_t, k_t$, scalar decay $\alpha_t \in (0, 1]$, scalar gate $\beta_t \in (0, 1)$. |
| `looped_transformers` | LoopedTransformers (`lsa/kappa_probe.py`) | Local repo checkout | `float32` | **No** | None | Iterated tied vs untied residual trajectory $h_{r+1} = \alpha h_r + \beta f_\theta(h_r)$; investigated via JVP/VJP cumulative trajectory Jacobian gains across passes 1–6. |
| `bpd_router` | BPD Pass-Tied Component Routing (`mechinterp/bpd/ci.py`) | Local repo checkout | `float32` | **No** | Component mask gating | Pass-tied component masking $h_{r+1} = h_r + \sum_i m_i f_i(h_r)$; investigated via equal-compute stability-aware vs uniform/shuffled/gradient routing. |

Frozen SmolLM2 tokenizer SHA-256 for Baby Goblin / Aleph: `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c` (`2,104,556 B`).

---

## Detailed Native Recurrence Specifications

### 1. Baby Goblin / Aleph 1B (`aleph_1b_100m`, `aleph_1b_10m`) & `BabyGoblin-3L`

- **Parameters**: `999,352,320` (`14` physical blocks, `128` safetensors entries: `blocks.{0..13}.{q, kp, v, o, gate, up, down, n1, n2}.weight`, `embed.weight [49152, 2048]`, `norm.weight [2048]`).
- **Geometry**: `width = 2048`, `heads = 16`, `kv_heads = 4` (4:1 GQA), `head_dim = 128`, `core_ff = 8960` (blocks 1–10), `shell_ff = 8192` (blocks 0, 11–13), `context = 2048`, tied input/output embeddings.
- **Normalization & Position Encoding**: Pre-RMSNorm (`eps = torch.finfo(float32).eps`) in FP32 accumulation; interleaved RoPE (`base = 10000.0`).
- **State Tensors**:
  1. **Sequence state**: Per-visit unexpanded GQA KV cache `ck, cv` of shape `[B, 4, T, 128]` for each of the `24` logical visits (`[0, 1..10, 1..10, 11, 12, 13]`). No erase operator, no decay gate; append-only.
  2. **Depth-recurrent state**: Residual hidden stream $h_r \in \mathbb{R}^{B \times T \times 2048}$ iterated through the weight-tied 10-block core $h_{r+1} = F_{\text{core}}(h_r) = (B_{10} \circ \dots \circ B_1)(h_r)$ for reasoning passes $r = 1, 2, \dots, R$.
- **Critical Finding**: **Baby Goblin / Aleph lacks any rank-one channel-wise erase operator $I - k(b \odot k)^\top$.** Rather than forcing incompatible Gated DeltaNet semantics onto Aleph, SE13-NATIVE verifies exact FP32/BF16 native forward parity via zero-mmap block streaming (`AlephStreamingAdapter`) and investigates Aleph's actual depth-recurrence stability across passes 1–4 using directional JVP trajectory gains in Stage 10.

### 2. Floodgates (`aleph_native_floodgates`, `dg-fg-x5-10`)

- **State Tensors**: `24` per-visit unexpanded KV cache pairs (`98,304 B/tok` in FP32, `49,152 B/tok` in BF16; `192 MiB` / `96 MiB` at 2,048 tokens). Two core passes never share K/V despite tied physical weights.
- **Reset Semantics**: Deterministic physical prefix truncation (rollback) upon speculative draft mismatch; exact zero-diff restoration (`rollback_max_abs_diff = 0.0`).
- **Critical Finding**: **Floodgates lacks any rank-one erase or soft decay operator.** It is a speculative-drafting and KV-rollback runtime over Aleph 1B.

### 3. DG-MEM-02 / DG-MEM-03 Persistent Fast-Weight Memory (`dg_mem02_persistent_delta`)

- **Checkpoint Geometry (`adapter.pt`)**: `width = 64`, `rank = 32`, `values = 8`, persistent state tensor $S \in \mathbb{R}^{32 \times 8}$ (`1,024 B` in FP32, `512 B` in BF16, `256 B` in INT8).
- **Native Operators**:
  - **Key normalization**: $k_t = W_k x_t / \|W_k x_t\|_2 \in \mathbb{S}^{d-1}$.
  - **Value projection**: $v_t = W_v x_t \in \mathbb{R}^{8}$.
  - **State-dependent scalar gate**: $\eta_t = \sigma(W_g [x_t;\; \|k_t^\top S_{t-1}\|_2;\; \|v_t - k_t^\top S_{t-1}\|_2] + b_g) \in (0, 1)$, with `gate.weight [1, 66]` and `erase_gate.weight [1, 66]`.
  - **Recurrence**:
    $$S_t = S_{t-1} + \eta_t k_t (v_t - k_t^\top S_{t-1})^\top = (I - \eta_t k_t k_t^\top) S_{t-1} + \eta_t k_t v_t^\top.$$
- **Critical Finding**: Baby Goblin's existing persistent-memory adapter **already uses scalar-gated aligned residual writes (Arm F)**. Because $\eta_t$ is scalar and $\|k_t\|_2 = 1$, its erase operator $I - \eta_t k_t k_t^\top$ is symmetric, orthogonal-complement preserving, and strictly non-expansive ($\sigma_{\max} = 1.0$).

### 4. Qwen3.5-4B Local Gated DeltaNet (`qwen3_5_4b_linear_attn_l0`)

- **Layer Topology**: 32 total layers (`24` `linear_attention` Gated DeltaNet layers, `8` `full_attention` layers every 4th block).
- **Verified Tensor Shapes (Layer 0)**:
  - `input_layernorm.weight`: `BF16 [2560]` (Qwen3.5 `(1 + w)` RMSNorm, `eps = 1e-6`)
  - `in_proj_qkv.weight`: `BF16 [8192, 2560]` (`16*128` Q + `16*128` K + `32*128` V), followed by causal depthwise `conv1d.weight [8192, 1, 4]` and SiLU
  - `in_proj_a.weight`: `BF16 [32, 2560]`, `A_log`: `F32 [32]`, `dt_bias`: `BF16 [32]` -> per-head scalar decay $\alpha_t = \exp(-\exp(A_{\log}) \cdot \text{softplus}(a_t + \text{dt\_bias})) \in (0, 1]$
  - `in_proj_b.weight`: `BF16 [32, 2560]` -> per-head scalar gate $\beta_t = \sigma(b_t) \in (0, 1)$
  - `in_proj_z.weight`: `BF16 [4096, 2560]`, `norm.weight`: `F32 [128]`, `out_proj.weight`: `BF16 [2560, 4096]`
- **State Tensor & Native Equation**: Per-value-head matrix $S_t \in \mathbb{R}^{128 \times 128}$ in FP32 accumulation (`32` heads, `2:1` GQA repetition on L2-normalized $q_t, k_t$):
  $$S_t = \alpha_t (I - \beta_t k_t k_t^\top) S_{t-1} + \beta_t k_t v_t^\top = \alpha_t S_{t-1} + \beta_t k_t (v_t - \alpha_t k_t^\top S_{t-1})^\top.$$
- **Critical Finding**: Even in a real trained Gated DeltaNet checkpoint (`Qwen3.5-4B`), the native erase gate $\beta_t$ is **per-head scalar**, NOT per-channel asymmetric $b_t \in [0, 1]^{128}$. Therefore its native transition operator is already symmetric and contractive ($\sigma_{\max} = \alpha_t \le 1$). In Stages 4–6 we test **both** the exact native scalar-$\beta$ trajectory and a channel-gated counterfactual perturbation derived from real layer-0 keys and `in_proj_z` activations.

### 5. LoopedTransformers & BPD

- **LoopedTransformers**: Weight-tied vs untied residual trajectories $h_{r+1} = h_r + F(h_r)$ over passes $r = 1 \dots 6$. Lack rank-one erase; analyzed via exact JVP/VJP cumulative trajectory Jacobian singular gains $\sigma_{\max}(\partial h_r / \partial h_0)$, validated against explicit small-state Jacobians (`torch.func.jacrev`).
- **BPD**: Pass-tied component selection $h_{r+1} = h_r + \sum_{i \in \mathcal{S}} m_i f_i(h_r)$ with equal active component budget $|\mathcal{S}| = K$. Analyzed by comparing source-only stability-aware routing (lowest single-pass component Jacobian gain at $h_0$, zero label leakage) against uniform, shuffled, and gradient-based selectors under equal CPU compute.
