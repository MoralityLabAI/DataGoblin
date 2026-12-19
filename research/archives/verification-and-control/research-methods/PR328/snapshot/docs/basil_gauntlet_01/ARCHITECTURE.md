# Basil-1B Native Architecture, State Machine, and LSA Comparison

**Pinned Upstream Source:** `https://github.com/Rhine-AI-Lab/basil@e3a743a21e294576e3daacb8799cbf51a4f2185c`  
**Verified Checkpoints:** `Rhine-AI/basil-1b@4a6f256d268118832c62fa6e27aa2df9c3d3bd75` & `Rhine-AI/basil-1b-tsd@d7b35d413d3fcb9c174b7e52e7dcd61f161af283`

## 1. Verified Physical Parameter Inventory

Measured directly from loaded `model.safetensors` (`2,000,519,952` bytes in BF16):

- **Total stored parameters:** `1,000,251,648` (`unique == stored`; embeddings and output head are **untied**)
- **Physical transformer layers (`DDiTBlock`):** `14` (`dim = 2048`, `n_heads = 32`, `head_dim = 64`, `mlp_ratio = 4` GELU-tanh with bias, `cond_dim = 128` adaLN, RoPE `base = 500,000`)
  - `tok_embeddings`: `65,536 × 2,048 = 134,217,728`
  - `output` (LM head, bias-free, untied): `65,536 × 2,048 = 134,217,728`
  - `14 × DDiTBlock`: `14 × 51,931,136 = 727,035,904`
    - `P2` prelude (layers `0..1`): `103,862,272`
    - `C5` shared recurrent core (layers `2..6`): `259,655,680`
    - `D7` coda (layers `7..13`): `363,517,952`
  - `loop_write` (`DiagonalWrite`): `2,048 × 2,048 + 2 × 2,048 = 4,198,400`
  - `sigma_map` (`TimestepEmbedder`), `norm` (`FinalNorm`), `loophole_norm` (`LoopholeNorm`): `581,888`
- **Verified parameter sharing:** `verify_parameter_sharing()` confirmed `unique_module_ids == 1` and identical `data_ptr()` for `attn_qkv`, `attn_out`, `mlp[0]`, `mlp[2]` across all `r = 0..3` visits of physical layers `2, 3, 4, 5, 6`.

## 2. Exact Native Update Equations

Each generated block $b$ of length $B = 32$ tokens occupies absolute positions $[bB, (b+1)B)$ and maintains a **five-register state machine**:

$$\mathcal{S}_{b,t} = \bigl(K^{\text{pfx}}_b,\; x_t,\; M_t,\; s_{t,r},\; L_{t-1}\bigr)$$

where:
1. **Prefix KV Cache** $K^{\text{pfx}}_b$: Step-indexed clean-stream K/V pairs $\{(K^{(\text{step})}, V^{(\text{step})})\}_{\text{step}=0}^{2 + 5R + 6}$ of shape `(1, 32, bB, 64)` each, computed at $\sigma = 0$ with $L = 0$ (no loophole). **Crucial architectural property:** even though Basil sets `loop_iter_conditioning = False` (no explicit loop clock), the clean prefix cache stores *distinct K/V slots per schedule step* (29 slots at $R=4$), providing an implicit visit-specific attention context to each core iteration!
2. **Noisy Token State** $x_t \in \{0, \dots, 65535\}^{32}$: Initialized uniformly $x_0 \sim \mathrm{Unif}(\{0, \dots, V-1\}^{32})$ on valid open positions.
3. **Commitment Mask** $M_t \in \{0, 1\}^{32}$ (`frozen` mask in stepwise / SSD / Prefix-EB / Gated-OF / RES).
4. **Recurrent Hidden State** $s_{t,r} \in \mathbb{R}^{32 \times 2048}$ for core visits $r = 0, \dots, R-1$.
5. **Cross-Denoising Loophole Latent State** $L_{t-1} \in \mathbb{R}^{32 \times 2048}$ (pre-`FinalNorm` output of layer 13 from pass $t-1$; absent at $t=0$).

### Step-by-Step Transition Inside Denoising Pass $t$

1. **Noise Schedule & Conditioning (`model.py:16-25, 237`; `dit.py:375-415, 766`):**
   $$\alpha_t = \varepsilon + (1 - \varepsilon)(1 - \tau_t), \qquad \sigma_t = -\log\bigl(\max(\alpha_t, 10^{-12})\bigr), \qquad c_t = \mathrm{SiLU}\bigl(\mathrm{TimestepEmbedder}(\sigma_t)\bigr) \in \mathbb{R}^{128}$$
   with $\varepsilon = 10^{-3}$ and no loop-index offset (`loop_map = None`).

2. **Input Embedding + Cross-Denoising Self-Conditioning (`dit.py:510-543, 739-744`):**
   $$h^{(0)}_t = E_{\text{tok}}[x_t] + \mathbf{1}_{t > 0}\,\mathrm{LoopholeNorm}(L_{t-1}), \qquad \mathrm{LoopholeNorm}(z) = \mathrm{LayerNorm}_{\text{no-bias}}(z) \odot w_{\text{lh}}$$
   Because `LoopholeNorm` has zero bias, $\mathrm{LoopholeNorm}(0) = 0$ identically.

3. **Prelude (`P2`, physical layers `0, 1`, schedule steps `0, 1`):**
   $$h_{\text{pre}} = f_1\bigl(f_0(h^{(0)}_t;\, c_t, K^{\text{pfx}}_0);\, c_t, K^{\text{pfx}}_1\bigr)$$
   where each `DDiTBlock` $f_\ell$ applies adaLN-modulated Pre-LayerNorm bidirectional self-attention (over `[prefix_kv; current_block]` with RoPE) and adaLN-modulated GELU-tanh MLP with residual gates `(gate_msa, gate_mlp)`.

4. **Noise-Initialized Recurrent Core (`C5^R`, physical layers `2..6`, visits $r = 0, \dots, R-1$, `dit.py:456-508, 774-789`):**
   - **Scratchpad initialization** (`loop_state_init = "noise"`):
     $$s_{t,0} \sim \mathcal{N}\!\left(0,\; \frac{1}{2048} I\right) \quad \text{(redrawn fresh every forward pass)}$$
   - **Per-visit `DiagonalWrite` prelude injection** (`loop_input_injection = "prelude"`):
     $$\delta = \mathrm{softplus}(g), \qquad \alpha = \exp\bigl(-\delta \odot \exp(\ell)\bigr), \qquad \tilde{s}_{t,r} = \alpha \odot s_{t,r} + \delta \odot (W_{\text{proj}}\, h_{\text{pre}})$$
   - **5-layer core transition** using step-specific prefix KV slots $k = 2 + 5r + j$:
     $$s_{t,r+1} = \bigl(f_6 \circ f_5 \circ f_4 \circ f_3 \circ f_2\bigr)\!\bigl(\tilde{s}_{t,r};\; c_t,\; K^{\text{pfx}}_{2+5r\,:\,2+5r+5}\bigr)$$

5. **Coda (`D7`, physical layers `7..13`, schedule steps `2 + 5R .. 8 + 5R`):**
   $$L_t = \bigl(f_{13} \circ \dots \circ f_7\bigr)\!\bigl(s_{t,R};\; c_t,\; K^{\text{pfx}}_{2+5R\,:\,9+5R}\bigr)$$
   The pre-`FinalNorm` tensor $L_t$ is saved as the outgoing cross-denoising loophole latent for pass $t+1$.

6. **Readout & Discrete Commitment (`dit.py:430-454`; `samplers.py:60-545`):**
   $$u_t = \mathrm{FinalNorm}(L_t;\, c_t), \qquad \ell_t = u_t W_{\text{out}}^\top \in \mathbb{R}^{32 \times 65536}, \qquad p_t = \mathrm{softmax}(\ell_t)$$
   Each position yields greedy token $\hat{x}_{t,i} = \arg\max_v p_{t,i,v}$, confidence $q_{t,i} = \max_v p_{t,i,v}$, and Shannon entropy $H_{t,i} = -\sum_v p_{t,i,v}\log p_{t,i,v}$.
   - **Stepwise:** commits the single highest-confidence open position per pass ($M_{t+1} = M_t \cup \{i^*\}$).
   - **Lossless Mix-Order SSD:** drafts $k=4$ top open positions, verifies tree nodes in one batched forward pass, accepts exact prefix + adjacent transposition hits.
   - **Prefix-EB & Gated-OF:** additionally accepts entropy-bounded free commits ($\sum H - \max H \le \gamma_{\text{free}}$) and confidence/entropy-gated order-free commits ($H \le \tau_{\text{of}}$ and score gap $\le \text{max\_gap}$).

7. **Block Finalization & Cache Extension (`model.py:188-211`):**
   Once block $b$ finishes, clean committed tokens $x^{(0)}_{bB:(b+1)B}$ are run once at $\sigma = 0, L = 0$ to append 32 new K/V vectors to all $2 + 5R + 7$ cache slots.

## 3. Structural LSA Comparison: Basil-1B vs. Inkling-2-Mini vs. DG Aleph-1B

| Property | **Basil-1B** | **Inkling-2-Mini** | **DG Aleph-1B** |
| --- | --- | --- | --- |
| **LSA Schedule Word** | `(P2 · C5^r · D7)^T_denoise` | `P6 · C12^3 · D6` | `P1 · (A5 · B5)^r · Y2^s · D1` |
| **Generation Paradigm** | Block diffusion ($B=32$) + nested recurrence | Autoregressive looped transformer | Autoregressive / typed looped reasoning + answer stack |
| **Physical Layers** | 14 (`2 + 5 + 7`) | 24 (`6 + 12 + 6`) | 14 (`1 + 10 + 2 + 1`) |
| **Stored Parameters** | `1,000,251,648` (untied 65k vocab) | ~10B BF16 (~20 GB deployed; 17.6 GB IQ4_NL) | `999,352,320` (tied 49k vocab) |
| **Default Depth / Visits** | $r = 4$ (29 blocks/pass) × $T \in [8, 32]$ passes/block | $r = 3$ (48 blocks/token) | $r = 2, s = 1$ (24 blocks/token; planning up to 74) |
| **Hidden Width / Attn** | `d=2048`, 32 MHA heads (`hd=64`) | `d=2304`, Attn-Res block readers | `d=2048`, 16Q / 4KV GQA (`hd=128`) |
| **Recurrent Init & Input** | Fresh $\mathcal{N}(0, I/d)$ noise + `DiagonalWrite(h_pre)` | Residual stream + learned cross-loop Attn-Res mix | Reasoning stream + direct or RLT boundary interpolation |
| **Explicit Loop Clock** | **None** (`loop_iter_conditioning=False`), implicit via step-indexed KV cache | Present in Attn-Res routing / varloop | Explicit `(visit_index, planned_depth)` clock |
| **Cross-Step Latent Carry** | `LoopholeNorm` (pre-FinalNorm coda output across denoising passes) | Cross-loop block messages within token | Soft answer state carry into `Y2` across visits |
| **KV Cache / Token (BF16)** | **232 KiB** (`2 × 29 × 2048 × 2 B`, MHA per schedule step!) | Causal per-layer KV + block message buffers | **48 KiB** (`2 × 24 × 512 × 2 B`, 4:1 GQA — **4.83× smaller!**) |
| **RTX 3050 4 GiB Fit** | **Native BF16 fits** (`1.98–2.42 GiB` up to 2048 ctx) | Exceeds 4 GiB VRAM (historical comparator only) | Fits in theory (~2.0 GiB BF16), no trained weights yet |
