# QWEN-GIMME-01 — Loop Schedule Algebra (LSA), XLA Nilpotent DeltaNet & Visit-Indexed Hybrid Cache Diagram

> **Architecture Status:** Proposed comparison (`Q2` nested vs `Q1` flat vs `Q0` stock) on **`Qwen/Qwen3.5-0.8B` (Google Colab TPU v5e-1)**. **Not yet an established winner.** Low-bit / ternary / 1-bit conversion is strictly excluded from this study.

## 1. Physical Block Partition (24 Unmodified `Qwen3.5-0.8B` Text Blocks)

All 24 physical decoder blocks of `Qwen/Qwen3.5-0.8B` (`revision=2fc06364715b967f1860aea9cf38778875588b17`) are preserved verbatim with zero weight duplication (`752,393,024` unique text parameters; `100,592,896` vision params and `mtp.*` excluded). Every stage boundary aligns cleanly with Qwen3.5's `3:1` hybrid attention period (`3 × GatedDeltaNet linear_attention + 1 × gated full_attention`):

| Stage | Physical Blocks (`0.8b_24l`) | Hybrid Composition | Role | `Q0` Visits | `Q1` Visits | `Q2` Visits |
|---|---|---|---|---:|---:|---:|
| **`P4`** | `0..3` (4 blocks) | `3 linear + 1 full` (`L3`) | Lexical/context prelude | `4` (`1×`) | `4` (`1×`) | `4` (`1×`) |
| **`A4`** | `4..7` (4 blocks) | `3 linear + 1 full` (`L7`) | Fast inner-loop refinement | `4` (`1×`) | `16` (`4×`) | `16` (`4×`) |
| **`B4`** | `8..11` (4 blocks) | `3 linear + 1 full` (`L11`) | Slow integrator | `4` (`1×`) | `8` (`2×`) | `8` (`2×`) |
| **`M4`** | `12..15` (4 blocks) | `3 linear + 1 full` (`L15`) | Existing 4-block candidate meta-coda | `4` (`1×`) | `8` (`2×`) | `8` (`2×`) |
| **`C8`** | `16..23` (8 blocks) | `6 linear + 2 full` (`L19, L23`) | Terminal output coda | `8` (`1×`) | `8` (`1×`) | `8` (`1×`) |
| **Total** | **24 unique blocks** | **18 linear + 6 full** | **Zero extra weights (`752.4M`)** | **24 (`18L+6F`)** | **44 (`33L+11F`)** | **44 (`33L+11F`)** |

*(Secondary scale-up profile `4b_32l` for `Qwen/Qwen3.5-4B` remains supported in `schedules.py`: `P4=[0..3]`, `A8=[4..11]`, `B8=[12..19]`, `M4=[20..23]`, `C8=[24..31]`, giving `Q0=32v [24L+8F]` and `Q1/Q2=68v [51L+17F]`.)*

---

## 2. Execution Graph Comparison (`Q0` vs `Q1` vs `Q2`) + Read-Only BPD Observer

```mermaid
flowchart TB
    subgraph Shared["Unmodified Physical Weight Pool (24 Qwen3.5-0.8B Text Blocks, 752.4M Unique Params)"]
        WP4["P4: Blocks 0..3 (3 Lin + 1 Full)"]
        WA4["A4: Blocks 4..7 (3 Lin + 1 Full)"]
        WB4["B4: Blocks 8..11 (3 Lin + 1 Full)"]
        WM4["M4: Blocks 12..15 (3 Lin + 1 Full, Meta-Coda)"]
        WC8["C8: Blocks 16..23 (6 Lin + 2 Full)"]
    end

    subgraph Q0["Q0: Stock Control — P4 A4 B4 M4 C8 (24 visits, 18L + 6F)"]
        direction LR
        q0_in["Embed"] --> q0_p["P4 (v0..3)"] --> q0_a["A4 (v4..7)"] --> q0_b["B4 (v8..11)"] --> q0_m["M4 (v12..15)"] --> q0_c["C8 (v16..23)"] --> q0_out["RMSNorm + Tied LM Head"]
    end

    subgraph Q1["Q1: Flat Matched Control — P4 A4^4 B4^2 M4^2 C8 (44 visits, 33L + 11F)"]
        direction LR
        q1_in["Embed"] --> q1_p["P4 (v0..3)"] --> q1_a1["A4 #1 (v4..7)"] --> q1_a2["A4 #2 (v8..11)"] --> q1_a3["A4 #3 (v12..15)"] --> q1_a4["A4 #4 (v16..19)"] --> q1_b1["B4 #1 (v20..23)"] --> q1_b2["B4 #2 (v24..27)"] --> q1_m1["M4 #1 (v28..31)"] --> q1_m2["M4 #2 (v32..35)"] --> q1_c["C8 (v36..43)"] --> q1_out["RMSNorm + Tied LM Head"]
    end

    subgraph Q2["Q2: Nested Candidate — P4 ((A4)^2 B4 M4)^2 C8 (44 visits, 33L + 11F)"]
        direction LR
        q2_in["Embed"] --> q2_p["P4 (v0..3)"]
        q2_p --> q2_a1["Outer 1: A4 #1 (v4..7)"] --> q2_a2["A4 #2 (v8..11)"] --> q2_b1["B4 #1 (v12..15)"] --> q2_m1["M4 #1 (v16..19)"]
        q2_m1 --> q2_a3["Outer 2: A4 #3 (v20..23)"] --> q2_a4["A4 #4 (v24..27)"] --> q2_b2["B4 #2 (v28..31)"] --> q2_m2["M4 #2 (v32..35)"]
        q2_m2 --> q2_c["C8 (v36..43)"] --> q2_out["RMSNorm + Tied LM Head"]
    end

    subgraph Diag["Strictly Read-Only Visit-Resolved BPD Observer (writes_enabled=False, steers_model=False)"]
        obs["Detached Visit Telemetry: ||h_v||, ||delta_h_v||, cross-visit cos(p,k), M4 boundary stats"]
    end

    q0_m -. "detached read-only (v15)" .-> obs
    q1_m1 -. "detached read-only (v31)" .-> obs
    q1_m2 -. "detached read-only (v35)" .-> obs
    q2_m1 -. "detached read-only (v19)" .-> obs
    q2_m2 -. "detached read-only (v35)" .-> obs
```

---

## 3. Colab TPU v5e-1 XLA Architecture (`xla_delta_rule.py` + `StaticVisitIndexedHybridCache`)

```mermaid
flowchart LR
    V["Logical Visit v (0..43) executing Physical Block p (0..23)"] --> Scope["cache.visit_scope(v, p) asserts schedule[v] == p"]
    Scope --> Split{"Block Type at p"}
    Split -- "linear_attention (33 visits)" --> LinSlot["XLA Nilpotent GatedDeltaNet: (I+L)^-1 via 6x 64x64 MXU matmuls + Slot v LinearAttentionLayer (conv [B,D,4] + S [B,16,128,128] FP32)"]
    Split -- "full_attention (11 visits)" --> FullSlot["Slot v StaticKVVisitLayer (fixed [B,2,L_max,256] BF16 + index_copy_ + static causal mask)"]
    BadCache["Stock 24-slot DynamicCache or Cross-Arm Cache"] -. "ValueError (FAIL CLOSED)" .-> Reject["Refused before layer execution"]
```

- **Why stock `DynamicCache` is unsafe on `Q1`/`Q2`:** Physical block `p = 4` (linear) and `p = 7` (full) each own a single slot in stock `DynamicCache`. Re-entering `p = 4` on visit 2 would corrupt conv and DeltaNet recurrent states; re-entering `p = 7` would double-append K/V on the sequence axis.
- **Why TPU v5e needs `xla_chunk_gated_delta_rule` + `StaticVisitIndexedHybridCache` + `KahanBF16AdamW`:**
  1. `flash-linear-attention` is CUDA/Triton-only; replacing `torch.linalg.solve_triangular` with exact 6-step nilpotent squaring `(I+L)^{-1} = (I-L)(I+L^2)(I+L^4)(I+L^8)(I+L^{16})(I+L^{32})` executes purely on TPU v5e MXUs (`< 1e-5` FP32 parity to stock).
  2. `StaticVisitIndexedHybridCache` keeps decode KV shapes fixed (`index_copy_` + fixed additive causal mask) so XLA compiles once instead of recompiling per generated token.
  3. `KahanBF16AdamW` with persistent 0-D tensor LR/step keeps static HBM at `7.01 GiB` (`~11.0 GiB / 15.7 GiB` peak at `micro_bs=4, seq_len=1024`) with FP32-equivalent small-LR updates and single XLA compilation.

---

## 4. Visual Schematic

![QWEN-GIMME-01 LSA Execution Graphs](lsa_diagram.svg)
