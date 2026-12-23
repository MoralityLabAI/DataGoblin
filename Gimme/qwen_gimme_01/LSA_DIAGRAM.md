# QWEN-GIMME-01 — Loop Schedule Algebra (LSA) & Visit-Indexed Hybrid Cache Diagram

> **Architecture Status:** Proposed comparison (`Q2` nested vs `Q1` flat vs `Q0` stock). **Not yet an established winner.** Low-bit / ternary / 1-bit conversion is strictly excluded from this study.

## 1. Physical Block Partition (32 Unmodified Qwen3.5-4B Text Blocks)

All 32 physical decoder blocks of `Qwen/Qwen3.5-4B` (`revision=c7429d5a8ed57f4a9cfdaf1af76a8943eba0ae97`) are preserved verbatim with zero weight duplication (`4,205,751,296` unique text parameters; `333,514,240` vision params and `mtp.*` excluded). Every stage boundary aligns cleanly with Qwen3.5's `3:1` hybrid attention period (`3 × GatedDeltaNet linear_attention + 1 × gated full_attention`):

| Stage | Physical Blocks | Hybrid Composition | Role | Q0 Visits | Q1 Visits | Q2 Visits |
|---|---|---|---|---:|---:|---:|
| **`P4`** | `0..3` (4 blocks) | `3 linear + 1 full` (`L3`) | Lexical/context prelude | `4` (`1×`) | `4` (`1×`) | `4` (`1×`) |
| **`A8`** | `4..11` (8 blocks) | `6 linear + 2 full` (`L7, L11`) | Fast inner-loop refinement | `8` (`1×`) | `32` (`4×`) | `32` (`4×`) |
| **`B8`** | `12..19` (8 blocks) | `6 linear + 2 full` (`L15, L19`) | Slow integrator | `8` (`1×`) | `16` (`2×`) | `16` (`2×`) |
| **`M4`** | `20..23` (4 blocks) | `3 linear + 1 full` (`L23`) | Existing 4-block candidate meta-coda | `4` (`1×`) | `8` (`2×`) | `8` (`2×`) |
| **`C8`** | `24..31` (8 blocks) | `6 linear + 2 full` (`L27, L31`) | Terminal output coda | `8` (`1×`) | `8` (`1×`) | `8` (`1×`) |
| **Total** | **32 unique blocks** | **24 linear + 8 full** | **Zero extra weights (`4.206B`)** | **32 (`24L+8F`)** | **68 (`51L+17F`)** | **68 (`51L+17F`)** |

---

## 2. Execution Graph Comparison (`Q0` vs `Q1` vs `Q2`) + Read-Only BPD Observer

```mermaid
flowchart TB
    subgraph Shared["Unmodified Physical Weight Pool (32 Qwen3.5-4B Text Blocks, 4.206B Unique Params)"]
        WP4["P4: Blocks 0..3 (3 Lin + 1 Full)"]
        WA8["A8: Blocks 4..11 (6 Lin + 2 Full)"]
        WB8["B8: Blocks 12..19 (6 Lin + 2 Full)"]
        WM4["M4: Blocks 20..23 (3 Lin + 1 Full, Meta-Coda)"]
        WC8["C8: Blocks 24..31 (6 Lin + 2 Full)"]
    end

    subgraph Q0["Q0: Stock Control — P4 A8 B8 M4 C8 (32 visits, 24L + 8F)"]
        direction LR
        q0_in["Embed"] --> q0_p["P4 (v0..3)"] --> q0_a["A8 (v4..11)"] --> q0_b["B8 (v12..19)"] --> q0_m["M4 (v20..23)"] --> q0_c["C8 (v24..31)"] --> q0_out["RMSNorm + Tied LM Head"]
    end

    subgraph Q1["Q1: Flat Matched Control — P4 A8^4 B8^2 M4^2 C8 (68 visits, 51L + 17F)"]
        direction LR
        q1_in["Embed"] --> q1_p["P4 (v0..3)"] --> q1_a1["A8 #1 (v4..11)"] --> q1_a2["A8 #2 (v12..19)"] --> q1_a3["A8 #3 (v20..27)"] --> q1_a4["A8 #4 (v28..35)"] --> q1_b1["B8 #1 (v36..43)"] --> q1_b2["B8 #2 (v44..51)"] --> q1_m1["M4 #1 (v52..55)"] --> q1_m2["M4 #2 (v56..59)"] --> q1_c["C8 (v60..67)"] --> q1_out["RMSNorm + Tied LM Head"]
    end

    subgraph Q2["Q2: Nested Candidate — P4 ((A8)^2 B8 M4)^2 C8 (68 visits, 51L + 17F)"]
        direction LR
        q2_in["Embed"] --> q2_p["P4 (v0..3)"]
        q2_p --> q2_a1["Outer 1: A8 #1 (v4..11)"] --> q2_a2["A8 #2 (v12..19)"] --> q2_b1["B8 #1 (v20..27)"] --> q2_m1["M4 #1 (v28..31)"]
        q2_m1 --> q2_a3["Outer 2: A8 #3 (v32..39)"] --> q2_a4["A8 #4 (v40..47)"] --> q2_b2["B8 #2 (v48..55)"] --> q2_m2["M4 #2 (v56..59)"]
        q2_m2 --> q2_c["C8 (v60..67)"] --> q2_out["RMSNorm + Tied LM Head"]
    end

    subgraph Diag["Strictly Read-Only Visit-Resolved BPD Observer (writes_enabled=False, steers_model=False)"]
        obs["Detached Visit Telemetry: ||h_v||, ||delta_h_v||, cross-visit cos(p,k), M4 boundary stats"]
    end

    q0_m -. "detached read-only" .-> obs
    q1_m1 -. "detached read-only (v55)" .-> obs
    q1_m2 -. "detached read-only (v59)" .-> obs
    q2_m1 -. "detached read-only (v31)" .-> obs
    q2_m2 -. "detached read-only (v59)" .-> obs
```

---

## 3. Visit-Indexed Hybrid Cache Isolation (`VisitIndexedHybridCache`)

```mermaid
flowchart LR
    V["Logical Visit v (0..67) executing Physical Block p (0..31)"] --> Scope["cache.visit_scope(v, p) asserts schedule[v] == p"]
    Scope --> Split{"Block Type at p"}
    Split -- "linear_attention (51 visits)" --> LinSlot["Slot v: Independent LinearAttentionLayer (conv_state [B,D,4] + DeltaNet S [B,32,128,128] FP32)"]
    Split -- "full_attention (17 visits)" --> FullSlot["Slot v: Independent DynamicLayer (K,V [B,4,T,256] BF16)"]
    BadCache["Stock 32-slot DynamicCache or Cross-Arm Cache"] -. "ValueError (FAIL CLOSED)" .-> Reject["Refused before layer execution"]
```

- **Why physical-layer caching is unsafe:** In stock `DynamicCache`, physical block `p = 4` (linear) and `p = 7` (full) each own a single slot. Re-entering `p = 4` on visit 2 would concatenate visit 1's conv state and seed visit 2's DeltaNet with visit 1's recurrent state; re-entering `p = 7` would append visit 2's K/V onto visit 1's sequence dimension.
- **`VisitIndexedHybridCache` invariant:** Allocates `68` independent visit slots (`51` `LinearAttentionLayer` + `17` `DynamicLayer`) bound to the schedule's SHA-256 `fingerprint`, preserving exact parity between `use_cache=False` and prefill + single-token decode (`use_cache=True`), and reducing to exact stock `DynamicCache` behavior at `(d_in=1, d_out=1)`.

---

## 4. Visual Schematic

![QWEN-GIMME-01 LSA Execution Graphs](lsa_diagram.svg)
