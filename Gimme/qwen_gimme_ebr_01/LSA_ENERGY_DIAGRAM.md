# QWEN-GIMME-EBR-01 — LSA Architecture Calculus & Dynamical Diagrams

**Parent Backbone:** Frozen banked `60M Q2_ord` (`Qwen/Qwen3.5-0.8B @ 2fc06364715b967f1860aea9cf38778875588b17`, 24 physical blocks: 18 GatedDeltaNet `linear_attention` + 6 `full_attention`, `hidden_size=1024`, `weights_sha256=26cdcd9f34726353ad2c406374eb43be3f80da7b2df41cc9ed43a7eb9a078b73`).  
**Notation Reference:** `LoopedTransformers @ 47c7b70d` (`docs/lsa_typed_architecture_calculus_v0.md`, December 25, 2026 EBR addendum).

---

## 1. LSA Execution Graphs & Dynamical Signatures

| Arm | LSA Word (`[G, K, N]`) | Physical Blocks | Transformer Visits (`L+F`) | Refinement Operator (`k × s`) | Dynamical Signature $\mathsf{D}=(\mathcal{X}, U, \mathcal{F}, J)$ |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`Q0` (Stock Anchor)** | `P4 A4 B4 M4 C8` `[G=id, K=visit-hybrid(24), N=pre-RMS]` | 24 | 24 (`18L+6F`) | `0` | 1-pass feedforward hybrid causal backbone |
| **`Q1` (Flat Control)** | `P4 A4^4 B4^2 M4^2 C8` `[G=id, K=visit-hybrid(44), N=pre-RMS]` | 24 | 44 (`33L+11F`) | `0` | Stage-sequential unnested 44-visit recurrence |
| **`Q2` (Frozen Parent)** | `P4 ((A4)^2 B4 M4)^2 C8` `[G=id, K=visit-hybrid(44), N=pre-RMS]` | 24 | 44 (`33L+11F`) | `0` | Nested 2-cycle recurrence (`M4` exits at visits `19, 35`) |
| **`E1` (Energy Meta-Coda)** | `P4 ((A4)^2 B4 M4 M_E)^2 C8` `[G=id+M_E, K=visit-hybrid(44), N=RMS-sphere]` | 24 + `E_phi` | 44 (`33L+11F`) | `1 × 2 = 2` | $\mathcal{X}=S^{d-1}_{\text{RMS}}\times \text{scale}$, $U=u_{P4}$, $\mathcal{F}=\Pi_{\mathcal{M}}(z-\alpha\operatorname{clip}(\nabla_{\mathcal{M}} E_\phi(z;u)))$ at outer boundary |
| **`O1_param` / `O1_flop`** | `P4 ((A4)^2 B4 M4 M_O)^2 C8` `[G=id+M_O, K=visit-hybrid(44), N=RMS-sphere]` | 24 + `f_theta` | 44 (`33L+11F`) | `1 × 2 = 2` | Matched ordinary tangent residual field (no scalar $E$, no $\nabla_h E$) |
| **`E2_aug` (Secondary Loop, Frozen-Safe)** | `P4 ((A4)^2 (G_E)^4 B4 M4)^2 C8` `[G=id+G_E^4, K=visit-hybrid(44), N=RMS-sphere]` | 24 + `E_phi` | 44 (`33L+11F`) | `4 × 2 = 8` | Alternates inner `(A4)^2` with $k=4$ energy-gradient steps at visits `11, 27`; reduces identically to frozen `Q2` at $\alpha=0$ |
| **`O2_param` / `O2_flop` / `O2_deep`** | `P4 ((A4)^2 (F_O)^k B4 M4)^2 C8` | 24 + `f_theta` | 44 (`33L+11F`) | `4×2=8` (`6×2=12` deep) | Param-matched (`d=180, k=4`), FLOP-matched (`d=274, k=4`), and depth-FLOP-matched (`d=180, k=6`) ordinary secondary loops |
| **`E2_replace` (Literal Replacement)** | `P4 ((A4)^2 (G_E)^4)^2 C8` `[G=id+G_E^4, K=visit-hybrid(28), N=RMS-sphere]` | 24 (`16` active) + `E_phi` | 28 (`21L+7F`) | `4 × 2 = 8` | Drops `B4 M4`, saving `28.2%` FLOPs & `36.4%` cache; requires Stage-2 `C8` re-adaptation (cannot run zero-shot on frozen `Q2`) |

---

## 2. Structural Comparison Diagram

```mermaid
flowchart LR
    subgraph FrozenParent["Frozen Banked 60M Q2_ord Parent (requires_grad=False)"]
        P4["P4 (0..3)\nPrelude\nCapture u"]
        A0["(A4)^2\nInner Core c0\nvisits 4..11"]
        B0["B4 + M4\nIntegrator/Meta c0\nvisits 12..19"]
        A1["(A4)^2\nInner Core c1\nvisits 20..27"]
        B1["B4 + M4\nIntegrator/Meta c1\nvisits 28..35"]
        C8["C8 (16..23)\nTerminal Coda\nvisits 36..43"]
        HEAD["Frozen RMSNorm\n+ Tied lm_head\n(248,320 vocab)"]
    end

    P4 --> A0 --> B0 --> A1 --> B1 --> C8 --> HEAD

    subgraph E1Branch["Hypothesis E1: Energy Meta-Coda (k=1 at outer boundary)"]
        ME0["M_E (1 step)\nvisit 19\n-alpha * grad_M E(z; u)"]
        ME1["M_E (1 step)\nvisit 35\n-alpha * grad_M E(z; u)"]
    end

    subgraph E2Branch["Hypothesis E2: Energy Secondary Loop (k=4 dynamical operator)"]
        GE0["(G_E)^4\nafter visit 11\n4x Riemannian grad_M E"]
        GE1["(G_E)^4\nafter visit 27\n4x Riemannian grad_M E"]
    end

    B0 -. "E1 boundary hook" .-> ME0 -.-> A1
    B1 -. "E1 boundary hook" .-> ME1 -.-> C8
    A0 -. "E2 inner-exit hook" .-> GE0 -.-> B0
    A1 -. "E2 inner-exit hook" .-> GE1 -.-> B1
    P4 -. "Fixed forcing anchor u" .-> ME0
    P4 -. "Fixed forcing anchor u" .-> GE0
```

## 3. Hybrid Cache & Scale-Preservation Invariants

1. **Scale-preserving spherical update:** Pretrained Qwen3.5 hidden states have layer-dependent RMS norms (`~2.0` at visit 19, `~3.5` at visit 43). Raw unit-sphere projection would break frozen `C8` and `lm_head`. Every refiner computes:
   $$z_{\text{hat}} = \frac{h}{\operatorname{RMS}(h)},\qquad z_{\text{next}} = \Pi_{\mathcal{M}}\!\left(z_{\text{hat}} - \alpha\,\operatorname{clip}(\nabla_{\mathcal{M}} E_\phi(z_{\text{hat}}; u_{\text{hat}}))\right),\qquad h_{\text{out}} = h + m_{\text{active}}(z_{\text{next}} - z_{\text{hat}})\operatorname{RMS}(h)$$
   When $m_{\text{active}}=0$ (`zero_init=True`), $h_{\text{out}} \equiv h$ **bit-for-bit (`0.0` logit diff)**.
2. **Exact `VisitIndexedHybridCache` invariance:** Because both $M_E$ and $(G_E)^k$ act pointwise across sequence positions $t$ conditioned only on $(h_t, u_t)$, prefill + incremental single-token decode with `VisitIndexedHybridCache` (33 GatedDeltaNet + 11 FullAttn slots for `Q2`/`E1`/`E2_aug`; 21 + 7 slots for `E2_replace`) maintains exact numerical parity with `use_cache=False`, and cross-schedule cache reuse fails closed (`ValueError`).
