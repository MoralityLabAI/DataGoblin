# QWEN-GIMME-EBR-01 — Embedded Energy vs. Secondary Energy Recurrence on Frozen Qwen3.5-0.8B Nested Parent

**Date:** 2026-12-25  
**Compute Envelope:** CPU-only (`0 MiB` discrete GPU VRAM, **`0` Colab CU**, `0` new full-model GPU training, `confirm_sealed` untouched).  
**Frozen Common Parent:** Banked `60M Q2_ord` (`Qwen/Qwen3.5-0.8B @ 2fc06364715b967f1860aea9cf38778875588b17`, `P4 ((A4)^2 B4 M4)^2 C8`, `44` visits, `752,393,024` unique tied parameters, `weights_sha256 = 26cdcd9f34726353ad2c406374eb43be3f80da7b2df41cc9ed43a7eb9a078b73`).  
**Pinned References:**
- Qwen Gimme package: `MoralityLabAI/DataGoblin` PR `#379` (`Gimme/qwen_gimme_01/`, `Gimme/qwen_gimme_02/`)
- LSA energy recurrence calculus: `MoralityLabAI/LoopedTransformers @ 47c7b70d` (`docs/lsa_typed_architecture_calculus_v0.md`, Dec 25, 2026 addendum)
- Energy-Based Reasoners (EBR): Chen et al., `arXiv:2611.08977`
- `BLC-16` negative diagnostic result: `MoralityLabAI/BPD @ 1b1b92b0` (`mechinterp/bpd/experiments/blc16/VERDICT.md`)

**Companion Artifacts:**
- [LSA_ENERGY_DIAGRAM.md](./LSA_ENERGY_DIAGRAM.md) — Typed LSA schedules, dynamical signatures, and hybrid-cache invariants
- [PREREGISTERED_MATRIX_AND_GPU_ESTIMATE.md](./PREREGISTERED_MATRIX_AND_GPU_ESTIMATE.md) — Exact parameter/FLOP accounting, preregistered gates, and itemized conditional RTX 5080 / H100 GPU estimate
- [receipts/PARENT_VERIFICATION_RECEIPT.json](./receipts/PARENT_VERIFICATION_RECEIPT.json) — SHA-256 verification of all 4 banked parents cross-checked against `r2_master_summary.json`
- [receipts/LIVE_08B_WRAPPER_RECEIPT.json](./receipts/LIVE_08B_WRAPPER_RECEIPT.json) — Real `0.8B` zero-init bitwise parity & `VisitIndexedHybridCache` verification
- [receipts/OFFLINE_FEASIBILITY_RECEIPT.json](./receipts/OFFLINE_FEASIBILITY_RECEIPT.json) & [receipts/COMPUTE_ACCOUNTING.json](./receipts/COMPUTE_ACCOUNTING.json) — Full 11-arm × 3-seed offline study & CPU timing receipts

---

## Executive Verdict

> **STAGE-1 OFFLINE VERDICT: `NO-GO / HOLD` ON STAGE-2 GPU INTEGRATION (`0 / 5` NON-COMPENSATORY PROMOTION GATES PASSED — `0` GPU HOURS SPENT).**
>
> 1. **Neither `E1` (boundary energy meta-coda) nor `E2` (secondary energy loop) statistically beats the frozen `60M Q2_ord` nested parent OR matched ordinary refinement controls (`O1`/`O2`) on unseen held-out roots (`N = 96` reasoning, `N = 32` retention, 3 seeds, exact full-`248,320`-vocab frozen readout).** The strongest overall arm on both held-out reasoning (**`23.61% ± 1.77%`**) and benign retention (**`57.29%`**) is an **ordinary matched control (`O2_deep_ctrl`)**, not an energy module.
> 2. **Boundary (`E1`) vs. Secondary Loop (`E2`) answer:** On frozen cached latent traces, iterating a `k=4` secondary energy loop `(G_E)^4` (`E2`, `4×` refinement FLOPs) gives **no accuracy gain over single-step boundary `E1`** (`E2_ebr - E1_ebr = -1.39 pp`, `95% CI [-6.60, +3.82] pp`; `E2_ce - E1_ce = +1.04 pp`, `95% CI [-3.12, +5.56] pp`), while **increasing retention KL divergence `5×`** (`0.0137` vs `0.0028` nats) and **increasing low-energy false consistency** (`84.5%` vs `72.3%`). The one genuine structural advantage observed for `E1` is **`5×–6×` tighter retention KL** (`0.0026–0.0028` nats vs `0.0163–0.0221` for ordinary `O1`/`O2`), reflecting conservative manifold adherence — but that does not translate into a statistically qualified accuracy gain or Pareto frontier improvement once `∇_z E` runtime cost is counted.
> 3. **`BLC-16` negative confidence-certificate result is directly corroborated on Qwen3.5-0.8B latents:** Across all 6 energy arms, raw `-E` AUROC is chance-level (`0.457–0.524`), raw `-||∇_M E||` AUROC is sub-chance (`0.391–0.443`), **`79.4%–95.1%` of wrong predictions satisfy dev-calibrated solved energy/gradient thresholds** (severe false consistency), and dev-fitted `+energy - base` `1 - Brier` is **negative on `4/6` arms** and `8×–16×` below the `0.02` mechanistic floor on the remaining `2/6`.
> 4. **Autograd runtime penalty hidden by FLOP-only accounting:** Even when `O1_flop` and `O2_flop` match `E1`/`E2` analytic FLOPs (`E_fwd + grad_z E`) within `0.14%`, eager `torch.autograd.grad` makes `E1` **`2.54×` slower** (`8.72 ms` vs `3.43 ms` per 16 tokens) and `E2_secondary_aug` **`1.64×` slower** (`19.07 ms` vs `11.60 ms`) in CPU inference wall-clock.

---

## 1. Frozen Parent SHA-256 & Real-0.8B Wrapper Qualification

All four banked `QWEN-GIMME-02` BF16 checkpoints passed `9/9` integrity, manifest, config, schedule-fingerprint, and `r2_master_summary.json` cross-checks (`receipts/PARENT_VERIFICATION_RECEIPT.json`):

| Parent Key | Role | LSA Word (`Visits`) | Steps / Cum. Pos | Exact Bytes | Verified `weights_sha256` |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`60m_q2_ord`** | **Primary Frozen Parent** | `P4 ((A4)^2 B4 M4)^2 C8` (`44v`) | `916` / `60.00M` | `1,504,827,520` | `26cdcd9f34726353ad2c406374eb43be3f80da7b2df41cc9ed43a7eb9a078b73` |
| `10m_q0` | Stock Anchor Control | `P4 A4 B4 M4 C8` (`24v`) | `305` / `10.00M` | `1,504,827,520` | `ffdc4cc0ea845e14442947b8078b55d169e711b5882c7397c079f23981e4bd4b` |
| `60m_q1_ord` | Flat Recurrence Control | `P4 A4^4 B4^2 M4^2 C8` (`44v`) | `916` / `60.00M` | `1,504,827,520` | `8883a29dfbd05607702ab77e48a2b9adccc691cf83d7a37d0af0e6beae5073b8` |
| `30m_q2_ord` | Pre-Specialist Reference | `P4 ((A4)^2 B4 M4)^2 C8` (`44v`) | `610` / `29.99M` | `1,504,827,520` | `947c2e5bcf074ef5a0a90b1be88af3a2fb91375696f4535b665c6abd773c3180` |

**Real-0.8B `RecurrentQwen35EBRWrapper` & CPU Test Qualification:**
- `test_qwen_gimme_ebr_01.py`: **`6/6` passed** (zero-init `0.0` parity across all 7 modules, FP32 `VisitIndexedHybridCache` prefill+decode parity `< 5e-5` across `Q2`, `E1`, `E2_aug`, `E2_replace`, fail-closed cross-schedule cache rejection, second-order `create_graph=True` gradient flow with `parent_trainable_params == 0`, tangent orthogonality `< 1e-6`, small-step energy descent `>= 95%`, `< 1%` parameter/FLOP matching, and 100% fixture lineage disjointness).
- Live `0.8B` `60m_q2_ord` verification (`receipts/LIVE_08B_WRAPPER_RECEIPT.json`):
  - **Zero-init parity:** Exact bitwise **`0.0`** max absolute logit diff across `E1`, `O1_param`, `O1_flop`, `E2`, `O2_param`, `O2_flop` with `parent_strictly_frozen = true` and `all_repeated_visits_share_exact_data_ptr = true`.
  - **Hybrid attention + GatedDeltaNet `VisitIndexedHybridCache` parity (BF16, 28-tok prefill + 4-tok decode):** `E1_metacoda` (`cos = 0.999787`, `44` slots = `33L + 11F`), `E2_secondary_aug` (`cos = 0.999790`, `44` slots), `E2_secondary_replace` (`cos = 0.999898`, `28` slots = `21L + 7F`), matching unmodified `Q2` BF16 cache precision, with cross-schedule cache reuse strictly rejected (`ValueError`).

---

## 2. Offline Cached-Latent-Trace Results (Four Axes Reported Separately)

**Setup:** Frozen `60m_q2_ord` traces extracted at answer-decision position `T-1` (`visits 3, 11, 19, 27, 35, 43`, `13.37 MB` cache, `sha256 = fa74c35d990ef121...`) over strictly disjoint splits (`train = 192`, `dev = 64`, `heldout = 128`, seed band `[81001..81999]`, zero overlap with R1/R2/sealed). Modules trained for `45` epochs across 3 seeds (`42, 137, 2026`), early-stopped strictly on `dev`, and evaluated ONCE on unseen `heldout` through the **exact frozen `248,320`-vocab `Qwen3_5RMSNorm + tied lm_head`**.

### Axis A & C — Verified Correctness & Benign Retention (`Heldout N = 128`: `32` / Family, 3-Seed Mean ± Std)

| Arm | Type | Reasoning Opt Exact (`N=96`) | Full-248k Greedy (`N=96`) | State Track (`N=32`) | Stagecraft (`N=32`) | Exact CSP (`N=32`) | `Δ` vs `Q2` (95% CI, sign `p`) | Retention Exact (`N=32`) | Ret. KL vs `Q2` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Q0_stock` (`10m_q0`)** | Anchor (`24v`) | `20.83%` | `21.88%` | — | — | — | `+2.08 pp` (`[-8.33, +11.46]`) | `59.38%` | — |
| **`Q1_flat` (`60m_q1_ord`)** | Anchor (`44v`) | `18.75%` | `18.75%` | — | — | — | `+0.00 pp` (`[-3.12, +3.12]`) | `68.75%` | — |
| **`30m_q2_ord`** | Anchor (`44v`) | `21.88%` | `21.88%` | — | — | — | `+3.12 pp` (`[-2.08, +8.33]`) | `53.12%` | — |
| **`Q2_nested_parent` (`60m_q2_ord`)** | **Frozen Parent** | **`18.75%`** | **`19.79%`** | `3.12%` | `21.88%` | **`31.25%`** | `0.00 pp` (baseline) | **`56.25%`** | `0.0000` |
| **`E1_ce`** | Energy `k=1` | `21.87% ± 1.48%` | `21.87%` | `13.5%` | `28.1%` | `24.0%` | `+3.12 pp` (`[-5.21, +11.11]`, `0.327`) | `53.12%` | **`0.0026`** |
| **`E1_ebr`** | Energy `k=1` + EBR | `23.26% ± 2.73%` | `23.26%` | `14.6%` | `28.1%` | `27.1%` | `+4.51 pp` (`[-3.47, +12.50]`, `0.061`) | `55.21%` | **`0.0028`** |
| **`E1_boundary_ctx`** | Energy `k=1` (`M4` ctx) | `21.88% ± 0.85%` | `21.88%` | `14.6%` | `28.1%` | `22.9%` | `+3.12 pp` (`[-5.90, +11.81]`, `0.327`) | `53.12%` | **`0.0028`** |
| `O1_param` | Ord. `k=1` (param) | `21.53% ± 1.77%` | `21.53%` | `14.6%` | `28.1%` | `21.9%` | `+2.78 pp` (`[-6.60, +12.50]`, `0.424`) | `53.12%` | `0.0181` |
| `O1_flop` | Ord. `k=1` (FLOP) | `20.14% ± 0.49%` | `20.14%` | `10.4%` | `28.1%` | `21.9%` | `+1.39 pp` (`[-7.65, +10.76]`, `0.678`) | `54.16%` | `0.0163` |
| **`E2_ce`** | Energy `k=4` | `22.92% ± 0.85%` | `22.92%` | **`18.8%`** | `28.1%` | `21.9%` | `+4.17 pp` (`[-5.56, +14.24]`, `0.424`) | `53.12%` | `0.0141` |
| **`E2_ebr`** | Energy `k=4` + EBR | `21.88% ± 1.70%` | `21.88%` | `15.6%` | `28.1%` | `21.9%` | `+3.12 pp` (`[-6.25, +12.85]`, `0.424`) | `53.12%` | `0.0137` |
| **`E2_inner_ctx`** | Energy `k=4` (`A4²` ctx) | `22.92% ± 0.00%` | `22.92%` | **`18.8%`** | `28.1%` | `21.9%` | `+4.17 pp` (`[-5.56, +14.24]`, `0.424`) | `53.12%` | `0.0122` |
| `O2_param` | Ord. `k=4` (param) | `21.18% ± 2.60%` | `20.84%` | `13.5%` | `29.2%` | `20.8%` | `+2.43 pp` (`[-6.94, +12.15]`, `0.377`) | `54.16%` | `0.0179` |
| `O2_flop` | Ord. `k=4` (FLOP) | `21.18% ± 2.46%` | `20.84%` | `11.5%` | `28.1%` | `24.0%` | `+2.43 pp` (`[-6.25, +11.11]`, `0.281`) | `55.21%` | `0.0189` |
| **`O2_deep_ctrl`** | **Ord. `k=6` (param+FLOP)** | **`23.61% ± 1.77%`** | `22.92%` | `13.5%` | **`30.2%`** | `27.1%` | `+4.86 pp` (`[-2.78, +12.50]`, `0.143`) | **`57.29%`** | `0.0221` |

### Head-to-Head Paired Contrasts (Heldout `N = 96` Reasoning Roots)

| Contrast | Mean Diff | Paired 95% Bootstrap CI | Excludes 0? | W / L / T | Two-Sided Sign `p` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `E1_ce − O1_param` | `+0.35 pp` | `[-4.17, +4.86] pp` | **No** | `10 / 8 / 78` | `0.8145` |
| `E1_ce − O1_flop` | `+1.74 pp` | `[-2.78, +6.25] pp` | **No** | `10 / 6 / 80` | `0.4545` |
| `E1_ebr − O1_param` | `+1.74 pp` | `[-4.17, +7.29] pp` | **No** | `15 / 8 / 73` | `0.2100` |
| `E1_ebr − O1_flop` | `+3.12 pp` | `[-2.78, +8.68] pp` | **No** | `16 / 8 / 72` | `0.1516` |
| `E2_ce − O2_param` | `+1.74 pp` | `[-2.43, +6.60] pp` | **No** | `8 / 7 / 81` | `1.0000` |
| `E2_ce − O2_flop` | `+1.74 pp` | `[-3.47, +6.95] pp` | **No** | `11 / 9 / 76` | `0.8238` |
| **`E2_ce − O2_deep_ctrl`** | **`-0.69 pp`** | `[-6.25, +5.56] pp` | **No** | `15 / 19 / 62` | `0.6076` |
| **`E2_ebr − O2_deep_ctrl`** | **`-1.74 pp`** | `[-7.29, +4.17] pp` | **No** | `14 / 20 / 62` | `0.3915` |
| **`E2_ce − E1_ce`** (Secondary vs Boundary) | `+1.04 pp` | `[-3.12, +5.56] pp` | **No** | `8 / 9 / 79` | `1.0000` |
| **`E2_ebr − E1_ebr`** (Secondary vs Boundary) | **`-1.39 pp`** | `[-6.60, +3.82] pp` | **No** | `9 / 13 / 74` | `0.5235` |
| `E2_inner_ctx − E1_boundary_ctx` | `+1.04 pp` | `[-3.12, +5.56] pp` | **No** | `7 / 5 / 84` | `0.7744` |

### Axis B — False Consistency & `BLC-16` Certificate Audit (Dev-Fitted Probes, Zero Refit on Heldout)

| Energy Arm | Decoy Trap Rate (`decoy \| wrong`) | `FC(low E)` | `FC(small ∇_M E)` | `FC(either)` | Raw `-E` AUROC | Raw `-‖∇_M E‖` AUROC | `base` 1-Brier (AUROC) | `+energy` 1-Brier (AUROC) | `energy − base` | `energy − shuf` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q2_nested_parent` | `43.6%` (`76%` Stg, `55%` CSP) | — | — | — | — | — | — | — | — | — |
| **`E1_ce`** | `40.0%` | `63.3%` | `72.1%` | `87.2%` | `0.5235` | `0.3910` | `0.83171` (`0.6334`) | `0.82985` (`0.6499`) | **`-0.00185`** | `+0.00604` |
| **`E1_ebr`** | `42.6%` | `72.3%` | `66.5%` | **`93.5%`** | `0.4781` | `0.4115` | `0.82118` (`0.6169`) | `0.82240` (`0.6105`) | `+0.00122` | `+0.01345` |
| **`E1_boundary_ctx`** | `40.4%` | `67.6%` | `57.4%` | **`95.1%`** | `0.4698` | `0.4061` | `0.82683` (`0.6146`) | `0.82934` (`0.6334`) | `+0.00251` | `+0.01024` |
| **`E2_ce`** | `41.0%` | `78.9%` | `64.5%` | `79.4%` | `0.4789` | `0.4377` | `0.81826` (`0.5652`) | `0.80953` (`0.5729`) | **`-0.00873`** | **`-0.00473`** |
| **`E2_ebr`** | `41.8%` | **`84.5%`** | `63.4%` | `84.5%` | `0.4572` | `0.4425` | `0.82731` (`0.5780`) | `0.82321` (`0.5804`) | **`-0.00410`** | `+0.00144` |
| **`E2_inner_ctx`** | `40.5%` | `71.2%` | `66.7%` | `87.8%` | `0.4834` | `0.4390` | `0.82096` (`0.5508`) | `0.81578` (`0.5684`) | **`-0.00518`** | **`-0.00446`** |

### Axis D — Full Inference Cost Summary (`E_fwd + grad_z E` + Measured CPU Latency)

- Full analytic + empirical table is in [PREREGISTERED_MATRIX_AND_GPU_ESTIMATE.md](./PREREGISTERED_MATRIX_AND_GPU_ESTIMATE.md) and [receipts/COMPUTE_ACCOUNTING.json](./receipts/COMPUTE_ACCOUNTING.json).
- `E1` adds `590,593` params (`+0.0785%`) and `3.672M` FLOP/tok (`+0.151%` vs `Q2`: `2.360M` `E_fwd` + `1.312M` `grad_z E`), yet runs **`2.54×` slower** on CPU than FLOP-matched `O1_flop` (`545.0` vs `214.3 µs/tok`) due to eager autograd overhead.
- `E2_secondary_aug` adds `590,596` params (`+0.0785%`) and `14.688M` FLOP/tok (`+0.604%` vs `Q2`: `9.441M` `E_fwd` + `5.247M` `grad_z E`), running **`1.64×` slower** than FLOP-matched `O2_flop` (`1191.9` vs `725.3 µs/tok`) and **`1.26×` slower** than higher-scoring `O2_deep_ctrl` (`947.4 µs/tok`).
- `E2_secondary_replace` (`P4 ((A4)^2 (G_E)^4)^2 C8`, `28` visits) cuts backbone FLOPs by `-28.16%` and hybrid cache by `-36.4%`, but cannot operate zero-shot atop frozen `Q2` without Stage-2 `C8` re-adaptation.

---

## 3. Non-Compensatory Gate Scorecard & Next-Step Recommendation

| Gate | Requirement | Stage-1 Result | Status |
| :---: | :--- | :--- | :---: |
| **G1** | Beat frozen `60M Q2_ord` (`95% CI > 0`, `>= +2 pp`) | Best energy `E1_ebr` `+4.51 pp` (`CI [-3.47, +12.50]`, `p=0.061`); `E2_ce` `+4.17 pp` (`CI [-5.56, +14.24]`) | **FAIL** |
| **G2** | Beat matched ordinary controls (`O1`/`O2`, `95% CI > 0`) | `E1_ebr - O1_flop` `+3.12 pp` (`CI [-2.78, +8.68]`); `E2_ce - O2_deep_ctrl` `-0.69 pp` (`CI [-6.25, +5.56]`) | **FAIL** |
| **G3** | False-consistency & `BLC-16` discipline | Decoy rate steady (`40–43%` vs `43.6%`), but `79.4%–95.1%` wrong states are low-E / small-grad; `4/6` energy probes negative (`1-Brier`), corroborating `BLC-16` | **CONDITIONAL (NO CERT)** |
| **G4** | Benign retention (`drop <= 2 pp`, `KL <= 0.15`) | `E1_ebr` passes (`-1.04 pp`, `KL=0.0028`); `E1_ce`/`E2_*` drop `-3.13 pp` (`53.12%` vs `56.25%`) | **MIXED (`E1_ebr` PASS / `E2` FAIL)** |
| **G5** | Cost-normalized `MAM-02` Pareto frontier | `O2_deep_ctrl` dominates all `E2` arms on accuracy, retention, decoy rate, AND runtime; `E1` pays `2.54×` autograd cost without statistically clearing `Q2` or `O1` | **FAIL** |

### Scientific Conclusion & Recommendation
1. **Do NOT launch Stage-2 GPU training (`HOLD / NO-GO`, saving `2.80` RTX 5080 hours / `0.72` H100 hours and `0` Colab CU).**
2. **Answering the core architectural question:** On a frozen mature nested recurrent LLM (`60M Q2_ord`), **neither boundary energy (`E1`) nor a secondary energy loop (`E2`) outperforms a matched ordinary residual refinement control** on multi-step state tracking, Stagecraft, or exact CSP. Single-token post-hoc latent refinement cannot recover missing multi-hop variable bindings that the frozen backbone failed to compute across earlier token positions (all arms remained trapped on `40–43%` naive/local-consistency decoys and degraded `exact_csp` from `31.25%` to `21–27%`). Between the two energy placements, **`E1` (boundary) is strictly cleaner than `E2` (secondary loop)** on frozen latents (`5×` lower retention KL, lower low-energy false consistency, lower cost), whereas iterating `(G_E)^4` on frozen latents does not behave as an independent second reasoning process.
3. **What would be required before ever revisiting energy recurrence on Gimme:** (i) sequence-level (multi-token) or explicit scratchpad/chain-of-thought state refinement rather than single-token final-state perturbation, (ii) analytic closed-form $\nabla_z E_\phi$ kernels to eliminate the `1.6×–2.5×` eager autograd runtime penalty, and (iii) keeping exact symbolic verifiers completely separate from learned energy per `BLC-16`.

---

## 4. Audited Shared-Root (`N=64`) Binary `k/48` & True Iso-FLOP Analysis (`Bo69` / `Bo141` vs. `CoT-48` / `CoT-160`)

**Root-Level Audit & Bug Fix (`shared_root_isocost.py`, [receipts/SHARED_ROOT_ISOCOST_RECEIPT.json](./receipts/SHARED_ROOT_ISOCOST_RECEIPT.json)):**
- Earlier 3-seed means over `48` shared reasoning roots produced increments of `1/144` (`21.53%`, `19.44%`, `15.97%`) and introduced fractional sign-test distortion when contrasting a deterministic binary arm against a fractional 3-seed average.
- Every individual seed (`42, 137, 2026`), every multi-restart arm (strictly aggregated per root via `argmin_k E` or `maj_k`), and every 3-seed root-level majority predictor (`maj3`) is now audited as a **strictly binary `{0, 1}` vector per root (exact multiples of `1/48` and `1/16`)**, with 3-seed means reported separately.
- Exact iso-FLOP restart budgets are solved directly from realized CoT FLOPs (`< 0.3%` match): **`Bo69` (`474.8 GF`) vs. `CoT-48` (`476.0 GF`, note `7/48` NPU timeouts)** and **`Bo141` (`647.4 GF`) vs. `CoT-160` (`646.5 GF`, `0` timeouts)**.
- **Banked Cost Baseline:** **`30M Q1 Flat (44v)`** (`weights_sha256 = 00f03ac87a0ed24af7caa79a7163013e87542a2302e49fd6c8e470361fbd7f3d`, [receipts/BANKED_COST_BASELINE.json](./receipts/BANKED_COST_BASELINE.json)) — `36.1%` Tier-1 macro and `17/48 (35.42%)` shared-root direct reasoning, tying `Basil-1B Direct` (`17/48`) at **`0.516×` estimated FLOPs** (`312.6` vs `606.2 GF`).

| Arm (Exact Same 64 Shared Roots: Binary `k/48` & `k/16`) | Reas `k/48` (`ITT`) | Per-Seed `k/48` (`3s` Mean) | Ret `k/16` (`arith / fact / json`) | `decoy_all` / `decoy \| wp` | `err` / `unp` | GFLOP / Item |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`30M Q1 Flat` Direct** *(Banked Cost Baseline)* | **`17/48` (`35.42%`)** | single ckpt | `9/16` (`1/6, 4/5, 4/5`) | `27.1%` / `41.9%` | `0` / `0` | **`312.6`** |
| **`Basil-1B` Direct** (1.0B DuoDiT) | **`17/48` (`35.42%`)** | single ckpt | `6/16` (`1/6, 1/5, 4/5`) | `31.2%` / `48.4%` | `0` / `0` | `606.2` |
| `60M Q1 Flat` CoT-160 | `15/48` (`31.25%`) | single ckpt | `14/16` (`6/6, 3/5, 5/5`) | `10.4%` / `15.6%` | `1` / `0` | `645.0` |
| `60M Q2 Nested` CoT-160 | `14/48` (`29.17%`) | single ckpt | `13/16` (`3/6, 5/5, 5/5`) | `20.8%` / `30.3%` | `0` / `1` | `646.5` |
| `Basil-1B` CoT-160 | `14/48` (`29.17%`) | single ckpt | `15/16` (`6/6, 4/5, 5/5`) | `18.8%` / `26.5%` | `0` / `0` | `1135.1` |
| `60M Q2 Nested` Direct (NPU) | `11/48` (`22.92%`) | single ckpt | `9/16` (`0/6, 4/5, 5/5`) | `39.6%` / `51.3%` | `0` / `0` | `309.4` |
| `60M Q2 + E1_ebr` (`k=1`) | `11/48` (`22.92%`) | `11, 10, 10` (`21.53%`) | `9/16` (`0/6, 4/5, 5/5`) | `31.2%` / `40.5%` | `0` / `0` | `310.0` |
| `60M Q2 + E2_ebr Bo69 (minE)` *(iso-`CoT-48`)* | `11/48` (`22.92%`) | `11, 12, 9` (`22.22%`) | `10/16` (`0/6, 5/5, 5/5`) | `29.2%` / `37.8%` | `0` / `0` | **`474.8`** |
| `Bonsai 2 4B` CoT-160 | `11/48` (`22.92%`) | single ckpt | **`16/16`** (`6/6, 5/5, 5/5`) | `20.8%` / `27.8%` | `0` / `1` | `3023.2` |
| `60M Q2 + O2_deep_ctrl` (`k=6`) | `10/48` (`20.83%`) | `11, 10, 10` (`21.53%`) | `9/16` (`0/6, 4/5, 5/5`) | `25.0%` / `31.6%` | `0` / `0` | `311.7` |
| `60M Q2 + E2_ebr` (`K=1`) / `Bo69 (Maj)` | `9/48` (`18.75%`) | `9, 9, 9` (`18.75%`) | `9/16` (`0/6, 4/5, 5/5`) | `31.2%` / `38.5%` | `0` / `0` | `311.8` / `474.8` |
| `60M Q2 Nested` CoT-48 *(degraded: `7` timeouts)* | `9/48` (`18.75%`) | single ckpt | `11/16` (`1/6, 5/5, 5/5`) | `22.9%` / `37.9%` | `7` / `3` | **`476.0`** |
| `60M Q2 + E2_ebr Bo141 (minE)` *(iso-`CoT-160`)* | `9/48` (`18.75%`) | `11, 11, 9` (`21.53%`) | `10/16` (`0/6, 5/5, 5/5`) | `29.2%` / `35.9%` | `0` / `0` | **`647.4`** |
| `60M Q2 + E2_ebr Bo141 (Maj)` *(iso-`CoT-160`)* | `9/48` (`18.75%`) | `9, 9, 9` (`18.75%`) | `9/16` (`0/6, 4/5, 5/5`) | `31.2%` / `38.5%` | `0` / `0` | **`647.4`** |
| `60M Q2` Frozen BF16 Raw Readout | `8/48` (`16.67%`) | single ckpt | `9/16` (`0/6, 4/5, 5/5`) | `37.5%` / `45.0%` | `0` / `0` | `309.4` |

**Audited Findings (Separating Reasoning Capability from Retention / Constraint Preservation):**
1. **Multi-Step Reasoning (`N=48`, strict binary `W/L`):** Neither CoT nor energy refinement establishes a statistically significant advantage over direct execution or matched controls: `60M_Q2 CoT-160 − Direct` = `+6.25 pp` (`CI [-6.25, +18.75]`, `W/L=7/4`, `p=0.549`); exact iso-FLOP `CoT-160 (646.5 GF) − Bo141 minE (647.4 GF)` = `+10.42 pp` (`[-4.17, +25.00]`, `W/L=9/4`, `p=0.267`); `CoT-160 − E1_ebr` = `+6.25 pp` (`[-10.42, +20.83]`, `W/L=9/6`, `p=0.607`); exact iso-FLOP `CoT-48 (476.0 GF, 7 timeouts) − Bo69 minE (474.8 GF)` = `-4.17 pp` (`[-18.75, +10.42]`, `W/L=6/8`, `p=0.791`); and `Bo141 (minE) − E2_ebr (K=1)` = **`+0.00 pp`** (`W/L=1/1`, `p=1.000`).
2. **Retention / Constraint Preservation (`N=16`, decomposed separately from reasoning):** Subtype decomposition isolates the exact mechanism of CoT-160's retention lift: `factual_mcq` (`4–5/5`) and `json_extract` (`4–5/5`) are nearly saturated in direct mode, whereas **2-step `arithmetic_mod10` (`(a*b+c) % 10`) jumps from `0–1/6` across all Direct and single-token EBR arms (`0/6` on `E1`/`E2`/`Bo69`/`Bo141`) to `3/6`–`6/6` under `CoT-160`** (`60M_Q2`: `W/L=4/0`, `+25.0 pp [+6.25, +50.00]`; `Basil-1B`: `W/L=9/0`, `+56.25 pp`, `p=0.0039`; `Bonsai 2 4B`: `W/L=6/0`, `+37.50 pp`, `p=0.0312`), alongside clean `decoy | wrong_parsed` reductions (`60M_Q2`: `51.3% -> 30.3%`, `60M_Q1`: `61.5% -> 15.6%`). Thus longer CoT preserves short sequential arithmetic/constraint rules without statistically solving the harder multi-hop state/Stagecraft/CSP reasoning benchmarks.
