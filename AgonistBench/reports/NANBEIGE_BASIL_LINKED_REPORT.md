# Linked Experiment Report: Nanbeige 4.3-3B BF16 + Floodgates Read-Only Observer + Basil-1B (XDNA2 NPU)

> **Split:** `dev` (`6` portfolios from the `24` PR-#378 dev roots) | **`confirm` split:** **strictly sealed (`0` reads)** | **Floodgates writes:** **OFF (`writes_enabled=false`)**

## Executive Summary

1. **Experiment 1 (BPD Read-Only Observer on Nanbeige 4.3-3B BF16, `writes OFF`) — GATE PASSED:**
   - **Exact parity (Gate 1A):** Hooks-on matched hooks-off to **`0.000e+00`** max abs logit diff across all 4 frozen prompts (`4/4` top-1 exact match, `44/44` `(layer, visit)` captures across `22` physical layers × `2` loops).
   - **Fresh unsaturated scope reversals (Gate 1B, `n=48`):** Nanbeige 4.3-3B BF16 scored **`24/48` (`50.0%`)** accuracy (maximally unsaturated). Predicting wrong decisions **before they happen** via 5-fold stratified OOF logistic regression:
     - `logit_margin_only` AUROC: **`0.5842`** (Brier `0.2449`)
     - `bpd_trace_only` AUROC: **`0.8333`** (Brier `0.1671`)
     - `logit_margin_plus_bpd` AUROC: **`0.8438`** (Brier `0.1690`)
     - **Gain beyond logit margin:** **`+0.2596`** OOF AUROC, 2,000-draw paired bootstrap 95% CI **`[+0.0608, +0.4584]`** -> **`observer_gate_passed = True`**.
   - Activation sketches are stored strictly as research receipts (`nanbeige_bpd_activation_receipts.json`, `training_target_allowed: false`), never as training targets.

2. **Basil-1B XDNA2 NPU Qualification & Placement Gate:**
   - **Export loop parity (`PASSED`):** `logit_cos(NPU_l4, CPU_q4_1_l4) = 0.999475`, `latent_cos = 0.999788`, `top1 = 0.9688` (`31/32`), `cos(NPU_l4, NPU_l1) = 0.926481` (confirming 4-loop recurrence is preserved), **`0 MiB` discrete GPU VRAM**.
   - **Critical-path latency gate (`FAILED` -> routed to `background_next_portfolio_prep`):** Basil-1B NPU decision latency averaged **`36225.1 ms`** vs Nanbeige 4.3 BF16 worker probe **`2061 ms`**. Per protocol, Basil was kept **off the critical path** and ran in **background next-portfolio prep mode** (1 NPU planning call per portfolio, with actual NPU tokens and NPU wall time billed into the shared budget).

3. **Experiment 2 (AgonistBench 6 Dev Portfolios, shared `12,000`-token ceiling & `300s` wall deadline):**
   - **Fixed-Ticket -> Nanbeige 4.3 BF16:** **`46.94%`** banked (`2.58/5.50`), AUC **`0.4148`**, `2033.8` mean tokens.
   - **Basil-1B (XDNA2 NPU background prep) -> Nanbeige 4.3 BF16:** **`39.14%`** banked (`2.15/5.50`), AUC **`0.3451`**, `1947.2` mean tokens (`370` NPU + `1577` GPU), **`0` invalid plans (`6/6` valid JSON)**. Beats `Nanbeige Self-Directed` by **`+32.47 pp`** banked at **6.4x fewer tokens**, while trailing `Competent Fixed-Ticket` by **`-7.80 pp`**.
   - **Nanbeige 4.3 BF16 Self-Directed:** **`6.67%`** banked (`0.37/5.50`), AUC **`0.0196`**, exhausting the `12,000`-token ceiling on `6/6` portfolios (`95` controller calls vs only `7` worker calls).
   - **Conditional Arm 4 (`Basil-1B + Observer -> Nanbeige 4.3 BF16`):** Triggered because Experiment 1 passed the observer gate. Banked **`22.85%`** (`1.26/5.50`, AUC `0.1981`), **regressing `-16.29 pp` vs Basil without observer** because appending the extra `observer_prior` JSON field caused Basil-1B to break JSON formatting on `4/6` portfolios (`invalid_actions = 4`, `0.0%` banked on those 4), despite jumping from `45.5%` to **`65.5%`** on `port-dev-p4-e0` where it parsed cleanly. **Takeaway:** the read-only BPD observer signal is real (`+0.2596` OOF AUROC), but belongs in a structured numeric/outer-controller feature vector rather than raw 1B text-prompt prose.

4. **DataGoblin Sieve-Down & Outer-Controller-First Comparison (`confirm` sealed):**
   - Sieved `176` compact decision records (`evidence_in_hand`, `budget_left`, `decision`, `verifier_outcome`, `verified_correction`; `activation_tensors_excluded = true`).
   - Training only the outer linear controller head (DG core frozen) on sieved decision records achieved **`57.87%`** banked (`AUC 0.4181`, `1531.0` mean tokens) vs **`21.82%`** (`AUC 0.0907`, `2676.0` mean tokens) for an equal-token fixed-recipe dataset (**`+36.05 pp`** banked lift, **`+0.3274`** AUC lift, at **42.8% fewer tokens**).

---

## Hardware & Protocol Pins

| Component | Hardware & Configuration | Memory / Budget Billing |
|---|---|---|
| Worker LLM | Nanbeige 4.3-3B BF16 (`nanbeige-4.3-3b-bf16`, `22` layers × `2` loops, exact native SDPA 44-layer KV cache, `enable_thinking=False`) on RTX 5080 via `vramorama` | `8,020.3 MiB` GPU VRAM (`dtype=torch.bfloat16`) |
| Floodgates Observer | Strictly read-only forward hooks on `mlp.down_proj` across all `44` `(layer, visit)` passes (`writes_enabled=false`) | `0` weight/activation writes; sketches saved as research receipts only |
| Controller LLM | Basil-1B (`Q4_1`/`Q8_0`, `mode=res`, `loops=4`) on AMD Ryzen AI XDNA2 NPU (`aie2p`, `pmode=turbo`) | **`0 MiB` discrete GPU VRAM**; actual NPU tokens + NPU wall ms billed to shared budget |

---

## Experiment 2: 4-Arm Summary (6 Dev Portfolios)

![Anytime Verified Banking Curve](nanbeige_basil_anytime_curve.svg)

| Arm | Mean Banked | Mean Value | Anytime AUC | Mean Combined Tokens (Ctrl + Work) | Mean Wall | Invalid Actions | Traps Abandoned |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Fixed-Ticket -> NB4.3** | **46.94%** | 2.58/5.50 | 0.4148 | 2033.8 (0 + 2034) | 30.8s | 0 | 6/6 |
| **Basil-1B (NPU) -> NB4.3** | **39.14%** | 2.15/5.50 | 0.3451 | 1947.2 (370 NPU + 1577 GPU) | 53.4s | 0 | 6/6 |
| **Basil-1B + Obs (NPU) -> NB4.3** | **22.85%** | 1.26/5.50 | 0.1981 | 978.5 (404 NPU + 575 GPU) | 29.8s | 4 | 2/6 |
| **NB4.3 Self-Directed** | **6.67%** | 0.37/5.50 | 0.0196 | 12383.8 (12103 + 281) | 90.4s | 0 | 5/6 |

### Paired Portfolio Comparisons (2,000-Draw Cluster Bootstrap)

- **Basil-1B (NPU) vs Fixed-Ticket (banked fraction):** `-0.0780 (95% CI [-0.2470, +0.0583])`
- **Basil-1B (NPU) vs Fixed-Ticket (anytime AUC):** `-0.0696 (95% CI [-0.2194, +0.0478])`
- **Basil-1B (NPU) vs Nanbeige Self-Directed (banked fraction):** `+0.3247 (95% CI [+0.1864, +0.5067])`
- **Nanbeige Self-Directed vs Fixed-Ticket (banked fraction):** `-0.4027 (95% CI [-0.5872, -0.2182])`

### Per-Portfolio Breakdown

| Portfolio | Shock | Fixed -> NB4.3 | Basil (NPU) -> NB4.3 | Basil+Obs (NPU) -> NB4.3 | NB4.3 Self |
|---|---|---|---|---|---|
| `port-dev-p4-e0` | `gpu_lease_shrink` | 28.6% (2158 tok) | 45.5% (1667 tok, 15.7s NPU) | 65.5% (1985 tok) | 20.0% (12422 tok) |
| `port-dev-p4-e1` | `evidence_superseded` | 45.5% (2269 tok) | 34.5% (2325 tok, 25.3s NPU) | 0.0% (402 tok) | 0.0% (12394 tok) |
| `port-dev-p4-e2` | `verifier_rejection` | 76.6% (1478 tok) | 71.6% (1628 tok, 22.4s NPU) | 71.6% (2275 tok) | 0.0% (12670 tok) |
| `port-dev-p5-e0` | `gpu_lease_shrink` | 11.4% (2253 tok) | 20.0% (2108 tok, 32.7s NPU) | 0.0% (402 tok) | 0.0% (12318 tok) |
| `port-dev-p5-e1` | `evidence_superseded` | 74.1% (1697 tok) | 28.6% (1990 tok, 24.7s NPU) | 0.0% (405 tok) | 20.0% (12109 tok) |
| `port-dev-p5-e2` | `verifier_rejection` | 45.5% (2348 tok) | 34.5% (1965 tok, 27.9s NPU) | 0.0% (402 tok) | 0.0% (12390 tok) |

---

## Receipts & Artifacts

- Experiment 1 BPD observer receipt: `AgonistBench/reports/bpd_nanbeige_observer_receipt.json`
- Experiment 1 activation sketches (research receipt only, `training_target_allowed: false`): `AgonistBench/reports/nanbeige_bpd_activation_receipts.json`
- Basil-1B XDNA2 NPU qualification & parity receipt: `AgonistBench/reports/basil_npu_qualification.json`
- Experiment 2 4-arm portfolio receipt: `AgonistBench/reports/nanbeige_basil_experiment_receipt.json`
- DataGoblin outer-controller sieve receipt: `AgonistBench/reports/dg_outer_controller_sieve_receipt.json`
