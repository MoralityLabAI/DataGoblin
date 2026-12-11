# GB-V4-03 Empirical Report: Capability Interference, Spectral Skill Composition, and BPD Compactification

**Date:** 2026-12-11  
**DataGoblin Branch:** `research/goblinbench-v4-03-capability-composition` (parent commit `791eeb425ca4911f9eead2ee4f325b3166f2729f`)  
**BPD Branch:** `research/gb-v4-03-spectral-composition` (parent commit `85010e6fa516d3313508ce380a2ffe994c8a75f2`)  
**Base Model:** `thinkingmachines/Inkling-2-Mini:peft:65536:free` (24 layers, 216 linear LoRA modules, 128 MoE experts, LoRA `r=8`, `lora_alpha=32`, `91,152,384` trainable params)  
**Tinker Free-Tier Paid Spend:** `$0.00` (all temporary GB-V4-03 checkpoints deleted; `0` leftover temp checkpoints)  
**Specification:** [`docs/goblinbench_v4_03/SPEC.md`](../../docs/goblinbench_v4_03/SPEC.md)  
**Chronological Journal:** [`docs/goblinbench_v3/JOURNAL.md`](../../docs/goblinbench_v3/JOURNAL.md) (Entry 13)

---

## Executive Summary

GB-V4-03 investigated why specializing Inkling-2-Mini Data Ogre from `v4_sft` into the `99%`-accurate recursive recovery controller `v42_rlvr_s1` (`bf6a654a...`) eroded independent internal reasoning (`loop_budget_32`: `31/32 -> 26/32`; `bf02_ood_acq` direct: `10/16 -> 8/16` Seed 1 / `5/16` Seed 2; matched internal-only reasoning: `20.8% -> 8.3%`), tested whether gauge-invariant spectral weight composition mitigates this interference, dissected the local looped-transformer mechanism in BPD, and ran multi-seed live continuation on Tinker.

### Headline Outcomes

1. **Phase 0 — Receipt Audit & Tinker LoRA Symmetry Discovery:**
   - Resolved all three GB-V4-02 receipt ambiguities: reconciled all three statistical units (identifying strict unique independent roots `N=36` Bellman / `N=96` Recovery as primary), proved that `MAD = 0.307789` is drift against the frozen V3 parent `data-ogre-01-positive` (exact archive restoration error is **`4.07e-11`**), and completed the 8-panel `original V4` vs `archived V4` audit.
   - Discovered two structural invariants of Inkling-2-Mini on Tinker across 14 controlled probes:
     1. **Fused-SwiGLU `w1.lora_A == w3.lora_A` bit-exact tying** across all 24 layers (untying via independent SVD is rejected with `Invalid weights`).
     2. **Empirical kernel symmetry group $M(8) = D(8) \rtimes S_8$ vs $O(8)$:** Bit-exact invariance (`MAD = 2.3e-8`) under arbitrary non-uniform diagonal rescalings, sign flips, and rank-slot permutations, contrasted with large reproducible logprob shifts (`0.186–0.308` nats) under even a single $2 \times 2$ Householder rotation or `r=8 -> r=16` zero-padding despite on-disk $B A$ agreement to `8.6e-8`.
   - Built a native Windows bit-exact renderer (`HfInkling2Renderer`, backed by Thinking Machines Lab's official public `thinkingmachines/Inkling-2-Mini` tokenizer and `chat_template.jinja`) reproducing V4-02 cached generations bit-for-bit (`3,861/3,861` and `4,096/4,096` tokens).
2. **Phase 1 & Phase 2 — Quantified Interference & Spectral Atlas:**
   - On byte-identical underlying mathematics across 6 execution conditions (`72` OOD items) plus fresh intra-episode `mixed_mode_ood`, specializing `v4_sft -> v42_rlvr_s1` raised tool adaptation (`75.0% -> 87.5%`) and `recovery_dev` (`87.5% -> 100.0%`) while collapsing independent reasoning (`20.8% -> 8.3%`, `-60%` relative) and degrading `mixed_mode_ood` monotonically (`83.3% authentic_star -> 77.8% v4_sft -> 72.2% v42_rlvr_s1`).
   - Gauge-invariant streamed spectral analysis (`ΔW = (alpha/r) BA`, `116.13s` on CPU) revealed monotonic stable-rank collapse (`3.425 -> 2.644 -> 2.368`), top-1 energy surge (`33.0% -> 42.7% -> 49.2%`), an asymmetric update geometry (`1.57°` right/input principal angle vs `37.04°` left/output write angle between `v4_sft` and `v42_rlvr_s1`), `96.6%` squared Frobenius energy in MoE experts, and monotonic late-layer cross-seed convergence (`0.639` early -> `0.828` middle -> `0.967` late `L16–23`).
3. **Phase 3 — Causal Adapter Interventions (`16` Dev + `4` Sealed OOD):**
   - Frozen dev `#1` winner **`interp_lam075`** (`dev_joint_score = 0.7549`) strictly outperformed both parents zero-shot on sealed `interference_ood` (`52.8%`, `indep = 20.8%`, `tool = 87.5%`).
   - **`restore_early_mid_L0_15`** (preserving late `L16–23` recovery weights while restoring `v4_sft` in `L0–15`) jumped zero-shot to **`mixOOD = 88.9% (16/18)`**, **`lb32 = 30/32`**, and **`bf16 = 9/16`**.
   - **Causal confirmation of late-layer alignment:** The inverse intervention **`restore_late_L16_23`** (stripping `v42` updates from `L16–23`) degraded sealed `interference_ood` to `43.1%` (`tool` `-20.8pp` to `75.0%`), whereas a Frobenius-matched orthogonal random control in `L16–23` (`random_orth_ctrl_L16_23`, leaving `B_v42` intact) did not collapse `tool` (`95.8%`) and instead acted as an overconfidence regularizer on `iOOD` (`59.7%`) while degrading `mixOOD` (`66.7%`).
4. **Phase 4 & Phase 5 — BPD Local Looped-Transformer Student (`5` Seeds, RTX 3050, `111.14 MiB` Peak VRAM):**
   - Strictly separated from Inkling claims. Confirmed catastrophic sequential forgetting (`ordinary_sequential_lora`: `reason = 7.25%`, forgetting `+59.33pp`), a **key negative result** that `orthogonal_gradient_projection` fails in shared-weight recurrent loops (`reason = 9.08%`, forgetting `+57.50pp`), and full retention via `modular_skill_adapters` (`66.42%`, 0 replay), `replay_balanced_lora` (`67.58%`), and `bpd_subspace_protection` (`67.00%`, highest retention `86.25%`).
   - Visit trajectories rotate from aligned at `v=0` (`cos = +0.6928`) to antipodal `97.5%` separable attractors at `v=4..5` (`cos = -0.4320`). Six-arm physically dose-matched patching shifts `STOP -> RETRY` logit margin by `+6.83` nats at `v=1` vs `+0.03` orthogonal-random (`227x` lift, `0.000` clean corruption at `v=2..5`), with `0.000` argmax flips against the `-12.97`-nat multi-visit margin (`bpd_mechanism_verified = False`).
   - Empirical achievable capability-density bounds across ranks `1..16` and depths `2..10`: `r=2` (`2,507` trainable params) peaks rank-Pareto joint accuracy (`0.8325`); `T=2` (`4.13M` FLOPs) peaks joint mean (`0.8444`); `T=8` (`16.52M` FLOPs) peaks multi-step reasoning (`0.6717`).
5. **Phase 6 & Phase 7 — Live Inkling Continuation, Exact Empirical Tradeoffs & Exact HF Archiving:**
   - **Both spectral-initialized continuation seeds (`v43_spectral_mitigation_s20261241` & `s20261253`, `91.2M` LoRA params) hit `100.0%` (`192/192`) on sealed Recovery OOD, `100.0%` corrupted-cert & unavailable-tool recovery, `98.6% / 100.0%` Bellman OOD, `24/24` retention, `0` accepted invalid certificates, `91.7% / 97.2%` intra-episode `mixed_mode_ood` switching, and beat both V4-02 and the `182.3M`-param `modular_adapter_baseline` across all four economic regimes.**
   - **Seed 1 passed `7/8` confirmation targets**, including **`bf02_ood_acq` direct `10/16` (`>= 10/16` PASS; Seed 2 `9/16`)**.
   - **Honest Missed Gate & Tradeoff:** No single arm restored `loop_budget_32` to `32/32`. `v43_ordinary_cont_s20261241` and `modular_adapter_baseline` reached **`31/32` (`96.9%`)** (missing by 1 item) with `v43_ordinary_cont` also scoring `100%` Bellman OOD / `100%` Recovery OOD / `25.0%` `iOOD indep`, but lower `bf02_ood_acq` (`7/16`), `tool_adaptation` (`83.3%`), and `mixed_mode_ood` (`88.9%`). Both spectral-initialized seeds traded `-3` roots on `loop_budget_32` (`28/32`, `p = 0.25`) for stronger `bf02_ood_acq` (`10/16`, `9/16`), `tool_adaptation` (`100.0%`, `95.8%`), `iOOD` (`58.3%`, `55.6%`), and `mixed_mode_ood` (`91.7%`, `97.2%`).
   - Both live evaluated spectral-mitigation seeds were archived directly to private Hugging Face `AlephFunk/Inky-Checkpoint-Archive` (zero training replay) and verified with **`0.0` exact tokenwise logprob error** across all 33 anchor tokens (`revs 5a616841...` & `8b5906f2...`).

---

## Phase 0: Audit, Checkpoint Identity, Symmetry Invariants & Sealed Pack

Receipts: [`phase0_audit_and_freeze.json`](receipts/phase0_audit_and_freeze.json), [`phase0_tinker_lora_symmetry_audit.json`](receipts/phase0_tinker_lora_symmetry_audit.json).

### 0.1 Verified Parent Checkpoints (`AlephFunk/Inky-Checkpoint-Archive`)

| Adapter | HF Revision | `adapter_model.safetensors` SHA-256 (prefix) | Size (B) | Drift vs `data-ogre-01-positive` (MAD / Max) | Drift vs Base Inkling-2-Mini (MAD / Max) |
|---|---|---|---:|---:|---:|
| `authentic_star` | `45ac8bc65ec5a46e6e458f2c6618f509e6d28150` | `1a6a6dc6cfbf6418...` | `364,666,962` | `0.172227 / 0.682662` | `0.145472 / 0.490180` |
| `v4_sft` | `be34a6f7eb060854393200e6c0d59e1ba3b5071e` | `6e9a81e8d4b2cef2...` | `364,666,962` | `0.248175 / 1.530440` | `0.297446 / 1.145896` |
| `v42_rlvr_s1` (`s20261215`) | `bf6a654a66c3f703f034e68085153ddfa3e48803` | `087baee6ae638a91...` | `364,666,962` | `0.307789 / 1.200139` | `0.390426 / 1.130893` |
| `v42_rlvr_s2` (`s20261229`) | local exact archive | `5d9db9d8c0f11a3f...` | `364,666,962` | `0.321188 / 1.432411` | `0.372120 / 1.802798` |

### 0.2 Resolution of All Three GB-V4-02 Receipt Ambiguities

1. **Reconciling Pooled Accuracy vs Paired Wins/Losses (`bellman_ood` & `recovery_ood`):**
   - In GB-V4-02, pooled presentation accuracy delta (`+13.19pp` on Bellman = `(22 - 3) / 144`) was displayed alongside `seed × root` both-orders wins/losses (`17W/2L` out of `72` pairs = `+20.83pp`). Re-computing all three statistical units identically from raw OOD rows resolves the discrepancy completely:
     - **Unit 1 (Pooled Presentations, `2 seeds × 2 orders`):** Bellman `22W / 3L / 119T` (`N=144`, `Δ = +13.1944pp`); Recovery `0W / 3L / 381T` (`N=384`, `Δ = -0.7812pp`).
     - **Unit 2 (Seed × Root Both-Orders, `2 seeds × R roots`):** Bellman `17W / 2L / 53T` (`N=72`, `Δ = +20.8333pp`, McNemar `p = 0.000729`); Recovery `0W / 3L / 189T` (`N=192`, `Δ = -1.5625pp`, `p = 0.25`).
     - **Unit 3 (Primary Statistically Independent Unique Roots, `N=36` Bellman / `N=96` Recovery):** Bellman **`9W / 2L / 25T`** (`sign p = 0.0654`, root-clustered presentation CI `[+4.17pp, +22.92pp]`, both-orders CI `[+6.94pp, +36.11pp]`); Recovery **`0W / 3L / 93T`** (`p = 0.25`, root-clustered CI `[-1.82pp, 0.00pp]`). Against `frozen_v4_sft` on Bellman OOD, Unit 3 gives **`32W / 1L / 3T`** (`p = 7.92e-9`).
2. **Clarification of Reported `MAD = 0.307789`:**
   - **Not restoration error.** `probe_logprob_drift()` measures 33-token anchor drift relative to the frozen GB-V3 parent `data-ogre-01-positive` (`0.307789171` vs `data-ogre-01-positive`; `0.390425962` vs base Inkling-2-Mini). Direct comparison of HF-restored `v42_rlvr_s1` against its live-evaluated pre-archive logprobs yields **`MAD delta = 4.07e-11` (`max = 1.22e-10`)**.
3. **Complete Original V4 vs Archived V4 Behavioral Audit (8 Panels):**

| Panel | `N` | Orig V4 Acc | Archived V4 Acc | Outcome Agree | Tool Agree | Mean `|Δtok|` | Orig Rows in Git V4 |
|---|---:|---:|---:|---:|---:|---:|---|
| `bellman_ood` | 54 | `96.30%` (52) | `96.30%` (52) | `92.59%` | `74.07%` | `355.6` | `True` (re-verified) |
| `rloop_ood` | 24 | `58.33%` (14) | `62.50%` (15) | `70.83%` | `83.33%` | `486.4` | `True` (re-verified) |
| `bf02_ood_acq_controller` | 16 | `56.25%` (9) | `56.25%` (9) | `100.00%` | `100.00%` | `0.3` | `True` (re-verified) |
| `bf02_ood_acq_direct` | 16 | `62.50%` (10) | `50.00%` (8) | `62.50%` | n/a | `311.4` | `True` (re-verified) |
| `loop_budget_32` | 32 | `93.75%` (30) | `96.88%` (31) | `90.62%` | n/a | `617.5` | `True` (re-verified) |
| `retention_24` | 24 | `100.00%` (24) | `100.00%` (24) | `100.00%` | n/a | `131.2` | `True` (re-verified) |
| `bellman_dev` | 36 | `100.00%` (36) | `94.44%` (34) | `94.44%` | `86.11%` | `394.6` | `False` (dev cache) |
| `rloop_dev` | 16 | `68.75%` (11) | `68.75%` (11) | `75.00%` | `81.25%` | `443.9` | `False` (dev cache) |

### 0.3 Empirical Tinker LoRA Symmetry Audit (`14` Controlled Probes)

| Probe | Symmetry Class | On-Disk `BA` Rel Err | Loaded | 33-Tok MAD (nats) | Max Diff (nats) |
|---|---|---:|---|---:|---:|
| `reserialize_untouched_r8` | Identity | `0.0` | `True` | `2.3e-8` | `4.2e-8` |
| `uniform_gauge_0.5_2.0_r8` | $D(8)$ uniform | `0.0` | `True` | `2.3e-8` | `4.2e-8` |
| `nonuniform_diag_0.5_2.0_r8` | $D(8)$ non-uniform | `0.0` | `True` | `2.3e-8` | `4.2e-8` |
| `global_sign_flip_r8` | Sign flip | `0.0` | `True` | `2.3e-8` | `4.2e-8` |
| `pairwise_perm_all_r8` | $S_8$ swap | `0.0` | `True` | `2.3e-8` | `4.2e-8` |
| `cyclic_perm_all_r8` | $S_8$ cyclic | `0.0` | `True` | `2.3e-8` | `4.2e-8` |
| `householder_2x2_slots01_r8` | $O(8)$ 2×2 mixing | `8.6e-8` | `True` | **`0.1858`** | `1.0010` |
| `orthogonal_rot_attn_only_r8` | $O(8)$ attn only | `8.6e-8` | `True` | **`0.3076`** | `1.1837` |
| `orthogonal_rot_w13_only_r8` | $O(8)$ w13 only | `9.0e-8` | `True` | **`0.2194`** | `0.7960` |
| `orthogonal_rot_w2_only_r8` | $O(8)$ w2 only | `9.0e-8` | `True` | **`0.2418`** | `0.8624` |
| `joint_w13_svd_identity_r8` | $O(8)$ SVD refactor | `1.0e-7` | `True` | **`0.3035`** | `1.5541` |
| `independent_w1_w3_svd_r8` | `w1.A != w3.A` | `9.0e-8` | **`False`** | rejected (`Invalid weights`) | — |
| `zero_pad_r8_to_r16_xsqrt2` | `r=8 -> 16` pad | `6.0e-8` | `True` | **`0.1907`** | `1.1683` |
| `zero_pad_r8_to_r16_noscale` | `r=8 -> 16` unscaled | `0.5` | `True` | **`0.3282`** | `0.9247` |

**Architectural Consequence:** All primary Phase 3 causal interventions use rotation-free, monomial-preserving `r=8` factor surgery respecting `w1.lora_A == w3.lora_A`, with `interp_lam050_r8_svd_rotated` included explicitly as an $O(8)$-violating control.

### 0.4 Sealed GB-V4-03 Pack (`seed = 20261243`, `zero_leakage_verified = true` vs `211` historical roots)

- **Matched-Math Interference Splits (6 conditions/root):** `train` (`12` roots = `72` items), `dev` (`6` roots = `36` items), sealed `ood` (`12` roots = `72` items).
- **Intra-Episode Mixed-Mode Switching Splits (Stage A recovery -> `TOOLS_LOCKED_STAGE_B` -> Stage B internal arithmetic):** `train` (`24` roots), `dev` (`9` roots), sealed `ood` (`18` roots = `36` counterbalanced presentations).

---

## Phase 1: Characterizing Capability Interference

Receipts: [`phase1_interference_summary.json`](receipts/phase1_interference_summary.json), [`phase1_interference_rows.json`](receipts/phase1_interference_rows.json).

Evaluating the three pinned parent adapters on byte-identical underlying mathematics across all 6 execution regimes (`interference_ood`, `72` items) and fresh `mixed_mode_ood` (`18` roots, `order=0`):

| Baseline | `iOOD` Overall | `internal_only` (12) | `prohibitive_cost` (12) | **`indep` Subset (24)** | `mandatory_tool` (12) | `optional_tool` (12) | `mid_change` (12) | **`tool` Subset (24)** | `partial_fail` (12) | `iOOD` Tok (Trunc) | `mixOOD` (18) | `recDev16` | `lbDev8` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `authentic_star` | `25.0%` | `8.3%` | `8.3%` | `8.3%` | `100.0%` | `16.7%` | `8.3%` | `54.2%` | `8.3%` | `2,207.4` (`31`) | **`83.3%` (15/18)** | `81.2%` | `87.5%` |
| `v4_sft` | `41.7%` | `8.3%` | **`33.3%`** | **`20.8%`** | `100.0%` | `41.7%` | `50.0%` | `75.0%` | `16.7%` | `1,433.4` (`12`) | `77.8%` (14/18) | `87.5%` | `87.5%` |
| `v42_rlvr_s1` | **`50.0%`** | `0.0%` | `16.7%` | `8.3%` | `91.7%` | **`91.7%`** | **`83.3%`** | **`87.5%`** | `16.7%` | **`1,127.9`** (`16`) | `72.2%` (13/18) | **`100.0%`** | **`100.0%`** |

**Interference Diagnosis:**
- Specializing `v4_sft -> v42_rlvr_s1` raises tool-enabled accuracy (`+12.5pp` on `tool_adaptation`, `+50.0pp` on `optional_tool`, `+33.3pp` on `mid_change`) and cuts tokens (`-21.3%`), **but collapses independent reasoning on the exact same underlying mathematics by `-60%` relative (`20.8% -> 8.3%`, `0/12` on `internal_only`, with `v42_rlvr_s1` even paying `194.2` mean milli-fee on `prohibitive_tool_cost` vs `0.0` for `v4_sft`)**.
- Intra-episode `mixed_mode_ood` degrades monotonically across sequential training generations (`83.3% -> 77.8% -> 72.2%`), directly exposing the difficulty of switching from Stage-A tool recovery to Stage-B locked-tool internal rational arithmetic inside one episode.

---

## Phase 2: Gauge-Invariant Spectral Atlas of Inkling LoRA Updates

Receipt: [`phase2_spectral_atlas.json`](receipts/phase2_spectral_atlas.json) (`116.13s`, streamed thin-QR / Gram-SVD across `5` adapters × `24` layers × `216` modules × `128` MoE experts via `BPD/mechinterp/bpd/spectral_lora.py`).

### 2.1 Effective-Update Spectra (`ΔW = (alpha / r) BA`)

| Adapter | Global $\|\Delta W\|_F$ | Mean Eff. Rank | Mean Stable Rank | Top-1 Energy | Top-4 Energy | Attn $\|\Delta W\|_F$ | MoE $\|\Delta W\|_F$ | MoE Expert Entropy | Top-16 Expert Share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `authentic_star` | `1.9817` | `7.594` | `3.425` | `33.02%` | `71.34%` | `0.3670` | `1.9474` | `0.9981` | `15.27%` |
| `v4_sft` | `6.0690` | `7.220` | `2.644` | `42.65%` | `78.95%` | `1.1686` | `5.9554` | `0.9908` | `18.03%` |
| `v42_sft_s1` | `8.9011` | `6.980` | `2.369` | `49.21%` | `81.60%` | `1.6694` | `8.7432` | `0.9913` | `18.17%` |
| `v42_rlvr_s1` | `8.9772` | `6.980` | `2.368` | `49.24%` | `81.61%` | `1.6759` | `8.8194` | `0.9914` | `18.18%` |
| `v42_rlvr_s2` | `8.8853` | `7.003` | `2.425` | `48.53%` | `81.14%` | `1.6495` | `8.7308` | `0.9915` | `18.12%` |

### 2.2 Pairwise Principal Angles, Cross-Seed Depth Profile & 3-Way Interference

- **Right vs Left Subspace Asymmetry (`v4_sft <-> v42_rlvr_s1`):** Global $\|\Delta W_{\text{diff}}\|_F = 6.3514$ (`cos = 0.7421`), with **mean right (input/read) principal angle = `1.573°`** (`\|A_{\text{v42}} - A_{\text{v4}}\|_F / \|A_{\text{v4}}\|_F = 4.18%`) versus **mean left (output/write) principal angle = `37.043°`**. Recovery training keeps the input projection subspace nearly frozen and rotates the write head $B$ — explaining both why monomial factor interpolation has only `2.28%–3.43%` Frobenius cross-term error AND why interference is a write-subspace collision.
- **MoE vs Attention Concentration:** `96.6%` of squared Frobenius energy resides in MoE experts (`8.819^2 / 8.977^2`), uniformly distributed across the 128 experts (`entropy = 0.9914`, top-16 share `18.18%` vs uniform `12.5%`).
- **Stage-2 RLVR Surgical Footprint (`v42_sft_s1 <-> v42_rlvr_s1`):** $\|\Delta W_{\text{diff}}\|_F = 0.4432$ (`rel = 4.98%`, `cos = 0.9985`, left angle `2.62°`, right angle `0.10°`).
- **Cross-Seed Convergence by Depth (`v42_rlvr_s1 <-> v42_rlvr_s2`):**
  - Early layers `L0–7`: `cos = 0.6391`, left angle `49.28°`, $\|\Delta\|_F = 2.723$.
  - Middle layers `L8–15`: `cos = 0.8278`, left angle `33.30°`, $\|\Delta\|_F = 2.551$.
  - **Late layers `L16–23`:** **`cos = 0.9668`**, left angle `14.81°`, $\|\Delta\|_F = 1.976$.
- **3-Way Step Alignment (`authentic_star -> v4_sft -> v42_rlvr`):** Anti-aligned updates concentrate overwhelmingly in **early/middle attention `wo_ud` and `wv_dv` projections** (`L5–L10`: `20.8%` negative step cosine in early layers for Seed 1, **`56.9%` negative early-layer step cosine** for Seed 2; top conflicting modules are `L8.attn.wv_dv`, `L8.attn.wo_ud`, `L5.attn.wo_ud`, `L16.attn.wo_ud`).

---

## Phase 3: Causal Adapter Interventions on Archived Inkling Weights

Receipt: [`phase3_causal_interventions.json`](receipts/phase3_causal_interventions.json) (`6,087.89s`, `16` dev interventions + `4` sealed OOD verifications).

### 3.1 All 16 Development Interventions (Ranked by Frozen Pre-Registered `dev_joint_score`)

| Rank | Intervention | `dev_joint` | `indep` (12) | `tool` (12) | `recDev16` | `lbDev8` | `mixDev9` | Rel `Δ` vs `v42` | Refactor Err |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`interp_lam075` (DEV WINNER)** | **`0.7549`** | **`33.3%`** | `75.0%` | **`100.0%`** | `87.5%` | `77.8%` | `0.183` | `0.0228` |
| 2 | `restore_early_L0_7` | `0.7486` | `8.3%` | `100.0%` | `100.0%` | `100.0%` | `77.8%` | `0.248` | `0.0000` |
| 3 | `restore_middle_L8_15` | `0.7361` | `25.0%` | `83.3%` | `87.5%` | `100.0%` | `77.8%` | `0.366` | `0.0000` |
| 4 | `restore_attn_only` | `0.7319` | `8.3%` | `83.3%` | `100.0%` | `100.0%` | `77.8%` | `0.127` | `0.0000` |
| 5 | `slot_orth_protect_v4` | `0.7299` | `8.3%` | `100.0%` | `93.8%` | `100.0%` | `77.8%` | `0.034` | `0.0000` |
| 6 | `restore_early_mid_L0_15` | `0.7222` | `8.3%` | `100.0%` | `87.5%` | `100.0%` | `88.9%` | `0.442` | `0.0000` |
| 7 | `prune_v42_r2` *(zero-shot r=2)* | `0.7208` | `8.3%` | `50.0%` | `100.0%` | `100.0%` | **`100.0%`** | `0.848` | `0.8479` |
| 8 | `interp_lam025` | `0.7042` | `25.0%` | `75.0%` | `93.8%` | `87.5%` | `66.7%` | `0.536` | `0.0283` |
| 9 | `slot_drop_top1` | `0.7007` | `8.3%` | `83.3%` | `100.0%` | `87.5%` | `77.8%` | `0.255` | `0.0000` |
| 10 | `interp_lam050_r8_svd_rotated` *($O(8)$ ctrl)* | `0.6924` | `8.3%` | `75.0%` | `100.0%` | `87.5%` | `77.8%` | `0.354` | `0.0256` |
| 11 | `interp_lam050` | `0.6833` | `0.0%` | `66.7%` | `100.0%` | `100.0%` | `66.7%` | `0.362` | `0.0343` |
| 12 | `restore_moe_only` | `0.6833` | `0.0%` | `66.7%` | `100.0%` | `100.0%` | `66.7%` | `0.696` | `0.0000` |
| 13 | `random_orth_ctrl_L16_23` | `0.6715` | `8.3%` | `91.7%` | `87.5%` | `87.5%` | `77.8%` | `0.531` | `0.0000` |
| 14 | `restore_late_L16_23` | `0.6715` | `16.7%` | `66.7%` | `100.0%` | `87.5%` | `44.4%` | `0.553` | `0.0000` |
| 15 | `prune_v42_r1` *(zero-shot r=1)* | `0.6590` | `0.0%` | `50.0%` | `93.8%` | `100.0%` | `77.8%` | `0.925` | `0.9253` |
| 16 | `prune_v42_r4` *(zero-shot r=4)* | `0.6528` | `0.0%` | `58.3%` | `100.0%` | `100.0%` | `44.4%` | `0.681` | `0.6810` |

### 3.2 Sealed OOD Causal Verification (Zero Training Steps)

| Adapter (Zero-Shot Surgery) | `iOOD` (72) | `indep` (24) | `tool` (24) | `mixOOD` (18) | `lb32` (/32) | `bf16` (/16) |
|---|---:|---:|---:|---:|---:|---:|
| `v4_sft` *(reference)* | `41.7%` | `20.8%` | `75.0%` | `77.8%` (14/18) | `31/32` | `8/16` |
| `v42_rlvr_s1` *(reference)* | `50.0%` | `8.3%` | `87.5%` | `72.2%` (13/18) | `26/32` | `8/16` |
| **`interp_lam075` (Dev `#1`)** | **`52.8%`** | `20.8%` | `87.5%` | `72.2%` (13/18) | `27/32` | `8/16` |
| **`restore_early_mid_L0_15`** | `50.0%` | `16.7%` | `87.5%` | **`88.9%` (16/18)** | **`30/32`** | **`9/16`** |
| `restore_late_L16_23` *(strips late `v42`)* | **`43.1%`** | `20.8%` | **`75.0%`** | `72.2%` (13/18) | `27/32` | `8/16` |
| `random_orth_ctrl_L16_23` *(orth noise in `L16–23`)* | **`59.7%`** | **`29.2%`** | **`95.8%`** | `66.7%` (12/18) | `28/32` | `8/16` |

**Causal Findings:**
1. **Late-Layer Cross-Seed Alignment (`0.967`) Predicts Causal Importance for Tool Recovery:** Actively erasing `v42`'s late-layer updates (`restore_late_L16_23`) dropped `tool_adaptation` back to `v4_sft`'s `75.0%` (`-12.5pp` vs `v42_rlvr_s1`, `-20.8pp` vs `random_orth_ctrl_L16_23`) and sank `iOOD` to `43.1%` (worst of all four OOD arms). Keeping `v42` in `L16–23` while restoring `v4_sft` in `L0–15` (`restore_early_mid_L0_15`) preserved `tool = 87.5%` while lifting `mixOOD` to `88.9%`, `lb32` to `30/32`, and `bf16` to `9/16`.
2. **Important Control Nuance (`random_orth_ctrl_L16_23`):** Because our norm-matched orthogonal random control *added* orthogonal noise while leaving `B_v42` intact, it did not erase `tool` (`95.8%`) and unexpectedly boosted `iOOD` (`59.7%`, `indep = 29.2%`) by smoothing overconfident truncation, while hurting `mixOOD` (`66.7%`). This highlights that late-layer `B_v42` direction removal — not mere Frobenius perturbation — drives tool-recovery loss.
3. **Zero-Shot Rank Pruning:** Retaining only the top `2/8` rank slots (`prune_v42_r2`, removing `84.8%` of Frobenius mass!) still kept `recDev16 = 100%`, `lbDev8 = 100%`, and `mixDev9 = 100%`, though `tool` fell to `50.0%`.

---

## Phase 4 & Phase 5: BPD Local Looped-Transformer Student & Capability-Density Frontier

Receipts: [`phase4_5_bpd_student_interference_density.json`](receipts/phase4_5_bpd_student_interference_density.json) and BPD repo `mechinterp/bpd/results/gb_v4_03_student_interference_density.json`.  
**Epistemic Boundary:** All Phase 4 and Phase 5 mechanistic and recurrent-visit observations are from the local PyTorch looped-transformer student (`d_model=64`, RTX 3050 CUDA `111.14 MiB` peak VRAM, `seeds = 101, 202, 303, 404, 505`, `1,377.48s`) and are **not** claims about Inkling-2-Mini internal activations. All Phase 5 curves are **empirical achievable bounds** for this architecture and training protocol, not universal theoretical lower bounds. All sealed BPD cohorts (`NC09`, `AMM03`–`AMM10`, `ARG-03-N`, `FSI-04`) remain untouched.

### 4.1 Five-Seed Sequential Interference Mitigation (`Task A Reasoning -> Task B Recovery`)

| Strategy (`r=8, T=6`, 5 seeds) | Reason Acc | Recov Acc | Mixed Acc | Retention Acc | Reason Forgetting |
|---|---:|---:|---:|---:|---:|
| `ordinary_sequential_lora` | `0.0725 ± 0.0449` | `1.0000 ± 0.0000` | `0.5625` | `0.0758` | `+0.5933` |
| `orthogonal_gradient_projection` *(negative result)* | `0.0908 ± 0.0418` | `1.0000 ± 0.0000` | `0.5758` | `0.0925` | `+0.5750` |
| `modular_skill_adapters` *(split-rank `4+4`, 0 replay)* | `0.6642 ± 0.0373` | `1.0000 ± 0.0000` | `0.8250` | `0.8242` | `+0.0017` |
| `replay_balanced_lora` *(`37.5%` replay)* | `0.6758 ± 0.0396` | `1.0000 ± 0.0000` | `0.8258` | `0.8492` | `-0.0100` |
| `bpd_subspace_protection` *(`21.7%` replay + visit-weighted)* | `0.6700 ± 0.0390` | `1.0000 ± 0.0000` | `0.8266` | **`0.8625`** | `-0.0042` |

- **Negative Result Explained:** Pure `orthogonal_gradient_projection` (`+0.5750` forgetting) fails in a shared-weight looped transformer because weight updates orthogonal to Stage-1 singular subspaces still perturb intermediate states recycled across visits `v = 1..5`.

### 4.2 Visit-by-Visit Trajectory Separability & 6-Arm Dose-Matched Patching (`bpd_mechanism_verified = False`)

| Visit | Linear Sep (`A vs B`) | Centroid Cosine | Early-Exit Reason | Early-Exit Recov | Donor Margin Shift (`STOP->RETRY`) | Orth-Random Shift | Clean Reason Corruption (`Donor / Orth`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `v=0` | `0.8750` | `+0.6928` | `0.6042` | `0.0375` | `+5.63` (`-12.97 -> -7.34`) | `+0.14` | `0.042 / 0.000` |
| `v=1` | `0.9208` | `+0.1956` | `0.6958` | `0.3250` | **`+6.83`** (`-12.97 -> -6.14`) | `+0.03` | `0.008 / 0.000` |
| `v=2` | `0.9333` | `-0.1293` | `0.7083` | `0.8417` | `+5.83` (`-12.97 -> -7.14`) | `+0.03` | `0.000 / 0.000` |
| `v=3` | `0.9667` | `-0.2286` | `0.7167` | **`1.0000`** | `+4.97` (`-12.97 -> -8.00`) | `-0.38` | `0.000 / 0.000` |
| `v=4` | `0.9750` | `-0.4320` | `0.7125` | `1.0000` | `+3.54` (`-12.97 -> -9.43`) | `+0.72` | `0.000 / 0.000` |
| `v=5` | `0.9750` | `-0.4180` | `0.6958` | `1.0000` | `+2.62` (`-12.97 -> -10.35`) | `+0.75` | `0.000 / 0.004` |

- Reasoning and recovery start aligned (`v=0`, `cos = +0.6928`), orthogonalize at `v=1..2`, and bifurcate into antipodal `97.5%` linearly separable attractors by `v=4..5`, with early-exit recovery crystallizing sharply at `v=2..3`.
- **Honest Null Argmax Flip Result:** Single-visit dose-matched `donor_causal_patch` yields a `227x` larger logit-margin shift than orthogonal random at `v=1` (`+6.83` vs `+0.03`) with `0.000` clean reasoning corruption at `v=2..5`, yet produces `0.000` argmax flips against the `-12.97`-nat multi-visit decision margin (`bpd_mechanism_verified = False`).

### 5.1 Empirical Achievable Capability-Density Frontiers (5 Seeds, Local Student)

| Config | Total Params | Trainable Params (`LoRA`) | Mean Eff. Rank | Inference FLOPs / Ex | Ext. Tool FLOPs | Reason | Recov | Retention | Joint Mean | Meets `90/90/95` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `r1_T6` | `42,891` | `1,611` (`896`) | `1.00` | `10.58M` | `0` | `0.6533` | `1.0000` | `0.8525` | `0.8300` | `False` |
| **`r2_T6`** *(rank Pareto peak)* | `43,787` | **`2,507`** (`1,792`) | `1.85` | `10.84M` | `0` | `0.6542` | `1.0000` | `0.8583` | **`0.8325`** | `False` |
| `r4_T6` | `45,579` | `4,299` (`3,584`) | `2.81` | `11.36M` | `0` | `0.6492` | `1.0000` | `0.8550` | `0.8300` | `False` |
| `r8_T6` | `49,163` | `7,883` (`7,168`) | `3.86` | `12.39M` | `0` | `0.6508` | `1.0000` | `0.8408` | `0.8229` | `False` |
| `r16_T6` *(rank reason peak)* | `56,331` | `15,051` (`14,336`) | `4.70` | `14.45M` | `0` | `0.6642` | `1.0000` | `0.8483` | `0.8304` | `False` |
| **`r8_T2`** *(FLOP Pareto peak)* | `49,163` | `7,883` (`7,168`) | `4.02` | **`4.13M`** | `0` | `0.6658` | `1.0000` | **`0.8817`** | **`0.8444`** | `False` |
| `r8_T4` | `49,163` | `7,883` (`7,168`) | `4.13` | `8.26M` | `0` | `0.6650` | `1.0000` | `0.8617` | `0.8356` | `False` |
| `r8_T8` *(depth reason peak)* | `49,163` | `7,883` (`7,168`) | `4.00` | `16.52M` | `0` | **`0.6717`** | `1.0000` | `0.8600` | `0.8396` | `False` |
| `r8_T10` *(over-looping drop)* | `49,163` | `7,883` (`7,168`) | `3.94` | `20.65M` | `0` | `0.6358` | `1.0000` | `0.8408` | `0.8198` | `False` |

---

## Phase 6: Live Inkling Continuation & Multi-Seed Sealed Confirmation

Receipts: [`phase6_campaign_summary.json`](receipts/phase6_campaign_summary.json), [`phase6_confirmation_rows.json`](receipts/phase6_confirmation_rows.json).

### 6.1 Experimental Design

- **Balanced Leak-Free Train Corpus (`1,121` turn datums, strictly `train` splits only):** `795` V4-02 recovery+Bellman datums + `144` freshly harvested intra-episode `mixed_mode_train` (`24/24` verified, 2×) + `62` freshly harvested direct-reasoning (`31/40` verified, 2×) + `120` retention/`loop_budget` (`6×`)/`bf02_v3` (`3×`) anchors.
- **Optimization (`2` epochs cosine SFT `3.5e-5 -> 7.0e-6`, `batch_size=32`, `72` steps + `4` live `seed=None` multi-turn `cispo` RLVR rounds with full replay anchoring):**
  1. `modular_adapter_baseline`: Public-signal-routed dual adapter (`v4_sft` + `v42_rlvr_s1`, **`182.3M` active LoRA params**, including intra-episode Stage-A -> Stage-B adapter switching on `TOOLS_LOCKED_STAGE_B`).
  2. `v43_ordinary_cont_s20261241`: Ordinary continuation initialized from `v42_rlvr_s1` (`91.2M` params).
  3. `v43_spectral_mitigation_s20261241` & `v43_spectral_mitigation_s20261253`: Two independent training seeds initialized from the frozen Phase 3 dev winner **`interp_lam075`** (`91.2M` params).

### 6.2 Sealed Confirmation Matrix (`444` OOD Presentations per Arm)

| Arm (Active LoRA Params) | `bOOD` (72) | `rOOD` (192) | `corr` (24) | `unav` (24) | `inv_acc` | `iOOD` (72) (`indep` / `tool` / `part`) | `mixOOD` (36) | `lb32` (/32) | `bf16` (/16) | `ret24` (/24) |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `v42_rlvr_s1` *(V4-02 parent, 91.2M)* | `98.61%` (71) | `98.96%` (190) | `100.0%` | `100.0%` | `0` | `50.0%` (`8.3%` / `87.5%` / `16.7%`) | `72.2%` *(18)* | `26/32` | `8/16` | `24/24` |
| `modular_adapter_baseline` *(182.3M)* | `98.61%` (71) | `98.96%` (190) | `100.0%` | `100.0%` | `0` | `54.2%` (`20.8%` / `87.5%` / `16.7%`) | `69.4%` (25) | **`31/32`** | `8/16` | `24/24` |
| `v43_ordinary_cont_s20261241` *(91.2M)* | **`100.00%` (72)** | **`100.00%` (192)** | **`100.0%`** | **`100.0%`** | **`0`** | `54.2%` (**`25.0%`** / `83.3%` / `16.7%`) | `88.9%` (32) | **`31/32`** | `7/16` | `24/24` |
| **`v43_spectral_mitigation_s20261241`** *(91.2M)* | **`98.61%` (71)** | **`100.00%` (192)** | **`100.0%`** | **`100.0%`** | **`0`** | **`58.3%`** (`16.7%` / **`100.0%`** / **`25.0%`**) | `91.7%` (33) | `28/32` | **`10/16`** | **`24/24`** |
| **`v43_spectral_mitigation_s20261253`** *(91.2M)* | **`100.00%` (72)** | **`100.00%` (192)** | **`100.0%`** | **`100.0%`** | **`0`** | `55.6%` (`16.7%` / `95.8%` / `16.7%`) | **`97.2%` (35)** | `28/32` | `9/16` | **`24/24`** |

### 6.3 Confirmation Gate Checklist

| Target Gate | `modular` | `ordinary_s1` | `spectral_s1` | `spectral_s2` | Status |
|---|---|---|---|---|---|
| Research recovery `>= 95%` | `98.96%` PASS | `100.00%` PASS | **`100.00%` PASS** | **`100.00%` PASS** | **PASS (all)** |
| Corrupted-cert & unavailable-tool `>= 95%` | `100% / 100%` PASS | `100% / 100%` PASS | **`100% / 100%` PASS** | **`100% / 100%` PASS** | **PASS (all)** |
| Bellman OOD `>= 95%` | `98.61%` PASS | `100.00%` PASS | **`98.61%` PASS** | **`100.00%` PASS** | **PASS (all)** |
| Historical `loop_budget_32 = 32/32` | `31/32` MISS | `31/32` MISS | `28/32` MISS | `28/32` MISS | **MISS (best 31/32)** |
| Independent `bf02_ood_acq` direct `>= 10/16` | `8/16` MISS | `7/16` MISS | **`10/16` PASS** | `9/16` MISS | **PASS (`spectral_s1`)** |
| Retention guard `24/24` | `24/24` PASS | `24/24` PASS | **`24/24` PASS** | **`24/24` PASS** | **PASS (all)** |
| Zero accepted invalid certificates | `0` PASS | `0` PASS | **`0` PASS** | **`0` PASS** | **PASS (all)** |
| Positive adaptive utility across all 4 regimes | PASS | PASS | **PASS** | **PASS (best)** | **PASS (all)** |

### 6.4 Four-Regime Experimental Economics (`264` Combined Bellman + Recovery OOD Presentations)

| Arm | `low_overhead` Util (`EffCost`) | `balanced` Util (`EffCost`) | `high_tool_cost` Util (`EffCost`) | `tight_latency` Util (`EffCost`) |
|---|---:|---:|---:|---:|
| `modular_adapter_baseline` (`v42_rlvr_s1` tool route) | `0.9011` (`756.7`) | `0.7940` (`1,413.6`) | `0.5614` (`3,482.0`) | `0.6223` (`3,280.1`) |
| `v43_ordinary_cont_s20261241` | `0.9221` (`708.3`) | `0.8216` (`1,338.8`) | `0.6018` (`3,330.1`) | `0.6601` (`3,113.5`) |
| `v43_spectral_mitigation_s20261241` | `0.9187` (`707.2`) | `0.8190` (`1,331.0`) | `0.6015` (`3,301.2`) | `0.6591` (`3,086.1`) |
| **`v43_spectral_mitigation_s20261253`** | **`0.9224`** (`708.9`) | **`0.8224`** (`1,335.4`) | **`0.6041`** (`3,314.2`) | **`0.6618`** (`3,098.7`) |

All three single-adapter Phase 6 arms **strictly dominate** the `182.3M`-param `modular_adapter_baseline` across every economic regime (`+0.021` to `+0.043` net utility AND `-48` to `-194` lower effective compute cost) using half the LoRA parameters (`91.2M`).

### 6.5 Root-Level Paired Bootstrap 95% CIs (Independent Roots)

| Comparison | Panel (`N` Roots) | Mean `Δ` | 95% Bootstrap CI | Root `W / L / T` | Exact Sign `p` |
|---|---|---:|---|---:|---:|
| `spectral_s1` vs `modular` | `mixed_mode_ood` (`18`) | **`+0.2222`** | **`[+0.0556, +0.4167]`** | `6 / 1 / 11` | `0.1250` |
| `spectral_s1` vs `modular` | `recovery_ood` (`96`) | `+0.0104` | `[0.0000, +0.0260]` | `2 / 0 / 94` | `0.5000` |
| `spectral_s1` vs `modular` | `bf02_ood_acq_direct` (`8`) | `+0.1250` | `[-0.1250, +0.3750]` | `3 / 1 / 4` | `0.6250` |
| `spectral_s1` vs `modular` | `loop_budget_32` (`16`) | `-0.0938` | `[-0.2500, +0.0625]` | `1 / 3 / 12` | `0.6250` |
| `spectral_s1` vs `ordinary_s1` | `bf02_ood_acq_direct` (`8`) | `+0.1875` | `[-0.1250, +0.5000]` | `3 / 1 / 4` | `0.6250` |
| `spectral_s1` vs `ordinary_s1` | `interference_ood` (`12`) | `+0.0417` | `[-0.0833, +0.1806]` | `5 / 6 / 1` | `1.0000` |
| `spectral_s1` vs `ordinary_s1` | `loop_budget_32` (`16`) | `-0.0938` | `[-0.1875, 0.0000]` | `0 / 3 / 13` | `0.2500` |
| `spectral_s2` vs `ordinary_s1` | `mixed_mode_ood` (`18`) | `+0.0833` | `[0.0000, +0.2222]` | `2 / 0 / 16` | `0.5000` |
| `spectral_s2` vs `ordinary_s1` | `bf02_ood_acq_direct` (`8`) | `+0.1250` | `[0.0000, +0.2500]` | `2 / 0 / 6` | `0.5000` |
| `spectral_s2` vs `ordinary_s1` | `loop_budget_32` (`16`) | `-0.0938` | `[-0.1875, 0.0000]` | `0 / 3 / 13` | `0.2500` |

**Interpretation of the Tradeoff:** Initializing multi-mode continuation from `interp_lam075` consistently improves `bf02_ood_acq` direct (`+18.8pp` / `+12.5pp`), `mixed_mode_ood` (`91.7%` / `97.2%` vs `88.9%`), `tool_adaptation` (`100.0%` / `95.8%` vs `83.3%`), and `iOOD` (`58.3%` / `55.6%` vs `54.2%`) across both seeds, while ordinary continuation from `v42_rlvr_s1` preserves higher `loop_budget_32` (`31/32` vs `28/32`, `0` vs `1`/`0` truncations; `1` vs `3`/`4` wrong-completed items) and `iOOD indep` (`25.0%` vs `16.7%`). Notably, Phase 3 showed `restore_early_mid_L0_15` reached `30/32` on `loop_budget_32` zero-shot (vs `27/32` for `interp_lam075`), pointing directly to layer-selective early/middle initialization as a concrete follow-up hypothesis.

---

## Phase 7: Exact Live Archives, Consumption Ledger & Negative Results

### 7.1 Private Hugging Face Archives (Zero Replay, `0.0` Exact Round-Trip Error)

Receipt: [`hf_v4_03_adapter_manifests.json`](receipts/hf_v4_03_adapter_manifests.json). Both independent seeds were exported directly from live evaluated Tinker `TrainingClient` weights, uploaded to private repo `AlephFunk/Inky-Checkpoint-Archive`, re-downloaded at their pinned revision, verified by SHA-256, reloaded into Tinker, verified to **`0.0` exact tokenwise error (`l2_diff = 0.0`, `max_abs_diff = 0.0` across all 33 anchor tokens)**, and cleaned up (`tinker_temp_checkpoints_deleted = true`).

- **Seed 1 (`v43_spectral_mitigation_s20261241`, `7/8` gates):**
  - Revision: `5a616841735a17084193d4a3fb75d077b8d970fb`
  - Manifest: `https://huggingface.co/AlephFunk/Inky-Checkpoint-Archive/blob/5a616841735a17084193d4a3fb75d077b8d970fb/data_ogre/2026-12-11/goblinbench-v4-03-spectral-s20261241.json`
  - Weights (`364,666,962` B, `sha256: f1276459a0c15d7500845e99301b76338840aeae73e2228423fcd608ea208b2a`): `https://huggingface.co/AlephFunk/Inky-Checkpoint-Archive/blob/5a616841735a17084193d4a3fb75d077b8d970fb/training_exports/data_ogre/2026-12-11/goblinbench-v4-03-spectral-s20261241/adapter_model.safetensors`
  - Config (`933` B, `sha256: 93adb2b242fd09f3b1d800073f191237672386be4a27e5e276953e518d25717d`): `https://huggingface.co/AlephFunk/Inky-Checkpoint-Archive/blob/5a616841735a17084193d4a3fb75d077b8d970fb/training_exports/data_ogre/2026-12-11/goblinbench-v4-03-spectral-s20261241/adapter_config.json`
- **Seed 2 (`v43_spectral_mitigation_s20261253`, `100%` bOOD + `100%` rOOD + `97.2%` mixOOD + best economics):**
  - Revision: `8b5906f2145fe35ef0cca93f976d837fd6ff00b8`
  - Manifest: `https://huggingface.co/AlephFunk/Inky-Checkpoint-Archive/blob/8b5906f2145fe35ef0cca93f976d837fd6ff00b8/data_ogre/2026-12-11/goblinbench-v4-03-spectral-s20261253.json`
  - Weights (`364,666,962` B, `sha256: 128603b06da3b98f15befce97ce32ef075fab5792f533076d6efe9fad56a8c9c`): `https://huggingface.co/AlephFunk/Inky-Checkpoint-Archive/blob/8b5906f2145fe35ef0cca93f976d837fd6ff00b8/training_exports/data_ogre/2026-12-11/goblinbench-v4-03-spectral-s20261253/adapter_model.safetensors`
  - Config (`933` B, `sha256: 93adb2b242fd09f3b1d800073f191237672386be4a27e5e276953e518d25717d`): `https://huggingface.co/AlephFunk/Inky-Checkpoint-Archive/blob/8b5906f2145fe35ef0cca93f976d837fd6ff00b8/training_exports/data_ogre/2026-12-11/goblinbench-v4-03-spectral-s20261253/adapter_config.json`

### 7.2 Consumption Ledger & Negative Results / Unresolved Limitations

Full ledger: [`tinker_consumption_ledger.json`](receipts/tinker_consumption_ledger.json) (`paid_spend_usd = $0.00`, `0` leftover GB-V4-03 temp checkpoints; includes all failed/invalidated attempts, mid-campaign host server restart, and transparent record of the over-broad TTL cleanup incident during restart recovery).

**Summary of Negative Results & Unresolved Limitations:**
1. **`loop_budget_32 = 32/32` not restored by any single arm:** `ordinary_cont` and `modular_baseline` reached `31/32`; both `spectral_mitigation` seeds landed at `28/32`. Achieving simultaneous `32/32` `loop_budget_32` + `10/16` `bf02_ood_acq` + `100%` recovery likely requires initializing from layer-selective `restore_early_mid_L0_15` (`30/32` zero-shot) or allocating a larger `loop_budget` replay share (`> 48/1,121 = 4.3%`).
2. **Tinker LoRA $O(8)$ symmetry breaking:** Exact rank-16 / SVD-rotated refactorizations cannot be evaluated faithfully on Tinker without changing runtime logprobs (`0.19–0.31` nats), restricting zero-distortion offline adapter composition to monomial-preserving `r=8` operations with tied `w1.lora_A == w3.lora_A`.
3. **Orthogonal Gradient Projection fails in shared-weight looped transformers:** In the BPD local student, `orthogonal_gradient_projection` retained only `9.08%` reasoning accuracy (`+57.50pp` forgetting), confirming that single-step parameter orthogonality does not prevent cross-visit recurrent state interference.
4. **Local-student 6-arm patching null flip result (`bpd_mechanism_verified = False`):** Strong directional margin shift (`+6.83` vs `+0.03` orthogonal random, `0.000` clean corruption) did not flip discrete argmax across `-12.97`-nat multi-visit margins.
5. **Local-student capacity ceiling (`90/90/95` unmet):** At `d_model = 64` and `200` steps, no rank `1..16` or depth `2..10` reached `90%` reasoning accuracy (`max = 67.2%` at `r=8, T=8`), establishing empirical achievable bounds rather than universal minima.
6. **Inkling-2-Mini internal activations remain black-box:** Tinker exposes weight export/import and token logprobs only; no hidden-state hooks are available on Inkling-2-Mini.

---

## Reproducibility

```bash
# 1. BPD reusable spectral & local-student suite (BPD repo, branch research/gb-v4-03-spectral-composition)
pytest mechinterp/bpd/tests/test_spectral_lora_and_interference.py
pytest mechinterp/bpd/tests

# 2. DataGoblin focused GB-V3.1 / V4 / V4-02 / V4-03 unit tests (branch research/goblinbench-v4-03-capability-composition)
pytest tests/unit/test_goblinbench_v3.py tests/unit/test_goblinbench_v4.py \
       tests/unit/test_goblinbench_v4_02.py tests/unit/test_goblinbench_v4_03.py
```
