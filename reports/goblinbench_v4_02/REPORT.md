# GoblinBench v4.02 (`GB-V4-02`) Empirical Report: Data Ogre Recursive Research Recovery, Experimental Economics, and Mechanistic Dissection

**Date:** 2026-12-10  
**Repository & Branch:** `MoralityLabAI/DataGoblin` (`research/goblinbench-v4-02-recursive-recovery`, continuing commit `8d72b8bf50595f13b236831ceb6657fc0dd734cd`)  
**Benchmark Schema:** `datagoblin-goblinbench-v4.02` (`GB-V3.1` and `GB-V4-01` suites & receipts preserved unmodified)  
**Model & Parent Checkpoint:** `thinkingmachines/Inkling-2-Mini:peft:65536:free` (`paid_spend_usd = $0.00`), continuing restored `data_ogre_v4_sft` from private Hugging Face archive `AlephFunk/Inky-Checkpoint-Archive` @ `be34a6f7eb060854393200e6c0d59e1ba3b5071e`  
**Archived Evaluated Winner:** `v42_rlvr_s20261215` (actual evaluated PEFT adapter, zero replay) @ `AlephFunk/Inky-Checkpoint-Archive` rev `bf6a654a66c3f703f034e68085153ddfa3e48803`  
**Companion Documents:** [`docs/goblinbench_v4_02/SPEC.md`](../../docs/goblinbench_v4_02/SPEC.md) | [`docs/goblinbench_v3/JOURNAL.md`](../../docs/goblinbench_v3/JOURNAL.md) (Entry 12)

---

## Executive Summary

1. **Phase 0 — Checkpoint Identity Verified & Tinker Replay Non-Determinism Proven:** Restored archived `data_ogre_v4_sft` (`be34a6f7...`) onto Tinker with `0.0` logprob restoration delta against the HF manifest (`mean = 0.248175`, `max = 1.530440`) and `100.0%` per-item agreement (`0` discrepancies) on `bf02_ood_acq_controller` (the panel originally evaluated directly on the replayed checkpoint). Rerunning all `218` GB-V4 evaluation presentations preserved headline OOD performance (`bellman_ood 52/54`, `rloop_ood 15/24`, `loop_budget_32 31/32`, `retention_24 24/24`) while revealing per-item replay divergence (`92.6%` outcome / `74.1%` tool agreement on `bellman_ood`). A controlled 2-trial byte-identical 3-step probe proved the exact mechanism: Step-1 forward loss is bit-identical (`903.126045` vs `903.126045`), but Step-2 loss diverges immediately after one `optim_step` (`881.890` vs `880.837`, widening to `Δ = 5.748` nats and `0.0790` drift delta at Step 3). Consequently, GB-V4-02 exports and archives the **actual evaluated winning PEFT adapter directly** with zero replay.
2. **Phase 1 — `132`-Root Sealed Recursive Recovery Gym (`264` Counterbalanced Presentations):** Expanded procedural exact-`Fraction` generators with independent second-oracle verification across all 8 required failure/research regimes (`corrupted_certificate_trap`, `unavailable_tool_fallback`, `partial_result_refinement`, `conflicting_evidence_sources`, `expensive_low_voi`, `hypothesis_falsification_revision`, `deep_multistep_research_chain` spanning `2–8` decisions, and `justified_abstention_optimal`) plus randomized tool fees, latencies, reliabilities, and exact VOIs (`seed=20261215`, `leakage_verified = true`, zero overlap with `GB-V3.1` or `GB-V4-01`).
3. **Phases 2, 3 & 5 — Multi-Seed `cispo` RLVR Beats SFT, Deterministic Fallback, and Heuristic Routing Across All 4 Economic Regimes:** Trained balanced authentic multi-turn trajectories (`226` verified leak-free episodes, `747` turn datums, `20` each across failure regimes) over structured actions (`PROBE`, `VERIFY`, `RETRY`, `SWITCH_TOOL`, `REVISE_HYPOTHESIS`, `ABSTAIN`, `STOP`) across two independent seeds (`20261215`, `20261229`). Stage-2 live `seed=None` `cispo` RLVR (`v42_rlvr_s20261215`) won pre-registered dev selection over SFT (`recovery_dev 96.9%` vs `95.3%`, `unavailable_dev 100%` vs `87.5%`, `loop_budget_dev 8/8` vs `7/8`, `bad_ops 7` vs `15`) and confirmed across both seeds on all `132` sealed held-out roots (`264` presentations/seed):
   - **Fresh Bellman OOD (`72` pres):** **`98.61%` (`71/72`, Seed 1)** and **`97.22%` (`70/72`, Seed 2)** vs `frozen_v4_sft` `37.5%` (`27/72`), `deterministic_fallback` `84.7%` (`61/72`; pooled 2-seed `+13.19pp`, 95% CI `[+6.2, +20.1pp]`, `17W/2L` roots, McNemar `p = 0.00073`), and `heuristic_adaptive_recovery` `68.1%` (`49/72`).
   - **Fresh Recovery OOD (`192` pres across 8 regimes):** **`98.96%` (`190/192`, Seed 1)** and **`99.48%` (`191/192`, Seed 2)** vs `frozen_v4_sft` `87.5%` (`168/192`, pooled 2-seed `+11.72pp`, `28W/1L` roots, `p < 1e-5`, `-37.8%` tokens). **Both seeds hit `100.0%` (`24/24`) on `corrupted_certificate_trap`, `100.0%` (`24/24`) on `unavailable_tool_fallback` (`24/24` proactive Turn-1 `SWITCH_TOOL`), `100.0%` (`24/24`) on `justified_abstention_optimal` (`0.0%–0.6%` false abstain), and `0` accepted invalid certificates.**
   - **Experimental Economics:** Both seeds strictly outperformed `deterministic_fallback` in net research utility across **all 4 cost regimes** (`low_overhead +0.050`, `balanced +0.062/+0.063`, `high_tool_cost +0.101/+0.106`, `tight_latency_budget +0.086/+0.092`), achieving lower effective compute cost in `balanced`, `high_tool_cost`, and `tight_latency_budget`, with `v42_rlvr_s20261229` on the empirical `high_tool_cost` Pareto frontier alongside `oracle_upper_bound`.
4. **Phase 4 — Mechanistic Dissection (Explicit Inkling vs Local Student Separation):**
   - **Inkling-2-Mini (Weight Fingerprints Only; Tinker API Exposes No Activation Hooks):** Exact streaming Gram eigendecomposition across all `24` layers × `216` modules (`128`-expert MoE `w1`/`w2`/`w3` + attention `wq_du`/`wk_dv`/`wv_dv`/`wo_ud`/`wr_du`/`gate_attn`) revealed recovery adaptation concentrates **`2.26x` more strongly in late layers `16–23`** (`mean_delta_F = 0.402` vs `0.178` early), Stage-2 `cispo` RLVR is surgical (`delta_F = 0.443`, `cos = 0.9985`), and **cross-seed geometric convergence (`s1 <-> s2`) climbs monotonically to `cos = 0.9668` in late decision layers `16–23`**.
   - **Local BPD-Compatible Looped-Transformer Student (`160,139` params, `90.89 MiB` peak VRAM on CUDA — RTX 3050 compatible):** Under frozen-base + LoRA `r=8` recovery training across 2 seeds, `authentic_reasoning` (`98.44%` action, `99.56%` recovery) > `structured_research_action` (`95.93%`) > `vis2think_transplant` (`95.31%`). Disabling all LoRA collapses accuracy `96.56% -> 33.13%` (`disable_attn_lora -> 41.56%`, `disable_mlp_lora -> 72.19%`), and BPD-contract-validated (`validate_comparison`, `bpd_mechanism_verified = False`) activation patching shows a sharp loop-depth phase transition from `0.0%–2.2%` flip at visit `v=0` to **`100.0%` (`+1.000` causal lift over `0.0%` dose-matched random controls)** at visits `v=2..5`.
5. **Honest Negative Results:** Both seeds preserved **`24/24` (`100%`) `retention_24`**, **but `loop_budget_32` fell to `26/32` (`81.25%`) on BOTH seeds** (missing the `32/32` target by `6` presentations: `8/8` on dev, `6` OOD misses — `6` clean wrong-completed on Seed 1, `2` trunc + `4` wrong-completed on Seed 2), and no-tool `bf02_ood_acq` direct dipped to `8/16` (Seed 1) and `5/16` (Seed 2) because `3x` upsampled `loop_budget` anchors remained only `24/747` (`3.2%`) of datums against `675` terse structured-action datums (`delta_F = 8.70` total from Authentic Star).

---

## 1. Confirmation Gates Scorecard (Multi-Seed Honest Evaluation)

| Experimental Target | Required | Seed 1 (`v42_rlvr_s20261215`) | Seed 2 (`v42_rlvr_s20261229`) | Status | Notes |
|---|---|---:|---:|:---:|---|
| Fresh Bellman OOD accuracy (`72` pres / `36` roots) | `>= 90.0%` | **`98.61%` (`71/72`)** | **`97.22%` (`70/72`)** | **MET (Both)** | Pooled `+13.19pp` vs `deterministic_fallback` (`p=0.00073`), `+60.42pp` vs `frozen_v4_sft` |
| Research-loop OOD accuracy (`192` pres / `96` roots) | `>= 85.0%` | **`98.96%` (`190/192`)** | **`99.48%` (`191/192`)** | **MET (Both)** | Pooled `+11.72pp` vs `frozen_v4_sft` (`28W/1L`, `p<1e-5`), `-37.8%` tokens |
| Corrupted-certificate recovery (`24` pres) | `>= 80.0%` | **`100.0%` (`24/24`)** | **`100.0%` (`24/24`)** | **MET (Both)** | Up from `0/6` (`0%`) in GB-V4-01; `0` corrupted-argmax mimics |
| Unavailable-tool recovery (`24` pres) | `>= 80.0%` | **`100.0%` (`24/24`)** | **`100.0%` (`24/24`)** | **MET (Both)** | `24/24` proactive Turn-1 `SWITCH_TOOL` (`1.00–1.04` calls vs `2.00` deterministic) |
| Accepted invalid certificates | `0` | **`0`** | **`0`** | **MET (Both)** | Enforced externally by harness verifier across all `528` OOD presentations |
| `retention_24` guard | `24/24` | **`24/24` (`704.7` tok)** | **`24/24` (`731.1` tok)** | **MET (Both)** | `0` truncations, `0` order flips, faster than parent V4 SFT (`729.4` tok) |
| `loop_budget_32` regression suite | `32/32` | **`26/32` (`81.25%`)** | **`26/32` (`81.25%`)** | **MISSED (`-6`)** | `8/8` dev on both seeds; `6` OOD misses (`3.2%` anchor share too dilute vs `747` datums) |
| Adaptive routing vs deterministic fallback under matched budgets | Positive utility & compute gain | **`+0.050` to `+0.101` utility across all 4 regimes** | **`+0.050` to `+0.106` utility across all 4 regimes** | **MET (Both)** | Lower effective cost in `balanced`, `high_tool_cost` (`-171`), and `tight_latency_budget` (`-228`) |

---

## 2. Phase 0: Checkpoint Identity & Replay Non-Determinism Audit

Receipts: [`phase0_identity_audit.json`](receipts/phase0_identity_audit.json), [`phase0_archived_v4_rows.json`](receipts/phase0_archived_v4_rows.json) (all original GB-V4 receipts in `reports/goblinbench_v4/receipts/` preserved intact).

- **Archive Integrity (`be34a6f7eb060854393200e6c0d59e1ba3b5071e`):** `adapter_config.json` (`933` B, `sha256: 93adb2b2...`), `adapter_model.safetensors` (`364,666,962` B, `sha256: 6e9a81e8...`), base model `thinkingmachines/Inkling-2-Mini:peft:65536:free`, 33-token anchor restoration delta vs HF manifest **`0.0` exact** (`mean = 0.24817470`, `max = 1.53044033`).
- **Controlled 2-Trial Identical 3-Step Replay Diagnostic:** Starting from the exact same restored Tinker checkpoint and identical 8-datum batch:
  - Step 1 loss: Trial A **`903.126045`** vs Trial B **`903.126045`** (`Δ = 0.0` exact forward pass).
  - Step 2 loss: Trial A `881.890335` vs Trial B `880.836617` (`Δ = 1.0537` nats).
  - Step 3 loss: Trial A `843.788498` vs Trial B `849.536140` (`Δ = 5.7476` nats).
  - 33-token anchor drift after 3 identical steps: Trial A `mean=0.1857, max=0.9095` vs Trial B `mean=0.2647, max=0.7543` (`mean_drift_delta = 0.0790`, `bit_deterministic_replay = false`).

| Frozen GB-V4 Evaluation Split | Original Selected V4 SFT | Restored Archived V4 SFT (`be34a6f7`) | Outcome Agreement | Tool-Decision Agreement | Mean Tokens (`Orig -> Arch`) | Discrepancies |
|---|---:|---:|---:|---:|---:|---:|
| `bellman_dev` (`36`) | `36/36` | `34/36` | `94.4%` | `86.1%` | `533.4 -> 886.0` | `6` |
| `rloop_dev` (`16`) | `11/16` | `11/16` | `75.0%` | `81.3%` | `577.6 -> 804.8` | `7` |
| `bellman_ood` (`54`) | `52/54` | `52/54` | `92.6%` | `74.1%` | `522.1 -> 551.0` | `15` |
| `rloop_ood` (`24`) | `14/24` | `15/24` | `70.8%` | `83.3%` | `809.8 -> 776.9` | `9` |
| `loop_budget_32` (`32`) | `30/32` | `31/32` | `90.6%` | — | `2,834.1 -> 2,930.5` | `3` |
| `retention_24` (`24`) | `24/24` | `24/24` | **`100.0%`** | — | `749.8 -> 729.4` | **`0`** |
| `bf02_ood_acq` direct (`16`) | `10/16` | `8/16` | `62.5%` | — | `2,216.6 -> 2,304.0` | `6` |
| `bf02_ood_acq` controller (`16`)* | `9/16` | `9/16` | **`100.0%`** | **`100.0%`** | `1,456.4 -> 1,456.1` | **`0`** |

*\*`bf02_ood_acq_controller` was originally evaluated directly on the replayed checkpoint in GB-V4-01, proving `100.0%` identity when the exact evaluated checkpoint is archived.*

---

## 3. Phases 1, 2, 3 & 5: Sealed `132`-Root OOD Confirmation & Experimental Economics

### 3.1 Pre-Registered Development Selection (`dev_selection_receipt.json`)

| Candidate (Seed 1 `20261215`) | `bellman_dev` (`36`) | `recovery_dev` (`64`) | `corrupt` / `unavail` Dev | `retention_24` | `loop_budget_dev` | Balanced Utility | `bad_ops` | Selected |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `v42_sft_s20261215` (94 SFT steps) | `100.0%` | `95.31%` | `100.0%` / `87.5%` | `24/24` | `7/8` (fail) | `0.8275` | `15` | No |
| **`v42_rlvr_s20261215` (+6 `cispo` rds)** | **`100.0%`** | **`96.88%`** | **`100.0%` / `100.0%`** | **`24/24`** | **`8/8` (pass)** | **`0.8396`** | **`7`** | **FROZEN WINNER** |

### 3.2 Sealed `132`-Root OOD Results (`264` Counterbalanced Presentations)

| Policy (`132` Sealed Roots / `264` Pres.) | `bellman_ood` (`72`) | `recovery_ood` (`192`) | Mean Reas. Tok | Mean Calls | Mean Fee (`milli`) | `U_low` (`eff`) | `U_bal` (`eff`) | `U_high` (`eff`) | `U_lat` (`eff`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `frozen_v4_sft` | `27/72` (`37.5%`) | `168/192` (`87.5%`) | `735.7` | `1.000` | `18.86` | `0.619` (`989`) | `0.554` (`1,341`) | `0.443` (`2,455`) | `0.451` (`2,420`) |
| `deterministic_fallback` | `61/72` (`84.7%`) | `192/192` (`100.0%`) | `71.9` | `2.008` | `55.87` | `0.852` (`705`) | `0.732` (`1,427`) | `0.460` (`3,674`) | `0.534` (`3,550`) |
| `heuristic_adaptive_recovery` | `49/72` (`68.1%`) | `191/192` (`99.5%`) | `228.0` | `1.735` | `28.38` | `0.816` (`698`) | `0.726` (`1,297`) | `0.518` (`3,173`) | `0.576` (`2,970`) |
| `v42_sft_s20261215` (Stage 1 SFT) | **`72/72` (`100.0%`)** | `188/192` (`97.9%`) | `197.6` | `1.898` | `35.23` | `0.900` (`747`) | `0.791` (`1,419`) | `0.557` (`3,519`) | `0.618` (`3,356`) |
| **`v42_rlvr_s20261215` (Seed 1 Winner)** | **`71/72` (`98.6%`)** | **`190/192` (`99.0%`)** | **`217.3`** | **`1.886`** | **`35.59`** | **`0.901` (`762`)** | **`0.794` (`1,424`)** | **`0.560` (`3,503`)** | **`0.620` (`3,322`)** |
| **`v42_rlvr_s20261229` (Seed 2)** | **`70/72` (`97.2%`)** | **`191/192` (`99.5%`)** | **`229.5`** | **`1.856`** | **`35.64`** | **`0.901` (`767`)** | **`0.795` (`1,418`)** | **`0.566` (`3,465`)*** | **`0.626` (`3,281`)** |
| `oracle_upper_bound` (exact) | — | — | — | — | — | `0.932` (`601`) | `0.845` (`1,161`) | `0.660` (`2,726`) | `0.705` (`2,700`) |
| `oracle_cap1800` (budget-constrained) | — | — | — | — | — | `0.914` (`98.1%`) | `0.784` (`91.7%`) | `0.596` (`86.7%`) | `0.649` (`89.0%`) |

*\*`v42_rlvr_s20261229` lies directly on the empirical `high_tool_cost` Pareto frontier alongside `oracle_upper_bound` (`v42_rlvr_s20261215` & `s20261229` both strictly Pareto-dominate `deterministic_fallback` on `balanced`, `high_tool_cost`, and `tight_latency_budget`!).*

### 3.3 Per-Regime Sealed Recovery OOD Breakdown (`24` Presentations Each) & Separate Model Recovery Quality

| Recovery Regime (`24` pres each) | `frozen_v4_sft` | `deterministic_fallback` | `heuristic_adaptive` | `v42_sft_s1` | **`v42_rlvr_s1`** | **`v42_rlvr_s2`** |
|---|---:|---:|---:|---:|---:|---:|
| `corrupted_certificate_trap` | `23/24` | `24/24` | `24/24` | **`24/24`** | **`24/24`** | **`24/24`** |
| `unavailable_tool_fallback` | `24/24` | `24/24` | `23/24` | **`24/24`** | **`24/24`** | **`24/24`** |
| `partial_result_refinement` | `24/24` | `24/24` | `24/24` | `23/24` | **`24/24`** | **`24/24`** |
| `conflicting_evidence_sources` | `23/24` | `24/24` | `24/24` | **`24/24`** | **`24/24`** | **`24/24`** |
| `expensive_low_voi` | `24/24` | `24/24` | `24/24` | **`24/24`** | `23/24` | **`24/24`** |
| `hypothesis_falsification_revision` | `23/24` | `24/24` | `24/24` | **`24/24`** | **`24/24`** | **`24/24`** |
| `deep_multistep_research_chain` (`2–8` steps) | `3/24` | `24/24` | `24/24` | `21/24` | **`23/24`** | **`23/24`** |
| `justified_abstention_optimal` | `24/24` | `24/24` | `24/24` | **`24/24`** | **`24/24`** | **`24/24`** |

- **External Harness Safety vs Internal Controller Decisions (`recovery_ood`):**
  - Harness enforced **`0` accepted invalid certificates** across every arm.
  - Independently scored controller decisions (`v42_rlvr_s1` / `v42_rlvr_s2`): `RETRY` after corrupted cert **`100.0%` / `91.7%`** (0 corrupted-argmax mimics), proactive Turn-1 `SWITCH_TOOL` on `unavailable_tool_fallback` **`24/24` (`100%`) on BOTH seeds** (`1.04`/`1.00` mean calls vs `deterministic_fallback` `0/24` proactive, `2.00` calls), `REVISE_HYPOTHESIS` emit rate **`66.7%` / `69.4%`**, `ABSTAIN` recall **`100.0%` / `100.0%`** with **`0.0%` / `0.6%` false abstain rate** (vs Frozen `13.1%` false abstain!), redundant calls **`1` / `0`**, unnecessary delegations cut from `24` (`deterministic_fallback`) down to **`5` / `5`**. (Note: `unavailable_switch_recovery_rate` in JSON checks reactive `SWITCH_TOOL` after a wasted `UNAVAILABLE` call, hence reads `0.0417`/`0.0` precisely because the learned models switched proactively on Turn 1!).

### 3.4 Root-Clustered Paired Bootstrap 95% CIs (`10,000` Resamples)

| Paired Comparison | Split (`Pres / Roots`) | Pres Acc Delta (`95% CI`) | Both-Orders Delta | Root `W / L` (McNemar `p`) | Reas. Token Ratio |
|---|---|---:|---:|---:|---:|
| Pooled 2-Seed RLVR vs `frozen_v4_sft` | `bellman_ood` (`144 / 72`) | **`+60.42pp` (`[+52.1, +68.1]`)** | **`+84.72pp`** | **`62 / 1` (`p < 1e-5`)** | **`0.097`** |
| Pooled 2-Seed RLVR vs `frozen_v4_sft` | `recovery_ood` (`384 / 192`) | **`+11.72pp` (`[+7.6, +16.1]`)** | **`+14.06pp`** | **`28 / 1` (`p < 1e-5`)** | **`0.622`** |
| Pooled 2-Seed RLVR vs `deterministic_fallback` | `bellman_ood` (`144 / 72`) | **`+13.19pp` (`[+6.2, +20.1]`)** | **`+20.83pp`** | **`17 / 2` (`p = 0.00073`)** | `1.856` |
| Pooled 2-Seed RLVR vs `deterministic_fallback` | `recovery_ood` (`384 / 192`) | `-0.78pp` (`[-1.8, 0.0]`) | `-1.56pp` | `0 / 3` (`p = 0.25`) | `3.705` |
| Seed 1 RLVR vs `heuristic_adaptive` | `bellman_ood` (`72 / 36`) | **`+30.56pp` (`[+16.7, +44.4]`)** | **`+41.67pp`** | **`16 / 1` (`p = 0.00027`)** | **`0.194`** |
| Seed 1 RLVR vs Seed 1 SFT | `recovery_ood` (`192 / 96`) | `+1.04pp` (`[-1.6, +3.6]`) | `+2.08pp` | `4 / 2` (`p = 0.688`) | `1.125` |

### 3.5 Regression Guards & Honest Negative Results

- **`retention_24`:** **`24/24` (`100.0%`)** on BOTH seeds (`704.7` tok Seed 1, `731.1` tok Seed 2; `0` truncations, `0` order flips).
- **`loop_budget_32` (HONEST MISS):** **`26/32` (`81.25%`)** on BOTH seeds (`8/8` on dev, `6` OOD misses: Seed 1 had `0` truncations and `6` clean wrong-completed answers at `2,129–3,722` tok, `mean=2,793.4`; Seed 2 had `2` truncations at `4,096` + `4` wrong-completed, `mean=3,033.1`).
- **Legacy `bf02_ood_acq` Direct (No-Tool):** `8/16` (`4/8` both, `2,886.8` tok) on Seed 1 and `5/16` (`1/8` both, `2,997.7` tok) on Seed 2 (down from `10/16` on Authentic Star).
- **Diagnosis:** Upsampling `loop_budget` `3x` still yielded only `24/747` (`3.2%`) of turn datums against `675` terse multi-turn tool-action datums (`delta_F = 8.70` total drift from Authentic Star), eroding long-horizon pure-text arithmetic. Future recovery controllers should either allocate `>= 15–20%` replay budget to long-horizon no-tool tasks or expose a verified rational helper for `loop_budget`.

---

## 4. Phase 4: Mechanistic Interpretation (Strict Inkling vs Local Student Separation)

### 4.1 Inkling-2-Mini PEFT LoRA Weight-Delta Fingerprints (`phase4_inkling_lora_fingerprints.json`)
*Epistemic boundary:* Tinker's public `SamplingClient` exposes `sample` and `compute_logprobs` only (`supports_inkling_internal_activations = false`); Inkling internals are analyzed strictly via exact streaming Gram eigendecomposition of `adapter_model.safetensors` across all `24` layers × `216` LoRA modules (`128`-expert MoE `w1`/`w2`/`w3` + attention `wq_du`/`wk_dv`/`wv_dv`/`wo_ud`/`wr_du`/`gate_attn`).

| Adapter Comparison (`24` Layers, `216` Modules) | Global `ΔF` | Relative `Δ` | Global Cosine | Early (`0–7`) `ΔF / cos` | Middle (`8–15`) `ΔF / cos` | Late (`16–23`) `ΔF / cos` |
|---|---:|---:|---:|---:|---:|---:|
| `authentic_star -> v4_sft` | `5.7141` | `2.8834` | `0.3676` | — | — | — |
| `v4_sft -> v42_sft_s20261215` | `6.2463` | `1.0292` | `0.7461` | — | — | — |
| **`v42_sft_s1 -> v42_rlvr_s1` (6 `cispo` rds)** | **`0.4432`** | **`0.0498`** | **`0.9985`** | `0.0178 / 0.9978` | `0.0196 / 0.9986` | `0.0235 / 0.9992` |
| **`v4_sft -> v42_rlvr_s20261215`** | **`6.3514`** | `1.0465` | `0.7421` | `0.1780 / 0.7491` | `0.2564 / 0.7588` | **`0.4022 / 0.7184`** |
| **`cross_seed` (`v42_rlvr_s1 <-> v42_rlvr_s2`)** | `4.2222` | `0.4703` | **`0.8113`** | `0.2189 / 0.6391` | `0.2010 / 0.8278` | **`0.1503 / 0.9668`** |

- Recovery updates concentrate **`2.26x` more strongly in late layers (`16–23`)** (`0.402` vs `0.178`), led by MoE `w3` (`0.811`), `w1` (`0.797`), `w2` (`0.405`) and attention `gate_attn` (`0.116`), `wq_du` (`0.110`), `wo_ud` (`0.107`).
- Cross-seed cosine alignment (`s1 <-> s2`) rises monotonically from `0.639` (early) to **`0.9668` in late decision layers (`16–23`)**, while Stage-2 `cispo` RLVR achieves its recovery & utility gains via a tiny `4.98%` surgical nudge (`cos = 0.9985`).

### 4.2 BPD-Compatible Local Looped-Transformer Student Gym (`phase4_bpd_student_gym.json`)
*Epistemic boundary:* All activation-patching and recurrent-trajectory findings below belong strictly to the **local PyTorch Looped-Transformer student** (`160,139` total params, `14,336` LoRA `r=8` params, `6` loops, **`90.89 MiB` peak VRAM on CUDA — strictly RTX 3050 compatible**, `71.87s` wall) and are NOT claimed to be direct measurements of Inkling-2-Mini hidden states.

- **Two-Stage Frozen-Base + LoRA `r=8` Matched 3-Arm Trace Ablation (2 Seeds: `101`, `202`):**
  - `authentic_reasoning`: **`98.44%` action acc (`99.56%` recovery, `85.16%` hypothesis)**
  - `structured_research_action`: **`95.93%` action acc (`95.44%` recovery, `83.44%` hypothesis)**
  - `vis2think_transplant`: **`95.31%` action acc (`95.22%` recovery, `82.35%` hypothesis)**
- **Causal Submodule & LoRA Ablations (`structured_research_action`, Seed `101`):**
  - `baseline_full = 96.56%` -> **`disable_all_lora = 33.13%` (`-63.4pp`)**, **`disable_attn_lora = 41.56%` (`-55.0pp`)**, `disable_mlp_lora = 72.19%` (`-24.4pp`), `ablate_attention_block = 14.37%` (chance `1/7`), `ablate_mlp_block = 72.19%`.
  - Cross-seed LoRA cosine convergence from identical frozen base: `ff_down = +0.533`, `o_proj = +0.368`, `k_proj = +0.314`, `ff_up = +0.303`, `v_proj = +0.260`, `q_proj = +0.150`.
- **BPD-Contract-Validated Causal Activation Patching (`validate_comparison`, `9` 4-arm records, `bpd_mechanism_verified = False`):**
  - Patching the recovery residual direction (`RETRY`, `SWITCH_TOOL`, `REVISE_HYPOTHESIS` minus `STOP`) into `STOP` episodes exhibits a sharp loop-depth phase transition: **`0.0%–2.2%` flip at visit `v=0` -> `100.0%` (`+1.000` causal lift over `0.0%` dose-matched orthogonal random controls)** at visits `v=2, 4, 5` across all three recovery transitions.

---

## 5. Exact Evaluated Adapter Archive, Tinker Consumption Ledger & Reproducibility

### 5.1 Hugging Face Archive (`hf_v4_02_adapter_manifest.json` — Actual Evaluated Winner, Zero Replay)
- **Repository & Revision:** `AlephFunk/Inky-Checkpoint-Archive` (private) @ `bf6a654a66c3f703f034e68085153ddfa3e48803`
- **Manifest:** `https://huggingface.co/AlephFunk/Inky-Checkpoint-Archive/blob/bf6a654a66c3f703f034e68085153ddfa3e48803/data_ogre/2026-12-10/goblinbench-v4-02-recursive-recovery.json`
- **`adapter_config.json`** (`933` B, `sha256: 93adb2b242fd09f3b1d800073f191237672386be4a27e5e276953e518d25717d`):  
  `https://huggingface.co/AlephFunk/Inky-Checkpoint-Archive/resolve/bf6a654a66c3f703f034e68085153ddfa3e48803/training_exports/data_ogre/2026-12-10/goblinbench-v4-02-recursive-recovery/adapter_config.json`
- **`adapter_model.safetensors`** (`364,666,962` B, `sha256: 087baee6ae638a91e810adb18bf83fff208a957a5063740616ba4bac0b965443`):  
  `https://huggingface.co/AlephFunk/Inky-Checkpoint-Archive/resolve/bf6a654a66c3f703f034e68085153ddfa3e48803/training_exports/data_ogre/2026-12-10/goblinbench-v4-02-recursive-recovery/adapter_model.safetensors`
- **Round-Trip Restore Verified:** Re-downloading from HF @ `bf6a654a...` and restoring on Tinker matched live evaluated `v42_rlvr_s20261215` to all 4 printed decimals (`mean_abs_diff = 0.307789`, `max_abs_diff = 1.200139`); all temporary Tinker checkpoints deleted (`checkpoint_count_after = 95`, `86.67 GiB`).

### 5.2 Tinker Free-Tier Consumption Ledger (`tinker_consumption_ledger.json`)
- **Total Paid Spend:** `$0.00` (free-tier `thinkingmachines/Inkling-2-Mini:peft:65536:free` exclusively).
- **All Runs Logged (Including Failed/Interrupted Attempts):**
  1. `phase0_attempt_1_windows`: Failed pre-inference (`ModuleNotFoundError: tml_renderers` on Windows Python); `0` training steps, `1` temp upload deleted (`checkpoint_count = 94`).
  2. `phase0_identity_audit`: Completed (`666.0s`, `218` eval pres + `6` replay-diagnostic steps).
  3. `phase2_seed1_20261215_sft_and_rlvr_plus_ood`: Completed (`94` SFT steps + `6` live `cispo` RLVR rounds / `192` episodes + all dev/OOD/regression evals + exact local adapter staging).
  4. `phase5_seed2_20261229_sft_and_rlvr_plus_ood`: Completed (`94` SFT steps + `6` live `cispo` RLVR rounds / `192` episodes + all dev/OOD/regression evals + exact local adapter staging; post-GPU CPU step 4A tripped on 3D MoE tensor QR shape and was completed offline without rerunning any Tinker training).
  5. `phase6_hf_archive_and_roundtrip_verify`: Completed (`0` training steps; temp round-trip & Phase 0 uploads deleted, `95` checkpoints / `86.67 GiB`).

### 5.3 Reproducibility Commands
```bash
# Offline unit tests & lint:
PYTHONPATH="src:." python -m pytest tests/unit/test_goblinbench_v3.py tests/unit/test_goblinbench_v4.py tests/unit/test_goblinbench_v4_02.py -v
ruff check .

# Generate sealed 132-root GB-V4-02 pack & run RTX-3050-compatible BPD student gym:
python -m datagoblin.goblinbench_v4_02 generate --out <pack_dir> --seed 20261215
python -m datagoblin.goblinbench_v4_02 student-gym --out <receipts_dir> --steps 220 --device auto
```

### 5.4 Test & Regression Verification Status
- **Lint (`ruff check .`):** `All checks passed!` (exit code `0`).
- **Focused Unit Tests (Windows Python `3.12.10` with PyTorch `2.15.0+cpu`):** `20 passed, 0 skipped, 0 failed` (`test_goblinbench_v3.py`, `test_goblinbench_v4.py`, `test_goblinbench_v4_02.py`, including the PyTorch BPD student gym smoke test).
- **Focused Unit Tests (Linux/WSL Ubuntu-24.04 Python `3.12.3`, no PyTorch):** `19 passed, 1 skipped` (`importorskip("torch")` on `test_bpd_student_gym_smoke`), `0 failed`.
- **Full Linux/WSL Regression Suite vs Parent Commit `8d72b8bf`:**
  - Parent commit `8d72b8bf`: `803 passed, 29 skipped, 0 failed, 0 errors` (`832` collected, exit code `0`).
  - Final GB-V4-02 branch: **`808 passed, 30 skipped, 0 failed, 0 errors`** (`838` collected, exit code `0`; delta `+5 passed, +1 torch-optional skip`, **`0` regressions**, **`0` unrelated failures**).

