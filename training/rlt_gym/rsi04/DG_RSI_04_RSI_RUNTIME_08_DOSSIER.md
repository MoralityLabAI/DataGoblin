# DG-RSI-04 / RSI-RUNTIME-08 — Anchored Recursive Distillation and Productive Recurrence

**Continuation base:** `MoralityLabAI/DataGoblin` commit `b8dbde2a5a9d4cd899f9e63057b61e1543995c53` (`PR #262`, RSI-03 receipts preserved untouched as immutable development evidence)  
**Branch:** `research/dg-rsi-04-rsi-runtime-08-20261202`  
**Execution envelope:** CPU-only (zero VRAM, live GPU pretraining untouched), 4 threads, `below_normal` priority, `vramorama` Job Object caps (`4096 MiB` inference / `8192 MiB` training), zero model downloads.

---

## Executive Summary

DG-RSI-04 / RSI-RUNTIME-08 audits RSI-03, qualifies all locally available real Aleph checkpoints (`10M`, `100M`, `400M`; `1B/step-2420` weights are not on disk and were not downloaded), establishes a strong verified-SFT warm-start on real `Aleph-400M`, disentangles moving-reference mechanisms via a full 2×2 factorial plus controls, evaluates anchored RSI with six admission gates, tests cost-charged productive internal recurrence controllers, implements and A/B/B/A-profiles `RSI-RUNTIME-08` super-dispatch, proves sufficient conditions for anchored RSI improvement, and confirms frozen CAL winners across 3 seeds (`11, 23, 37`) on `128` fresh ordinary + `128` fresh OOD roots.

### Headline Outcomes (All Measured on Real Aleph Weights)

1. **Stage A (RSI-03 Attribution Audit):** Documented 5 programmatic attribution corrections (`audit_digest = 1ece1062a295...`): cached-text vs regenerated-text conflation, implicit verifier access in `best_wrong`, task-regime separation, re-labeling RSI-03's `6.27×` as a multiplicative projection, and `BPD` vs `family_only` (+0.0016 AUC) + `8107/8192 MiB` RAM headroom. Opened outstanding RSI-03 PR `#262`.
2. **Stage B (Competence Ladder `10M -> 100M -> 400M` on 64 paired CAL roots, `1531/4096 MiB`):**
   - General text NLL drops monotonically: `10.1156` (ppl `24,727`) → `6.3475` (ppl `571.05`) → **`4.1665` (ppl `64.49`)**.
   - Open-ended JSON generation emerges at `400M`: `0/14` (`10M`) → `0/14` (`100M`) → **`4/14` schema-valid JSON parsed** (`0/14` exact verified pre-SFT).
   - **Developmental depth specialization:** `Aleph-100M` peaks at extrapolated `R=3` (`R1..R4: 0.359 / 0.391 / 0.453 / 0.438`, `+6.25 pp` at `R=3`), whereas `Aleph-400M` specializes sharply at its pretraining depth `R=2` (`R1..R4: 0.438 / 0.500 / 0.391 / 0.359`, **`+6.25 pp` from `R=1->R=2`**, then **`-10.94 pp` at `R=3`** and **`-14.06 pp` at `R=4`**).
   - Sequential repair (`d=1..8` at `R=2`) transitions from destructive (`10M`: 9 regressions vs 4 repairs) to zero-regression plateau (`400M`: 0 repairs, 0 regressions, `expected -0.0086`) — positive verifier-free repair headroom has **not** yet emerged at 400M tokens.
3. **Stage C (Verified SFT Bootstrap on Isolated Real `Aleph-400M`, `7069/8192 MiB`):**
   - Replacing Windows `safe_open` mmap with a zero-mmap 32 MiB chunked streaming BF16 reader cut commit charge by **`3,770 MiB`** (`7,958 -> 4,193 MiB` VMS), enabling both Answer-Coda LoRA (`1,058,816` params, step-0 parity `0.00e+00`) and gradient-checkpointed 10-block Recurrent-Core + Coda LoRA (`1,298,432` params, `cal14 greedy = 0.5714` at `u=32`).
   - Answer-Coda Verified SFT scales monotonically across `32 -> 128 -> 256` roots and `16 -> 128` updates from baseline **`0.4375`** to frozen warm-start **`0.6406` CAL greedy (`+20.31 pp`)**, `expected = 0.2924`, `brier = 0.6871`, with **zero general-text NLL degradation** (`4.1583 -> 4.1564`, `-0.0019 nats`).
4. **Stage D (2×2 Moving-Reference Factorial + Controls on `Aleph-400M` Warm-Start `0.6406`):**
   - Unanchored moving weights **strictly degrade** performance (`D2 = 0.3906`, `-7.81 pp` vs `D1 = 0.4688`; `D4 = 0.3750`, `-10.94 pp` vs `D3 = 0.4844`). EMA partially damps drift (`D5 = 0.4375`, `+6.25 pp` over `D4`), while controls without unverified refinement KL (`D6_shuffled_ref = 0.6875`, `D8_indep_sampling = 0.6562`) outperform all unverified refinement KL arms.
5. **Stage E (Anchored RSI Tournament `L = SFT + alpha * gate(x) * RSI_KL + beta * KL_to_base`):**
   - Successive halving across 20 `(alpha, beta)` cells selected Verified SFT `(0.0, 0.0)` as top overall and `(alpha=0.25, beta=0.0)` as best non-zero anchored RSI.
   - Among 6 admission gates at `u=24`, **`positive_repair_surplus`** (`accept = 0.3906`, `CAL greedy = 0.5938`, `expected = 0.2887`, `4` regressions) ranked first — matching principal control Verified SFT (`0.5938`, `expected = 0.2884`) and beating `verified_correctness`, `teacher_confidence`, `bpd_loop_geometry`, `cross_model_agreement`, and `random_matched_rate`.
6. **Stage F (Productive Internal Recurrence on `400M` and `100M`):**
   - **Negative result preserved honestly:** `family_only` (`R1->R2 Spearman rho = +0.648` on `400M`, `+0.712` on `100M`) beats `bpd_r1_free` (`+0.609` / `+0.651`) and strictly dominates cost-charged `bpd_displacement_r2` (`minR=2` = `24 visits/tok` mandatory acquisition cost). Once task family is residualized out, `residualized_bpd` drops to near zero (`rho = +0.067` on `400M`, `+0.027` on `100M`).
7. **Stage G (`RSI-RUNTIME-08` Super-Dispatch, `1575/4096 MiB`):**
   - Opt-in `--features rsi-r08-superdispatch` achieves **`0.0` bit-for-bit same-ISA logit parity** (and `0.0` rollback parity), reduces dispatches/step by **`-19.83%`** (`121 -> 97`), cuts `barrier_wait_subset` by **`53%–73%`**, and speeds up prefill (`1.22×–1.30×`), decode (`1.02×–1.08×`), and rollouts (`1.07×–1.22×`) on real `Aleph-400M`. Under live host variance (`B1=10.11 < A1=12.30`), the conservative A/B/B/A gate keeps default VNNI untouched pending 6-round clean-host confirmation.
8. **Stage H & I (Compactification Theory + 3-Seed Prospective Confirmation on `ORD128` & `OOD128`, `6463/8192 MiB`):**
   - On `ORD128` (3 seeds `11, 23, 37`), **Verified SFT** (`0.6771`, `+22.40 pp` vs base `0.4531`, 95% CI `[+0.1406, +0.3073]`, `0.3385` verified/CPU-s = **`1.49×` actual measured efficiency**) and **Anchored RSI** (`0.6771`, `0.3378` verified/CPU-s, `text_nll = 4.1564`) tie cleanly, completely eliminating the collapse of `fixed_ref_kl` (`0.5938`) and `moving_ref_kl` (`0.5677`, `-2.60 pp` vs fixed on `ORD128`; `-3.65 pp`, 95% CI `[-0.0729, -0.0052]` strictly negative on `OOD128`).
   - **Promotion verdict:** `retain_verified_sft_as_principal_baseline_preserve_negative_promotion_gate` (`promote_anchored_rsi_over_sft = false`), directly explained by Theorem H since measured post-SFT repair surplus on `Aleph-400M` remains negative (`-0.0067 <= 0`).

---

## Stage A — RSI-03 Attribution Audit & Local Checkpoint Inventory

Receipt: [stage_a_rsi03_audit.json](receipts/stage_a_rsi03_audit.json) (`audit_digest = 1ece1062a295...`). RSI-03 receipts in `training/rlt_gym/rsi03/receipts/` remain byte-for-byte untouched and were opened for review in `PR #262`.

| Audit ID | Attribution Correction Applied in DG-RSI-04 |
|---|---|
| `AUDIT-01` | Separated cached-text moving-weight distillation (`D2`) from genuinely regenerated on-policy text (`D3`, `D4`, `D5`). |
| `AUDIT-02` | Audited RSI-03 `best_wrong` implicit verifier access; all unverified Stage B/D arms use strictly verifier-free `argmax` priors, while `D7_verified_ref` is segregated under `privileged_verified_arms`. |
| `AUDIT-03` | Separated open-ended JSON generation, exact verification, candidate-ranking greedy/expected accuracy, calibration (ECE/Brier), and verifier-assisted `pass@k`. |
| `AUDIT-04` | Re-labeled RSI-03's `6.27×` combined speedup as a multiplicative projection; Stages H & I measure actual fitted student runtime (`verified_solutions_per_cpu_s`). |
| `AUDIT-05` | Addressed RSI-03 `BPD` vs `family_only` (`+0.0016` AUC) via Stage F cost-charged marginal-utility routers and `residualized_bpd`; resolved `8107/8192 MiB` RAM tightness via zero-mmap chunked BF16 loading (`6463-7069 MiB` peak). |

### Local Checkpoint Inventory (Zero Downloads Performed)

| Checkpoint | Tokens Seen | Step | Source SHA-256 (prefix) | Local Status |
|---|---:|---:|---|---|
| `aleph_10m_step39` | `10,000,000` | 39 | `2e40e32da6a6...` | Local + Q4-P16 packed |
| `aleph_100m_step383` | `100,000,000` | 383 | `1f226c608302...` | Local + Q4-P16 packed |
| `aleph_400m_gold_v1` | `400,000,000` | 999 | `921210cf82c3...` | Local + Q4-P16 packed (**Primary**) |
| `aleph_1b_next450m_step2420` | `1,000,000,000` | 2420 | `54cd8cef41e3...` | Metadata JSON only; weights absent locally (not downloaded per policy) |

---

## Stage B — Checkpoint Competence Ladder (`10M -> 100M -> 400M`)

Receipt: [stage_b_competence_ladder.json](receipts/stage_b_competence_ladder.json) (`suite_manifest_digest = d5cfd72856d9...`, `seed = 20261202`, `0` overlap with K06, RSI-03, or across `TRAIN=256 / CAL=64 / ORD=128 / OOD=128`; `peak_mib = 1531 / 4096 MiB`).

| Checkpoint | Text NLL (PPL) | Open JSON (14 CAL) | `R=1` Greedy | `R=2` Greedy (Exp) | `R=3` Greedy | `R=4` Greedy | Free Seq `d1->d4` Greedy (Rep/Reg) | Ver Best-of-4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Aleph-10M` | `10.1156` (`24727`) | `0/14` (`0` ver) | `0.2813` | `0.2656` (`0.2790`) | `0.2969` | `0.2813` | `0.2656 -> 0.1875` (`4 / 9`) | `0.6563` |
| `Aleph-100M` | `6.3475` (`571.05`) | `0/14` (`0` ver) | `0.3594` | `0.3906` (`0.3027`) | **`0.4531`** | `0.4375` | `0.3906 -> 0.4063` (`1 / 0`) | `0.6875` |
| `Aleph-400M` | **`4.1665` (`64.49`)** | **`4/14`** (`0` ver) | `0.4375` | **`0.5000`** (`0.2882`) | `0.3906` | `0.3594` | `0.5000 -> 0.5000` (`0 / 0`) | **`0.7031`** |

**Key Developmental Findings:**
- **Recurrence depth specialization:** Between `100M` and `400M` tokens, native `R=2` climbs `+10.94 pp` (`0.3906 -> 0.5000`), and the `R=1 -> R=2` step becomes strongly productive (`+6.25 pp`). However, extrapolating to `R=3` (`0.3906`) and `R=4` (`0.3594`) reverses from `+6.25 pp` at `100M` to `-10.94 pp` / `-14.06 pp` at `400M`, confirming depth aliasing/specialization to the fixed pretraining loop count.
- **Sequential repair headroom:** By `400M` tokens, destructive sequential regressions disappear (`9 -> 0`), and `paired14` `R=2` expected accuracy ticks up (`0.2961 -> 0.3170`), but full-panel `64 CAL` verifier-free repair headroom remains non-positive (`expected -0.0086`, `greedy 0.0`).

---

## Stage C — Verified SFT Bootstrap on Real `Aleph-400M`

Receipt: [stage_c_sft_bootstrap.json](receipts/stage_c_sft_bootstrap.json) (`source_sha256 = 921210cf...`, `peak_mib = 7069 / 8192 MiB`). Train bank provenance is strictly tagged (`reference_solver_demo: 125`, `synthetic_repair: 131`, `model_generated_repair: 0`).

| Configuration | Train Roots | Updates | CAL Greedy | CAL Expected | CAL Brier | Text NLL ($\Delta$ vs Base) | Fit Wall / CPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline `Aleph-400M` BF16 | 0 | 0 | `0.4375` | `0.2892` | `0.7026` | `4.1583` (`0.0000`) | — |
| Coda-LoRA (`r=8`, 1.06M) | 32 | 64 | `0.5000` | `0.2801` | `0.7082` | `4.1446` (`-0.0137`) | `180.6s / 712.4s` |
| Coda-LoRA (`r=8`, 1.06M) | 128 | 64 | `0.5625` | `0.2828` | `0.7009` | `4.1489` (`-0.0093`) | `182.8s / 721.8s` |
| Coda-LoRA (`r=8`, 1.06M) | 256 | 64 | `0.5781` | `0.2845` | `0.6977` | `4.1476` (`-0.0107`) | `183.8s / 724.7s` |
| **Frozen Warm-Start Coda-LoRA** | **256** | **128** | **`0.6406`** | **`0.2924`** | **`0.6871`** | **`4.1564` (`-0.0019`)** | `300.8s / 1186.7s` |
| Core+Coda LoRA (`r=4`, 1.30M, ckpt) | 32 | 16 / 32 | `0.5000 / 0.5714` *(cal14)* | `0.2823 / 0.2821` | — | — | `285.9s / 1130.6s` |

Open-ended JSON on the 7-root balanced CAL probe remained `1/7` parsed (`0/7` exact verified) pre- and post-SFT; full generative exact-JSON emergence requires longer multi-turn generative fine-tuning beyond 128 updates.

---

## Stage D — Disentangling Moving-Reference Mechanisms (2×2 Factorial + Controls)

Receipt: [stage_d_moving_ref_factorial.json](receipts/stage_d_moving_ref_factorial.json) (all arms start from frozen Stage C warm-start `CAL greedy = 0.6406`, matched `32` updates / `2` rounds / `128` teacher passes; response-only forward KL via PR `#189` `response_kl`).

| Arm | Privilege Class | Teacher Weights | Reference Text | Regen Switches | Verifier Calls | CAL Greedy ($\Delta$ vs Warm) | CAL Expected | Text NLL |
|---|---|---|---|---:|---:|---:|---:|---:|
| `D1_frozen_w_frozen_txt` | `unverified` | `frozen` | `frozen` | 0 | 0 | `0.4688` (`-0.1719`) | `0.2811` | `4.1559` |
| `D2_moving_w_frozen_txt` | `unverified` | `moving` | `frozen` | 0 | 0 | `0.3906` (`-0.2500`) | `0.2749` | `4.1545` |
| `D3_frozen_w_regen_txt` | `unverified` | `frozen` | `regen` | 6 | 0 | `0.4844` (`-0.1563`) | `0.2811` | `4.1561` |
| `D4_moving_w_regen_txt` | `unverified` | `moving` | `regen` | 15 | 0 | `0.3750` (`-0.2656`) | `0.2754` | `4.1547` |
| `D5_ema_w_regen_txt` | `unverified` | `ema (0.9)` | `regen` | 12 | 0 | `0.4375` (`-0.2031`) | `0.2774` | `4.1552` |
| `D6_shuffled_ref` | `unverified_control` | `frozen` | `frozen (shuf)` | 0 | 0 | **`0.6875` (`+0.0469`)** | `0.2867` | `4.1659` |
| `D8_indep_sampling` | `unverified_control` | `frozen` | `indep_sample` | 0 | 0 | **`0.6562` (`+0.0156`)** | `0.2906` | `4.1550` |
| `D7_verified_ref` | **`privileged_verified`** | `frozen` | `verified_gold` | 0 | 64 | `0.5469` (`-0.0938`) | `0.2871` | `4.1566` |

**2×2 Main Effects (CAL Greedy):**
- Moving weights (frozen text): **`-0.0781`** (`D2 - D1`); Moving weights (regen text): **`-0.1094`** (`D4 - D3`).
- On-policy regen text (frozen weights): `+0.0156` (`D3 - D1`); On-policy regen text (moving weights): `-0.0156` (`D4 - D2`).
- **Causal diagnosis:** Unanchored pure self-distillation without verified SFT anchoring erodes the warm-start policy, and moving weights amplify this drift (`-7.8` to `-10.9 pp`). Even privileged `D7_verified_ref` (`0.5469`) drops `-9.38 pp` without the SFT anchor term.

---

## Stage E — Anchored RSI Tournament

Receipt: [stage_e_anchored_tournament.json](receipts/stage_e_anchored_tournament.json).  
Objective: $\mathcal{L}(\theta) = \mathcal{L}_{\text{SFT+preserve}}(\theta) + \alpha \cdot g(x)\,\mathrm{KL}(q_T(\cdot|x)\,\|\,p_\theta(\cdot|x)) + \beta\,\mathrm{KL}(p_0(\cdot|x)\,\|\,p_\theta(\cdot|x))$.

- **Successive halving (`20` cells $\alpha \in \{0, 0.1, 0.25, 0.5, 1.0\} \times \beta \in \{0, 0.01, 0.1, 0.5\}$, R1 `u=8` → R2 `u=16` → R3 `u=32`):** Top overall was Verified SFT `(0.0, 0.0)`; best non-zero anchored RSI selected on CAL was `(alpha=0.25, beta=0.0)`. Larger anchor strength `beta=0.5` reduced regressions vs base from `4 -> 3` (`89.29%` preservation) and lowered `text_nll` to `4.1520`.
- **6-Gate Tournament at `(alpha=0.25, beta=0.0, u=24)`:**

| Admission Gate | Accept Rate | CAL Greedy | CAL Expected | CAL Brier | Repairs / Regressions vs Base | Preservation |
|---|---:|---:|---:|---:|---:|---:|
| `principal_control_verified_sft` (`alpha=0`) | `1.0000` | **`0.5938`** | `0.2884` | `0.6924` | `14 / 4` | `0.8571` |
| **`positive_repair_surplus` (Selected)** | **`0.3906`** | **`0.5938`** | **`0.2887`** | **`0.6922`** | **`14 / 4`** | **`0.8571`** |
| `verified_correctness` | `0.4531` | `0.5781` | `0.2884` | `0.6927` | `14 / 5` | `0.8214` |
| `bpd_loop_geometry` | `0.5000` | `0.5781` | `0.2886` | `0.6926` | `14 / 5` | `0.8214` |
| `teacher_confidence` | `0.5000` | `0.5781` | `0.2881` | `0.6934` | `13 / 4` | `0.8571` |
| `cross_model_agreement` | `0.5781` | `0.5625` | `0.2884` | `0.6929` | `13 / 5` | `0.8214` |
| `random_matched_rate` | `0.4531` | `0.5625` | `0.2878` | `0.6940` | `13 / 5` | `0.8214` |

---

## Stage F — Productive Internal Recurrence (`400M` & `100M`)

Receipts: [stage_f_productive_recurrence.json](receipts/stage_f_productive_recurrence.json) (`400M`), [stage_f_productive_recurrence_100m.json](receipts/stage_f_productive_recurrence_100m.json) (`100M`).  
Target: $V(x, R) = (\mathbb{E}[\text{acc}(x, R+1)] - \mathbb{E}[\text{acc}(x, R)]) / \Delta\text{Visits}(R \to R+1)$ with explicit acquisition-cost accounting (`bpd_displacement_r2` charged mandatory `min_start_r = 2`, i.e., `24 visits/tok`).

| Controller (`Aleph-400M`, `N=64`) | Min Start $R$ | Best Exp Acc | Greedy at Best Exp | Mean Visits/Tok | Total CPU-s | $R_1\to R_2$ Spearman $\rho$ | $R_1\to R_2$ Sign Acc | $R_2\to R_3$ Spearman $\rho$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 1 | `0.2944` | `0.5000` | `20.72` | `744.1s` | `+1.000` | `1.000` | `+1.000` |
| **`family_only`** | **1** | **`0.2932`** | `0.4375` | **`15.56`** | **`557.9s`** | **`+0.648`** | **`0.828`** | `+0.445` |
| `bpd_r1_free` | 1 | `0.2931` | `0.4375` *(peaks `0.4844` @ 19.0 vis)* | `15.41` | `553.2s` | `+0.609` | `0.766` | **`+0.588`** |
| `bpd_displacement_r2` *(cost-charged)* | **2** | `0.2884` | `0.5000` | `29.31` | `1014.1s` | `+0.609` | `0.766` | `+0.588` |
| `entropy` | 1 | `0.2921` | `0.4375` | `14.00` | `496.1s` | `+0.407` | `0.594` | `+0.349` |
| `margin` | 1 | `0.2921` | `0.4375` | `14.00` | `496.1s` | `+0.285` | `0.578` | `+0.534` |
| `residualized_bpd` | 1 | `0.2921` | `0.4375` | `14.00` | `496.1s` | **`+0.067`** | `0.594` | `+0.187` |
| `shuffled_geometry` | 1 | `0.2921` | `0.4375` | `14.00` | `496.1s` | `-0.099` | `0.562` | `+0.350` |

**Honest Verdict:** On both `Aleph-400M` and `Aleph-100M` (`family_only rho = +0.712` vs `residualized_bpd rho = +0.027`), BPD loop-geometry features owe nearly all marginal-utility predictive power to task-family confounding, and charging `bpd_displacement_r2`'s mandatory `R=2` acquisition cost renders it strictly dominated by zero-cost `family_only` and `bpd_r1_free`.

---

## Stage G — RSI-RUNTIME-08 (`--features rsi-r08-superdispatch`)

Receipt: [stage_g_runtime_08.json](receipts/stage_g_runtime_08.json) (`peak_mib = 1575 / 4096 MiB`, real `aleph-400m-q4-p16.alephp`, `below_normal`, 4 threads, `cargo test --all-features` = `5/5` passed).

- **Implementation (`Agonist/cpu_runner/native_kernels/src/{pool.rs,model.rs}`):** Opt-in feature flag preserving default VNNI untouched; eliminates 24 short-context GQA worker barriers/step (`len <= 32`) via inline single-thread head loop and adds contention-resilient `max_take=4` guided micro-chunking + yield-before-park persistent workers (`256`-spin barrier yield). Preserves exact `eval_batch` / `eval_token` semantics for PR `#159` FG-X5 compatibility.
- **Exact same-ISA parity:** `B=1` `max_abs_logit_diff = 0.0` (bit-for-bit identical); rollback parity `A2 vs A1 = 0.0`.
- **Measured A/B/B/A Gains on Real `Aleph-400M`:**

| Batch | Dispatches/Step | `barrier_wait_subset` | Prefill Speedup | Decode Speedup (A -> B tok/s) | Rollout Speedup |
|---:|---:|---:|---:|---:|---:|
| `B=1` | `121.0 -> 97.0` (`-19.83%`) | `12.39% -> 5.27%` (`-57.5%`) | **`1.2925×`** | `1.0629×` (`10.575 -> 11.240`) | `1.0691×` |
| `B=2` | `121.0 -> 97.0` (`-19.83%`) | `11.11% -> 2.99%` (`-73.1%`) | **`1.3028×`** | `1.0232×` | **`1.2214×`** |
| `B=4` | `121.0 -> 97.0` (`-19.83%`) | `15.01% -> 7.06%` (`-53.0%`) | **`1.2185×`** | **`1.0824×`** | `1.0773×` |

- **Decision:** `keep_default_vnni_superdispatch_experimental_only` — conservative A/B/B/A gate did not flip default because `B1=10.11 < A1=12.30` under concurrent host load.

---

## Stage H — Compactification Theory & Sufficient Conditions for Anchored RSI

Receipt: [stage_h_compactification.json](receipts/stage_h_compactification.json).

### Theorem (Sufficient Conditions for Anchored Recursive Self-Improvement)

Consider the anchored RSI objective over a bounded verifier reward $R(x, y) \in [0, 1]$:
$$
\mathcal{L}(\theta) = \mathcal{L}_{\text{SFT}}(\theta) + \alpha\,\mathbb{E}_{x}\!\left[g(x)\,\mathrm{KL}\!\big(q_T(\cdot\mid x)\,\|\,p_\theta(\cdot\mid x)\big)\right] + \beta\,\mathbb{E}_{x}\!\left[\mathrm{KL}\!\big(p_0(\cdot\mid x)\,\|\,p_\theta(\cdot\mid x)\big)\right],
$$
with admission set $G = \{x : g(x) = 1\}$ of probability mass $\gamma = \mathbb{P}(G) \in (0, 1]$.

**Assumptions:**
1. **(A1 Bounded Reward):** $R(x, y) \in [0, 1]$ for all $(x, y)$.
2. **(A2 Gated Teacher Surplus):** On admitted prompts $G$, the teacher $q_T$ achieves expected reward surplus $\mathbb{E}[R(q_T) - R(p_0)\mid G] \ge \Delta_T > 0$.
3. **(A3 Distillation Fidelity):** The fitted student achieves $\mathbb{E}[\mathrm{KL}(q_T(\cdot\mid x)\,\|\,p_\theta(\cdot\mid x))\mid G] \le \varepsilon_{\text{KL}}$.
4. **(A4 Anchor Trust Region):** The anchor term $\beta$ bounds student drift off the admitted set by $\mathbb{E}[\mathrm{KL}(p_0(\cdot\mid x)\,\|\,p_\theta(\cdot\mid x))\mid G^c] \le \varepsilon_{\text{anchor}}(\beta)$.

**Proof & Bound:** Decompose the expected policy improvement across $G$ and $G^c$:
$$
\mathbb{E}[R(p_\theta) - R(p_0)] = \gamma\,\mathbb{E}[R(p_\theta) - R(p_0)\mid G] + (1-\gamma)\,\mathbb{E}[R(p_\theta) - R(p_0)\mid G^c].
$$
For bounded $R \in [0,1]$, $|R(p) - R(q)| \le \mathrm{TV}(p, q) \le \sqrt{\tfrac{1}{2}\mathrm{KL}(q\|p)}$ by Pinsker's inequality and Jensen's inequality (concavity of $\sqrt{\cdot}$). Hence:
$$
\mathbb{E}[R(p_\theta) - R(p_0)\mid G] = \mathbb{E}[R(q_T) - R(p_0)\mid G] - \mathbb{E}[R(q_T) - R(p_\theta)\mid G] \ge \Delta_T - \sqrt{\frac{\varepsilon_{\text{KL}}}{2}},
$$
and on $G^c$:
$$
\mathbb{E}[R(p_\theta) - R(p_0)\mid G^c] \ge -\sqrt{\frac{\varepsilon_{\text{anchor}}(\beta)}{2}}.
$$
Combining both regions yields the sufficient condition for strict policy improvement $\mathbb{E}[R(p_\theta)] > \mathbb{E}[R(p_0)]$:
$$
\gamma\!\left(\Delta_T - \sqrt{\frac{\varepsilon_{\text{KL}}}{2}}\right) > (1-\gamma)\sqrt{\frac{\varepsilon_{\text{anchor}}(\beta)}{2}}.
$$
**Empirical Verification on `Aleph-400M` (Paired `CAL14` Repair Kernels):**

| Model / Adapter | $p_1$ (Attempt 1) | $P(\text{correct}\mid\text{wrong})$ | $P(\text{preserve}\mid\text{correct})$ | Repair Surplus | $\lambda_2$ | Cat. KL / TV vs Verifier Op |
|---|---:|---:|---:|---:|---:|---:|
| `baseline_400m` | `0.2970` | `0.2465` | `0.3704` | `-0.0137` | `0.1239` | — |
| `coda_lora_sft_warmstart` | `0.3067` | **`0.2781` (`+0.0316`)** | `0.3494` | `-0.0067` (`+0.0070`) | `0.0713` | `0.1824 / 0.1656` |
| `anchored_rsi_best_gate` | `0.3001` | `0.2722` (`+0.0257`) | `0.3427` | `-0.0067` | `0.0705` | **`0.1775 / 0.1648`** |
| `core_lora_post_32_updates` | `0.2821` | `0.2356` (`-0.0109`) | `0.3552` | `-0.0128` (`+0.0010`) | `0.1196` | — |

Because even post-SFT `Aleph-400M` has negative repair surplus (`-0.0067 <= 0`, violating A2 $\Delta_T > \sqrt{\varepsilon_{\text{KL}}/2}$), Theorem H predicts exactly what Stages D, E, and I observed: unanchored KL collapses (`-8` to `-27 pp`), while Anchored RSI prevents collapse and matches Verified SFT without yet surpassing it.

---

## Stage I — Prospective Confirmation (`ORD128` & `OOD128`, 3 Seeds `11, 23, 37`)

Receipt: [stage_i_prospective_confirmation.json](receipts/stage_i_prospective_confirmation.json) (`source_unchanged_after_run = true`, `peak_mib = 6463 / 8192 MiB`). Candidate selection was frozen strictly on CAL (`moving_arm = D5_ema_w_regen_txt`, `anchored_rsi = (alpha=0.25, beta=0.0, gate=positive_repair_surplus)`).

| Arm | `ORD128` Greedy (Exp) | `ORD128` Verified / CPU-s | `OOD128` Greedy (Exp) | General Text NLL |
|---|---:|---:|---:|---:|
| `baseline_400m` | `0.4531` (`0.2860`) | `0.2271` | **`0.5313`** (`0.3016`) | `4.1583` |
| **`verified_sft` (Principal)** | **`0.6771`** (`0.2902`) | **`0.3385` (`1.49×`)** | `0.5182` (`0.2805`) | `4.1567` |
| `anchored_rsi` | **`0.6771`** (`0.2903`) | `0.3378` (`1.49×`) | `0.5078` (`0.2808`) | `4.1564` |
| `fixed_ref_kl` | `0.5938` (`0.2821`) | `0.2961` | `0.4714` (`0.2747`) | `4.1563` |
| `moving_ref_kl` (`D5`) | `0.5677` (`0.2785`) | `0.2835` | `0.4349` (`0.2709`) | `4.1556` |

### Paired Root-Bootstrap 95% CIs (`B=2000`) & Promotion Gates

- `ORD128 sft_vs_base_greedy`: **`+0.2240`**, 95% CI `[+0.1406, +0.3073]` (**excludes 0 positive**).
- `ORD128 anchored_vs_base_greedy`: **`+0.2240`**, 95% CI `[+0.1406, +0.3099]` (**excludes 0 positive**).
- `ORD128 anchored_vs_sft_greedy`: `0.0000`, 95% CI `[-0.0104, +0.0104]` (`excludes_zero_positive = false`).
- `ORD128 moving_vs_fixed_greedy`: `-0.0260`, 95% CI `[-0.0547, +0.0026]` (`excludes_zero_positive = false`).
- `OOD128 moving_vs_fixed_greedy`: **`-0.0365`**, 95% CI `[-0.0729, -0.0052]` (**strictly negative**).
- `OOD128 anchored_vs_sft_expected`: `+0.000314`, 95% CI `[+0.000143, +0.000496]` (excludes 0 positive on expected probability, while greedy is `-0.0104`).
- **Verifier-assisted sequential refinement vs Independent Best-of-N (`ORD128`, matched proposal budgets):** Independent Best-of-N strictly outperforms sequential refinement at `N=2` (`0.4944 vs 0.4835`), `N=4` (`0.7409 vs 0.7264`), and `N=8` (`0.9298 vs 0.9233`) because $r = 0.2722 < p_1 = 0.2903$.
- **Promotion Gate Verdict:** `retain_verified_sft_as_principal_baseline_preserve_negative_promotion_gate`.

---

## Resource Governance, GDK Lanes & Continuation Commands

- **Resource Cap Summary:** [resource_cap_summary.json](receipts/resource_cap_summary.json) — every final run remained well within `vramorama` Job Object limits (`Stage B: 1531/4096 MiB`, `Stage G: 1575/4096 MiB`, `Stage C: 7069/8192 MiB`, `Stages D-I: 6463/8192 MiB`, `limit_hit = false`).
- **GDK Lanes Registered (`configs/hillclimb/lanes.json`):** `anchored_distillation`, `productive_recurrence`, `runtime_superdispatch` (independently climbable via `python -m training.rlt_gym.rsi04.run_dg_rsi_04 --lane <lane> --out-dir <dir>`).
- **Ranked Follow-Up Queue (including Aleph-1B continuation commands):** [ranked_followup_experiments.json](receipts/ranked_followup_experiments.json).
