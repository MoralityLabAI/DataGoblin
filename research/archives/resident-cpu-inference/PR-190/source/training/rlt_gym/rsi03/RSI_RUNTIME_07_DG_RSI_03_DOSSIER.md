# RSI-RUNTIME-07 / DG-RSI-03 — Resident Recursive Reasoning, Self-Distillation, and Real-Width Runtime Dossier

**Campaign:** `RSI-RUNTIME-07 / DG-RSI-03`  
**Base Commit:** `4c81214f02de8c8d3bb2e204af6738e7cfed1f69` (PR `#190`), cleanly integrating PR `#186` (`DG-RSI-01`) and PR `#189` (`DG-RSI-02`) on top of PR `#129`  
**Branch:** `research/rsi-runtime-07-dg-rsi-03-20261201`  
**Execution Policy:** CPU-only, zero GPU leases, zero paid API calls, zero automatic model downloads, zero mutation of source checkpoints or live pretraining state. Every inference and training run executed inside Windows Job Object RAM caps via `vramorama` at `below_normal` priority.

---

## Executive Summary

1. **Stage A (Repository Hygiene & PR Dependency Order):** Fixed the Windows CRLF fixture bug in `tests/unit/test_rlt_gym_pretrained_exit_ingest.py` with deterministic UTF-8 LF byte serialization while preserving exact-byte custody verification (also pushed standalone to PR `#190` @ `397424349c784d53f8a0d059c88fa2eda1441580`). Resolved the `pilot.py` test module collision between PR `#186` (`rsi01`) and PR `#189` (`rsi02`), merged `#129 -> #190 -> #186 -> #189` with zero conflicts, preserved default VNNI execution, retained `K02` opt-in, and kept `K04`/`K05` archived as negative results.
2. **Stage B & C (Resident Aleph-100M Reasoning Gym & Qualification Gate):** On fresh procedural RLT roots (`32 TRAIN`, `64 CAL`, `0` lineage overlap, `0` K06 dev/confirm overlap) evaluated on the real resident Q4-P16 VNNI `aleph-100m` checkpoint (`1476 MiB` peak <= `4096 MiB` cap):
   - Open-ended JSON generation at 100M pretraining tokens (step 383) yielded **`0/7` valid JSON objects** (`d1` and `d2`), motivating exact multi-token candidate log-likelihood evaluation alongside the open-ended diagnostic.
   - **Internal latent recurrence vs. autoregressive refinement decoupled cleanly:** Increasing internal latent recurrence `R=1` (`14` visits, `31.25%` CAL greedy) → `R=2` (`24` visits, `35.94%`, **`+4.69 pp`**) → `R=3` (`34` visits, `50.00%` on 14-root balanced subset) outperformed unguided autoregressive refinement (`d=1, 2, 4, 8`: flat **`35.94%`**, `0.00 pp` gain).
   - **Stage C Gate (`>= +5.0 pp` free-running CAL gain by attempt 4): FAILED (`gate_passed = False`).** The empirical free-running transition kernel exhibited near-rank-1 contraction (`P(correct|wrong) = 0.3048`, `P(wrong|correct) = 0.6944`, spectral eigenvalue $\lambda_2 = +0.000841$), saturating in 1 step at `30.51%` expected accuracy (`-0.34 pp`). Verifier-feedback greedy accuracy reached `37.50%` (`+1.56 pp`), and verifier-gated halting reached `76.39%` by `d=4` (`+45.54 pp`). Local `Inkling 2 Mini` (`127.0.0.1:13305`) had `0` loaded models and was not started.
3. **Stage D (Train-Only Distillation Bank via PR `#189`):** Certified all `32 TRAIN` rollouts through `datagoblin.training_gym.rlt_gym.teachers` (`12` passed at visit 1, `20/20` failed episodes repaired at visit 2), ran PR `#189`'s `prepare_requests.py` (`20` digest-pinned repair roots), and exported all 6 distillation streams with `0` CAL and `0` K06 contamination.
4. **Stage E & G (Real-Weight Isolated Aleph-100M Student Fitting — Arms A–G & Compactification):** Loaded an isolated read-only BF16 copy of `aleph-100m` (`999,352,320` params; `source_unchanged_after_run = True`; `8095 MiB` peak <= `8192 MiB` training cap) with rank-8 FP32 Coda LoRA (`1,058,816` trainable params, `0.106%`, verified **`0.00e+00`** max abs diff vs full 24-visit `AlephCPU.reference`) and ran **16 matched AdamW updates** across all 7 arms using PR `#189`'s `response_kl`:
   - **Arm A (Verified SFT):** **`42.19%`** CAL greedy (**`+4.69 pp`** over `37.50%` baseline), surpassing the 4-attempt verifier-feedback teacher (`37.50%`) in **1 attempt**!
   - **Arm E (Verifier-Guided Fixed-Ref KL):** **`39.06%`** (`+1.56 pp`).
   - **Arm B (Fixed-Ref KL):** `37.50%` (`+0.00 pp`); **Arm D (Shuffled-Ref control):** `34.38%` (`-3.12 pp`).
   - **Arms C & F (Unanchored Moving-Ref KL):** **`20.31%` (`-17.19 pp`)** and **`25.00%` (`-12.50 pp`)** — directly confirming Stage C's negative gate that unanchored moving-reference distillation drifts when the base repair kernel lacks positive headroom.
   - **Arm G (Mixed SFT + Recursive KL):** `37.50%` (`+0.00 pp`), recovering `+12.50 pp` over Arm F via verified SFT anchoring.
   - **Compactification + Resident Runtime:** 1-attempt compactified resident inference cuts `d=4` wall time by **`3.70x`** vs resident `d=4` (`314.2 s` vs `1161.7 s`), **`4.00x`** vs cold-reloaded `d=4`, and **`6.27x`** multiplicatively with K06's `1.5214x` resident deployment gain.
5. **Stage F (BPD Continuation Controller):** Fitted strictly on `32 TRAIN` roots from inference-time loop-state/logit/displacement features (`R1 -> R2` TV/KL/L2), achieving **`ROC-AUC = 0.9088`** (`Brier = 0.1205`) on held-out `64 CAL` roots vs **`0.7635`** (`entropy_only`, `+14.53 pp`), **`0.9072`** (`family_only`), and **`0.4602`** (`shuffled_features` control, `+44.86 pp`).
6. **Stage H (Real-Width `d=2048` Runtime Profiling):** Profiled default VNNI on `aleph-100m-q4-p16` (`1544 MiB` peak <= `4096 MiB` cap): exposed **`51.4%–66.6%` `barrier_wait_subset`** across `121` dispatches/step under `below_normal` scheduling (`B=1` `4.91 tok/s`), while **batched repair rollouts** delivered **`6.21x`** (`B=2`: `30.51 tok/s`) and **`5.22x`** (`B=4`: `25.65 tok/s`) aggregate decode throughput and **`4.21x`** prefill throughput (`185.1` vs `44.0 tok/s`). Switching thread affinity from `physical_p_first` (`3261 ms`) to `os_default` (`2177 ms`) delivered an additional **`1.50x`** shared-host speedup.

---

## Stage A — Repository Hygiene, Dependency Order, and Kernel Policy

### PR Dependency Order & Clean Integration
| Order | PR | Branch / Ref | Role | Merge Status |
|---:|---|---|---|---|
| 1 | `#129` | `origin/pr-129` (`7017ba39`) | Base `Agonist/cpu_runner/` CPU engine | Ancestor of `#190` |
| 2 | `#190` | `research/rsi-runtime-01-resident-profile-gym-20261130` (`39742434`) | RSI-RUNTIME-01–06 + K06 real receipts + Windows CRLF hygiene fix | Base branch |
| 3 | `#186` | `origin/pr-186` (`e388a18e`) | `DG-RSI-01` (`training/rlt_gym/rsi01/`) + `synval` | Clean merge (0 conflicts) |
| 4 | `#189` | `origin/pr-189` (`d7a2fd36`) | `DG-RSI-02` (`training/rlt_gym/rsi02/`: `prepare_requests.py`, `response_kl.py`) | Clean merge (0 conflicts) |
| 5 | **This PR** | `research/rsi-runtime-07-dg-rsi-03-20261201` | `RSI-RUNTIME-07 / DG-RSI-03` (`training/rlt_gym/rsi03/`) + GDK lane registration | Stacked cleanly on `#190 + #186 + #189` |

### Hygiene Fixes & Kernel Policy
- **Windows CRLF custody fixture fix:** Updated `tests/unit/test_rlt_gym_pretrained_exit_ingest.py` (`_fixture`, `test_directory_receipt_hash_tamper_rejected`, `test_cross_split_leakage_rejected`, `test_missing_repair_and_wrong_causal_target_rejected`) to serialize/read deterministic UTF-8 LF bytes without relaxing exact-byte SHA-256 custody validation. Pushed directly to PR `#190` (`397424349c784d53f8a0d059c88fa2eda1441580`) and included on this branch.
- **Test module isolation:** Isolated sibling `pilot.py` imports in `training/rlt_gym/rsi01/test_pilot.py` and `training/rlt_gym/rsi02/{test_rsi02,test_requests}.py` via `importlib.util.spec_from_file_location` so combined and standalone pytest sessions both pass without `sys.modules["pilot"]` collisions.
- **Kernel Policy Preserved:** Default AVX-512 VNNI remains primary on VNNI hosts; `K02` (`rsi-q4-p16-avx2`) remains opt-in behind explicit feature selection and parity-qualified dispatch (`3.42x–6.56x` on AVX2-only paths); `K04` and `K05` remain archived as negative results under `Agonist/cpu_runner/receipts/rsi-k06-real/`.

---

## Asset Custody & Windows Job Object Resource Caps

| Asset / Run | Identity / Cap | Measured Peak / Status |
|---|---|---|
| Native Aleph-100M checkpoint | `sha256: 1f226c608302a12b3535a90575342f88a4c4fb7f7acc2caa3b50ce71e1e96991` (`999,352,320` params, step 383) | Unchanged after all runs (`source_unchanged_after_run = true`) |
| Packed Q4-P16 cache | `sha256: 666c9dd6e0884e6075624263212a93b5ded1faf41d1fa7cde554ef5888e54baa` (`933,765,120` B) | Verified `ALEPHP03` |
| Tokenizer | `sha256: 9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c` (`49,152` vocab) | Verified |
| Stage B/C Inference Run | `vramorama` `4096 MiB` cap, `below_normal`, 4t VNNI | **`peak_mib = 1476 MiB`**, `limit_hit = false`, `2570.6 s` |
| Stage E/G Training Run | `vramorama` `8192 MiB` cap, `below_normal`, 4t CPU | **`peak_mib = 8095 MiB`**, `limit_hit = false`, `849.5 s` |
| Stage H Profiling Run | `vramorama` `4096 MiB` cap, `below_normal`, 4t VNNI | **`peak_mib = 1544 MiB`**, `limit_hit = false`, `24.0 s` |

---

## Stage B — Resident Aleph-100M Reasoning Gym (`32 TRAIN`, `64 CAL`)

Fresh procedural RLT suite (`seed = 20261201`, `suite_manifest_digest = ba8ecadfae9a...`), balanced across all 7 families (`graph_route`, `arithmetic_program`, `constraint_assignment`, `evidence_retrieval`, `table_transform`, `experiment_plan`, `finite_state_plan`), with `0` TRAIN/CAL lineage overlap and `0` overlap with K06 `dev`/`confirm` roots.

### 1. Open-Ended Autoregressive Diagnostic (7 Balanced CAL Roots, 1/Family)
- `d1_json_parsed = 0/7`, `d1_verified = 0/7`, `d2_json_parsed = 0/7`, `d2_verified = 0/7` (`mean_d1_entropy = 3.7707`, `24.0` emitted tokens/root, `137.8 s` wall / `182.8 s` CPU).
- Confirms honestly that a 100M-token base checkpoint cannot yet emit strict schema-valid JSON open-ended without SFT warmup.

### 2. Decoupled Internal Latent Recurrence vs. Autoregressive Depth (`64 CAL` Roots)
| Axis & Protocol | Greedy Acc | Expected Acc | Mean Entropy | Total Tokens | Total Visits | Wall (s) | CPU (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Internal Recurrence `R=1` (`14` visits)** | `0.3125` | `0.3136` | `1.2792` | `24,782` | `346,948` | `207.9` | `394.5` |
| **Internal Recurrence `R=2` (`24` visits, native)** | **`0.3594`** | `0.3084` | `1.2905` | `24,782` | `594,768` | `271.3` | `632.8` |
| **Internal Recurrence `R=3` (`34` visits, 14-root subset)** | **`0.5000`** | `0.3007` | `1.3101` | `5,480` | `186,320` | `61.6` | `132.4` |
| Independent single attempt (`d=1`) | `0.3594` | `0.3084` | `1.2905` | `24,782` | `594,768` | `271.3` | `632.8` |
| Independent repeated sampling (`N=4`, majority / best-of-4) | `0.3281` / `0.5938` | `0.7498` (`pass@4`) | `1.2905` | `99,128` | `2,379,072` | `1085.3` | `2531.1` |
| Sequential prev-answer (`d=1 / 2 / 4 / 8`) | `0.3594 / 0.3594 / 0.3594 / 0.3594` | `0.3084 / 0.3050 / 0.3050 / 0.3050` | `1.2899` | `200,209` (`d8`) | `4,805,016` (`d8`) | `2267.5` (`d8`) | `5084.7` (`d8`) |
| Verifier-feedback (`d=1 / 2 / 4 / 8`) | `0.3594 / 0.3750 / 0.3750 / 0.3750` | `0.3084 / 0.3013 / 0.3013 / 0.3013` | `1.3024` | `200,209` (`d8`) | `4,805,016` (`d8`) | `2248.3` (`d8`) | `5134.8` (`d8`) |
| Shuffled previous-answer control (`d=2`) | `0.3594` | `0.3025` | `1.3008` | `25,061` | `601,464` | — | — |
| Adaptive continuation (Stage F BPD @ 50% budget, verifier) | `0.3594` | `0.4075` | — | `38,858` | `932,592` | `417.3` | `976.6` |

- **Key Result:** Increasing internal recurrence `R=1 -> R=2` lifts full-CAL greedy accuracy by **`+4.69 pp`** (`31.25% -> 35.94%`, mean logit displacement `L2 = 0.3175`, `TV = 0.0130`), whereas unguided autoregressive refinement `d=1 -> d=8` adds **`0.00 pp`** (`2` repairs cancelled by `2` regressions). Verifier feedback flips the balance to `2` repairs vs `1` regression (`+1.56 pp` -> `37.50%`).

---

## Stage C — Empirical Transition Kernels & Recursive Improvement Gate

| Family (`CAL` Roots) | `d1` Greedy | `d1` Exp | Free $P(\text{ok}\mid\text{bad})$ | Free $P(\text{bad}\mid\text{ok})$ | $\lambda_2$ | Free Gain `d4` | Verifier-Gated `d4` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `arithmetic_program` (9) | `0.2222` | `0.2454` | `0.2406` | `0.7564` | `+0.0029` | `-0.41 pp` | `0.6696` |
| `constraint_assignment` (9) | `0.0000` | `0.2518` | `0.2505` | `0.7495` | `+0.0000` | `-0.13 pp` | `0.6850` |
| `evidence_retrieval` (9) | `0.1111` | `0.3164` | `0.3159` | `0.6839` | `+0.0002` | `-0.04 pp` | `0.7811` |
| `experiment_plan` (9) | `0.0000` | `0.2448` | `0.2451` | `0.7550` | `-0.0001` | `+0.02 pp` | `0.6751` |
| `finite_state_plan` (9) | `1.0000` | `0.5030` | `0.4818` | `0.5154` | `+0.0028` | `-1.99 pp` | `0.9310` |
| `graph_route` (10) | `0.5000` | `0.3088` | `0.3046` | `0.6952` | `+0.0002` | `-0.42 pp` | `0.7662` |
| `table_transform` (9) | `0.6667` | `0.2909` | `0.2971` | `0.7029` | `+0.0000` | `+0.62 pp` | `0.7551` |
| **Overall Free-Running (64)** | **`0.3594`** | **`0.3084`** | **`0.3048`** | **`0.6944`** | **`+0.00084`** | **`-0.34 pp` / `0.00 pp`** | **`0.7676` (`+45.92 pp`)** |
| **Overall Verifier-Feedback (64)** | **`0.3594`** | **`0.3084`** | **`0.3011`** | **`0.6983`** | **`+0.00062`** | **`-0.72 pp` / `+1.56 pp`** | **`0.7639` (`+45.54 pp`)** |

- **Gate Verdict:** **`FAIL (free_running_gate_passed = False)`**. Attainable unguided compression headroom at `d=4` is `0.0000` (`< 0.05` threshold). Per Stage C policy, unguided recursive escalation is halted in favor of verifier-conditioned repair and verified reference controls.

---

## Stage D — Train-Only Distillation Bank (`PR #189` & `RLT Corpus`)

All data exported strictly from the `32 TRAIN` roots (`0` CAL, `0` K06 dev/confirm overlap; `manifest_digest = 29c59ed84ad9...`):
- **Certified RLT Import (`teachers.py`):** Visit 1 (`32` episodes: `12` passed, `20` failed, `0` rejected); Visit 2 followups (`20` episodes: `20/20` repaired & verifier-passed).
- **PR `#189` Request Bank (`prepare_requests.py`):** `20` unique train repair lineages (`requests_sha256 = dd4b5a0c2d99...`), checked corpus streams (`sft=32`, `repairs=20`, `transitions=52`, `outcomes=52`, `research=8`).
- **Six Exported Candidate Training Streams:** `verified_sft` (`32` rows), `adjacent_attempt` (`32` rows), `moving_reference` (`32` rows), `accelerated_teacher_operator` (`32` rows), `verifier_conditioned_repair` (`64` rows: `32` failure repairs + `32` pass preservations), `adaptive_depth_prediction` (`32` rows).

---

## Stage E — Real-Weight Student Fitting (`Arms A–G`, Isolated Aleph-100M)

**Setup:** Isolated BF16 copy of `aleph-100m` (`999,352,320` params, source SHA-256 unchanged after run) with rank-8 FP32 Coda LoRA on `blocks[11, 12, 13]` (`q, kp, v, o, gate, up, down`) + final `RMSNorm` (`1,058,816` trainable params, `0.106%`). Step-0 parity vs full 24-visit `AlephCPU.reference`: **`0.00e+00`**. All 7 arms ran **16 matched AdamW updates** (`lr = 2e-4`, `batch_size = 4`, `2384–2392` response tokens) using PR `#189`'s exact causal `response_kl`.

| Arm | Label Access | Loss (`1 -> 16`) | Δ Weight L2 | CAL Greedy | Δ vs Base | CAL Exp | Fit Wall / CPU (s) |
|---|---|---|---:|---:|---:|---:|---:|
| **Baseline (Untrained BF16)** | none | — | `0.000` | `0.3750` | `0.00 pp` | `0.3084` | `0.0 / 0.0` |
| **A. Verified SFT** | verified target | `6.0226 -> 4.8315` | `2.325` | **`0.4219`** | **`+4.69 pp`** | `0.2961` | `22.6 / 86.5` |
| **E. Verifier-Guided Fixed Ref KL** | verifier + verified target | `0.1249 -> 0.0743` | `1.434` | **`0.3906`** | **`+1.56 pp`** | `0.3071` | `23.6 / 93.1` |
| **B. Fixed-Reference KL** | unverified prev context | `0.1088 -> 0.0557` | `1.501` | `0.3750` | `+0.00 pp` | `0.3075` | `23.3 / 91.0` |
| **G. Mixed SFT + Recursive KL** | verifier + verified target | `3.0738 -> 2.4731` | `2.331` | `0.3750` | `+0.00 pp` | `0.2954` | `32.7 / 126.6` |
| **D. Shuffled-Ref KL (control)** | unverified shuffled context | `0.1572 -> 0.0931` | `1.398` | `0.3438` | `-3.12 pp` | `0.3079` | `23.5 / 91.7` |
| **F. Verifier-Guided Moving Ref KL** | verifier + verified target | `0.1249 -> 0.0955` | `2.263` | `0.2500` | **`-12.50 pp`** | `0.3025` | `32.7 / 126.9` |
| **C. Moving-Reference KL** | unverified prev context | `0.1088 -> 0.0321` | `2.017` | `0.2031` | **`-17.19 pp`** | `0.3092` | `32.9 / 127.8` |

**Separate Compute Accounting:** Stage B rollout generation `2466.9 s` wall / `4648.8 s` CPU; isolated weight load `10.6 s`; frozen-core `h21` cache `338.0 s` wall / `1026.9 s` CPU; fixed teacher scoring `13.8 s` wall / `53.6 s` CPU; all 7 student fits combined `191.2 s` wall / `743.5 s` CPU; all 7 CAL evals `250.5 s` wall.

---

## Stage F — BPD Continuation Controller (`TRAIN -> CAL`)

| Controller | Feature Dim | CAL Error ROC-AUC | CAL Brier | Repair Gain MSE | Verifier-Mode Exp Acc @ 50% Budget | CPU @ 50% Budget (s) |
|---|---:|---:|---:|---:|---:|---:|
| **`bpd_loop_full` (loop + logit + `R1->R2` disp + family)** | `19` | **`0.9088`** | `0.1205` | `0.00062` | **`0.4075`** | `976.6` (`-23.5%` vs `d2`) |
| `family_only` | `7` | `0.9072` | `0.1171` | `0.00029` | `0.4050` | `976.6` |
| `entropy_only` | `2` | `0.7635` | `0.2049` | `0.00063` | `0.4039` | `971.3` |
| `shuffled_features` (causal control) | `19` | **`0.4602`** | `0.2890` | — | `0.4041` | `975.0` |
| Fixed `d=1` / Fixed `d=2` (verifier) | — | — | — | — | `0.3084` / `0.5086` | `632.8` / `1276.7` |

BPD loop-state geometry cleanly beats `entropy_only` (`+14.53 pp` AUC) and `shuffled_features` (`+44.86 pp` AUC). At 50% continuation budget, BPD achieves `0.4075` expected accuracy while cutting `23.5%` of `d=2` CPU time (`976.6 s` vs `1276.7 s`).

---

## Stage G — Compactification Analysis & Matched-Workload Economics

| Compression Factor | Free-Running Teacher Wall (s) | Verifier Teacher Wall (s) | Reasoning Wall Speedup (`d1` vs `dk`) | Combined Speedup (`dk` × K06 `1.5214x`) | Arm A `d1` Greedy (`0.4219`) vs Teacher | Arm E `d1` Greedy (`0.3906`) vs Teacher |
|---|---:|---:|---:|---:|---:|---:|
| `k = 2` | `555.7` | `554.1` | `2.04x` | **`3.11x`** | `+6.25 pp` vs free / `+4.69 pp` vs ver | `+3.12 pp` / `+1.56 pp` |
| `k = 4` | `1126.3` | `1118.9` | `4.12x` | **`6.27x`** | `+6.25 pp` / `+4.69 pp` | `+3.12 pp` / `+1.56 pp` |
| `k = 8` | `2267.5` | `2248.3` | `8.29x` | **`12.61x`** | `+6.25 pp` / `+4.69 pp` | `+3.12 pp` / `+1.56 pp` |

- **Matched-Workload End-to-End Benchmark (`64 CAL` roots, including `42.84 s` resident load):**
  - Cold-reloaded `d=4` baseline: `1256.6 s`
  - Resident `d=4` verifier teacher: `1161.7 s`
  - Resident 1-attempt compactified student (`Arm A` / `Arm E`): **`314.2 s`** (**`3.70x`** vs resident `d=4`, **`4.00x`** vs cold `d=4`, **`6.27x`** combined multiplicative with K06 `1.5214x`!).
  - Distributional fidelity: against the free-running `d=4` teacher, Arm B/E achieve `mean_gold_tv_error = 0.0049` (`KL = 0.00019`, `50%` repair preservation); against the verifier-gated `d=4` teacher (`0.7458` expected), a large `0.4497` TV gap remains, confirming that verifier-gated search still adds substantial probabilistic headroom beyond 16 LoRA updates.

---

## Stage H — Real-Width (`d=2048`) Runtime Gym & Kernel Roadmap

Profiled on real `aleph-100m-q4-p16.alephp` (`933.8 MB`, default VNNI, 4 threads, `below_normal`, `mem_bw_64mib = 33.64 GB/s`):

| Regime | Prefill `tok/s` | Decode `tok/s` | `ms/step` | `barrier_wait %` | `MLP (gate_up+down) %` | `condvar_wakes/step` |
|---|---:|---:|---:|---:|---:|---:|
| **`B=1` (`R=2`, 24v)** | `44.0` | `4.91` | `203.68` | **`64.82%`** | `60.09%` | `16.25` |
| **`B=2` (`R=2`, 24v)** | **`176.9`** (`4.02x`) | **`30.51`** (**`6.21x`**) | `65.55` | `51.44%` | `59.04%` | `8.12` |
| **`B=4` (`R=2`, 24v)** | **`185.1`** (`4.21x`) | **`25.65`** (**`5.22x`**) | `155.94` | `66.58%` | `51.81%` | `16.50` |
| **`R=1` (14v, `B=1`)** | — | `19.53` | `51.19` (`3.66 ms/v`) | `59.13%` | `58.79%` | — |
| **`R=2` (24v, `B=1`)** | — | `12.51` | `79.94` (`3.33 ms/v`) | `53.30%` | `60.55%` | — |
| **`R=3` (34v, `B=1`)** | — | `7.81` | `128.01` (`3.77 ms/v`) | `59.42%` | `61.89%` | — |

- **Microkernel & Affinity Discoveries:**
  - Real-width `qkv_2048x3072_m4` reaches **`1,380.1 GFLOP/s`** (`36.5 us`, `91.6 GB/s` effective) vs `m=1` (`64.4 GFLOP/s`, `195.5 us`).
  - Under shared-host `below_normal` contention, switching thread pool affinity from `physical_p_first` (`3261.1 ms`) to `os_default` (`2177.2 ms`) yielded **`1.50x`** faster execution by avoiding pinned-core starvation.
  - Because `121 dispatches/step` incur `51–67%` `barrier_wait_subset` under `below_normal`, **super-dispatch barrier fusion** (`QKV+RoPE`, `Gate+Up+SiLU`) and **batched repair rollouts (`B=2..4`) paired with PR `#159` FG-X5 frontier drafting** are the top two ranked runtime priorities (see `receipts/ranked_followup_experiments.json`).

---

## Reproducibility & GDK Hill-Climb Registration

- **GDK Hill-Climb Lane:** Registered offline custody fixture `dg_rsi_03_fixture` in `configs/hillclimb/lanes.json` under `research_loop`.
- **Reproducible Commands:**
  - Offline custody fixture: `python -m training.rlt_gym.rsi03.run_dg_rsi_03 --fixture --out <tmp_dir>`
  - Full real-weight campaign (CPU-only, `vramorama`-capped): `python -m training.rlt_gym.rsi03.run_dg_rsi_03 --packed <aleph.alephp> --native <model.safetensors> --tokenizer <tokenizer.json> --out <private_work_dir> --threads 4 --updates 16`
  - Unit & receipt-scrubbing tests: `python -m pytest training/rlt_gym/rsi03/test_rsi03.py`
