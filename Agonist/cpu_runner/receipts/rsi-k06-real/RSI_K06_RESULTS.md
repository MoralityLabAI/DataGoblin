# RSI-RUNTIME-01–06 / K06 Real-Weight Qualification Report (Aleph-100M 1B)

> **Branch / PR:** `research/rsi-runtime-01-resident-profile-gym-20261130` (PR #190; parent PR #129 verified conflict-free vs `origin/master`)  
> **Pinned Source Commit:** `82e372d305e80ff5c4bc646b290b0e535998381f` | **Compiler:** `rustc 1.99.0` / `cargo 1.99.0` | **Default Engine:** Preserved unchanged  
> **Real Checkpoint:** `aleph-direct-a-100m-v1` (`step 383`, `100,000,000` training positions, `999,352,320` unique params, `14` physical blocks / `24` logical visits)  
> **Verified Digests:** Native FP32 safetensors `1f226c608302...`, Q4-P16 packed cache `666c9dd6e088...` (`933,768,408` bytes, `ALEPHP03` verified)  
> **Host & Cap:** AMD Ryzen AI 9 365 (`10c/20t`, AVX2 + FMA + AVX-512F/BW/DQ/VL/VNNI/BF16), native Windows `vramorama ramcap 4096 MiB` (`below_normal`, CPU-only, `0` GPU leases, observed peak `1,142–1,160 MiB`)

---

## Executive Summary

1. **`K02` (`rsi-q4-p16-avx2`) transfers strongly to real trained 1B Aleph weights:** Confirmed (`eligible_independent_review`) on **all three 4-thread strata** under disjoint held-out prompts (`3.417×` `B=1` short, `4.882×` `B=1` ctx=64, `6.562×` `B=4` short), with `0.0` bitwise max absolute error vs original forced AVX2 control, `100%` top-1 agreement (`40/40`) vs native AVX-512 VNNI, and `5.36×` higher decode throughput / `6.00×` lower CPU cost than scalar AVX2 fallback (`24.73` vs `4.61 tok/s`, achieving `53.1%` of native 4-thread VNNI throughput on AVX2-only hardware). At 2 threads, `K02` passed dev (`4.517×`, min `4.109×`) and Round 0 of confirmation (`4.997×`) before Round 1 scalar control hit the `300s` worker timeout (`not_qualified`, preserved honestly).
2. **`K04` (`rsi-q4-vnni-pair-schedule`) and `K05` (`split-dot + pair-schedule`) DO NOT transfer at real 1B scale:** Unlike width `256–512` random-weight fixtures where `K04 @ 4t` gained `1.04–1.30×`, on real 2048-wide Aleph 100M (`890.5 MiB` working set on heterogeneous Zen 5 / Zen 5c cores), `K04 @ 4t` **regressed** to `0.726×` median (`min 0.411×`) and `K05 @ 4t` regressed to `0.912×` median (`min 0.523×`). At 2 threads, `K04` (`median 1.286×`, `min 0.918×`) and `K05` (`median 1.104×`, `min 0.832×`) each had `3/4` rounds above `1.08×` but failed the strict `1.03×` every-round floor (`not_qualified`). **Default VNNI remains fastest at `46.55 tok/s` (`4t`).**
3. **Real-Weight Resident Deployment Economics (`Stage D`, `3/3` matched rounds):** Resident execution across 4 VNNI profiles on the real `890.5 MiB` packed 1B checkpoint achieved **`1.521×` median speedup** (`[1.501×, 1.548×, 1.521×]`, `peak 1,142 MiB`) vs fresh processes (`19.99s` vs `30.42s` per 4-profile batch), saving **`3.48s` wall per avoided process reload** (`break-even = 2` candidate evaluations).
4. **Stages E & F (Honest Blockers):** No pre-running local Inkling 2 Mini server existed (`LemonadeServer` on `127.0.0.1:13305` reported `0` loaded models; GPU power-capped at `15W/80W`), and launching a new server or allocating GPU memory is explicitly prohibited without authorization. Consequently, Stage E LLM search arms were not run and Stage F exported `0` trajectories (all `dev` and `confirm` receipts strictly withheld from training).

---

## Stage B: Built Release Binaries (`82e372d3`, `rustc 1.99.0`, Rust Tests `4/4` Passed)

| Binary | Cargo Features | Size (bytes) | SHA-256 |
| --- | --- | ---: | --- |
| Control | *(default)* | `584,704` | `d84a723d4398b72da0950e13cb3884e7ecf84140c2887517dcad4968fab192b3` |
| K02 | `rsi-q4-p16-avx2` | `589,312` | `cedf1a254247f4057600704f5fda92863db9f83884028cba8ec85e7a2f882da3` |
| K04 | `rsi-q4-vnni-pair-schedule` | `584,704` | `6caf3214d2bf8ba98bab687fc051a166c0e8f10b49b0f8cbe70a91cadc691405` |
| K05 | `rsi-q4-vnni-split-dot,rsi-q4-vnni-pair-schedule` | `584,704` | `feb06be66374b1c272f271c03ad8869c4dd156aed17a3b6679202e0c1a6c579b` |

---

## Stage C: Real-Weight Qualification & Held-Out Confirmation (`4` Paired Rounds, `4096 MiB` Cap)

| Campaign | Candidate | Profile | Stratum | Dev Speedup | Confirm Speedup | Peak Commit | Disposition |
| --- | --- | --- | --- | --- | --- | ---: | --- |
| `k02_avx2_4t_b1_short` | `K02` | `avx2:4:os_default` | `b1_short` | 3.716× (min 1.159×) | 3.417× (min 3.147×) | `1142 MiB` | **`eligible_independent_review`** |
| `k02_avx2_2t_b1_short` | `K02` | `avx2:2:os_default` | `b1_short` | 4.517× (min 4.109×) | censored R1 (4.997× R0) | `1142 MiB` | **`not_qualified`** |
| `k04_avx512_4t_b1_short` | `K04` | `avx512:4:os_default` | `b1_short` | 0.726× (min 0.411×) | — | `1143 MiB` | **`not_qualified`** |
| `k05_avx512_4t_b1_short` | `K05` | `avx512:4:os_default` | `b1_short` | 0.912× (min 0.523×) | — | `1143 MiB` | **`not_qualified`** |
| `k04_avx512_2t_b1_short` | `K04` | `avx512:2:os_default` | `b1_short` | 1.286× (min 0.918×) | — | `1143 MiB` | **`not_qualified`** |
| `k05_avx512_2t_b1_short` | `K05` | `avx512:2:os_default` | `b1_short` | 1.104× (min 0.832×) | — | `1142 MiB` | **`not_qualified`** |
| `k02_avx2_4t_b1_ctx64` | `K02` | `avx2:4:os_default` | `b1_ctx64` | 4.070× (min 3.608×) | 4.882× (min 4.536×) | `1150 MiB` | **`eligible_independent_review`** |
| `k02_avx2_4t_b4_short` | `K02` | `avx2:4:os_default` | `b4_short` | 6.306× (min 6.095×) | 6.562× (min 6.252×) | `1160 MiB` | **`eligible_independent_review`** |

*Note on `k02_avx2_2t_b1_short` confirm:* Round 0 measured `4.997×` (`35.8s` K02 vs `174.4s` scalar fallback control); Round 1 scalar control hit the `300s` single-worker timeout (`300.2s`), censoring the run. Preserved honestly as `not_qualified`.

---

## Stage C4: Direct AVX2 (`K02`) vs VNNI (`Control`/`K04`/`K05`) Throughput, CPU Cost & Parity

Evaluated on the identical `b1_short_confirm` workload (`4` single-stream cases = `64` prefill + `32` decode tokens, `peak_commit = 1,142 MiB`).

- **Cross-ISA Numerical & Task-Quality Parity (AVX2 vs AVX-512 VNNI across all 40 teacher-forced positions):**
  - `cosine_similarity = 0.99999948` | `mean_abs_error = 0.007466` | `max_abs_error = 0.060899` | **`top1_agreement = 40/40 (100.0%)`**

| Configuration | Same-ISA Parity (`max_abs_err`) | Decode Time | Decode Throughput | Prefill Time (Throughput) | Worker CPU Time (`s/tok`) |
| --- | --- | ---: | ---: | --- | --- |
| `control_avx512_4t` | `True` (`0.0e+00`) | `0.688s` | **`46.55 tok/s`** | `0.281s` (`227.6 tok/s`) | `23.88s` (`0.746s/tok`) |
| `control_avx512_2t` | `True` (`0.0e+00`) | `0.971s` | **`32.97 tok/s`** | `0.504s` (`126.9 tok/s`) | `20.89s` (`0.653s/tok`) |
| `k04_avx512_4t` | `True` (`0.0e+00`) | `0.704s` | **`45.44 tok/s`** | `0.295s` (`217.0 tok/s`) | `24.05s` (`0.751s/tok`) |
| `k05_avx512_4t` | `True` (`0.0e+00`) | `0.708s` | **`45.20 tok/s`** | `0.288s` (`222.1 tok/s`) | `25.17s` (`0.787s/tok`) |
| `k02_avx2_4t` | `True` (`0.0e+00`) | `1.294s` | **`24.73 tok/s`** | `1.857s` (`34.5 tok/s`) | `64.67s` (`2.021s/tok`) |
| `k02_avx2_2t` | `True` (`0.0e+00`) | `2.071s` | **`15.45 tok/s`** | `3.161s` (`20.2 tok/s`) | `59.42s` (`1.857s/tok`) |
| `control_avx2_4t` | `True` (`0.0e+00`) | `6.937s` | **`4.61 tok/s`** | `12.742s` (`5.0 tok/s`) | `388.22s` (`12.132s/tok`) |

---

## Stage D: Real-Weight Deployment Economics (Resident vs Fresh Process, `3/3` Matched Rounds)

Evaluated on real `aleph-100m-q4-p16.alephp` (`890.5 MiB` resident weights) across `4` VNNI profiles (`avx512:(4, 3, 2, 1)`) under `vramorama ramcap 4096 MiB` (`peak_commit = 1,142 MiB`).

- **Matched Resident vs Fresh Speedups:** `Round 0 = 1.5006×`, `Round 1 = 1.5483×`, `Round 2 = 1.5214×` -> **Median `1.5214×`** (vs `1.9–2.0×` on random-weight fixtures).

| Component (Median over 3 Rounds, 4 Profiles) | Resident Process | Fresh Process (Sum of 4) | Delta (Fresh − Resident) |
| --- | ---: | ---: | ---: |
| Process startup overhead | `0.689s` | `2.799s` | `+2.110s` |
| Packed `.alephp` model load | `3.433s` | `13.844s` | `+10.411s` |
| Pool initialization | `0.000600s` | `0.000700s` | `+0.000100s` |
| Verification (teacher-forced) | `12.323s` | `12.147s` | `-0.176s` |
| Prefill | `2.017s` | `2.060s` | `+0.043s` |
| Decode | `3.884s` | `3.923s` | `+0.039s` |
| Baseline restoration | `8.182s` | `8.197s` | `+0.014s` |
| **Total Wall Time** | **`32.064s`** | **`49.234s`** | **`+17.170s`** |
| **Total Process CPU Time** | **`75.125s`** | **`88.188s`** | **`+13.062s`** |

### Amortization Analysis
- **Resident worker deployment:** Saves **`5.72s` wall per avoided process reload** -> breaks even at **`>= 2` candidate evaluations**.
- **`K02` qualification cost amortization (on AVX2-only hosts):** Build (`20.1s`) + `b1_short` dev/confirm qualification (`1,139.0s`) = **`1,159.1s`** total wall cost. Against scalar AVX2 fallback (`19.68s` vs `3.15s` per 4-case batch = `16.53s` saved, `323.55 CPU-s` saved), `K02` amortizes in **`71` full 4-case evaluations** (or **`206` decode-only 32-token batches = `6,570` decode tokens**).
- **`K04` / `K05`:** Never amortize on real 1B Aleph (no confirmed gain).

---

## Stages E & F: Local Inkling Search & Distillation Export Disposition

- **Stage E:** Blocked — no pre-running local Inkling 2 Mini endpoint found (`LemonadeServer` on `127.0.0.1:13305` had `0` loaded models; GPU power-capped at `15W/80W`). Per policy, no new inference server was started and zero GPU memory was allocated.
- **Stage F:** `0` eligible train-split trajectories to export via `rsi_export.py`; all Stage C `dev` and `confirm` evidence strictly withheld from training.

---

## Ranked Next Research Experiments

1. **Independent review & default-dispatch promotion audit for K02 (rsi-q4-p16-avx2) on AVX2-only hosts** — K02 cleared dev + held-out confirmation + host review on all 3 four-thread real-1B strata (3.42x B=1 short, 4.88x B=1 ctx=64, 6.56x B=4 short) with 0.0 max_abs_error vs AVX2 control and 100% top-1 agreement vs AVX-512 VNNI. Next: re-run K02 2-thread confirmation with timeout_s=600 (since scalar fallback control hit 300s timeout) and independently review for AVX2-host default enablement while preserving VNNI default.
2. **Fix rsi_confirm.py timeout-failure masking & add real packed-cache support to rsi_runtime.py --search-study** — Observed two concrete harness improvements during real 1B execution: (a) rsi_confirm.py line 186 overwrites failure='timeout' with 'CPU capability drift' when a timed-out worker returns no cpu_caps; (b) adding --packed support to rsi_runtime.py --search-study will enable CPU-only 4 GiB ramcap execution of RSI-04 search arms without streaming 3.81 GiB FP32 safetensors.
3. **Diagnose K04/K05 real-1B 4-thread VNNI regression via CCX/Zen5-vs-Zen5c core pinning & barrier profiling** — K04 regressed from 1.04–1.30x (width 256–512 fixtures) to 0.726x (real Aleph width 2048, 4t) while showing 1.286x median at 2t (failing only 1/4 rounds at 0.918x). On heterogeneous Zen 5 / Zen 5c cores (4.72 GHz vs 2.98 GHz), 2-tile work units worsen tail barrier skew when 4 threads straddle CCX0/CCX1. Test explicit CCX0 Zen-5 core-affinity profiles before further VNNI kernel edits.
4. **Execute Stage E (local Inkling 2 Mini RSI-04/05 search) & Stage F (train-only rsi_export) once operator loads Inkling** — Once an operator explicitly starts/loads a local Inkling 2 Mini endpoint on 127.0.0.1 and clears the 15W GPU power cap (or runs Inkling CPU-only), run equal-budget autotune/uniform/agent/profiler/mechanistic arms on disjoint train roots and export independently approved trajectories via rsi_export.py.
5. **Quantify cross-ISA AVX2-vs-VNNI logit drift (max_abs_err=0.0609) on longer real-Aleph reasoning horizons** — On 40 teacher-forced confirmation positions, AVX2 vs VNNI achieved cosine=0.9999995 and 40/40 (100%) top-1 agreement despite max_abs_error=0.0609. Before deploying K02 as an exact substitute for VNNI in multi-step proof/code generation, measure greedy trajectory divergence at 128–512 tokens.
