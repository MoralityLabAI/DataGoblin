# HG-EPD-01: Hypergame Epistemic Dynamics — Ranked Research Report

**Branch:** `research/hg-epd-01-epistemic-dynamics` (DataGoblin PR #135)  
**Compute & Custody:** 100% CPU-only (`0 GB` VRAM, peak RSS `308.9 MB`, Aleph pretraining untouched, `0` paid API calls, historical Fable traces kept strictly `research_only`, `teacher_data_included: false`).

---

## 1. Executive Findings (Ranked by Scientific Evidence)

1. **Learned Convex-Combination Epistemic Gating Solves Both Opaque Drift and Noisy-Channel Overshoot (EPD-02 — Strongest Result):**
   In the base 8-arm `EpistemicNet` tournament, unbounded additive residual loops (`tied`, `selective`) plateaued at `0.198–0.201` dev hidden Brier even at 400 steps (`selective` achieved exact `0.0000` opaque drift via hard freezing, yet still overshot on noisy non-opaque observations). Replacing unbounded residual addition with a **learned per-slot convex-combination gate** $z_{t,s} = (1 - g_{t,s}) z_{t-1,s} + g_{t,s} \tilde{z}_{t,s}$ (`EPD-02`) dropped dev hidden Brier to **`0.1675–0.1720`** in just 80 steps across both seeds—beating hard-coded `oracle` gating (`0.1723–0.1815`), `shuffled` gate controls (`0.1862–0.1886`, where opaque drift jumped `10x–20x`), `unconditional` recurrence (`0.1760–0.1881`), `frozen` prior (`0.1858`), and 400-step `gru` (`0.1768`).
2. **Exact Separation Between Observable Dynamics and Hidden-Agent Epistemic Deterioration Verified (Phase 1):**
   - **Historical PR #131 Trilogy Audit Reproduced (1,448 scored hidden cells across 3 worlds):** On every world, observable transition MAE beat persistence (`0.0134 vs 0.0162`, `0.0096 vs 0.0163`, `0.0082 vs 0.0155`), while retaining first-seen hidden estimates beat continual revision (`0.0968 vs 0.1445`, `0.1337 vs 0.1367`, `0.1288 vs 0.1472`).
   - **511-Path Independent Rational Witness Verified:** Full $2^n$ binary history enumeration ($n = 0 \dots 8$) reproduced `opaque_reference_receipt.json` to the last digit: observable transition Brier improves `1/4 (0.2500) -> 7822371/39280132 (0.1991)` while misspecified IID hidden Brier deteriorates `15/64 (0.2344) -> 0.4165`.
3. **Excess Uncalibrated Recurrent Loops Degrade Correct Beliefs; Value Supervision Stabilizes Recurrence (Phase 2):**
   Scaling inference loops beyond training depth (`d = 4 -> 6`) produced **`2.4x` more correct-to-wrong (`0.0060`) than wrong-to-correct (`0.0025`)** flips on `tied`. Removing value supervision (`no_value`) amplified degradation to **`11.6x` (`c2w = 0.0081` vs `w2c = 0.0007`)** and collapsed closed-loop stopping (`queries = 3.000`, never stopping). Damping (`rlt`, `damp`) recovered `-0.0075` Brier over undamped `tied` at 400 steps.
4. **Myopic 1-Step Value Supervision Overfits Audits in Full-Horizon Closed-Loop Control (Phase 2b / Phase 4):**
   At 100 steps on 84 fresh 3-turn worlds, all four recurrent transformers (`rlt-137` `0.0570`, `tied-137` `0.0573`, `damp-137` `0.0575`, `selective-137` `0.0591`) beat `naive_iid` (`0.0598`), `last_only` (`0.0620`), `frozen` (`0.1378`), and `gru` (`0.0905`) on exact conditional Bellman path regret, cutting opaque-family regret by `2.6x`. Scaling offline `lookahead=1` training to 400 steps improved `gru` closed-loop reward (`0.7024 -> 0.7396`, regret `0.0739`), whereas 1-step-supervised transformers over-audited (`0.70–0.81` audits vs exact `0.619`), raising closed-loop regret to `0.1439–0.1599`.
5. **When Frozen Beliefs Turn Catastrophic & Blindspot Source Separation (EPD-03, EPD-04, EPD-05, EPD-06):**
   - **EPD-05 (Dynamic Agents):** `frozen_prior` matches exact HMM under opaque bursts (`0.1703`) but collapses to **`0.4441–0.4682`** under genuine trait flips, while exact HMM (`0.1497–0.1845`) and learned dynamic GRU (`0.1485–0.1776`) resist bursts *and* track flips.
   - **EPD-03 (Unknown Reliability / Blindspots):** On 4 identical `-1` reports, exact blindspot Bayes assigns `259/502 (0.5159)` for one repeated source vs `2401/8962 (0.2679)` for four independent sources (while naive IID collapses both to `1/82 = 0.0122`). A reliability-blind GRU matches exact oracle Brier (`0.1722` vs `0.1757`, crushing naive IID `0.2648`).
   - **EPD-04 (Continuation-Sufficient Memory):** Under `opaque + consult_only`, decision-value continuation width collapses to `1` at every depth while observation-predictive PSR tracks engine state (`2` classes at `t=1`); under `confounded + full_actions`, `75` reachable posteriors compress to `11` continuation classes (`14.7%`).
   - **EPD-06 (Adaptive Recurrent Stopping):** Internal VoT halting saves **`30.7%` loops on dev (`25.3%` OOD)** with slightly improved posterior MAE (`0.1957` vs `0.1961`), allocating `+0.45` more loops to confounded (`3.08`) than opaque (`2.63`) states (`premature_stop_rate = 1.78%` dev / `0.28%` OOD; `wasted_loop_rate = 38.6%` remaining headroom).

---

## 2. Phase 1 — Qualification & Historical Trilogy Audit

- **Regression Suites:** `tests/test_hg_epd_01.py` (`23/23` passed) and `tests/test_hg_epd_extensions.py` (`4/4` passed) — **27/27 passing**.
- **Historical PR #131 Trilogy Audit** ([trilogy_historical_audit.json](receipts/trilogy_historical_audit.json), `research_only`, `training_eligible: false`):

| World Trace | Observable MAE | Persistence MAE | Hidden Revision MAE | Hidden First-Seen MAE | Hidden Zero MAE | Scored Hidden Cells |
|---|---:|---:|---:|---:|---:|---:|
| `fable_glass_concordat_trace.json` | 0.0134 | 0.0162 | 0.1445 | **0.0968** | 0.2272 | 530 |
| `fable_three_lanterns_curriculum_trace.json` | 0.0096 | 0.0163 | 0.1367 | **0.1337** | 0.2530 | 486 |
| `fable_vesper_exchange_quarantine_trace.json` | 0.0082 | 0.0155 | 0.1472 | **0.1288** | 0.2420 | 432 |

---

## 3. Phase 2 — 8-Arm Architecture Tournament (CPU Pilot & 400-Step Scaling)

All 16 cells of the registered 8-arm × 2-seed (`137`, `163`) 100-step CPU pilot (`count=32`, `eval_count=24`, `horizon=8`, `width=32`, `loops=3`, `peak_rss_mb=306.5 MB`) completed cleanly with zero censored cells.

### Analytic Baselines vs. 100-Step Pilot (Mean over Seeds 137 & 163)

| Arm / Baseline | Params | Visits / Seed | Wall (s) | Peak RSS (MB) | Dev Hidden Brier | OOD Hidden Brier | Dev Opaque Brier | Opaque Drift | Dev Trans Brier | Dev Nested MAE | Dev Decision Regret |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `exact` (oracle) | — | — | — | — | 0.1059 | 0.1047 | 0.1636 | 0.0000 | 0.1961 | 0.1205 | 0.0000 |
| `naive_iid` | — | — | — | — | 0.1266 | 0.1205 | 0.1664 | 0.0721 | 0.1973 | 0.1316 | 0.0097 |
| `last_only` | — | — | — | — | 0.1621 | 0.1876 | 0.2193 | 0.0395 | 0.2201 | 0.1509 | 0.0151 |
| `frozen` | — | — | — | — | 0.1858 | 0.2087 | 0.2396 | 0.0000 | 0.2500 | 0.1644 | 0.0218 |
| `gru` (d=1) | 26,544 | 14,400 | 2.7 | 304.5 | **0.1910** | **0.1971** | **0.2218** | 0.0580 | **0.2495** | **0.1807** | 0.0240 |
| `stateless` (d=1) | 16,272 | 14,400 | 4.7 | 304.5 | 0.1952 | 0.2047 | 0.2431 | 0.0560 | 0.2507 | 0.1825 | 0.0240 |
| `selective` (d=3) | 16,272 | 43,200 | 9.2 | 305.9 | 0.1975 | 0.2079 | 0.2433 | **0.0000** | 0.2507 | 0.1844 | 0.0237 |
| `damp` (d=3) | 16,272 | 43,200 | 7.6 | 305.9 | 0.1981 | 0.2073 | 0.2453 | 0.0082 | 0.2506 | 0.1848 | **0.0235** |
| `rlt` (d=3) | 16,272 | 43,200 | 8.6 | 305.9 | 0.1981 | 0.2074 | 0.2453 | 0.0082 | 0.2506 | 0.1847 | **0.0235** |
| `tied` (d=3) | 16,272 | 43,200 | 8.0 | 305.4 | 0.1984 | 0.2076 | 0.2451 | 0.0077 | 0.2506 | 0.1850 | 0.0237 |
| `no_value` (d=3) | 16,272 | 43,200 | 7.4 | 306.5 | 0.2045 | 0.2117 | 0.2485 | 0.0058 | 0.2509 | 0.1845 | 0.0341 |
| `terminal` (d=3) | 16,272 | 43,200 | 9.0 | 306.0 | 0.2177 | 0.2164 | 0.2387 | 0.0104 | 0.2501 | 0.1944 | 0.0240 |

### Per-Loop Depth Scaling & Correct-to-Wrong Flip Rates (100-Step Pilot, Dev)

| Recurrent Arm | Depth 1 | Depth 2 | Depth 3 | Depth 4 | Depth 6 | Flip `4→6` C→W | Flip `4→6` W→C |
|---|---:|---:|---:|---:|---:|---:|---:|
| `selective` | 0.1972 | **0.1966** | 0.1975 | 0.1983 | 0.1996 | **0.0042** | 0.0021 |
| `damp` | 0.1991 | 0.1976 | 0.1981 | 0.1987 | 0.1997 | 0.0044 | 0.0021 |
| `rlt` | 0.1991 | 0.1976 | 0.1981 | 0.1988 | 0.2001 | 0.0056 | 0.0025 |
| `tied` | 0.1996 | 0.1980 | 0.1984 | 0.1989 | 0.2000 | 0.0060 | 0.0025 |
| `no_value` | 0.2025 | 0.2031 | 0.2045 | 0.2057 | 0.2077 | 0.0081 | 0.0007 |
| `terminal` | 0.2219 | 0.2183 | 0.2177 | 0.2178 | 0.2183 | 0.0104 | 0.0109 |

### 400-Step Data-Scaling Check (`count=64`, Seed 137, `peak_rss_mb=308.9 MB`)
- `gru`: dev hidden Brier drops `0.1910 -> 0.1768` (OOD `0.1878`, transition Brier `0.2205`, cleanly beating `frozen` `0.1858`).
- `damp` (`0.1936`) and `rlt` (`0.1939`) beat undamped `tied` (`0.2012`) and `selective` (`0.2002`, `op_drift=0.0000`), confirming that un-gated additive residual recurrence overshoots noisy non-opaque updates whereas convex-combination gating (`EPD-02`, `0.1675–0.1720` in 80 steps) resolves the bottleneck.

---

## 4. Phase 3 — EPD-02 through EPD-06 Mathematical Extensions

Full exact receipts in [epd_extensions_receipt.json](receipts/epd_extensions_receipt.json), implemented in [hg_epd_extensions.py](../../src/datagoblin/training_gym/hg_epd_extensions.py).

- **EPD-02 (Learned Epistemic Gating, 2 seeds × 4 modes):** `learned` (`0.1720` / `0.1675` dev Brier; `0.0006` / `0.0016` opaque drift) beats `oracle` (`0.1815` / `0.1723`), `shuffled` (`0.1862` / `0.1886`, drift `0.0125` / `0.0172`), and `unconditional` (`0.1881` / `0.1760`) on both seeds.
- **EPD-03 (Unknown Reliability & Shared Blindspots):** Exact 4-report witness confirms `259/502` (repeated source) vs `2401/8962` (4 independent sources) vs `1/82` (naive IID), with exact CPF bounds `m1=7/16, m2=19/64, m3=67/256`, `k2_excess=27/256`. Reliability-blind GRU matches exact oracle (`repeat_brier=0.1722` vs exact `0.1757`, naive IID `0.2648`).
- **EPD-04 (Continuation-Sufficient Memory):** `opaque + consult_only` collapses decision-value continuation width to `1` at `t=0,1,2` while PSR tracks `2` engine states at `t=1`; `confounded + full_actions` compresses `75 -> 11` states at `t=2`; majority-of-3 terminal 2-block regret `0` vs online 2-state automaton regret `1/8`.
- **EPD-05 (Dynamic Latent Agents):**
  - `static_opaque_burst`: exact `0.1703`, frozen `0.1703`, learned dynamic GRU `0.1700`, naive static IID `0.3227`.
  - `dynamic_regime_flip`: exact `0.1497`, learned dynamic GRU `0.1485`, naive static IID `0.3722`, **frozen `0.4441`**.
  - `mixed_shift_and_burst`: exact `0.1845`, learned dynamic GRU `0.1776`, naive static IID `0.4461`, **frozen `0.4682`**.
- **EPD-06 (Adaptive Recurrent Stopping):** Saves `30.7%` loops on dev (`25.3%` OOD) at `mean_loops_opaque=2.63` vs `mean_loops_confounded=3.08`, improving posterior MAE (`0.1957` vs `0.1961` full depth), `premature_stop_rate=1.78%` dev / `0.28%` OOD, `vot_mae=0.0041`, `external_voi_mae=0.0187`.

---

## 5. Phase 4 — Closed-Loop Hypergame Policy Evaluation (84 Fresh 3-Turn Worlds)

Evaluated with keyed common random numbers across all 7 families (`12` fresh roots/family = `84` worlds, seed `20261130`) in [policy_tournament_100step.json](receipts/policy_tournament_100step.json) and [policy_tournament_400step.json](receipts/policy_tournament_400step.json):

| Policy (100-Step Pilot) | Realized Reward | Exact Path Regret | OOD Regret | Opaque Regret | Query Cost | Mean Queries | Mean Audits |
|---|---:|---:|---:|---:|---:|---:|---:|
| `exact` (full-horizon oracle) | 0.8093 | **0.0000** | **0.0000** | **0.0000** | 0.0895 | 1.393 | 0.619 |
| `rlt-137` | 0.7275 | **0.0570** | 0.0562 | 0.0469 | 0.0225 | 1.357 | 0.012 |
| `tied-137` | **0.7314** | 0.0573 | 0.0564 | **0.0456** | 0.0186 | 1.190 | 0.000 |
| `damp-137` | 0.7279 | 0.0575 | 0.0562 | 0.0469 | 0.0221 | 1.333 | 0.012 |
| `selective-137` | 0.7234 | 0.0591 | 0.0610 | 0.0508 | 0.0266 | 1.202 | 0.071 |
| `naive_iid` | 0.7718 | 0.0598 | 0.0405 | 0.1237 | 0.0973 | 1.893 | 0.619 |
| `last_only` | 0.7513 | 0.0620 | 0.0301 | 0.1250 | 0.0939 | 1.512 | 0.643 |
| `gru-137` | 0.7024 | 0.0905 | 0.0536 | 0.0938 | 0.0298 | 1.571 | 0.048 |
| `frozen` | 0.6724 | 0.1378 | 0.0913 | 0.1719 | 0.0776 | 1.464 | 0.500 |
| `no_value-137` | 0.6138 | 0.1608 | 0.1300 | 0.0990 | 0.0469 | 3.000 | 0.000 |

---

## 6. Phase 5 — Verified 1.56M-Token DataGoblin Synthetic Corpus & 10M Scaling Gate

Generated via [build_hg_epd_01_corpus.py](../../scripts/build_hg_epd_01_corpus.py) and archived under `reports/hg_epd_01/corpus/` ([corpus_manifest.json](corpus/corpus_manifest.json)):

- **Tokenizer:** Aleph frozen SmolLM2 (`SHA-256 = 9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`, verified).
- **Scale & Diversity:** `3,140` unique roots (`train=2,500`, `dev=400`, `ood=240`), **`1,564,123` unique actor-visible public tokens** + **`6,104,825` evaluator-only gold tokens** (`7,668,948` combined), **`0.0%` structural duplication** (`3,140 / 3,140` unique visible histories, `1,551` unique config+cue templates, family Shannon entropy `2.6104` bits), **`0` cross-split overlap**, `66/66` independent exact-oracle spot checks passed, `0` Fable/teacher data.
- **10M Scaling Gate:** **HOLD 10M expansion on static `lookahead=1` trajectories alone.** Scale to 10M only after blending **EPD-03 blindspot sources**, **EPD-05 dynamic trait regime shifts**, and **full-horizon (`lookahead=3`) Bellman decision trajectories**, which directly resolve the myopic audit overfitting observed in `policy_400`.
- **Ecosystem Integration:**
  - **SelfModels:** Maps first/second-order belief slots (`sA`, `sB`) and opaque drift onto recursive self/other-model probes (`nafsprobe` / `smtk`).
  - **HybridTRMLDT:** Supplies per-loop belief/value supervision and EPD-06 VoT halting targets for tied recurrent TRM/LDT depth extrapolation.
  - **EvalMath:** Embeds ESF-01 CPF moment bounds (EPD-03), gold-calibration triad confounds, and compactification/revocation Nerode widths (EPD-04).
  - **DG-LEAN-01:** Registers opaque posterior invariance, nested 2nd-order belief $q^2+(1-q)^2$, and EPD-04 1-class value collapse as Lean 4 formalization targets.
