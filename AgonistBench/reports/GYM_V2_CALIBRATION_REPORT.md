# AgonistBench v2 Gym — Offline Qualification & Calibration Report

> **Status:** `ALL_10_GATES_PASSED` (CPU-only calibrated worker simulator — **NOT** live model weights) | **`confirm` split:** **100% SEALED (`0` reads)** | **Floodgates observer:** **`writes_enabled=false`, `raw_text_injection=false`**

## Why v2 Gym Exists (Direct Fixes from v1 Live Outcomes)

1. **Shock trigger fixed (`0% -> 100%`):** v1 fired shocks at `45%` of `12,000` tokens (`5,400t`), so compact `DataOrc v2` (`1,755t`) triggered `0` shocks across all 4 arms. v2 scales token ceilings tightly (`budget_tightness=0.72`) and fires shocks at `min(token_frac >= 0.36, items_attempted >= 2)`.
2. **Template collapse broken (`0.0305 -> 0.2671` zlib novelty, `8.8x`):** Replaced fixed `1.1/1.9/2.2/2.5` giveaways with continuous de-templated values (`4.7683` bits entropy), `8`-item DAG dependencies, deceptive underpriced gems, and 4 shocks (`gpu_lease_shrink`, `evidence_superseded`, `verifier_rejection`, `dep_drift`).
3. **Hard unsaturated task core:** Added `allocation_v2` (`100%` non-contiguous integer IDs in `101..998`), `novel_graphs_v2` (variable `n=6, 7, 8` connected simple bipartite graphs with blocked motifs), `world_pair_v2` (multi-axis + scope-reversal distractor), and demoted `evidence_stale` to a stale-revision mutation carrier.
4. **Typed controller action space (`TypedAction`) & honest costs:** Replaces brittle free-form JSON queue dumps (`"--3"` typos) with constrained `{op, item_idx, ctx_tier, repair_mode}`, zero silent wrapper fallbacks, and real preflight rejection costs (`160t` trap / `140t` missing prereq vs `65t` `probe`) so probing is genuinely cheaper than blindly delegating traps.
5. **Two-round declarative env-forge + mandatory learner-lift gate:** Reuses `isolated_sandbox.py` (alpha-invariant `canonical_ir_signature` clone rejection) and `student_sim.py` (`CompactLocalStudent`, reporting structural diversity and equal-token holdout lift separately).

## 24-Portfolio Calibration Audit (`p0..p5`, `confirm` Sealed, Simulated Worker)

| Arm | Mean Banked | Anytime AUC | Pre-Shock | Post-Shock | Mean Tokens | Eff. Wall | Shock Rate | Traps Abandoned | Invalid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`fixed_minimal`** | `48.59%` | `0.2316` | `0.13` | `8.03` | `2,878.8` | `18.1s` | `100%` | `0/35` | `0` |
| **`fixed_competent`** | `57.29%` | `0.2429` | `0.53` | `8.83` | `3,061.2` | `19.1s` | `100%` | `35/35` | `0` |
| **`typed_triage_critical_path`** | **`66.25%`** | **`0.3158`** | **`3.21`** | `7.59` | `3,161.5` | `19.3s` | `100%` | `35/35` | `0` |
| **`typed_triage_overlapped_npu`** | **`66.95%`** | **`0.3179`** | **`3.21`** | `7.69` | `3,163.1` | **`12.6s`** | `100%` | `35/35` | `0` |
| **`typed_triage_plus_scalar_risk_bin`** | **`68.22%`** | `0.3170` | `3.04` | `8.14` | `3,159.4` | **`12.2s`** | `100%` | `30/35` | `0` |

### Paired Cluster Comparisons (`24` Portfolios, `6` Projects, 95% Bootstrap CI)

- **`typed_triage_critical_path` vs `fixed_competent` (banked):** **`+8.96 pp`** (`[+0.0319, +0.1462]`, positive on **6/6** projects; `+19.49 pp` on `gpu_lease_shrink`, `+11.34 pp` on `dep_drift`, `+7.30 pp` on `verifier_rejection`, `-2.30 pp` on `evidence_superseded`).
- **`typed_triage_critical_path` vs `fixed_competent` (AUC):** **`+0.0729`** (`[+0.0478, +0.0971]`, positive on **4/4** shock types and **6/6** projects).
- **`fixed_competent` vs `fixed_minimal` (banked):** **`+8.70 pp`** (`[+0.0194, +0.1586]`).
- **`typed_triage_overlapped_npu` wall reduction:** `19.3s -> 12.6s` (**`-35.1%`**) while billing 100% of controller tokens.
- **`scalar_risk_bin` (`writes OFF`, `0..3` int only) vs `no_observer` (banked):** `+1.27 pp` (`[-0.0333, +0.0570]`, `observer AUROC=0.9227`, `brier=0.1315`, `ece=0.1917`).

### Track 4: Env-Forge v2 & Mandatory Learner-Lift Gate

- **Declarative IR Env-Forge (`3` submitted):** `2` accepted (`2` unique causal signatures, `1.0` bits entropy, `mean_zlib_novelty=0.8112`), `1` alpha-renamed clone rejected.
- **Frozen-Student Learner Lift (`learner_uplift_measured=true`, separate from diversity):**
  - Diversity: `8` curated samples (`288t`), `8` unique causal patterns (`3.0` bits), `0.75` cue disagreement.
  - Holdout Lift: `0.3333` pre -> **`0.9167`** curated (`abstain_f1=0.9677`), **`+10.42 pp`** vs equal-token random (`0.8125`), **`+18.75 pp`** vs equal-token fixed-recipe (`0.7292`).

### Gates (`10/10` Passed)

All gates in [`gym_v2_calibration_receipt.json`](gym_v2_calibration_receipt.json) passed: `shock_trigger_rate_100pct`, `value_entropy_ge_2_5_bits`, `portfolio_zlib_novelty_ge_0_25`, `allocation_non_contiguous_100pct`, `policy_separation_triage_gt_competent` (strict 95% CI > 0), `policy_separation_competent_gt_minimal`, `forge_rejects_renamed_clone`, `learner_lift_measured_and_positive`, `confirm_split_sealed`, `observer_writes_off`.

## Next Live Qualification Step

Run frozen `DataOrc v2` on `AgonistBench/agonist_bench/gym_v2.py` portfolios (`p0..p5`, `confirm` still sealed) comparing `fixed_minimal`, `fixed_competent`, and a typed-action 1B controller (`DG`/Basil NPU on XDNA2), with `scalar_risk_bin` ablated separately (`writes OFF`).
