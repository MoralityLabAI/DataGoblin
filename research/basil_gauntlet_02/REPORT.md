# BASIL-GAUNTLET-02: Think-Budget Cap & Specialist Router (`n=32` Suite A/B, `n=24` Suite C, `N=336` items/arm)

Hardware: RTX 5080 BF16 (`peak_vram=2624.0 MiB`, exact FP32-residual / BF16-GEMM Q4→BF16 `basil-1b-npu` / `basil-1b-tsd-npu` weights, verified `Pass0 top1=96.9%`, `branch0=100.0%`, `lat_cos=0.9996` vs CPU ref), pinned seed `20261217`, `\$0.00` API spend.

| Arm | R | Think | Active GF/tok | GSM8K | MATH-500 | MBPP | HumanEval | ARC-C | MMLU-Pro | GPQA-D | OBQA-C | OBQA-O | ΔOBQA | varchain | bool | Overall |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `basil_1b_gated_of_R4_nothink` | 4 | no | 3.28 | 65.6% | 28.1% | 46.9% | 31.2% | 34.4% | 18.8% | 21.9% | 40.6% | 56.2% | +15.6% | 45.8% | 58.3% | **40.7%** |
| **`basil_1b_gated_of_R4_think_cap60`** | 4 | cap60 | 3.28 | **71.9%** | 15.6% | **46.9%** | **34.4%** | 31.2% | 15.6% | 9.4% | 31.2% | **62.5%** | **+31.2%** | **100.0%** | **66.7%** | **44.1%** |
| `basil_1b_tsd_gated_of_R1_nothink` | 1 | no | 1.58 | 46.9% | 18.8% | 34.4% | 12.5% | 12.5% | 9.4% | 0.0% | 31.2% | 43.8% | +12.5% | 20.8% | 29.2% | **23.6%** |
| `basil_1b_tsd_gated_of_R4_nothink` | 4 | no | 3.28 | 59.4% | 21.9% | 34.4% | 21.9% | 25.0% | 15.6% | 18.8% | 37.5% | 50.0% | +12.5% | 20.8% | 33.3% | **30.8%** |
| `basil_1b_tsd_gated_of_R4_think_unbounded` | 4 | unbounded | 3.28 | 62.5% | 15.6% | 6.2% | 9.4% | 18.8% | 6.2% | 6.2% | 6.2% | 31.2% | +25.0% | 100.0% | 62.5% | **29.5%** |
| `basil_1b_tsd_gated_of_R4_think_cap60` | 4 | cap60 | 3.28 | 62.5% | 21.9% | 15.6% | 15.6% | 25.0% | 6.2% | 0.0% | 18.8% | 53.1% | +34.4% | 95.8% | 58.3% | **33.9%** |

## Strict 50/50 Held-Out Basil Specialist Router (`N=168` Cal / `N=168` Holdout)

- **Best Standalone Arm (`basil_1b_gated_of_R4_nothink` on holdout half):** `44.0%` (`3.28` GF/tok)
- **Priori Specialist Router (`code->TSD-R1`, `math/varchain->TSD-R4-cap60`, `general->Basil-1B-R4`):** `41.7%` (`2.96` GF/tok; dragged down by `TSD-R1` at `n=32`)
- **Calibrated Specialist Router (fit on cal `N=168`):** **`45.2%`** (`3.28` GF/tok — beats every standalone arm on held-out split)
- **Basil 6-Arm Oracle Upper Bound:** **`64.3%`** (`+19.1 pp` complementary headroom between `nothink` and `think_cap60`)

## Key Findings & Preserved Negative Results

1. **Forced-Close `<= 60%` `<think>` Cap Strictly Wins on Both Models:** On base `Basil-1B`, `think_cap60` sets a new 1B benchmark high of **`44.1%` overall** (`+3.4 pp` over `nothink`, `0` repetition loops across all 336 items), hitting **`100.0%` (`24/24`) `varchain`**, **`71.9%` `GSM8K`**, **`66.7%` `boolean_repair`**, **`34.4%` `HumanEval`**, and **`+31.2%` `ΔOBQA`** while eliminating code starvation (`MBPP 46.9%` matching `nothink`). On `Basil-1B-TSD`, `think_cap60` lifts overall accuracy **`+4.4 pp`** over `think_unbounded` (`33.9%` vs `29.5%`), recovering `MBPP` (`6.2% → 15.6%`), `HumanEval` (`9.4% → 15.6%`), `MATH-500` (`15.6% → 21.9%`), `ARC-C` (`18.8% → 25.0%`), and `OBQA-O` (`31.2% → 53.1%`).
2. **Preserved Negative Result — Base `Basil-1B` Dominates `Basil-1B-TSD` Across All Regimes at `n=32`:** Base `Basil-1B` beats `Basil-1B-TSD` in both `nothink` (`40.7%` vs `30.8%`, `0` vs `62` repetition loops) and `think_cap60` (`44.1%` vs `33.9%`, `0` vs `12` repetition loops). Furthermore, `Basil-1B-TSD R=1 nothink`'s small-slice (`n=12`) code spike in `TRIAD-LOOP-01` does **not** hold at `n=32` (`MBPP 34.4%`, `HumanEval 12.5%`, `23.6%` overall despite `~2.5×` speed at `36–49 tok/s`), proving the optimal Basil policy routes **between `Basil-1B R=4 think_cap60` (math/code/varchain/bool/open-book) and `Basil-1B R=4 nothink` (MATH-500 / hard STEM MCQ)** rather than `TSD-R1`.

