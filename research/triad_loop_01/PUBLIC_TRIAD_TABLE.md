# TRIAD-BENCH-01: Unified Public Capability Frontier (`10B / 89B / 800B`)

Pinned seed `20261217`, `$0.00` API spend, exact deterministic verifiers (`n=24` per benchmark across all primary arms; Huginn `r∈{4,16,32}` generative sweep arms use `n=8` gen / `n=24` MCQ).

| Arm | Tokens | FLOPs | Active GF/tok | GSM8K | MATH-500 | MBPP | HumanEval | ARC-C | MMLU-Pro | GPQA-D | OBQA-C | OBQA-O | ΔOBQA | varchain | bool | Overall | Gen tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `aleph_a_1b_s90_short_prompted` | 9.9B | 1.09e+20 | 3.5 | 4.2% | 0.0% | 0.0% | 0.0% | 16.7% | 12.5% | 25.0% | 25.0% | 29.2% | +4.2% | 16.7% | 62.5% | **17.4%** | 11.2 |
| `aleph_a_1b_s90_zero_shot` | 9.9B | 1.09e+20 | 3.5 | 4.2% | 0.0% | 0.0% | 0.0% | 29.2% | 8.3% | 25.0% | 29.2% | 20.8% | -8.3% | 25.0% | 54.2% | **17.8%** | 6.0 |
| `basil_1b_gated_of_R4_nothink` | 89.0B | 2.05e+21 | 3.3 | 58.3% | 20.8% | 45.8% | 25.0% | 37.5% | 4.2% | 8.3% | 41.7% | 75.0% | +33.3% | 29.2% | 66.7% | **37.5%** | 1.8 |
| `basil_1b_tsd_gated_of_R1_nothink` | 89.0B | 2.05e+21 | 1.7 | 33.3% | 16.7% | 58.3% | 41.7% | 25.0% | 0.0% | 8.3% | 33.3% | 75.0% | +41.7% | 25.0% | 58.3% | **34.1%** | 3.7 |
| `basil_1b_tsd_gated_of_R2_nothink` | 89.0B | 2.05e+21 | 2.2 | 25.0% | 16.7% | 33.3% | 33.3% | 16.7% | 8.3% | 16.7% | 16.7% | 66.7% | +50.0% | 16.7% | 50.0% | **27.3%** | 3.3 |
| `basil_1b_tsd_gated_of_R4_nothink` | 89.0B | 2.05e+21 | 3.3 | 45.8% | 12.5% | 45.8% | 16.7% | 25.0% | 4.2% | 8.3% | 33.3% | 70.8% | +37.5% | 29.2% | 54.2% | **31.4%** | 1.6 |
| `basil_1b_tsd_gated_of_R4_think` | 89.0B | 2.05e+21 | 3.3 | 66.7% | 25.0% | 0.0% | 0.0% | 8.3% | 0.0% | 0.0% | 16.7% | 25.0% | +8.3% | 66.7% | 50.0% | **23.5%** | 2.7 |
| `basil_1b_tsd_lossless_R4_nothink` | 89.0B | 2.05e+21 | 3.3 | 33.3% | 16.7% | 50.0% | 16.7% | 16.7% | 0.0% | 8.3% | 25.0% | 75.0% | +50.0% | 33.3% | 50.0% | **29.5%** | 0.8 |
| `basil_1b_tsd_stepwise_R4_nothink` | 89.0B | 2.05e+21 | 3.3 | 25.0% | 16.7% | 50.0% | 25.0% | 25.0% | 8.3% | 8.3% | 33.3% | 66.7% | +33.3% | 33.3% | 58.3% | **31.8%** | 2.2 |
| `huginn_0125_npu_r16_compress_anchor_4` | 800.0B | 1.40e+23 | 65.6 | 0.0% | 0.0% | 37.5% | 0.0% | 25.0% | 16.7% | 20.8% | 37.5% | 50.0% | +12.5% | 12.5% | 50.0% | **22.7%** | 0.5 |
| `huginn_0125_npu_r32_compress_anchor_4` | 800.0B | 1.40e+23 | 126.6 | 0.0% | 0.0% | 37.5% | 0.0% | 29.2% | 16.7% | 25.0% | 45.8% | 54.2% | +8.3% | 12.5% | 50.0% | **24.6%** | 0.3 |
| `huginn_0125_npu_r4_compress_anchor_4` | 800.0B | 1.40e+23 | 19.8 | 0.0% | 25.0% | 0.0% | 0.0% | 20.8% | 12.5% | 20.8% | 37.5% | 37.5% | +0.0% | 0.0% | 50.0% | **18.6%** | 1.5 |
| `huginn_0125_npu_r8_compress_anchor_4` | 800.0B | 1.40e+23 | 35.0 | 4.2% | 4.2% | 29.2% | 0.0% | 12.5% | 4.2% | 20.8% | 41.7% | 41.7% | +0.0% | 4.2% | 45.8% | **18.9%** | 0.9 |

## Aleph-A-1B (`shard_90`, `9.90B` tok) Held-Out `dev_panel_gold` 4-Lane NLL

- **4-lane weighted NLL (`266,264` tok):** `2.10931` (`research_taste_gold=3.0975`, `open_swe_resolved=1.4626`, `openthoughts3_gold=1.5940`, `teichai_frontier_gold=2.2871`).

## AR x Diffusion Disagreement & Zero-VRAM NPU Convergence-Router Dyad (Held-Out 50%)

- **Primary pair (`huginn_0125_npu_r8_compress_anchor_4` vs `basil_1b_gated_of_R4_nothink`, `N=264`):** both correct=`28`, Huginn-only=`22`, Basil-only=`71`, both wrong=`143`.
- **Exported short verified post-train pack (`ar_vs_diff_disagreement_pack.jsonl`):** `77` short non-looping verified traces (`sha256=f2f07862436a689b`).
- **Primary Held-Out Dyad (`N=132`):** Huginn standalone `17.4%` (`35.04` GF/tok) vs Basil-1B standalone `34.8%` (`3.28` GF/tok) vs Aleph-A-1B `12.9%` vs **Calibrated NPU Dyad `34.1%` (`6.24` GF/tok)** (Triad oracle `44.7%`).
- **Secondary Basil-TSD Held-Out Dyad (`basil_1b_tsd_gated_of_R4_nothink`, `N=132`):** Huginn `17.4%` vs Basil-TSD `26.5%` vs **Calibrated Dyad `28.8%` (`6.24` GF/tok)** (Triad oracle `40.9%`; contingency both=`26`, Huginn-only=`24`, Basil-TSD-only=`57`).
