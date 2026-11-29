# BPD-INFER-01 — Native Adaptive Looped Inference: Results & Receipts

- **Branch HEAD:** `e91384e60d14f6f5edc041fd43c0ab54599310e4`
- **Primary target:** Immutable `999,352,320`-parameter native Aleph Direct-A (`[0, (1..10)^K, 11, 12, 13]`), evaluated on local CPU under `RAMWatchdog` (zero GPU preemption, zero Aleph pretraining interruption, zero paid API calls).
- **Integrated baselines:** `GB-BF-02` (PR #143) and `HG-EPD-07` (PR #138), both verified via full unit tests.
- **Reusable backend:** `Agonist/bpd_infer/` implementing extended Loop Schedule Algebra $\mathcal{A} = (S, \Phi, w, \rho, g, \sigma, \pi)$.


## Independent review: scope of the claims (2026-11-29)

The controlled fixture's observed fixed-K=2 arm matches adaptive BPD accuracy (239/240) at mean K=2 rather than 3.038 and higher net utility (0.9660 versus 0.9588). This is an evaluation-panel comparison, not a retrospectively selected deployable policy. A future transfer test must select the strongest fixed depth and logit-only adaptive thresholds on calibration roots, freeze them, and evaluate paired held-out utility and measured wall time. BPD improves regression R² in the competent fixture but its sign accuracy (0.6365) trails logit-only (0.6510). On native 100M, BPD R² (0.0026) trails logits (0.0312). Native results contain 16 eval roots and no fixed-depth accuracy changes; these do not establish useful native adaptive compute.

At 100M, serial K=2 takes 9279.3 ms and BPD Floodgates takes 13459.9 ms (1.451x serial wall time); untrained and random drafters also accept more proposals than BPD. The demonstrated benefit is exact shared-entry multi-depth prefill and tested greedy parity, not a general generation speedup. Cached-vs-cold decode has nonzero logit error in BF16, and greedy parity is empirical. Exact factoring raises MAC count; wall-time comparisons require timing. Finite-trie syntax validity is separate from task accuracy (zero on the two tested native instances).

The five Phase D witnesses are scoped in [MECHANISTIC_THEORY.md](MECHANISTIC_THEORY.md). Historical receipt values remain intact. Prioritize the Rust exact-serving bridge, freeze checkpoint-transfer gates, and test continuation compactification in BPD-INFER-06 before claiming native state compression. FUSE training-only optimizations remain excluded from inference speedup estimates.


## Phase A: Native Qualification & FUSE Inference Applicability

### 1. FUSE-01..14 Inference Applicability Audit

| Mechanism | Applies to Inference? | Class | Speedup Accounting | Technical Rationale |
|---|---|---|---|---|
| `FUSE-05..11` | **NO** | `backward_pass_only` | `EXCLUDED` | Reuses residual D = W - (VU)^T across repeated autograd backward calls during BPD training; inference has no V/U training residual reconstruction. |
| `FUSE-12..13` | **NO** | `backward_pass_only` | `EXCLUDED` | Eliminates repeated autograd ToCopyBackward0 casts of D, V, U for joint backward; inference runs under torch.inference_mode() with no backward graph. |
| `FUSE-14` | **NO** | `backward_pass_only_in_training_form` | `EXCLUDED_IN_AUTOGRAD_FORM` | FUSE-14's VRAM win comes from collapsing R*T autograd-saved BF16 weight copies. Under inference_mode() no cast is retained across visits, though pre-casting weights once to persistent BF16 eliminates per-visit FP32->BF16 conversion compute. |
| `INFER-PRECAST-BF16` | **YES** | `exact_execution_optimization` | `ADMITTED_EXACT` | Eliminates 24..84 per-visit FP32->BF16 casts per token and halves weight memory bandwidth (3.81 -> 1.91 GiB for Aleph 1B) with exact parity vs BF16 autocast. |
| `INFER-SHARED-PREFILL-INCREMENTAL-K` | **YES** | `exact_execution_optimization` | `ADMITTED_EXACT` | Blocks 0..(1..10)^k depend only on visits <= k; continuing from loop k to k+1 reuses exact states and per-visit KV caches with 0.0 ULP error vs cold K+1. |
| `INFER-FLOODGATES-EXACT` | **YES** | `exact_execution_optimization` | `ADMITTED_EXACT` | Draft proposals are verified in one chunked target pass with exact KV rollback; greedy output matches serial target 100% identically. |
| `INFER-BPD-FACTORED-EXACT-VS-TRUNC` | **YES** | `approximate_model_modification` | `SEPARATE_APPROXIMATE_ONLY` | Evaluating exact (x V) U + x D costs STRICTLY MORE FLOPs than dense x W (2*r*(d_in+d_out) extra MACs). Only dropping/replacing D (approximate) reduces MACs. |

- **Executable arithmetic witness (`w=512, r=32, L=4`):** Pre-cast BF16 vs autocast BF16 `max_abs=0.000e+00` (`bitwise=True`); exact factored `(x V) U + x D` requires **`1.125x`** the MACs of dense `x W` (`max_abs=3.159e-06`), showing exact factored inference has higher MAC count and only truncated/selective modifications (`0.125x` MACs, `rel_l2=1.415077`) reduce FLOPs.

### 2. Native Qualification (`K = 1, 2, 3, 4, 6, 8`)

#### `aleph_10m_v2` (`999,352,320` physical params, SHA-256 `2e40e32da6a6d975...`, `torch.bfloat16`)
- **Exact parity gates:** incremental-vs-cold exact greedy = **True** (0.0 error = **True**); cached-decode-vs-cold exact greedy = **True**; shared-entry incremental multi-depth speedup = **`2.341x`** (`2051.1 -> 876.0 ms`); peak RSS = `6.1774 GiB`.

| K | Executed Blocks/Tok | Executed Params/Tok | Reuse Ratio | KV Bytes/Tok | KV @2048 (MiB) | Cold Prefill (ms) | Decode (ms/tok) | Inc vs Cold MaxAbs | Cached vs Cold MaxAbs | Greedy Match |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 14 | 999,352,320 | 1.00x | 28,672 | 56.0 | 128.6 | 113.8 | 0.00e+00 | 3.91e-02 | **YES** |
| 2 | 24 | 1,654,753,280 | 1.66x | 49,152 | 96.0 | 174.4 | 169.0 | 0.00e+00 | 3.91e-02 | **YES** |
| 3 | 34 | 2,310,154,240 | 2.31x | 69,632 | 136.0 | 267.7 | 237.9 | 0.00e+00 | 3.91e-02 | **YES** |
| 4 | 44 | 2,965,555,200 | 2.97x | 90,112 | 176.0 | 333.1 | 281.9 | 0.00e+00 | 3.52e-02 | **YES** |
| 6 | 64 | 4,276,357,120 | 4.28x | 131,072 | 256.0 | 494.0 | 382.1 | 0.00e+00 | 3.91e-02 | **YES** |
| 8 | 84 | 5,587,159,040 | 5.59x | 172,032 | 336.0 | 653.2 | 502.3 | 0.00e+00 | 4.69e-02 | **YES** |

#### `aleph_100m_v1` (`999,352,320` physical params, SHA-256 `1f226c608302a12b...`, `torch.bfloat16`)
- **Exact parity gates:** incremental-vs-cold exact greedy = **True** (0.0 error = **True**); cached-decode-vs-cold exact greedy = **True**; shared-entry incremental multi-depth speedup = **`2.701x`** (`3825.0 -> 1415.9 ms`); peak RSS = `6.8233 GiB`.

| K | Executed Blocks/Tok | Executed Params/Tok | Reuse Ratio | KV Bytes/Tok | KV @2048 (MiB) | Cold Prefill (ms) | Decode (ms/tok) | Inc vs Cold MaxAbs | Cached vs Cold MaxAbs | Greedy Match |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 14 | 999,352,320 | 1.00x | 28,672 | 56.0 | 202.9 | 182.8 | 0.00e+00 | 6.25e-02 | **YES** |
| 2 | 24 | 1,654,753,280 | 1.66x | 49,152 | 96.0 | 319.9 | 303.4 | 0.00e+00 | 3.12e-02 | **YES** |
| 3 | 34 | 2,310,154,240 | 2.31x | 69,632 | 136.0 | 528.8 | 438.1 | 0.00e+00 | 3.12e-02 | **YES** |
| 4 | 44 | 2,965,555,200 | 2.97x | 90,112 | 176.0 | 792.9 | 560.2 | 0.00e+00 | 3.12e-02 | **YES** |
| 6 | 64 | 4,276,357,120 | 4.28x | 131,072 | 256.0 | 893.4 | 802.5 | 0.00e+00 | 3.12e-02 | **YES** |
| 8 | 84 | 5,587,159,040 | 5.59x | 172,032 | 336.0 | 1087.0 | 1083.7 | 0.00e+00 | 3.12e-02 | **YES** |

## Phase B & C: Native Checkpoint Intervention Tournament & 8-Family Capability Suite

> **Scientific Provenance Note:** Aleph 10M (39 steps, 10M tokens) and 100M (383 steps, 100M tokens) are early pretraining checkpoints of a 10B schedule and remain near-unigram/early-syntax on multi-step semantic option menus. Real-checkpoint results below are reported honestly alongside a genuinely competent multi-loop controlled solver trained on disjoint roots.

### Native Tournament: `aleph_10m_v2` (Cal=8 roots, Eval=16 untouched roots across 8 families)

| Arm | Class | Acc | Opt Mass | Margin | Regret | Brier | ECE | Mean K | Mean Block-Tok Visits | Net Util |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fixed_K1` | `exact_execution_optimization` | 0.4375 | 0.3186 | -0.2521 | 0.5253 | 0.6784 | 0.0404 | 1.00 | 2623 | 0.3086 |
| `fixed_K2` | `exact_execution_optimization` | 0.4375 | 0.3026 | -0.3204 | 0.5253 | 0.7021 | 0.0476 | 2.00 | 4497 | 0.2826 |
| `fixed_K3` | `exact_execution_optimization` | 0.4375 | 0.2880 | -0.3673 | 0.5253 | 0.7219 | 0.0594 | 3.00 | 6371 | 0.2580 |
| `fixed_K4` | `exact_execution_optimization` | 0.4375 | 0.2761 | -0.3974 | 0.5253 | 0.7358 | 0.0795 | 4.00 | 8244 | 0.2361 |
| `confidence_adaptive_stop` | `approximate_model_modification` | 0.4375 | 0.3101 | -0.2659 | 0.5253 | 0.6907 | 0.0464 | 1.94 | 5648 | 0.2907 |
| `bpd_delta_v_adaptive_stop` | `approximate_model_modification` | 0.4375 | 0.3186 | -0.2521 | 0.5253 | 0.6784 | 0.0404 | 1.00 | 2623 | 0.3086 |
| `control_shuffled_depth` | `approximate_model_modification` | 0.4375 | 0.3186 | -0.2521 | 0.5253 | 0.6784 | 0.0404 | 1.00 | 2623 | 0.3086 |
| `oracle_depth_ceiling` | `diagnostic_non_deployable_ceiling` | 0.4375 | 0.3273 | -0.1530 | 0.5253 | 0.6580 | 0.0423 | 1.50 | 3871 | 0.3123 |
| `bpd_component_selective` | `approximate_model_modification` | 0.4375 | 0.2993 | -0.3400 | 0.5253 | 0.7069 | 0.0463 | 2.00 | 4497 | 0.2793 |
| `control_ordinary_svd` | `approximate_model_modification` | 0.4375 | 0.3011 | -0.3414 | 0.5253 | 0.7070 | 0.0429 | 2.00 | 4497 | 0.2811 |
| `control_random_subspace` | `approximate_model_modification` | 0.4375 | 0.3031 | -0.3136 | 0.5253 | 0.6999 | 0.0498 | 2.00 | 4497 | 0.2831 |
| `bpd_lowrank_steering` | `approximate_model_modification` | 0.4375 | 0.3059 | -0.3748 | 0.5253 | 0.7094 | 0.0362 | 2.00 | 4497 | 0.2859 |
| `control_random_steering` | `approximate_model_modification` | 0.4375 | 0.3102 | -0.3098 | 0.5253 | 0.6989 | 0.0311 | 2.00 | 4497 | 0.2902 |
| `epistemic_gated_updates` | `approximate_model_modification` | 0.1875 | 0.2010 | -1.2622 | 0.5778 | 0.9893 | 0.3346 | 2.00 | 4497 | 0.1810 |
| `control_shuffled_gate` | `approximate_model_modification` | 0.4375 | 0.3310 | -0.2310 | 0.5253 | 0.6561 | 0.0387 | 2.00 | 4497 | 0.3110 |

**Loop-to-Loop Transitions (`C->W` vs `W->C`):**

| Transition | N | C->C | C->W | W->C | W->W | Net Gain |
|---|---:|---:|---:|---:|---:|---:|
| `K=1 -> K=2` | 16 | 7 | 0 | 0 | 9 | +0 |
| `K=2 -> K=3` | 16 | 7 | 0 | 0 | 9 | +0 |
| `K=3 -> K=4` | 16 | 7 | 0 | 0 | 9 | +0 |

**Prospective $\Delta V_k$ Predictor (`cost=0.01`):** BPD (`MSE=0.000362, R2=0.0929, sign_acc=0.8542`) vs Logit-only (`MSE=0.000369, R2=0.0753, sign_acc=0.8542`) vs Shuffled (`MSE=0.000438, R2=-0.0978, sign_acc=0.8542`).

**Exact Floodgates Speculative Decoding (`verify_K=2`, `draft_K=1`, 100% Exact Greedy Parity):**

| Policy | Exact Greedy Parity | Acceptance Rate | Tokens / Verifier Call | Total Block-Token Visits | Wall (ms) |
|---|---|---:|---:|---:|---:|
| `serial_K2` | **YES** | n/a | 1.000 | 2,784 | 8421.6 |
| `floodgates_bpd` | **YES** | 0.5833 | 1.625 | 5,066 | 12202.2 |
| `floodgates_untrained` | **YES** | 0.5833 | 1.625 | 5,066 | 11936.1 |
| `floodgates_random` | **YES** | 0.5833 | 1.625 | 5,066 | 14017.4 |
| `suffix_repeat` | **YES** | 0.9500 | 2.000 | 2,904 | 5470.8 |

**GB-BF-02 Constrained (Finite-Trie) vs Unconstrained (Free) JSON Competence:**

| K | Mode | Budget | N | Valid Legal JSON Rate | Accuracy | Mean Regret (Valid) | Mean Visits | Mean Wall (ms) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `free` | 40 | 2 | 0.0000 | 0.0000 | n/a | 9471 | 11750.4 |
| 1 | `trie` | 40 | 2 | 1.0000 | 0.0000 | 0.6866 | 9044 | 4706.9 |
| 2 | `free` | 40 | 2 | 0.0000 | 0.0000 | n/a | 16236 | 22346.0 |
| 2 | `trie` | 40 | 2 | 1.0000 | 0.0000 | 0.6866 | 15492 | 7991.2 |
| 4 | `free` | 40 | 2 | 0.0000 | 0.0000 | n/a | 29766 | 37989.1 |
| 4 | `trie` | 40 | 2 | 1.0000 | 0.0000 | 0.6866 | 28402 | 12173.7 |

### Native Tournament: `aleph_100m_v1` (Cal=8 roots, Eval=16 untouched roots across 8 families)

| Arm | Class | Acc | Opt Mass | Margin | Regret | Brier | ECE | Mean K | Mean Block-Tok Visits | Net Util |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fixed_K1` | `exact_execution_optimization` | 0.4375 | 0.3870 | -0.6690 | 0.5253 | 0.8971 | 0.4093 | 1.00 | 2623 | 0.3770 |
| `fixed_K2` | `exact_execution_optimization` | 0.4375 | 0.3845 | -0.6357 | 0.5253 | 0.8775 | 0.3735 | 2.00 | 4497 | 0.3645 |
| `fixed_K3` | `exact_execution_optimization` | 0.4375 | 0.3780 | -0.6025 | 0.5253 | 0.8629 | 0.3706 | 3.00 | 6371 | 0.3480 |
| `fixed_K4` | `exact_execution_optimization` | 0.4375 | 0.3734 | -0.5625 | 0.5253 | 0.8478 | 0.2970 | 4.00 | 8244 | 0.3334 |
| `confidence_adaptive_stop` | `approximate_model_modification` | 0.4375 | 0.3756 | -0.6377 | 0.5253 | 0.8737 | 0.3231 | 2.75 | 4860 | 0.3481 |
| `bpd_delta_v_adaptive_stop` | `approximate_model_modification` | 0.4375 | 0.3870 | -0.6690 | 0.5253 | 0.8971 | 0.4093 | 1.00 | 2623 | 0.3770 |
| `control_shuffled_depth` | `approximate_model_modification` | 0.4375 | 0.3870 | -0.6690 | 0.5253 | 0.8971 | 0.4093 | 1.00 | 2623 | 0.3770 |
| `oracle_depth_ceiling` | `diagnostic_non_deployable_ceiling` | 0.4375 | 0.3922 | -0.5967 | 0.5253 | 0.8760 | 0.3471 | 1.38 | 3074 | 0.3784 |
| `bpd_component_selective` | `approximate_model_modification` | 0.4375 | 0.3801 | -0.6143 | 0.5253 | 0.8689 | 0.3713 | 2.00 | 4497 | 0.3601 |
| `control_ordinary_svd` | `approximate_model_modification` | 0.4375 | 0.3818 | -0.6445 | 0.5253 | 0.8765 | 0.3738 | 2.00 | 4497 | 0.3618 |
| `control_random_subspace` | `approximate_model_modification` | 0.4375 | 0.3820 | -0.6328 | 0.5253 | 0.8760 | 0.3756 | 2.00 | 4497 | 0.3620 |
| `bpd_lowrank_steering` | `approximate_model_modification` | 0.4375 | 0.3813 | -0.6103 | 0.5253 | 0.8768 | 0.3708 | 2.00 | 4497 | 0.3613 |
| `control_random_steering` | `approximate_model_modification` | 0.4375 | 0.3852 | -0.6406 | 0.5253 | 0.8783 | 0.3733 | 2.00 | 4497 | 0.3652 |
| `epistemic_gated_updates` | `approximate_model_modification` | 0.4375 | 0.3721 | -0.5859 | 0.5253 | 0.8513 | 0.3002 | 2.00 | 4497 | 0.3521 |
| `control_shuffled_gate` | `approximate_model_modification` | 0.4375 | 0.3806 | -0.6338 | 0.5253 | 0.8757 | 0.3755 | 2.00 | 4497 | 0.3606 |

**Loop-to-Loop Transitions (`C->W` vs `W->C`):**

| Transition | N | C->C | C->W | W->C | W->W | Net Gain |
|---|---:|---:|---:|---:|---:|---:|
| `K=1 -> K=2` | 16 | 7 | 0 | 0 | 9 | +0 |
| `K=2 -> K=3` | 16 | 7 | 0 | 0 | 9 | +0 |
| `K=3 -> K=4` | 16 | 7 | 0 | 0 | 9 | +0 |

**Prospective $\Delta V_k$ Predictor (`cost=0.01`):** BPD (`MSE=0.00024, R2=0.0026, sign_acc=0.875`) vs Logit-only (`MSE=0.000233, R2=0.0312, sign_acc=0.875`) vs Shuffled (`MSE=0.000306, R2=-0.2737, sign_acc=0.875`).

**Exact Floodgates Speculative Decoding (`verify_K=2`, `draft_K=1`, 100% Exact Greedy Parity):**

| Policy | Exact Greedy Parity | Acceptance Rate | Tokens / Verifier Call | Total Block-Token Visits | Wall (ms) |
|---|---|---:|---:|---:|---:|
| `serial_K2` | **YES** | n/a | 1.000 | 2,784 | 9279.3 |
| `floodgates_bpd` | **YES** | 0.5561 | 1.675 | 5,028 | 13459.9 |
| `floodgates_untrained` | **YES** | 0.5889 | 1.750 | 4,928 | 12042.8 |
| `floodgates_random` | **YES** | 0.5889 | 1.750 | 4,928 | 13449.0 |
| `suffix_repeat` | **YES** | 0.1291 | 1.175 | 3,744 | 9779.0 |

**GB-BF-02 Constrained (Finite-Trie) vs Unconstrained (Free) JSON Competence:**

| K | Mode | Budget | N | Valid Legal JSON Rate | Accuracy | Mean Regret (Valid) | Mean Visits | Mean Wall (ms) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `free` | 40 | 2 | 0.0000 | 0.0000 | n/a | 9471 | 13233.8 |
| 1 | `trie` | 40 | 2 | 1.0000 | 0.0000 | 0.6866 | 9044 | 4364.1 |
| 2 | `free` | 40 | 2 | 0.0000 | 0.0000 | n/a | 16236 | 21713.1 |
| 2 | `trie` | 40 | 2 | 1.0000 | 0.0000 | 0.6866 | 15504 | 7349.8 |
| 4 | `free` | 40 | 2 | 0.0000 | 0.0000 | n/a | 29766 | 32595.5 |
| 4 | `trie` | 40 | 2 | 1.0000 | 0.0000 | 0.6866 | 28424 | 13410.9 |

## Phase B & C (Controlled Competent Multi-Loop Regime)

Disjoint `train=240`, `cal=120`, `eval=240` multi-hop reasoning instances (`d* in {1,2,3,4}` with late-loop drift at `K=6`).

| Arm | Class | Accuracy | Opt Mass | Regret | Brier | ECE | Mean K | Net Utility |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `fixed_K1` | `exact_execution_optimization` | 0.7958 | 0.7804 | 0.2042 | 0.3241 | 0.1383 | 1.000 | 0.7684 |
| `fixed_K2` | `exact_execution_optimization` | 0.9958 | 0.9900 | 0.0042 | 0.0087 | 0.0050 | 2.000 | 0.9660 |
| `fixed_K3` | `exact_execution_optimization` | 0.9833 | 0.9849 | 0.0167 | 0.0212 | 0.0109 | 3.000 | 0.9489 |
| `fixed_K4` | `exact_execution_optimization` | 0.9625 | 0.9580 | 0.0375 | 0.0746 | 0.0370 | 4.000 | 0.9100 |
| `fixed_K6` | `exact_execution_optimization` | 0.9208 | 0.9201 | 0.0792 | 0.1583 | 0.0782 | 6.000 | 0.8481 |
| `confidence_adaptive_stop` | `approximate_model_modification` | 0.9208 | 0.9201 | 0.0792 | 0.1583 | 0.0782 | 3.471 | 0.8784 |
| `bpd_delta_v_adaptive_stop` | `approximate_model_modification` | 0.9958 | 0.9953 | 0.0042 | 0.0083 | 0.0036 | 3.038 | 0.9588 |
| `control_shuffled_depth` | `approximate_model_modification` | 0.9625 | 0.9614 | 0.0375 | 0.0643 | 0.0292 | 3.038 | 0.9250 |
| `epistemic_gated_K6` | `approximate_model_modification` | 0.9958 | 0.9958 | 0.0042 | 0.0082 | 0.0040 | 6.000 | 0.9238 |
| `control_shuffled_gate_K6` | `approximate_model_modification` | 0.9417 | 0.9315 | 0.0583 | 0.0741 | 0.0321 | 6.000 | 0.8596 |
| `bpd_component_selective_K4` | `approximate_model_modification` | 0.9625 | 0.9621 | 0.0375 | 0.0691 | 0.0369 | 4.000 | 0.9141 |
| `control_ordinary_svd_K4` | `approximate_model_modification` | 0.9625 | 0.9585 | 0.0375 | 0.0752 | 0.0381 | 4.000 | 0.9104 |
| `control_random_subspace_K4` | `approximate_model_modification` | 0.9583 | 0.9579 | 0.0417 | 0.0776 | 0.0380 | 4.000 | 0.9100 |
| `bpd_lowrank_steering_K4` | `approximate_model_modification` | 0.9708 | 0.9731 | 0.0292 | 0.0477 | 0.0253 | 4.000 | 0.9251 |
| `control_random_steering_K4` | `approximate_model_modification` | 0.9583 | 0.9579 | 0.0417 | 0.0765 | 0.0365 | 4.000 | 0.9099 |
| `oracle_depth_ceiling` | `diagnostic_non_deployable_ceiling` | 1.0000 | 0.9985 | 0.0000 | 0.0000 | 0.0015 | 1.571 | 0.9796 |

- **Prospective $\Delta V_k$ (Competent Regime):** **BPD** (`R2=0.3944, sign_acc=0.6365, MSE=0.03348`) vs **Logit-only** (`R2=0.3133, sign_acc=0.651, MSE=0.037963`) vs **Shuffled control** (`R2=-0.4118, sign_acc=0.4865, MSE=0.07805`).

| Transition | N | C->C | C->W | W->C | W->W | Net Gain |
|---|---:|---:|---:|---:|---:|---:|
| `K=1 -> K=2` | 240 | 191 | 0 | 48 | 1 | +48 |
| `K=2 -> K=3` | 240 | 235 | 4 | 1 | 0 | -3 |
| `K=3 -> K=4` | 240 | 231 | 5 | 0 | 4 | -5 |
| `K=4 -> K=6` | 240 | 221 | 10 | 0 | 9 | -10 |

## Phase D: Mechanistic Mathematical Witnesses (`all_verified=True`)

| # | Theorem | Arithmetic | Verified | Key Exact Quantitative Witness |
|---:|---|---|---|---|
| 1 | `continuation_sufficiency_and_quotient_obstruction` | `fractions.Fraction` | **PASS** | Scalar collision `V_0=1/2==1/2`, diverges `V_1=1 vs 0`; BPD quotient exact across all depths |
| 2 | `state_dependent_residual_damping_epistemic_drift_suppression` | `fractions.Fraction` | **PASS** | Loss: state-dependent `1/4` < best constant `363041288129/1099511627776` (`g=7/32`) < unconditional `4` |
| 3 | `local_jacobian_geometry_and_dark_fiber_transport` | `fractions.Fraction` | **PASS** | Dark delta in `ker(J_R)`: 1-loop gain `0`, 2-loop transport gain `3/4` |
| 4 | `recurrent_aliasing_per_visit_kv_distinctness` | `float64` | **PASS** | Shared-KV aliasing L2 error `1.32727445` (`max_abs=1.0`) |
| 5 | `cross_loop_causal_transport_bpd_support_fidelity` | `float64` | **PASS** | 8-loop BPD chain norm `1.0000` vs random subspace `0.000004` (`269541.78x`) |

## Ranked Follow-Up Gyms

| Rank | Gym | Title | Class | Repos |
|---:|---|---|---|---|
| 1 | `BPD-INFER-03` | Exact Shared-Entry Multi-Depth Serving + Rust AVX-512 Integration (CPU-LOOP-01 Bridge) | `exact_execution_optimization` | `DataGoblin, LoopedTransformers` |
| 2 | `BPD-INFER-02` | Competent-Checkpoint BPD Delta-V & Adaptive Stopping Transfer (1B / 10B Aleph Milestones) | `approximate_model_modification` | `DataGoblin, BPD` |
| 3 | `BPD-INFER-06` | Continuation-Sufficient Compactification of Recurrent State | `approximate_model_modification` | `DataGoblin, BPD, LoopedTransformers, EvalMath, MathCan` |
| 4 | `BPD-INFER-04` | Trained BPD-Aligned Floodgates Drafters with Scaled Width-2048 Learning Rate | `exact_execution_optimization` | `DataGoblin, HybridTRMLDT, BPD` |
| 5 | `BPD-INFER-05` | Online Epistemically Gated Core Loop Training on Mixed Carry Depths (HG-EPD-07 -> Aleph) | `approximate_model_modification` | `DataGoblin, LoopedTransformers` |
