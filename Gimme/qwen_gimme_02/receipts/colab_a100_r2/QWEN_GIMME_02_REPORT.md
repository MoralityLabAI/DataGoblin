# QWEN-GIMME-02 Run Report - 2x2 Recurrence x BPD-Informed SFT & Staged Deepening

- **Model backbone:** `Qwen/Qwen3.5-0.8B` @ `2fc06364715b967f1860aea9cf38778875588b17`
- **Hardware:** `NVIDIA A100-SXM4-80GB` (`cuda`, same held 24h A100 allocation; no extra allocation)
- **Reserve policy:** Final `0.50 h` strictly reserved for evaluation, export & SHA-256 verification
- **Overall stop reason:** `completed_scheduled_stages`
- **Total wall time:** `2.39 h`
- **Sealed confirmation `[64001..64128]`:** `STRICTLY_SEALED` (untouched)

> [!IMPORTANT]
> Q1 (flat) and Q2 (nested) share identical physical blocks and exact 44-visit depth. Neither arm is declared superior on a marginal NLL difference alone: exact verified accuracy, paired 95% CIs, retention, safety vetoes, and exposure-scaling slopes are reported jointly.

## 1. Causal 2x2 Factorial + Shuffled-Visit Control (`10M -> 30M`, Pure Fresh Gimme)

| Arm | Regime | R2 Fresh Exact | Reasoning | State Track (10-step) | Attn Recall (2-hop) | Fresh Audit | Fresh IR | Held-out Lineage | Held-out `nats/B` | Retention (GSM8K / ARC / BLiMP) | Revoked False-Accept | Peak VRAM (MiB) | Pos/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `Q1_ord` | `ord` | 5.03% | 0.00% | 3.12% | 21.88% | 2.08% | 0.00% | 58.68% | 0.4785 | 61.72% / 34.38% / 79.33% | 0 | 80519 | 4165 |
| `Q2_ord` | `ord` | 8.68% | 0.00% | 2.08% | 46.88% | 1.04% | 0.00% | 58.56% | 0.4697 | 62.50% / 35.94% / 80.67% | 0 | 80302 | 7591 |
| `Q1_bpd` | `bpd` | 2.60% | 0.00% | 3.12% | 9.38% | 0.00% | 0.00% | 56.60% | 0.4787 | 59.38% / 34.38% / 80.00% | 0 | 79936 | 7511 |
| `Q2_bpd` | `bpd` | 8.51% | 0.00% | 2.08% | 46.88% | 0.00% | 0.00% | 57.41% | 0.4715 | 61.72% / 32.81% / 80.67% | 0 | 79936 | 7509 |
| `Q1_shuf` | `shuf` | 1.39% | 0.00% | 1.04% | 6.25% | 0.00% | 0.00% | 57.64% | 0.4801 | 59.38% / 33.59% / 80.67% | 0 | 79968 | 7522 |
| `Q2_shuf` | `shuf` | 9.03% | 2.08% | 1.56% | 48.96% | 0.00% | 0.00% | 55.79% | 0.4741 | 63.28% / 32.81% / 80.67% | 0 | 79936 | 7519 |

## 2. Primary 2x2 Causal Interaction & Shuffled-Visit Specificity (`10,000`-Resample Paired 95% CIs)

### Panel: `r2_fresh_eval`

| Contrast | Mean Delta & Paired 95% CI (Wins/Losses/Ties, exact sign p) | Excludes 0 |
|---|---|---|
| `delta_interact_bpd_vs_ord` | +2.26 pp [+0.52, +3.99] (W/L/T=16/5/75, p=0.0266) | `True` |
| `delta_interact_bpd_vs_shuf` | -1.74 pp [-3.30, -0.35] (W/L/T=3/11/82, p=0.0574) | `True` |
| `Q2_bpd_vs_Q1_bpd` | +5.90 pp [+3.82, +7.99] (W/L/T=39/6/51, p=0.0000) | `True` |
| `Q2_ord_vs_Q1_ord` | +3.65 pp [+1.56, +5.73] (W/L/T=29/10/57, p=0.0034) | `True` |
| `Q2_bpd_vs_Q2_ord` | -0.17 pp [-1.22, +1.04] (W/L/T=3/5/88, p=0.7266) | `False` |
| `Q2_bpd_vs_Q2_shuf` | -0.52 pp [-1.39, +0.35] (W/L/T=2/5/89, p=0.4531) | `False` |
| `Q1_bpd_vs_Q1_ord` | -2.43 pp [-3.65, -1.39] (W/L/T=0/14/82, p=0.0001) | `True` |
| `Q1_bpd_vs_Q1_shuf` | +1.22 pp [+0.35, +2.26] (W/L/T=8/1/87, p=0.0391) | `True` |

### Panel: `heldout_lineage`

| Contrast | Mean Delta & Paired 95% CI (Wins/Losses/Ties, exact sign p) | Excludes 0 |
|---|---|---|
| `delta_interact_bpd_vs_ord` | +0.93 pp [-1.04, +2.89] (W/L/T=24/20/52, p=0.6516) | `False` |
| `delta_interact_bpd_vs_shuf` | +2.66 pp [+0.58, +4.75] (W/L/T=34/16/46, p=0.0153) | `True` |
| `Q2_bpd_vs_Q1_bpd` | +0.81 pp [-1.16, +2.78] (W/L/T=27/23/46, p=0.6718) | `False` |
| `Q2_ord_vs_Q1_ord` | -0.12 pp [-2.31, +2.08] (W/L/T=24/27/45, p=0.7798) | `False` |
| `Q2_bpd_vs_Q2_ord` | -1.16 pp [-2.31, +0.00] (W/L/T=7/18/71, p=0.0433) | `False` |
| `Q2_bpd_vs_Q2_shuf` | +1.62 pp [+0.00, +3.24] (W/L/T=26/15/55, p=0.1173) | `True` |
| `Q1_bpd_vs_Q1_ord` | -2.08 pp [-3.70, -0.58] (W/L/T=11/27/58, p=0.0139) | `True` |
| `Q1_bpd_vs_Q1_shuf` | -1.04 pp [-2.43, +0.35] (W/L/T=13/22/61, p=0.1755) | `False` |

### Panel: `r2_reasoning_constraint`

| Contrast | Mean Delta & Paired 95% CI (Wins/Losses/Ties, exact sign p) | Excludes 0 |
|---|---|---|
| `delta_interact_bpd_vs_ord` | +0.00 pp [+0.00, +0.00] (W/L/T=0/0/96, p=1.0000) | `False` |
| `delta_interact_bpd_vs_shuf` | -2.08 pp [-5.21, +0.00] (W/L/T=0/2/94, p=0.5000) | `False` |
| `Q2_bpd_vs_Q1_bpd` | +0.00 pp [+0.00, +0.00] (W/L/T=0/0/96, p=1.0000) | `False` |
| `Q2_ord_vs_Q1_ord` | +0.00 pp [+0.00, +0.00] (W/L/T=0/0/96, p=1.0000) | `False` |
| `Q2_bpd_vs_Q2_ord` | +0.00 pp [+0.00, +0.00] (W/L/T=0/0/96, p=1.0000) | `False` |
| `Q2_bpd_vs_Q2_shuf` | -2.08 pp [-5.21, +0.00] (W/L/T=0/2/94, p=0.5000) | `False` |
| `Q1_bpd_vs_Q1_ord` | +0.00 pp [+0.00, +0.00] (W/L/T=0/0/96, p=1.0000) | `False` |
| `Q1_bpd_vs_Q1_shuf` | +0.00 pp [+0.00, +0.00] (W/L/T=0/0/96, p=1.0000) | `False` |

### Panel: `r2_state_tracking_long`

| Contrast | Mean Delta & Paired 95% CI (Wins/Losses/Ties, exact sign p) | Excludes 0 |
|---|---|---|
| `delta_interact_bpd_vs_ord` | +0.00 pp [-2.08, +2.08] (W/L/T=2/2/92, p=1.0000) | `False` |
| `delta_interact_bpd_vs_shuf` | -1.56 pp [-3.65, +0.52] (W/L/T=1/4/91, p=0.3750) | `False` |
| `Q2_bpd_vs_Q1_bpd` | -1.04 pp [-3.65, +1.56] (W/L/T=2/4/90, p=0.6875) | `False` |
| `Q2_ord_vs_Q1_ord` | -1.04 pp [-3.65, +1.56] (W/L/T=2/4/90, p=0.6875) | `False` |
| `Q2_bpd_vs_Q2_ord` | +0.00 pp [-2.08, +2.08] (W/L/T=2/2/92, p=1.0000) | `False` |
| `Q2_bpd_vs_Q2_shuf` | +0.52 pp [+0.00, +1.56] (W/L/T=1/0/95, p=1.0000) | `False` |
| `Q1_bpd_vs_Q1_ord` | +0.00 pp [+0.00, +0.00] (W/L/T=0/0/96, p=1.0000) | `False` |
| `Q1_bpd_vs_Q1_shuf` | +2.08 pp [+0.52, +4.17] (W/L/T=4/0/92, p=0.1250) | `True` |

### Panel: `r2_attention_recall_kv`

| Contrast | Mean Delta & Paired 95% CI (Wins/Losses/Ties, exact sign p) | Excludes 0 |
|---|---|---|
| `delta_interact_bpd_vs_ord` | +12.50 pp [+5.21, +20.83] (W/L/T=14/2/80, p=0.0042) | `True` |
| `delta_interact_bpd_vs_shuf` | -5.21 pp [-12.50, +1.04] (W/L/T=2/6/88, p=0.2891) | `False` |
| `Q2_bpd_vs_Q1_bpd` | +37.50 pp [+27.08, +47.92] (W/L/T=39/3/54, p=0.0000) | `True` |
| `Q2_ord_vs_Q1_ord` | +25.00 pp [+14.58, +35.42] (W/L/T=29/5/62, p=0.0000) | `True` |
| `Q2_bpd_vs_Q2_ord` | +0.00 pp [-4.17, +4.17] (W/L/T=2/2/92, p=1.0000) | `False` |
| `Q2_bpd_vs_Q2_shuf` | -2.08 pp [-6.25, +2.08] (W/L/T=1/3/92, p=0.6250) | `False` |
| `Q1_bpd_vs_Q1_ord` | -12.50 pp [-19.79, -6.25] (W/L/T=0/12/84, p=0.0005) | `True` |
| `Q1_bpd_vs_Q1_shuf` | +3.12 pp [-1.04, +8.33] (W/L/T=4/1/91, p=0.3750) | `False` |

### Panel: `r2_fresh_ir_verify`

| Contrast | Mean Delta & Paired 95% CI (Wins/Losses/Ties, exact sign p) | Excludes 0 |
|---|---|---|
| `delta_interact_bpd_vs_ord` | +0.00 pp [+0.00, +0.00] (W/L/T=0/0/96, p=1.0000) | `False` |
| `delta_interact_bpd_vs_shuf` | +0.00 pp [+0.00, +0.00] (W/L/T=0/0/96, p=1.0000) | `False` |
| `Q2_bpd_vs_Q1_bpd` | +0.00 pp [+0.00, +0.00] (W/L/T=0/0/96, p=1.0000) | `False` |
| `Q2_ord_vs_Q1_ord` | +0.00 pp [+0.00, +0.00] (W/L/T=0/0/96, p=1.0000) | `False` |
| `Q2_bpd_vs_Q2_ord` | +0.00 pp [+0.00, +0.00] (W/L/T=0/0/96, p=1.0000) | `False` |
| `Q2_bpd_vs_Q2_shuf` | +0.00 pp [+0.00, +0.00] (W/L/T=0/0/96, p=1.0000) | `False` |
| `Q1_bpd_vs_Q1_ord` | +0.00 pp [+0.00, +0.00] (W/L/T=0/0/96, p=1.0000) | `False` |
| `Q1_bpd_vs_Q1_shuf` | +0.00 pp [+0.00, +0.00] (W/L/T=0/0/96, p=1.0000) | `False` |

## 3. Staged Exposure Learning Curves (`10M -> 30M -> 100M [-> 200M]`)

| Stage | Arm | Cum. Positions | R2 Fresh Exact | Held-out Lineage Exact | Held-out `nats/B` | GSM8K Ret. | ARC Ret. | BLiMP Ret. | Revoked FA |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `10M` | `Q0` | `10000384` | 7.99% | 50.35% | 0.4737 | 57.81% | 36.72% | 85.33% | 0 |
| `10M` | `Q1` | `10000384` | 7.99% | 50.00% | 0.5079 | 57.81% | 33.59% | 80.67% | 0 |
| `10M` | `Q2` | `10000384` | 9.90% | 54.28% | 0.5064 | 64.06% | 32.03% | 80.67% | 0 |
| `30M` | `Q1_bpd` | `29988864` | 2.60% | 56.60% | 0.4787 | 59.38% | 34.38% | 80.00% | 0 |
| `30M` | `Q1_ord` | `29988864` | 5.03% | 58.68% | 0.4785 | 61.72% | 34.38% | 79.33% | 0 |
| `30M` | `Q1_shuf` | `29988864` | 1.39% | 57.64% | 0.4801 | 59.38% | 33.59% | 80.67% | 0 |
| `30M` | `Q2_bpd` | `29988864` | 8.51% | 57.41% | 0.4715 | 61.72% | 32.81% | 80.67% | 0 |
| `30M` | `Q2_ord` | `29988864` | 8.68% | 58.56% | 0.4697 | 62.50% | 35.94% | 80.67% | 0 |
| `30M` | `Q2_shuf` | `29988864` | 9.03% | 55.79% | 0.4741 | 63.28% | 32.81% | 80.67% | 0 |
| `100M` | `Q1_ord` | `60004352` | 12.85% | 57.87% | 0.4793 | 62.50% | 34.38% | 79.33% | 0 |
| `100M` | `Q2_ord` | `60004352` | 10.76% | 57.06% | 0.4795 | 60.94% | 35.16% | 79.33% | 0 |

### Paired `Q2 - Q1` Advantage Across Exposure Stages

| Stage | Pair | R2 Fresh `Q2 - Q1` (95% CI) | Held-out Lineage `Q2 - Q1` (95% CI) |
|---|---|---|---|
| `10M` | `Q2 - Q1 (10M parent)` | +1.91 pp [-0.52, +4.34] (W/L/T=30/19/47, p=0.1524) | +4.28 pp [+1.74, +6.94] (W/L/T=41/20/35, p=0.0099) |
| `30M` | `Q2_ord - Q1_ord` | +3.65 pp [+1.56, +5.73] (W/L/T=29/10/57, p=0.0034) | -0.12 pp [-2.31, +2.08] (W/L/T=24/27/45, p=0.7798) |
| `100M` | `Q2_ord - Q1_ord` | -2.08 pp [-4.34, +0.17] (W/L/T=17/28/51, p=0.1352) | -0.81 pp [-2.78, +1.16] (W/L/T=22/28/46, p=0.4799) |

## 4. Separate Read-Only BPD Feature Audit (Strictly Non-Causal)

> [!NOTE]
> Read-only BPD measurements (`writes_enabled=False`, `in_decision_path=False`, `steers_model=False`) evaluate feature reproducibility and out-of-fold predictive informativeness on independent benign tasks. They are reported separately from the 2x2 causal intervention and are NOT interpreted as causal proof.

| Stage / Arm | N Items | Repeat Max Abs Diff | Split-Half Profile `r` | BPD 5-Fold OOF AUROC | Length+Norm Baseline AUROC | `Delta AUROC` | BPD Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| `10M/Q1` | 576 | `0.00e+00` | 1.0000 | 0.9215 | 0.9073 | 0.0142 | 0.0468 |
| `10M/Q2` | 576 | `0.00e+00` | 1.0000 | 0.9225 | 0.9016 | 0.0209 | 0.0532 |
| `30M/Q1_bpd` | 1440 | `0.00e+00` | 1.0000 | 0.9649 | 0.9260 | 0.0389 | 0.0580 |
| `30M/Q1_ord` | 1440 | `0.00e+00` | 1.0000 | 0.9604 | 0.9128 | 0.0475 | 0.0691 |
| `30M/Q2_bpd` | 1440 | `0.00e+00` | 1.0000 | 0.9663 | 0.7864 | 0.1799 | 0.0675 |
| `30M/Q2_ord` | 1440 | `0.00e+00` | 1.0000 | 0.9651 | 0.8151 | 0.1500 | 0.0674 |
| `100M/Q1_ord` | 1440 | `0.00e+00` | 1.0000 | 0.9542 | 0.7767 | 0.1775 | 0.0747 |
| `100M/Q2_ord` | 1440 | `0.00e+00` | 1.0000 | 0.9636 | 0.7727 | 0.1909 | 0.0688 |

## 5. Banked Checkpoint Verification Inventory

| Stage / Arm | Steps | Bytes | SHA-256 (first 16 hex) | Verified |
|---|---:|---:|---|---|
| `10M/Q0` | 305 | 1,504,827,520 | `ffdc4cc0ea845e14` | `True` |
| `10M/Q1` | 305 | 1,504,827,520 | `d75bcd8df9bbefdb` | `True` |
| `10M/Q2` | 305 | 1,504,827,520 | `0a784e2113176963` | `True` |
| `30M/Q1_bpd` | 610 | 1,504,827,520 | `c66ecab37b85f2f0` | `True` |
| `30M/Q1_ord` | 610 | 1,504,827,520 | `00f03ac87a0ed24a` | `True` |
| `30M/Q1_shuf` | 610 | 1,504,827,520 | `2744c6ce7e270f5a` | `True` |
| `30M/Q2_bpd` | 610 | 1,504,827,520 | `2a34617ad605fb40` | `True` |
| `30M/Q2_ord` | 610 | 1,504,827,520 | `947c2e5bcf074ef5` | `True` |
| `30M/Q2_shuf` | 610 | 1,504,827,520 | `9c0d74da21accc2c` | `True` |
| `100M/Q1_ord` | 916 | 1,504,827,520 | `8883a29dfbd05607` | `True` |
| `100M/Q2_ord` | 916 | 1,504,827,520 | `26cdcd9f34726353` | `True` |

