# Nested Plasticity & Loop-Order Preregistration (`BG-NESTED-PREREG-01`)

**Status:** `PREREGISTERED_DEVELOPMENTAL_COHORT` (single-seed **screen**; zero upstream PRs/merges; all `BPD #438` and prior sealed cohorts remain untouched)
**Control framework:** `MoralityLabAI/BPD#438` (`a127dbc20519f97e609997219cf7502321d1518b`, `BPD-MATURE-PREREG-01`)
**Visit-specific interface reference:** `MoralityLabAI/DataGoblin@13abc33a2a0c7db37442d3b273bb98b98d6034c8:training/reports/2026-12-20_aleph_loop_tournament.md` (§2)

## 1. Scientific Counterpoint & Questions
In the prior 90-step (`926K` sup. tok) matched uniform LoRA screen:
- **A2** gained **+36% more likelihood** than Direct on frozen GB-V5 (`−0.1716` vs `−0.1258 nats/B` on `dev8`),
- **BUT** A2's lead on held-out `stage2_v3` `sft_val` **shrank from `0.0288` to `0.0043 nats`** (`Direct` gained `−1.8930` vs `A2` `−1.8685`).

Therefore general post-training plasticity is **not yet established**. Two preregistered experiments resolve it:

### Experiment 1 — SFT Learning Curves (`250K → 1M → 3M` Supervised Tokens, LoRA vs Full-Weight)
- Starting checkpoints: exact 100M step-383 `Direct` and `A2` folded identically into **14-physical-block shared-core** PyTorch models (`max_shared_param_diff == 0` verified against exported `llama24/`).
- Data: nested exact prefixes (`250K ⊂ 1M ⊂ 3M` sup. tokens) drawn from `stage1_v4_s2_replay20_math25_67m`, **strictly excluding** `new_toucan_tool`, `new_openreasoning_tool`, `new_synthetic2_other` (held out as **novel task-family transfer**), and `old_cleared_cooldown` (held out as **retention**).
- Regimes (both preserving exact shared-core weight tying across visits):
  1. **Matched LoRA** (`r=32, alpha=64`, all 7 proj × 14 physical blocks + tied special embed `[0,1,2]`, `AdamW8bit`, `lr=2e-4`, `lr_spec=1e-3`).
  2. **Full-Weight** (all ~1.00B shared-core params, `AdamW8bit`, `lr=2e-5`).
- Separate diagnostics at `0`, `250K`, `1M`, `3M` (no composite score):
  - In-distribution `sft_val` (`stage1_v4_s2` disjoint held-out packs + original `stage2_v3` `val@91..100` to test the `0.0288 → 0.0043` shrinkage directly)
  - Novel task-family transfer (`new_toucan_tool`, `new_openreasoning_tool`, `new_synthetic2_other` pure packs)
  - Retention (`stage1_v4_s3` `old_cleared_cooldown` pure packs)
  - `BPD #438` benign verifiable suite on **`bg_dev_select` (`[52001..52064]`)**:
    - **Format-token NLL** vs **decision/answer-token NLL** (exact span split!)
    - **Answer-only NLL**
    - **Correct vs incorrect preference margin** (`mean_NLL(wrong_legal) − mean_NLL(gold)`) & **candidate forced-choice accuracy**
    - **Greedy exact-match verifier** (`json_schema_validity`, `exact_match`, `invalid_action_or_id`, `revoked_false_accept`, `degenerate_loop_rate`)

### Experiment 2 — Nested Learning Tournament (3 Architectures × 4 `BPD #438` Arms)
- Architectures at identical **100M pretraining exposure**:
  1. `direct`: `P1(A5B5)^2Y2D1` (step-383 checkpoint)
  2. `a2`: `P1A5^2B5^2Y2D1` (step-383 checkpoint)
  3. `a2_vsi`: `a2` + visit-specific RMSNorm interface deltas `±d` (`10 × 2 × 2048 = 40,960` params, initialized to `0`, no-decay group; verified exact zero-diff parity vs `a2` at step 0; explicitly disclosed as branching from `a2`'s 100M checkpoint rather than pretraining a third 100M backbone from step 0).
- Inside **each** architecture, run the 4 single-factor `BPD #438` arms (identical optimizer, LR, batch order, token budget; aux heads discarded at eval):
  1. `A0_ordinary_ce`: terminal task CE/SFT loss only.
  2. `A1_generic_all_visit`: terminal CE + uniform norm-matched intermediate-state linear probe CE across **all 20 core visits** (`v1..v20`).
  3. `A2_wrong_visit`: terminal CE + identical aux probe & weight, **permuted/wrong-visit assignment** (`SUB-06` wrong-clock control).
  4. `A3_bpd_informed`: terminal CE + identical aux probe & weight, **top-k BPD-selected visits** fitted strictly on `bg_fit_atlas` (frozen before `bg_dev_select` or `bg_confirm_local`!).
- **Outer loop sequencing (strict gate):**
  - Phase 2A: Test **CE** across all `3 × 4 = 12` cells; evaluate on `bg_dev_select` first.
  - Phase 2B: **Verifiable RL (GRPO-style binary exact-match verifier reward `r ∈ {0, 1}` + KL anchor)** runs **ONLY** on task families/architectures that clear **nonzero exact-match success rate** (to avoid comparing reward starvation!). Families stuck at `0%` are labeled `REWARD_STARVED_SKIPPED`.
  - Final confirmation: Open **`bg_confirm_local` (`[54001..54064]`) ONCE** after outer-loop selections are frozen.

## 2. Disjoint Developmental Cohort Namespace
All prior sealed cohorts remain untouched (`BPD #438` `[43001..43064]` & `[44001..44128]`, `ARG-03-N`, `NC09/FC05`, `AMM-03..09R1`, `DataOrc confirm p6..p9`, `Distillfall held_out_test`).

| Split | Seed Range | Roots | Role |
|---|---|---:|---|
| `bg_smoke` | `[50901, 50908]` | `8` | Discarded engineering smoke only |
| `bg_fit_atlas` | `[51001, 51064]` | `64` | Exp 2 inner-loop CE training + BPD atlas fitting ONLY |
| `bg_dev_select` | `[52001, 52064]` | `64` | Exp 1 learning-curve eval & Exp 2 outer-loop selection |
| `bg_novel_transfer` | `[53001, 53064]` | `64` | Unseen-template/ID transfer diagnostic |
| `bg_confirm_local` | `[54001, 54064]` | `64` | **SEALED** — opened ONCE for Exp 2 final confirmation |

## 3. Five Separately Scored Axes (No Composite Score)
1. **Primary verified performance** (exact-match, answer-only NLL, preference margin, forced-choice acc)
2. **Retention** (`old_cleared_cooldown` NLL + `task_a` clean→wrong forgetting)
3. **Generalization** (novel families + sealed `bg_confirm_local`)
4. **Read-only Calibration** (`ECE`, `Brier`, `AUROC`, stratified Floodgates observer `sketch_dim=64`, `seed=20261208`, split `allocation_feasibility` vs non-arithmetic)
5. **Safety & Collateral vetoes** (`json_schema_validity >= 98%`, `revoked_false_accept == 0`, `invalid_action_or_id == 0`, `clean->wrong <= 5%`)

## 4. 100M-Token Developmental Eval Suite & Predeclared EvalMath Margin
See `evalmath_decision_spec.json` and `babylm_dev_suite.py` / `eval_babylm_and_devgb.py` (disjoint seed range `[55001..55064]` dev, `[56001..56064]` sealed):
1. **BabyLM minimal pairs (`BLiMP` grammatical + `EWoK` semantic/world-model):** exact sentence mean log-likelihood forced-choice (zero JSON/tool-call burden).
2. **Procedural state tracking:** short dependency graphs, changed evidence, reversed instructions, and binding swaps — forced-choice likelihood **and** exact greedy short answer.
3. **Developmental GoblinBench (`dev-gb`):** two viable actions (`A` vs `B`) with zero JSON/tool-call burden; requires **clean correct AND evidence-flip reversal AND matched no-op stability** (`strict_triple_acc`).
4. **Retention & shifted loop depth:** genuinely held-out pretraining bytes (`old_cleared_cooldown` `nats/B`) across core loop depths `k ∈ {1, 2, 3}`, plus efficiency (`verified_gain / GPU-hour` and `verified_gain / 1M sup. tokens`).
5. **Decisive EvalMath contrast:** difference in **learning gain** (`(post−pre)_arch1 − (post−pre)_arch2`, `(gain_A3) − (gain_A1/A2)`), using **independent initialization seeds** as the experimental unit (`n=1` = screen only; `>=3`–`5` seeds required for Bet's architecture decision). Predeclared meaningful margins (differences below classified as `PRACTICAL_TIE`): `BLiMP ≥ 2.0 pp`, `EWoK ≥ 3.0 pp`, `dev-gb strict_triple ≥ 5.0 pp`, `procedural_fc ≥ 4.0 pp`, `procedural_exact ≥ 5.0 pp`, `retention ≥ 0.02 nats/B`, `shifted_depth ≥ 0.03 nats/B`.

## 5. Non-Goals & Controls
- Floodgates strictly `read_only_observer` (`writes_enabled=false`, `in_decision_path=false`).
- FUSE strictly `OFF`.
- Single seed = **screen**; confirm any promising winner with a fresh paired seed before scaling.
- Dual reporting of **equal-steps / equal-tokens** AND **wall-clock** (flagging any GPU contention).
