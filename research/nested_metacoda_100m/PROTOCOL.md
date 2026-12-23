# Nested Recurrence + BPD Meta-Coda 100M Architecture Tournament (`NMC-100M-PREREG-01`)

**Status:** `PREREGISTERED_PRE_CONFIRMATION` (sealed confirmation cohort `nmc_confirm_sealed [64001..64128]` untouched)
**Prior Art & External References:**
- **HRM-Text** ([arXiv:2605.20613](https://arxiv.org/abs/2605.20613)): multi-timescale fast/slow alternating recurrence.
- **Hierarchical vs. Flat Iteration in Shared-Weight Transformers** ([arXiv:2604.14442](https://arxiv.org/abs/2604.14442)): controlled comparison of hierarchical vs flat shared-weight loops.
- **Beyond the Training Horizon: Mechanisms and Limits of Length Generalization in Looped Transformers** ([arXiv:2609.33144](https://arxiv.org/abs/2609.33144)): finite-state composition, knowledge-graph traversal, polynomial iteration, computational status directions, and beyond-horizon depth/length generalization limits.

**Novelty Targeted:** Coupling hierarchical nested recurrence with an **explicitly observable, BPD-supervised meta-coda (`M₁`)** at each outer-loop boundary — tested under a fixed outer-loop update (no adaptive routing in this first controlled comparison) so that **nested ordering** and **BPD meta-coda supervision** are isolated as two separate falsifiable hypotheses.

---

## 1. Exact LSA Candidate & 7-Arm Tournament Design

All 7 arms share **exact 14 unique physical Transformer blocks (`0..13`), 24 logical visits, tied embeddings, and identical per-seed initialization tensors `θ₀(s)`**:

| # | Arm | LSA Word | Physical Visit Order (len 24) | Supervision Regime | Hypothesis Role |
|---|---|---|---|---|---|
| 1 | `direct` | `P₁(A₅B₅)²Y₂D₁` | `[0, 1..10, 1..10, 11, 12, 13]` | Ordinary CE (`λ_aux = 0`) | Aleph/BabyGoblin reference |
| 2 | `a2` | `P₁A₅²B₅²Y₂D₁` | `[0, 1..5, 1..5, 6..10, 6..10, 11, 12, 13]` | Ordinary CE (`λ_aux = 0`) | Grouped-loop reference |
| 3 | `flat_matched` | `P₁ A₂⁴ B₃² M₁² C₇` | `[0, (1,2)×4, (3,4,5)×2, 6, 6, 7..13]` | Ordinary CE (`λ_aux = 0`) | **Exact parameter-ownership & visit-count flat control** |
| 4 | `nested_ce` | `P₁((A₂)² B₃ M₁)² C₇` | `[0, (1,2,1,2,3,4,5,6)×2, 7..13]` | Ordinary CE (`λ_aux = 0`) | **Isolates H1 (nested ordering vs flat/Direct/A2)** |
| 5 | `nested_generic_aux` | `P₁((A₂)² B₃ M₁)² C₇` | `[0, (1,2,1,2,3,4,5,6)×2, 7..13]` | Generic uniform stage LM CE (`λ_aux = 0.10`) | **Qualifies BPD against generic deep supervision** |
| 6 | `nested_bpd_metacoda` | `P₁((A₂)² B₃ M₁)² C₇` | `[0, (1,2,1,2,3,4,5,6)×2, 7..13]` | BPD visit credit + explicit observable `M₁` (`λ_aux = 0.10`) | **Isolates H2 (BPD meta-coda interface)** |
| 7 | `nested_shuffled_credit` | `P₁((A₂)² B₃ M₁)² C₇` | `[0, (1,2,1,2,3,4,5,6)×2, 7..13]` | Wrong-visit / shuffled-credit control (`λ_aux = 0.10`) | **Exact equal-aux-budget / marginal-matched sham control** |

### Block Ownership & Visit-Count Invariant (`flat_matched` vs `nested_*`)
- `P₁` = block `0` (`1` visit) — prelude
- `A₂` = blocks `{1, 2}` (`4` visits each = `8` visits) — fast inner loop
- `B₃` = blocks `{3, 4, 5}` (`2` visits each = `6` visits) — slow integrator
- `M₁` = block `6` (`2` visits = `2` visits) — meta-coda at each outer-loop boundary (`visits 8, 16` in nested; `visits 15, 16` in flat)
- `C₇` = blocks `{7..13}` (`1` visit each = `7` visits) — output coda
- Total: `1 + 2 + 3 + 1 + 7 = 14` unique physical blocks; `1 + 8 + 6 + 2 + 7 = 24` logical visits.
- Under every depth shift `(k_outer, k_inner)`, `flat_matched` (`P₁ A₂^(k_out·k_in) B₃^(k_out) M₁^(k_out) C₇`) preserves identical per-block visit counts to `nested` (`P₁((A₂)^(k_in) B₃ M₁)^(k_out) C₇`).

### Explicit Observable `M₁` Meta-Coda Interface (Zero Extra Backbone Parameters)
At each outer-loop boundary visit `c ∈ {1..k_outer}` of `M₁` (block `6`), the first `K = 6` coordinates of `RMSNorm(h_{M_c})` carry an explicitly observable summary directly in the residual stream (fixed outer-loop update, no adaptive routing, no auxiliary heads at inference):
1. `progress_nll`: normalized cycle NLL drop `(ce_entry - ce_Mc) / 4`
2. `remaining_gap`: normalized NLL gap remaining to `C₇`
3. `uncertainty_entropy`: normalized final predictive entropy `H(p_final) / log(V)`
4. `error_prob_logit`: calibrated logit predicting final-layer top-1 error (yields direct `ECE`, `Brier`, `AUROC`)
5. `inner_convergence`: fast inner-loop `A₂` state convergence `1 - cos(h_{A_last}, h_{A_prev})`
6. `bpd_credit_alignment`: fast-to-slow BPD update alignment `cos(Δh_A, Δh_B)`

### Scale Presets (Exact Parameter Parity Across Arms)
- `100m_param`: `d=640, m=2048, 10 heads / 2 kv, head_dim=64, SmolLM2 vocab 49,152` → **`100,829,440` unique parameters** (fast 100M-param tournament on `10M` or `100M` tokens).
- `1b_aleph`: `d=2048, m=8960, 16 heads / 4 kv, head_dim=128, SmolLM2 vocab 49,152` → **`1,018,226,688` unique parameters** (uniform 14-block Aleph 1B geometry so all 7 arms own identical block dimensions).
- `tiny_smoke`: `d=64, m=160, 4 heads / 2 kv, byte-256 vocab` (CPU verification & CI parity).

---

## 2. Strictly Matched Controls & Experimental Hygiene

1. **Identical Initialization Pairs:** Every seed `s` builds one canonical FP32 parameter dictionary `θ₀(s)` (`shared_init_sha256`), loaded identically into all 7 arms. Step-0 forward logits across all 4 nested arms are asserted bitwise identical (`max_diff == 0.0`).
2. **Identical Tokenizer, Corpus Order, Compute, & SFT Exposure:** Pinned SmolLM2 tokenizer (`9ca9acddb6525a19...`), identical ordered batch sequence (`corpus_sha256`), identical SFT batch order (`sft_sha256`, strictly drawn from `nmc_fit_atlas [61001..61096]` at in-horizon lengths `L ∈ {2, 3}`), identical AdamW hyperparameters and cosine schedule.
3. **Equal Auxiliary-Loss Budget:** `nested_generic_aux`, `nested_bpd_metacoda`, and `nested_shuffled_credit` all use `λ_aux = 0.10`. `nested_shuffled_credit` uses the exact same `α_obs = 0.50`, `meta_obs_gain = 2.0`, loss functional, weight multiset (anti-aligned wrong-visit permutation), and per-channel target marginal distribution (cycle-swapped + deterministically rolled across supervised positions).
4. **Exact Wall-Time & Contention Logging:** Monotonic pretrain, SFT, and eval wall seconds, tokens/sec, peak VRAM, active FLOPs, and NVML GPU contention flags recorded per cell. Contended wall times are flagged and excluded from speed claims.
5. **Read-Only Floodgates Observer:** `sketch_dim=64, seed=20261208`, strictly `writes_enabled=false`, `in_decision_path=false`.

---

## 3. Six Separately Scored Evaluation Axes (No Composite Score)

1. **Developmental Reasoning:** `BLiMP` grammatical + `EWoK` semantic minimal pairs, plus 2-action counterfactual `dev_gb` triples (`clean ∧ flip ∧ noop` → `strict_triple_acc`).
2. **Counterfactual State Tracking (arXiv:2609.33144):** Four non-shortcut families (`fsm_s3` non-abelian `S₃` group, `kg_traversal` multi-hop graph, `poly_iter` affine iteration mod 7, `belief_swap` entity-box binding swap), each scored as strict `(clean, counterfactual flip, matched no-op)` triples split by **`in_horizon`** (`L ∈ {2, 3}`) vs **`beyond_horizon`** (`L ∈ {4, 5, 6}`).
3. **Held-Out Answer Likelihood & Pretrain Retention:** Exact UTF-8 `nats/B` and answer-only NLL pre-SFT and post-SFT.
4. **Post-SFT Improvement & Retention Delta:** Paired `Δ_SFT = post - pre` on every axis alongside retention drift `Δ_ret = nats/B_post - nats/B_pre`.
5. **Depth-Shift Checks:** Exact frozen weights evaluated across outer-loop sweeps `k_out ∈ {1, 2, 3, 4}` and inner-loop sweeps `k_in ∈ {1, 2, 3}` on both held-out `nats/B` and beyond-horizon state tracking.
6. **Observable `M₁` Meta-Coda Calibration:** Direct readout of `m_c[0..5]` (progress `r`/MAE, entropy `r`/MAE, final error `AUROC`/`Brier`/`ECE`).

---

## 4. Disjoint Cohort Namespace & Predeclared EvalMath Effect Sizes

| Split | Seed Range | Independent Roots | Role |
|---|---|---:|---|
| `nmc_smoke` | `[60901, 60908]` | `8` | Discarded engineering verification only |
| `nmc_fit_atlas` | `[61001, 61096]` | `96` | SFT training (in-horizon only) + BPD atlas fitting ONLY |
| `nmc_dev_pilot` | `[62001, 62096]` | `96` | EvalMath preflight power + 95%/95% sham calibration (`96 ≥ 93`, avoids sample-max trap) |
| `nmc_confirm_sealed` | `[64001, 64128]` | `128` | **SEALED** — opened ONCE only after EvalMath `preflight.py --report --strict` passes |

### Predeclared Minimum Meaningful Effect Sizes (`planned_comparisons = 8`, Holm-Bonferroni `α = 0.05`)

| Contrast ID | Hypothesis | Candidate vs Baseline | Metric | Min Meaningful Floor | Target |
|---|---|---|---|---:|---:|
| `H1_nested_ce_vs_flat_matched_state_tracking` | H1 | `nested_ce` vs `flat_matched` | State-tracking strict triple acc | `+4.0 pp` (`0.04`) | `+8.0 pp` |
| `H1_nested_ce_vs_direct_state_tracking` | H1 | `nested_ce` vs `direct` | State-tracking strict triple acc | `+4.0 pp` (`0.04`) | `+8.0 pp` |
| `H1_nested_ce_vs_a2_state_tracking` | H1 | `nested_ce` vs `a2` | State-tracking strict triple acc | `+4.0 pp` (`0.04`) | `+8.0 pp` |
| `H1_nested_ce_vs_flat_matched_dev_reasoning` | H1 | `nested_ce` vs `flat_matched` | Dev-GB strict triple acc | `+3.0 pp` (`0.03`) | `+7.0 pp` |
| `H2_bpd_metacoda_vs_nested_ce_state_tracking` | H2 | `nested_bpd_metacoda` vs `nested_ce` | State-tracking strict triple acc | `+4.0 pp` (`0.04`) | `+8.0 pp` |
| `H2_bpd_metacoda_vs_generic_aux_state_tracking` | H2 | `nested_bpd_metacoda` vs `nested_generic_aux` | State-tracking strict triple acc | `+3.0 pp` (`0.03`) | `+7.0 pp` |
| `H2_bpd_metacoda_vs_shuffled_credit_state_tracking` | H2 | `nested_bpd_metacoda` vs `nested_shuffled_credit` | State-tracking strict triple acc | `+3.0 pp` (`0.03`) | `+7.0 pp` |
| `H2_bpd_metacoda_vs_shuffled_credit_post_sft_gain` | H2 | `nested_bpd_metacoda` vs `nested_shuffled_credit` | Post-SFT strict triple gain | `+3.0 pp` (`0.03`) | `+7.0 pp` |

Secondary practical-tie floors: `BLiMP ≥ 2.0 pp`, `EWoK ≥ 3.0 pp`, held-out likelihood/retention `≥ 0.02 nats/B`, depth-shift extrapolation (`k=3 − k=2`) `≥ 3.0 pp`, `M₁` error `AUROC ≥ +5.0 pp` / `Brier ≤ −0.03`. Confirmation requires `≥ 4` paired initialization seeds and EvalMath `confirm.py --strict` on the untouched `128`-root sealed cohort.

---

## 5. Reproduction Commands

### Local CPU Verification & Unit Tests (`0` GPU)
```powershell
pytest research/nested_metacoda_100m/test_tournament.py -v
```

### Paired GPU 100M-Param × 10M-Token Rapid Screen (via `vramorama`)
```powershell
vramorama run --vram 12000M --owner nmc-100m-screen --max-commit 92 --guard-power 60 --restart 3 -- `
  python -u research/nested_metacoda_100m/run_tournament.py `
    --mode zip10m `
    --preset 100m_param `
    --seeds 20261223,20261224 `
    --tokenizer-path <path_to_smollm2_tokenizer.json> `
    --zip10m-path <path_to_Aleph-10M-replacement-v2.zip> `
    --eval-split nmc_dev_pilot --eval-roots 96 `
    --sft-roots 96 --sft-epochs 2 --batch-size 2 --seq-len 2048 --grad-ckpt `
    --out-dir <out_dir>
```
