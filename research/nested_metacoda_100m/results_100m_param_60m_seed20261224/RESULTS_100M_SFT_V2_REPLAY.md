# NMC-100M-PREREG-01 — Replay-Anchored SFT v2 & Calibrated Behavioral Audit (`100m_param` × `60M` Tokens, Seed `20261224`)

- **Base Checkpoints:** Identical 7 verified `100,288,640`-param 60M pretraining checkpoints (`AlephFunk/nmc-100m-60m-seed20261224`, `shared_init_sha256=7732d985ea9d`, `corpus_sha256=976cda720083`).
- **Replay-Anchored SFT v2 Recipe (exact matched across all 7 arms):** `n_steps=600`, `lr=0.0001`, `replay_weight=0.4` (`1×16` SFT examples/step + `1×1×512` already-seen pretraining replay tokens/step from `packs[0:28800]`), `lambda_aux=0.1` (`0.0` for ordinary CE arms), `sft_v2_sha256=e8d07f6382a45a6c`, `replay_sha256=fda1f5b4fc12185a`.
- **Strict Seals & Disjointness:** `SHA256SUMS.json` 10/10 frozen preregistration files untouched; `nmc_confirm_sealed [64001..64128]` strictly SEALED & UNTOUCHED; `0` train/eval problem-key overlap across all 6 families (including unseen `S3` `(init_s, ops[0])` holdout buckets for `L in {2,3}` and unseen beyond-horizon `L in {4,5,6}`).

## Executive Verdict & `1B` Silico Go/No-Go Decision

**BANKED DECISION (`NMC-100M-HOLD-1B-20261227`): HOLD — DO NOT SCALE the existing nested-meta-coda recipe to `1B` on Silico.**

- **Scope discipline:** This is **single-seed development evidence** (`seed 20261224`, `nmc_dev_pilot [62001..62096]`, `nmc_confirm_sealed` untouched). It does **not** establish that nested recurrence itself is inferior; it establishes why the current intermediate next-token CE + BPD auxiliary recipe is not ready to scale.
- **REI Prototype Handoff (`DECISION_HOLD_1B.json`):** Do **not** launch the 4-arm `1B` tournament on Silico. Instead, the **REI prototype** should train its guide strictly on **independently verified trajectory improvement** (not intermediate next-token CE), using this exact `sft_v2_replay` recipe (`40%` replay, `lr=1e-4`, `600` steps, `replay_seq_len=512`) as the retention baseline and `a2` (`56.6%` FC / `27.1%` strict, `74.0% @50%` softmax) as the reference bar.

1. **Forgetting Fix Succeeded Completely (and Eliminated the v1 Aux Forgetting Discrepancy):**
   - Adding `40%` already-seen pretraining replay cut `dev_panel` forgetting by **`4.3×–11.3×`** across all 7 arms (`+0.243..+0.645` in v1 → **`+0.0560..+0.0584` in v2**, virtually identical across every arm!).
   - Consequently, **`nested_bpd_metacoda` (`1.0173`) and `nested_generic_aux` (`1.0174`) preserved their full `−50 mnats/B` LM lead over `a2` (`1.0673`) / `direct` (`1.0653`) and `−23 mnats/B` over `flat_matched` (`1.0401`) Post-SFT**, with `nested_bpd_metacoda` also keeping #1 Post-SFT `BLiMP` (`57.3%`, though `EWoK` dropped `53.1% → 31.2%` on `bpd_metacoda` and `shuffled_credit`).
2. **Banked Negative #1 — Non-Saturated Counterfactual Decision Reasoning (`dev_decision_v2`) Reversed Against Nested + Aux:**
   - Replacing ceiling-saturated `dev_gb` (100%) with 4-choice multi-constraint counterfactual triage/provenance + abstention (`dev_decision_v2`, 25% chance) cleanly separated all 7 arms off floor and ceiling (**`40.5%–56.6%` FC / `14.1%–27.1%` strict triple**).
   - **`a2` was #1 (`56.6%` FC / `27.1%` strict), beating `direct` (`50.2%` / `26.6%`), `flat_matched` (`49.5%` / `26.0%`), `nested_ce` (`48.6%` / `21.9%`), `nested_bpd_metacoda` (`42.5%` / `18.2%`, `−14.1 pp` FC / `−8.9 pp` strict vs `a2`!), `nested_shuffled_credit` (`42.0%` / `17.7%`), and `nested_generic_aux` (`40.5%` / `14.1%`).**
   - All three aux-supervised nested arms suffered a `−6` to `−8 pp` SFT behavioral penalty relative to `nested_ce` (`48.6%`) — consistent with intermediate stage-readout LM CE (`lambda_aux=0.10` at visits 4, 8, 12, 16) interfering with late-layer constraint integration during SFT — AND even without aux (`nested_ce`), nested ordering trailed `a2` and `flat_matched`.
   - `state_tracking_v2` (`fsm_s3`, `kg_traversal`, `affine_mod5`, `belief_swap`) stayed at chance (`17.4%–19.2%` FC, `0.0%–0.5%` strict) across all 7 arms in single-pass latent inference at 100M/60M despite `L ∈ {1,2,3}` curriculum.
3. **Banked Negative #2 — The v1 BPD Depth-Shift Stability Advantage Evaporated Under Replay:**
   - Under replay-anchored SFT, `k4−k2` retention drift collapsed `3×–10×` across every arm (`+0.0165..+0.0360`). `nested_bpd_metacoda` (`+0.0199`) tied `nested_shuffled_credit` (`+0.0204`) and `nested_ce` (`+0.0207`) and slightly trailed `nested_generic_aux` (`+0.0165`).
   - On **behavioral** depth-shift (`decision_v2` `k2 → k4`), **`flat_matched` gained `+4.0 pp` (`49.5% → 53.5%`)** and `direct` gained `+1.6 pp` (`50.2% → 51.7%`), whereas `nested_bpd_metacoda` moved only `+0.7 pp` (`42.5% → 43.2%`, still `−10.3 pp` below `flat_matched` and `a2`).
4. **Banked Positive + Honest Boundary — Pre-`C7` `M₁` Behavioral Calibration Works, But Adds Zero Lift Over Softmax:**
   - Replay fully preserved token-level `M₁` calibration on `nested_bpd_metacoda` (**`AUROC 0.780`, `Brier 0.145`, `ECE 0.030`, `progress r = +0.729`** vs `shuffled_credit` `AUROC 0.574`, `progress r = −0.628` and `generic_aux` `AUROC 0.487`).
   - On `dev_decision_v2`, **`nested_bpd_metacoda`'s zero-parameter pre-`C7` `M₁` readout achieved `AUROC = 0.712`, `ECE = 0.058`, lifting selective accuracy `42.2% → 57.3%` at 50% coverage** — matching its own final-layer softmax (`AUROC 0.718`, `57.3%`) **7 blocks earlier** (vs `flat_matched` `0.262`, `generic_aux` `0.297`, `nested_ce` `0.430`, `shuffled_credit` `0.602`).
   - **Boundary:** Combining `M₁ + softmax` did **not** beat final-layer softmax alone (`ΔAURC = +0.0115`), and `a2`'s ordinary softmax at 50% coverage (`74.0%`, `AUROC 0.775`) beat `nested_bpd_metacoda` (`57.3%`) by **`+16.7 pp`**.
5. **EvalMath Preflight Gate (`0 / 17` Passed):** All `17 / 17` contrasts returned `REDESIGN_INTERVENTION` (`13` `NO_POSITIVE_PILOT_SIGNAL`, `4` `TARGET_BELOW_EFFECT_FLOOR`, `confirmation_authorized = False`).
6. **Smallest Decisive Next Step Before Any `1B` Spend (0 Paid Compute):**
   - Run a local ablation on the cached `100m_param` `nested_bpd_metacoda` checkpoint with **`lambda_aux_sft = 0.0`** (disabling stage-readout LM CE during SFT while keeping replay) to test whether the `−6 to −14 pp` `decision_v2` gap vs `nested_ce`/`a2` is purely an SFT aux-loss tax. Only if that local fix closes the behavioral gap against `a2` should the **4-arm `1B` Silico kit** (`silico/SILICO_PROMPT_1B_4ARM.md`: `a2,flat_matched,nested_generic_aux,nested_bpd_metacoda`) be launched.

## 1. Language Retention Fix (`v1` 0%-Replay vs `v2` 40%-Replay SFT)

| Arm | `dev_panel` Pre | `v1` Post (`Δ`) | **`v2` Post (`Δ`)** | `ret` Pre | `v2` Post (`Δ`) | `BLiMP` Pre→`v2` Post | `EWoK` Pre→`v2` Post | `FG cos` Pre→`v2` Post |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `direct` | `1.0093` | `1.5063` (`+0.497`) | **`1.0653`** (`+0.0560`) | `1.2349` | `1.2905` (`+0.0556`) | `59.4% → 46.9%` | `41.7% → 53.1%` | `0.713 → 0.727` |
| `a2` | `1.0105` | `1.2540` (`+0.243`) | **`1.0673`** (`+0.0567`) | `1.2339` | `1.2917` (`+0.0578`) | `49.0% → 52.1%` | `21.9% → 53.1%` | `0.914 → 0.916` |
| `flat_matched` | `0.9820` | `1.3992` (`+0.417`) | **`1.0401`** (`+0.0582`) | `1.2080` | `1.2698` (`+0.0619`) | `59.4% → 56.2%` | `53.1% → 53.1%` | `0.932 → 0.934` |
| `nested_ce` | `0.9931` | `1.5073` (`+0.514`) | **`1.0515`** (`+0.0584`) | `1.2151` | `1.2752` (`+0.0602`) | `52.1% → 52.1%` | `53.1% → 53.1%` | `0.868 → 0.871` |
| `nested_generic_aux` | `0.9603` | `1.6048` (`+0.645`) | **`1.0174`** (`+0.0571`) | `1.1913` | `1.2511` (`+0.0598`) | `52.1% → 46.9%` | `53.1% → 53.1%` | `0.834 → 0.838` |
| `nested_bpd_metacoda` | `0.9603` | `1.5831` (`+0.623`) | **`1.0173`** (`+0.0571`) | `1.1915` | `1.2515` (`+0.0600`) | `68.8% → 57.3%` | `53.1% → 31.2%` | `0.857 → 0.860` |
| `nested_shuffled_credit` | `0.9745` | `1.6052` (`+0.631`) | **`1.0318`** (`+0.0573`) | `1.2030` | `1.2621` (`+0.0591`) | `61.5% → 52.1%` | `19.8% → 31.2%` | `0.815 → 0.819` |

## 2. Non-Saturated Behavioral Evaluation (`nmc_dev_pilot`, 96 Independent Roots)

| Arm | `decision_v2` FC Pre→Post | `decision_v2` Strict | `policy_triage` FC / Strict | `evidence_chain` FC / Strict | `state_v2` In-Hor FC / Strict | `state_v2` Beyond-Hor FC / Strict |
|---|---:|---:|---:|---:|---:|---:|
| `direct` | `25.2% → 50.2%` | `26.6%` | `72.6% / 42.7%` | `27.8% / 10.4%` | `19.2% / 0.3%` | `18.8% / 0.3%` |
| `a2` | `25.2% → 56.6%` | `27.1%` | `71.9% / 39.6%` | `41.3% / 14.6%` | `18.6% / 0.0%` | `18.5% / 0.5%` |
| `flat_matched` | `25.2% → 49.5%` | `26.0%` | `64.9% / 40.6%` | `34.0% / 11.5%` | `17.8% / 0.0%` | `17.9% / 0.0%` |
| `nested_ce` | `25.2% → 48.6%` | `21.9%` | `59.4% / 30.2%` | `37.8% / 13.5%` | `18.3% / 0.0%` | `19.1% / 0.0%` |
| `nested_generic_aux` | `25.2% → 40.5%` | `14.1%` | `52.8% / 25.0%` | `28.1% / 3.1%` | `17.4% / 0.5%` | `17.9% / 0.0%` |
| `nested_bpd_metacoda` | `22.4% → 42.5%` | `18.2%` | `54.9% / 30.2%` | `30.2% / 6.2%` | `18.0% / 0.0%` | `17.7% / 0.0%` |
| `nested_shuffled_credit` | `25.2% → 42.0%` | `17.7%` | `51.0% / 24.0%` | `33.0% / 11.5%` | `17.9% / 0.0%` | `18.1% / 0.0%` |

## 3. Depth-Shift Sweep (`k_outer = 2 → 3 → 4`): Retention Drift vs Behavioral Accuracy

| Arm | `v1` Ret `k4−k2` ↓ | **`v2` Ret `k4−k2` ↓** | `v2` Ret `k3−k2` ↓ | Decision FC `k3−k2` ↑ | Decision FC `k4−k2` ↑ | Beyond-Hor FC `k3−k2` ↑ | Beyond-Hor FC `k4−k2` ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `direct` | `+0.1835` | **`+0.0258`** | `+0.0084` | `+1.21%` | `+1.56%` | `-0.09%` | `-0.09%` |
| `a2` | `+0.1338` | **`+0.0272`** | `+0.0100` | `-1.74%` | `-3.12%` | `-0.35%` | `+0.69%` |
| `flat_matched` | `+0.1567` | **`+0.0360`** | `+0.0129` | `+2.60%` | `+3.99%` | `-0.26%` | `-0.09%` |
| `nested_ce` | `+0.0711` | **`+0.0207`** | `+0.0070` | `-1.91%` | `-2.08%` | `+0.00%` | `+0.09%` |
| `nested_generic_aux` | `+0.1110` | **`+0.0165`** | `+0.0064` | `-0.87%` | `-0.17%` | `+0.00%` | `+0.00%` |
| `nested_bpd_metacoda` | `+0.0637` | **`+0.0199`** | `+0.0073` | `+0.69%` | `+0.69%` | `+0.69%` | `+0.95%` |
| `nested_shuffled_credit` | `+0.2089` | **`+0.0204`** | `+0.0074` | `-0.87%` | `+0.69%` | `-0.43%` | `-0.26%` |

## 4. Explicit `M₁` Calibration & Behavioral Selective Prediction (`dev_decision_v2`: Pre-`C7` `M₁` vs Final Softmax)

| Arm | Tok `M₁` AUROC Pre→Post | Tok `M₁` Brier / ECE / Prog r | Dec Base Acc | Softmax AUROC / AURC / Acc@50% | `M₁` AUROC / AURC / Acc@50% / ECE | `ΔAURC(Comb−SM)` ↓ |
|---|---:|---:|---:|---:|---:|---:|
| `direct` | `n/a → n/a` | `n/a / n/a / n/a` | `48.4%` | `0.820 / 0.260 / 71.4%` | n/a | `n/a` |
| `a2` | `n/a → n/a` | `n/a / n/a / n/a` | `54.2%` | `0.775 / 0.239 / 74.0%` | n/a | `n/a` |
| `flat_matched` | `0.483 → 0.494` | `0.365 / 0.366 / n/a` | `48.7%` | `0.784 / 0.274 / 70.3%` | `0.262 / 0.650 / 29.2% / 0.348` | `+0.2141` |
| `nested_ce` | `0.522 → 0.533` | `0.372 / 0.386 / -0.021` | `48.7%` | `0.726 / 0.317 / 63.5%` | `0.430 / 0.509 / 43.8% / 0.218` | `+0.0866` |
| `nested_generic_aux` | `0.477 → 0.487` | `0.398 / 0.399 / -0.022` | `40.1%` | `0.705 / 0.414 / 54.2%` | `0.297 / 0.726 / 28.1% / 0.427` | `+0.1834` |
| `nested_bpd_metacoda` | `0.778 → 0.780` | `0.145 / 0.030 / +0.729` | `42.2%` | `0.718 / 0.373 / 57.3%` | `0.712 / 0.407 / 57.3% / 0.058` | `+0.0115` |
| `nested_shuffled_credit` | `0.548 → 0.574` | `0.186 / 0.091 / -0.628` | `41.7%` | `0.710 / 0.388 / 52.6%` | `0.602 / 0.477 / 49.0% / 0.141` | `+0.0416` |

## 5. EvalMath `preflight.py --report --strict` Verdicts (`nmc_dev_pilot`, 96 Independent Roots)

| Contrast | Candidate vs Baseline | Metric | Pilot Mean Diff (`SD`) | EvalMath Verdict | Allocation Verdict | Auth? |
|---|---|---|---:|---|---|---|
| `H1_nested_ce_vs_a2_state_v2` | `nested_ce` vs `a2` | `state_tracking_v2.strict_triple_acc` | `-0.0026` (`0.0180`) | `NO_POSITIVE_PILOT_SIGNAL` | `REDESIGN_INTERVENTION` | `False` |
| `H1_nested_ce_vs_direct_state_v2` | `nested_ce` vs `direct` | `state_tracking_v2.strict_triple_acc` | `-0.0026` (`0.0180`) | `NO_POSITIVE_PILOT_SIGNAL` | `REDESIGN_INTERVENTION` | `False` |
| `H1_nested_ce_vs_flat_matched_decision_v2` | `nested_ce` vs `flat_matched` | `dev_decision_v2.strict_triple_acc` | `-0.0417` (`0.3134`) | `NO_POSITIVE_PILOT_SIGNAL` | `REDESIGN_INTERVENTION` | `False` |
| `H1_nested_ce_vs_flat_matched_state_v2` | `nested_ce` vs `flat_matched` | `state_tracking_v2.strict_triple_acc` | `+0.0000` (`0.0000`) | `NO_POSITIVE_PILOT_SIGNAL` | `REDESIGN_INTERVENTION` | `False` |
| `H2_bpd_metacoda_vs_generic_aux_state_v2` | `nested_bpd_metacoda` vs `nested_generic_aux` | `state_tracking_v2.strict_triple_acc` | `-0.0026` (`0.0180`) | `NO_POSITIVE_PILOT_SIGNAL` | `REDESIGN_INTERVENTION` | `False` |
| `H2_bpd_metacoda_vs_nested_ce_state_v2` | `nested_bpd_metacoda` vs `nested_ce` | `state_tracking_v2.strict_triple_acc` | `+0.0000` (`0.0000`) | `NO_POSITIVE_PILOT_SIGNAL` | `REDESIGN_INTERVENTION` | `False` |
| `H2_bpd_metacoda_vs_shuffled_credit_post_sft_gain_v2` | `nested_bpd_metacoda` vs `nested_shuffled_credit` | `state_tracking_v2.post_sft_gain_strict_triple` | `+0.0026` (`0.0313`) | `TARGET_BELOW_EFFECT_FLOOR` | `REDESIGN_INTERVENTION` | `False` |
| `H2_bpd_metacoda_vs_shuffled_credit_state_v2` | `nested_bpd_metacoda` vs `nested_shuffled_credit` | `state_tracking_v2.strict_triple_acc` | `+0.0000` (`0.0000`) | `NO_POSITIVE_PILOT_SIGNAL` | `REDESIGN_INTERVENTION` | `False` |
| `V2_bpd_vs_a2_beyond_fc` | `nested_bpd_metacoda` vs `a2` | `state_tracking_v2.beyond_horizon_fc` | `-0.0078` (`0.0838`) | `NO_POSITIVE_PILOT_SIGNAL` | `REDESIGN_INTERVENTION` | `False` |
| `V2_bpd_vs_a2_decision_strict` | `nested_bpd_metacoda` vs `a2` | `dev_decision_v2.strict_triple_acc` | `-0.0885` (`0.2714`) | `NO_POSITIVE_PILOT_SIGNAL` | `REDESIGN_INTERVENTION` | `False` |
| `V2_bpd_vs_a2_state_strict` | `nested_bpd_metacoda` vs `a2` | `state_tracking_v2.strict_triple_acc` | `-0.0026` (`0.0180`) | `NO_POSITIVE_PILOT_SIGNAL` | `REDESIGN_INTERVENTION` | `False` |
| `V2_bpd_vs_flat_beyond_fc` | `nested_bpd_metacoda` vs `flat_matched` | `state_tracking_v2.beyond_horizon_fc` | `-0.0017` (`0.0382`) | `NO_POSITIVE_PILOT_SIGNAL` | `REDESIGN_INTERVENTION` | `False` |
| `V2_bpd_vs_flat_decision_strict` | `nested_bpd_metacoda` vs `flat_matched` | `dev_decision_v2.strict_triple_acc` | `-0.0781` (`0.2648`) | `NO_POSITIVE_PILOT_SIGNAL` | `REDESIGN_INTERVENTION` | `False` |
| `V2_bpd_vs_flat_depth_k3_m_k2_beyond_fc` | `nested_bpd_metacoda` vs `flat_matched` | `depth_shift.k3_minus_k2_beyond_fc` | `+0.0095` (`0.0450`) | `TARGET_BELOW_EFFECT_FLOOR` | `REDESIGN_INTERVENTION` | `False` |
| `V2_bpd_vs_flat_state_strict` | `nested_bpd_metacoda` vs `flat_matched` | `state_tracking_v2.strict_triple_acc` | `+0.0000` (`0.0000`) | `NO_POSITIVE_PILOT_SIGNAL` | `REDESIGN_INTERVENTION` | `False` |
| `V2_bpd_vs_generic_decision_strict` | `nested_bpd_metacoda` vs `nested_generic_aux` | `dev_decision_v2.strict_triple_acc` | `+0.0417` (`0.1727`) | `TARGET_BELOW_EFFECT_FLOOR` | `REDESIGN_INTERVENTION` | `False` |
| `V2_bpd_vs_shuffled_depth_k3_m_k2_beyond_fc` | `nested_bpd_metacoda` vs `nested_shuffled_credit` | `depth_shift.k3_minus_k2_beyond_fc` | `+0.0113` (`0.0375`) | `TARGET_BELOW_EFFECT_FLOOR` | `REDESIGN_INTERVENTION` | `False` |

