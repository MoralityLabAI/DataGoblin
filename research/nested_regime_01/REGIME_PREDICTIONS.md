# `NESTED-REGIME-01` — Pre-Registered Conditional Regime Predictions

- **Preregistration SHA-256:** `2ee0a4f40ebfbae5828e298502d62feb09ecd25c16e094d2ce07a95fb46aad5f`
- **Cached Evidence Replay SHA-256:** `50710008cf288508e204445a3a6c2d58d4faa86451d48b2de487001939568391`
- **Frozen UTC:** `2026-12-27T15:43:09Z` (emitted strictly **before** generating or running any new benchmark)
- **Compute Envelope:** CPU-only (`0 MiB` GPU VRAM, `torch.cuda.is_initialized() == False`, `nanbeige43_gpu_launched = false`, `$0.00` paid compute)
- **Fresh Disjoint Seed Band:** `[1300001..1309999]` (train `[1300001..1305999]`, fresh v2 dev regime map `[1306801..1307999]`, unopened sealed confirm reserve `[1308001..1309999]`; zero overlap with all historical reserves)

## 1. Replayed Pinned Prior Evidence (Reframed as Conditional Regime Boundary)

| Pinned Source | Key Replayed Finding | Conditional Regime Diagnosis |
| :--- | :--- | :--- |
| `100M SFT v2 @ 67e7c6c2` + `HOLD @ d009c998` | `40%` replay cut LM forgetting `4.3x–11.3x` (`+0.056..+0.058`); yet `dev_decision_v2` FC/strict ranked `a2` (`56.6%`/`27.1%`) > `flat_matched` (`49.5%`/`26.0%`) > `nested_ce` (`48.6%`/`21.9%`) > `nested_bpd_metacoda` (`42.5%`/`18.2%`); `0/17` EvalMath preflights passed | Shows failure of **intermediate next-token CE aux** and **shallow non-coupled decision tasks**, NOT an architecture verdict against nested recurrence under verified transition supervision |
| `EBR-REPRO-01 (#381) @ f7cb8dfa` | Exact solver global MAM-02 frontier (`100.0%`, `0.57 ms/quad`); `recurrent_transformer` (`4.28%`) beat `ebr_native` (`0.00%`) at matched `1.43e16` FLOPs, yet suffered `95.72%` false consistency (`95.72%` wrong given stationary); `5/5` preflights blocked | Confirms **premature convergence to locally consistent decoys** without verified intermediate transitions; highlights necessity of non-compensatory MAM-02 evaluation |
| `EBR-TOY-02 @ f2b0c27c` | Recurrent CE (`65.1%`) > Feedforward (`34.9%`) > Native EBR (`26.6%`, `76.7%` false stationary attractors); exact `+local_deficit` boosted observer AUROC to `0.9179` (`+0.0781` `1-Brier`) | Direct mechanistic motivation for supervising **externally verified local & global state transitions** rather than internal energy or next-token CE |
| `EvalMath MAM-02 @ dc5a0d28` | Exact rational witness verified (`True`); vendored `evalmath_preflight.py` SHA-256 `5cf20e37bafba5e1...` | Enforces non-compensatory 3D `(Utility, Assurance, -Cost)` paired finite-sample frontier and calibrated sham bounds |

## 2. Pre-Registered 3D Regime Grid Predictions (`18` Cells: `L × G × N`)

| Cell | `L` | `G` | `N` | Pre-Registered Regime Class | `nested_tsup` vs `flat_tsup` | `nested_tsup` vs `nested_ce` | `nested_ce` vs `flat_ce` | `output_only` Viable? |
| :--- | :---: | :---: | :---: | :--- | :--- | :--- | :--- | :---: |
| `L1_G0_Nlow` | `1` | `0` | `low` | `NULL_OR_NEGATIVE_NO_GLOBAL_REVISION` | `null_or_flat_parity` | `small_or_null` | `null_or_negative` | `True` |
| `L1_G0_Nhigh` | `1` | `0` | `high` | `NULL_OR_NEGATIVE_NO_GLOBAL_REVISION` | `null_or_flat_parity` | `small_or_null` | `null_or_negative` | `False` |
| `L1_G1_Nlow` | `1` | `1` | `low` | `TRANSITION_BOUNDARY_SHALLOW_LOCAL` | `small_or_null` | `positive_supervision_gain` | `null_or_negative` | `False` |
| `L1_G1_Nhigh` | `1` | `1` | `high` | `TRANSITION_BOUNDARY_SHALLOW_LOCAL` | `small_or_null` | `positive_supervision_gain` | `null_or_negative` | `False` |
| `L1_G2_Nlow` | `1` | `2` | `low` | `MODERATE_POSITIVE_OUTER_REVISION` | `small_positive_or_parity_amplified_by_high_N` | `large_positive_supervision_gain` | `null_or_negative` | `False` |
| `L1_G2_Nhigh` | `1` | `2` | `high` | `MODERATE_POSITIVE_OUTER_REVISION` | `small_positive_or_parity_amplified_by_high_N` | `large_positive_supervision_gain` | `null_or_negative` | `False` |
| `L2_G0_Nlow` | `2` | `0` | `low` | `NULL_OR_NEGATIVE_NO_GLOBAL_REVISION` | `null_or_flat_parity` | `small_or_null` | `null_or_negative` | `False` |
| `L2_G0_Nhigh` | `2` | `0` | `high` | `NULL_OR_NEGATIVE_NO_GLOBAL_REVISION` | `null_or_flat_parity` | `small_or_null` | `null_or_negative` | `False` |
| `L2_G1_Nlow` | `2` | `1` | `low` | `MODERATE_POSITIVE_COMPOSITIONAL` | `nested_transition_sup_beats_flat_transition_sup` | `large_positive_supervision_gain` | `null_or_negative` | `False` |
| `L2_G1_Nhigh` | `2` | `1` | `high` | `MODERATE_POSITIVE_COMPOSITIONAL` | `nested_transition_sup_beats_flat_transition_sup` | `large_positive_supervision_gain` | `null_or_negative` | `False` |
| `L2_G2_Nlow` | `2` | `2` | `low` | `POSITIVE_COMPOSITIONAL_NESTING` | `nested_transition_sup_beats_flat_transition_sup` | `large_positive_supervision_gain` | `null_or_negative` | `False` |
| `L2_G2_Nhigh` | `2` | `2` | `high` | `POSITIVE_COMPOSITIONAL_NESTING` | `nested_transition_sup_beats_flat_transition_sup` | `large_positive_supervision_gain` | `null_or_negative` | `False` |
| `L3_G0_Nlow` | `3` | `0` | `low` | `NULL_OR_NEGATIVE_NO_GLOBAL_REVISION` | `null_or_flat_parity` | `small_or_null` | `null_or_negative` | `False` |
| `L3_G0_Nhigh` | `3` | `0` | `high` | `NULL_OR_NEGATIVE_NO_GLOBAL_REVISION` | `null_or_flat_parity` | `small_or_null` | `null_or_negative` | `False` |
| `L3_G1_Nlow` | `3` | `1` | `low` | `MODERATE_POSITIVE_COMPOSITIONAL` | `nested_transition_sup_beats_flat_transition_sup` | `large_positive_supervision_gain` | `null_or_negative` | `False` |
| `L3_G1_Nhigh` | `3` | `1` | `high` | `POSITIVE_COMPOSITIONAL_NESTING` | `nested_transition_sup_beats_flat_transition_sup` | `large_positive_supervision_gain` | `null_or_negative` | `False` |
| `L3_G2_Nlow` | `3` | `2` | `low` | `STRONG_POSITIVE_DEEP_COMPOSITIONAL` | `nested_transition_sup_beats_flat_transition_sup` | `large_positive_supervision_gain` | `null_or_negative` | `False` |
| `L3_G2_Nhigh` | `3` | `2` | `high` | `STRONG_POSITIVE_DEEP_COMPOSITIONAL` | `nested_transition_sup_beats_flat_transition_sup` | `large_positive_supervision_gain` | `null_or_negative` | `False` |

## 3. Pre-Registered Primary Hypotheses & Falsification Criteria

- **`H1_CONDITIONAL_NESTING_UNDER_VERIFIED_TRANSITIONS`**: Strictly positive quad_exact_acc and global_revision_resolution_rate lift, strongest at (L=3, G=2, N=high).
- **`H2_VERIFIED_TRANSITION_VS_ORDINARY_CE`**: Large positive lift in quad_exact_acc and counterfactual_flip_acc, plus large drop in premature_convergence.
- **`H3_PLACEBO_SHUFFLED_TRANSITION_CONTROL`**: Large positive lift; shuffled transitions at equal aux budget do not rescue nested_ce.
- **`H4_NEGATIVE_REGION_NO_GLOBAL_REVISION`**: Null or negative region: nesting offers no meaningful advantage when G=0; output_only_baseline stays competitive at L=1, G=0, N=low.
- **`H5_NEGATIVE_REGION_ORDINARY_CE_REPRODUCES_100M_AND_EBR`**: Null or negative region: ordinary terminal CE alone fails to unlock nesting and exhibits high premature convergence on G >= 1.
- **`H6_MAM02_3D_FRONTIER`**: exact_solver certified-dominates globally; on the neural-only frontier, nested_transition_sup dominates nested_ce, flat_ce, and nested_shuffled_transition in compositional cells while output_only_baseline remains nondominated on -cost.
