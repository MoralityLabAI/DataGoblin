# PROTOCOL — VOLTRON-NATIVE-01 (Stages D, G, H: Goblin-Ensemble-01, CausalMemory Integration & Distillation)

- **Repository / Branch**: `MoralityLabAI/DataGoblin` (`research/voltron-native-01-20261207`)
- **Models**:
  - DataGoblin intermediate checkpoint recovered from `AlephFunk/aleph-10b-stage-100m-checkpoints` (`runs/stage_neon3110m_tpu_v5e1/shard_15/group_8751_aea36bde788b`, `step=8751`, `2,293,466,112` positions) wrapped in `NativeAlephModel`.
  - Voltron 1.2 Mini (`Akahsizrr/voltron-1.2-mini@431f1a60399517f28948114cc4e4655f73cda537`).

## Stage D: GOBLIN-ENSEMBLE-01 Native Run
- Split 40 deterministic tasks (`stage_b_roster.py`) strictly into 20 `dev` roots (odd/even per domain) and 20 held-out `eval` roots.
- Preserve native prompt framing: plain-text/completion framing for SmolLM2-tokenized base DataGoblin vs LFM3 ChatML template for Voltron.
- Execute sequential model residency with explicit load/offload timing and measure all 10 arms (`A..J`):
  - `A`: DataGoblin alone (`r=2`). `B`: Voltron alone. `C`: Both + exact verifier. `D`: Goblin selectively queries Voltron (uncertainty heuristic). `E`: Voltron critiques Goblin. `F`: Goblin repairs Voltron. `G`: Extra Goblin compute (`r=4` + resample). `H`: Extra Voltron compute (`2x` samples). `I`: Lightweight logistic router trained strictly on `dev` observable features (no gold labels), frozen prior to `eval`. `J`: Explicit oracle upper bound.
- **Provisional Gate**: Held-out ensemble verified accuracy at least `+5 pp` over strongest standalone model, evaluated against matched compute arms `G`/`H`.

## Stage G: Opt-In Goblin Memory Integration (`MemoryAlephModel`)
- Wrap `CausalMemory` and `ThermoRouter` (`research/voltron_ensemble/memory.py`) with causal/packed-segment isolation, shared or loop-specific gates, incremental KV+n-gram caching, CPU-resident tables, and INT8 table quantization.
- Validate disabled-mode equivalence (`atol=0`), future-token & cross-segment causal isolation, gradient flow, serialization parity, and incremental decode parity.
- Compare `backbone_only`, `memory_augmented`, `param_matched_dense`, `compute_matched_dense`, plus `ctrl_random_retrieval` and `ctrl_address_permutation` on LM NLL, factual recall, compositional generalization, downstream reasoning, and tokens-to-solution.

## Stage H: Distillation Shard Export
- Harvest verified repairs (`A fail & E pass`, `B fail & F pass`), verified alternatives, and multi-recurrence successes strictly from `dev` roots.
- Exclude and SHA256-verify zero overlap with held-out `eval` / confirmation roots.
