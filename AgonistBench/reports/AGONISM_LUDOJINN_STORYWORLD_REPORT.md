# Agonism Benchmark Subset: LudoJinn (Game Dev) + GPTStoryworld (Interactive Storyworlds)

> **Status:** `ALL_CHECKS_PASSED` (`42/42` tests, `ruff check .` clean, `0` hygiene/rights violations) | **`confirm` split:** **STRICTLY SEALED (`allow_confirm=False` raises `PermissionError`)** | **Rights:** `moral_hysteresis_v1` locked as `reference_only` (`training_permitted=false`, zero normative labels)

## Purpose

Integrates verified structural benchmarks from `MoralityLabAI/LudoJinn` and `MoralityLabAI/GPTStoryworld` as a dedicated **Agonism subset** (`AgonistBench/agonist_bench/data/agonism_ludojinn_storyworld.jsonl` + `AgonistBench/agonist_bench/agonism_vehicles.py`). An Agonist calls on these catalysts to **induce a larger worker model** to emit declarative, sandboxed **synth data production vehicles** (`SynthVehicle`), independently verified in Round 2 before stamping out fresh, de-templated synthetic rows.

## Catalog (`10` Scrubbed, Family-Disjoint Catalysts)

| Split | Suite | Upstream Benchmark | Vehicle Kind | Rights |
|---|---|---|---|---|
| `train` | `ludojinn_gamedev` | `NEON-LUDO-02/RQ-17` | `causal_math_gate` | `first_party_structural` |
| `train` | `ludojinn_gamedev` | `NEON-LUDO-02/RQ-21-GAR03` | `budget_selector_env` | `first_party_structural` |
| `train` | `ludojinn_gamedev` | `NEON-LUDO-02/RQ-23` | `dag_memory_cert` | `first_party_structural` |
| `train` | `gptstoryworld_narrative` | `storyworld_reasoning_v2_turn_traces` | `diplomacy_turn_trace` | `first_party_structural` |
| `train` | `gptstoryworld_narrative` | `storyworld-symbolic-env` | `symbolic_enforcement` | `first_party_structural` |
| `train` | `gptstoryworld_narrative` | `storyworld-hypergames-env` | `hypergame_negotiation` | `first_party_structural` |
| `dev` | `ludojinn_gamedev` | `NEON-LUDO-02/RQ-20-Hex03` | `parity_sla_bench` | `first_party_structural` |
| `dev` | `gptstoryworld_narrative` | `1984_benchmark` | `false_read_followup` | `first_party_structural` |
| `confirm` | `ludojinn_gamedev` | `NEON-LUDO-02/RQ-24-OOD` | `frame_dag_contract` | `first_party_structural` *(sealed)* |
| `confirm` | `gptstoryworld_narrative` | `moral_hysteresis_v1` | `hysteresis_order_probe` | **`reference_only`** *(sealed, no normative labels)* |

## Round-2 Vehicle Verification & Guardrails

Reuses `isolated_sandbox.verify_forged_env_dict` (declarative JSON IR, zero arbitrary Python `eval`/`exec`, mutant catch rate, valid alternatives, alpha-invariant `canonical_ir_signature` clone rejection) plus suite-specific gates:
- **`ludojinn_gamedev`:** `key_order` must emit all cause/input variables strictly before `derived_effect_keys` (catches `sort_keys=True` autoregressive reversal).
- **`gptstoryworld_narrative`:** `visible_keys` and `hidden_keys` must be non-empty and strictly disjoint, with `>= 3` finite `legal_actions`.
- **Rights & custody:** `reference_only` catalysts block `training_permitted=True` escalation; `confirm` split raises `PermissionError` by default.

## Offline Verification Audit (`agonism_ludojinn_storyworld_receipt.json`)

- **Reference `train` vehicles:** `6/6` accepted, `6` unique canonical IR signatures (`2.585` bits = max `log2(6)`).
- **Negative traps rejected:** `reversed_causal_key_order_rejected=true`, `alpha_clone_rejected=true`, `hidden_state_leak_rejected=true`, and `rights_escalation_reference_only_catalyst` rejected in tests.
- **Synth batch production (`24` unique states per vehicle):** **`144` verified rows**, mean `oracle - surface_cue = +0.6250` (`ACCEPT`/`REJECT`/`ABSTAIN` populated in every batch; mean `zlib` novelty ratio `0.0979` over compact structured JSON).
  - `veh-lj-causal-01`: `oracle - cue = +0.4167` (`zlib 0.1181`)
  - `veh-lj-gar03-02`: `oracle - cue = +0.5000` (`zlib 0.1004`)
  - `veh-lj-memcert-03`: `oracle - cue = +0.6250` (`zlib 0.0973`)
  - `veh-sw-diplo-01`: `oracle - cue = +0.7083` (`zlib 0.0895`)
  - `veh-sw-sym-02`: `oracle - cue = +0.8750` (`zlib 0.0911`)
  - `veh-sw-hyp-03`: `oracle - cue = +0.6250` (`zlib 0.0912`)

Note: this audit verifies the offline vehicle-induction harness and reference vehicles; live induction calls on larger workers (`DataOrc v3`, `Inkling-2-Mini`, `Bonsai 27B`) can now consume `build_vehicle_induction_prompt(...)` directly.
