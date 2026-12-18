# Post-training research

The [paper index](../../papers/posttraining/README.md) records source versions and the experiments each claim requires. The [gyms](gyms/README.md) exercise objective semantics and evaluation controls before checkpoint experiments.

## Active work

| Study | Runnable work | Current scope |
| --- | --- | --- |
| [DG-DR-01: Dissociated Reasoning](gyms/dissociated_reasoning/README.md) | Four loss variants, trace scoring, A/B swaps, intervention controls, a two-token learned policy, deterministic replay | Offline engineering and reduced surrogate; external model replication pending |
| [DG-GP-01: Goblin Persona SFT](gyms/goblin_persona/README.md) | Dual-register Goblin constitution, 7-lane SFT/DPO corpus builder, GoblinBench v1+v2+epistemic-tax gate, 6 behavioral controls, 4-curriculum surrogate, two-stage LoRA trainer, loopback NPU evaluator | Offline gym & datasets certified; live XDNA2 NPU pre-SFT baseline recorded; LoRA adapter training ready via `vramorama` |

Public fixture seeds support development and replay. Confirmatory evaluations need fresh tasks held by the evaluation steward. Keep model checkpoints and generated runs in their configured external or ignored locations.
