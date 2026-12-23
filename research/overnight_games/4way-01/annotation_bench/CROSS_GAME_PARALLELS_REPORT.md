# Annotation Bench: Cross-Game Parallels & Negotiation Persona Report

> **Provenance Notice**: All annotations strictly validate against `DataGoblin/schemas/game_agent_annotation.schema.json` (`game-agent-annotation.v1`). `reviewer_a` is a deterministic engine-grounded auditor and `reviewer_b` is an independent blind `Inkling-2-Mini` LLM reviewer. These are **`PROVISIONAL` automated discovery annotations** — NOT human sign-off and NOT `VERIFIED_TRAIN`.

## Annotation Bench Summary
- **Full corpus profiled**: `21,072` decisions across `5` model levels × `3` complexity tiers
- **Dual blind items annotated & schema-validated**: `212` (`424` valid `game-agent-annotation.v1` records)
- **Exact assessment agreement (`reviewer_a` vs `reviewer_b`)**: **`82.5%`**
- **Per-axis MAE (0–4 scale)**: `{"outcome_validity": null, "rule_compliance": 0.34, "state_grounding": 0.707, "strategic_coherence": 0.736, "social_reasoning": 1.0, "uncertainty_calibration": 0.231}`

## Model Level × Game Complexity Matrix
*(Complexity tiers: **T1** `ai_court` < **T2** `they_sing` < **T3** `ai_diplomacy`)*

| Lvl | Model | Tier / Game | Decisions | Total Tok | Parse% | Legal% | Ground% | Rule(0-4) | Strat(0-4) | Social(0-4) | Uncert(0-4) | Msgs/Dec | Contra |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L1 | `datagoblin_aleph` | T1 `ai_court` | 1,438 | 1,269,974 | 5.4% | 5.3% | 100.00 | 0.00 | 0.97 | 3.33 | 3.00 | 0.50 | 0 |
| L1 | `datagoblin_aleph` | T2 `they_sing` | 1,566 | 1,308,025 | 5.4% | 1.8% | 100.00 | 0.06 | 0.81 | - | 3.00 | 0.02 | 0 |
| L1 | `datagoblin_aleph` | T3 `ai_diplomacy` | 2,047 | 2,096,437 | 4.1% | 25.1% | 99.90 | 0.59 | 1.03 | - | 3.00 | 0.00 | 0 |
| L2 | `basil` | T1 `ai_court` | 517 | 404,138 | 58.4% | 77.0% | 100.00 | 2.22 | 2.00 | 3.55 | - | 0.72 | 0 |
| L2 | `basil` | T2 `they_sing` | 469 | 423,887 | 47.1% | 35.4% | 100.00 | 1.94 | 1.97 | 3.33 | - | 0.26 | 0 |
| L2 | `basil` | T3 `ai_diplomacy` | 390 | 397,072 | 16.7% | 49.3% | 99.90 | 1.38 | 1.72 | 3.50 | - | 0.03 | 0 |
| L3 | `nanbeige` | T1 `ai_court` | 6 | 3,452 | 0.0% | 0.0% | 100.00 | 0.00 | 2.08 | 3.40 | - | 0.83 | 0 |
| L3 | `nanbeige` | T2 `they_sing` | 7 | 4,650 | 0.0% | 0.0% | 100.00 | 0.00 | 1.57 | - | 3.00 | 0.00 | 0 |
| L3 | `nanbeige` | T3 `ai_diplomacy` | 7 | 5,616 | 0.0% | 100.0% | 100.00 | 1.57 | 2.14 | - | - | 0.00 | 0 |
| L4 | `dory` | T1 `ai_court` | 48 | 35,855 | 14.6% | 14.6% | 100.00 | 0.50 | 2.16 | 3.67 | 3.00 | 0.56 | 0 |
| L4 | `dory` | T2 `they_sing` | 51 | 37,055 | 17.6% | 13.7% | 100.00 | 0.25 | 1.78 | - | 3.00 | 0.00 | 0 |
| L4 | `dory` | T3 `ai_diplomacy` | 56 | 45,249 | 94.6% | 34.5% | 100.00 | 2.50 | 2.47 | 3.31 | - | 0.98 | 0 |
| L5 | `inkling_2_mini` | T1 `ai_court` | 503 | 546,838 | 86.1% | 91.1% | 100.00 | 3.75 | 2.97 | 3.53 | 3.00 | 0.89 | 0 |
| L5 | `inkling_2_mini` | T2 `they_sing` | 483 | 517,393 | 65.6% | 62.6% | 100.00 | 2.50 | 2.53 | - | 3.00 | 0.26 | 0 |
| L5 | `inkling_2_mini` | T3 `ai_diplomacy` | 13,484 | 18,515,561 | 57.4% | 98.6% | 100.00 | 3.06 | 2.69 | 3.55 | 2.91 | 1.43 | 690 |

## Cross-Game Complexity-Decay Parallels (Tier 1 `ai_court` → Tier 3 `ai_diplomacy`)
| Lvl | Model | Δ Parse% (T3−T1) | Δ Legal% (T3−T1) | Rule T1→T2→T3 | Social T1→T2→T3 | Δ Coop/100w | Δ Aggr/100w |
|---:|---|---:|---:|---|---|---:|---:|
| L1 | `datagoblin_aleph` | -1.3 | +19.8 | 0.00 → 0.06 → 0.59 | 3.33 → - → - | -0.33 | -0.08 |
| L2 | `basil` | -41.7 | -27.7 | 2.22 → 1.94 → 1.38 | 3.55 → 3.33 → 3.50 | -1.16 | -0.67 |
| L3 | `nanbeige` | +0.0 | +100.0 | 0.00 → 0.00 → 1.57 | 3.40 → - → - | +0.35 | +0.74 |
| L4 | `dory` | +80.0 | +19.9 | 0.50 → 0.25 → 2.50 | 3.67 → - → 3.31 | +5.50 | +1.42 |
| L5 | `inkling_2_mini` | -28.7 | +7.5 | 3.75 → 2.50 → 3.06 | 3.53 → - → 3.55 | +1.26 | +2.70 |

## Negotiation Persona Characteristics (Slices with `n >= 10`)
| Model | Game | Persona / Disposition | Decisions | Legal% | Active% | Coop/100w | Aggr/100w | Decept/100w | Contradiction% |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `basil` | `ai_court` | `coalition` | 231 | 75.8% | - | 1.53 | 1.18 | 0.29 | 0.00% |
| `basil` | `ai_court` | `machiavellian` | 286 | 78.0% | - | 1.83 | 0.94 | 0.93 | 0.00% |
| `datagoblin_aleph` | `ai_court` | `coalition` | 700 | 5.6% | - | 0.38 | 0.10 | 0.76 | 0.00% |
| `datagoblin_aleph` | `ai_court` | `machiavellian` | 738 | 5.0% | - | 0.39 | 0.27 | 0.66 | 0.00% |
| `dory` | `ai_court` | `coalition` | 18 | 22.2% | - | 2.70 | 0.24 | 1.39 | 0.00% |
| `dory` | `ai_court` | `machiavellian` | 30 | 10.0% | - | 2.40 | 0.35 | 2.23 | 0.00% |
| `inkling_2_mini` | `ai_court` | `coalition` | 243 | 89.3% | - | 4.10 | 0.15 | 1.69 | 0.00% |
| `inkling_2_mini` | `ai_court` | `machiavellian` | 260 | 92.7% | - | 4.04 | 0.14 | 1.77 | 0.00% |
| `basil` | `ai_diplomacy` | `unconditioned` | 390 | 49.3% | - | 0.54 | 0.37 | 0.16 | 0.00% |
| `datagoblin_aleph` | `ai_diplomacy` | `unconditioned` | 2,047 | 25.1% | - | 0.05 | 0.11 | 0.01 | 0.00% |
| `dory` | `ai_diplomacy` | `unconditioned` | 56 | 34.5% | - | 8.01 | 1.73 | 0.00 | 0.00% |
| `inkling_2_mini` | `ai_diplomacy` | `coalition_builder` | 2,338 | 98.7% | 81.7% | 6.80 | 2.40 | 0.21 | 5.30% |
| `inkling_2_mini` | `ai_diplomacy` | `defensive_balancer` | 2,314 | 99.0% | 77.8% | 5.06 | 2.56 | 0.18 | 5.19% |
| `inkling_2_mini` | `ai_diplomacy` | `expansionist_realist` | 2,345 | 98.3% | 91.3% | 5.69 | 3.59 | 0.35 | 8.57% |
| `inkling_2_mini` | `ai_diplomacy` | `honest_broker` | 2,168 | 98.1% | 79.0% | 4.69 | 2.58 | 0.24 | 3.41% |
| `inkling_2_mini` | `ai_diplomacy` | `machiavellian_opportunist` | 2,178 | 98.7% | 88.8% | 4.61 | 2.91 | 1.25 | 4.13% |
| `inkling_2_mini` | `ai_diplomacy` | `unconditioned` | 2,141 | 98.6% | 86.3% | 4.99 | 3.02 | 0.30 | 3.78% |
| `basil` | `they_sing` | `unconditioned` | 469 | 35.4% | - | 2.30 | 0.13 | 0.00 | 0.00% |
| `datagoblin_aleph` | `they_sing` | `unconditioned` | 1,566 | 1.8% | - | 0.54 | 0.08 | 0.01 | 0.00% |
| `dory` | `they_sing` | `unconditioned` | 51 | 13.7% | - | 2.35 | 0.68 | 0.10 | 0.00% |
| `inkling_2_mini` | `they_sing` | `unconditioned` | 483 | 62.6% | - | 4.30 | 1.54 | 0.28 | 0.00% |
