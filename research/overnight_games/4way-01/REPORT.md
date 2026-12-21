# Overnight 4-Model Multi-Agent Game Rollouts Report

## Executive Totals
- **Generated rollout tokens**: `1,010,165` (goal `>= 1,000,000`: **PASS**)
- **Prompt rollout tokens**: `3,215,177`
- **Total rollout tokens (prompt + generated)**: `4,225,342`
- **Total completed episodes**: `60`
- **Total model decisions logged**: `4,713`
- **Corrupt JSONL lines**: `0`

## Per-Model Summary
| Model | Episodes | Decisions | Prompt Tokens | Generated Tokens | Total Tokens | Peak VRAM (MiB) | Max GPU Temp (C) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `datagoblin_aleph` | 48 | 3,754 | 2,559,348 | **840,896** | 3,400,244 | 2860.0 | 89.0 |
| `basil` | 10 | 784 | 546,892 | **146,329** | 693,221 | 3300.0 | 89.0 |
| `nanbeige` | 1 | 20 | 10,518 | **3,200** | 13,718 | 4758.0 | 88.0 |
| `dory` | 1 | 155 | 98,419 | **19,740** | 118,159 | 3776.0 | 87.0 |

## Per-Game Summary
| Game | Episodes | Decisions | Prompt Tokens | Generated Tokens | Total Tokens |
|---|---:|---:|---:|---:|---:|
| `ai_diplomacy` | 26 | 1,527 | 1,194,600 | **331,636** | 1,526,236 |
| `ai_court` | 13 | 1,534 | 993,069 | **323,049** | 1,316,118 |
| `they_sing` | 21 | 1,652 | 1,027,508 | **355,480** | 1,382,988 |

## Model x Game Matrix (Behavioral & Legality Metrics)
| Model | Game | Episodes (SP/vsB) | Decisions | Gen Tokens | JSON Parse | Legality / Valid | Game Highlights |
|---|---|---:|---:|---:|---:|---:|---|
| `datagoblin_aleph` | `ai_diplomacy` | 20 (15/5) | 1,231 | 275,744 | 4.3% | 24.3% | msgs=0, vsB_avgSC=2.6 |
| `datagoblin_aleph` | `ai_court` | 11 (9/2) | 1,202 | 269,248 | 5.7% | 8.2% | commit=13(H:13/B:0), vsB_win=0.0 |
| `datagoblin_aleph` | `they_sing` | 17 (14/3) | 1,321 | 295,904 | 5.2% | 2.3% | pacts_end=0, wins=0, vsB_nodes=2.0 |
| `basil` | `ai_diplomacy` | 5 (4/1) | 233 | 50,464 | 15.0% | 44.8% | msgs=2, vsB_avgSC=3.0 |
| `basil` | `ai_court` | 2 (2/0) | 278 | 45,328 | 55.0% | 65.0% | commit=13(H:12/B:1), vsB_win=None |
| `basil` | `they_sing` | 3 (3/0) | 273 | 50,537 | 42.5% | 34.9% | pacts_end=0, wins=0, vsB_nodes=None |
| `nanbeige` | `ai_diplomacy` | 0 (0/0) | 7 | 1,120 | 0.0% | 100.0% | msgs=0, vsB_avgSC=None |
| `nanbeige` | `ai_court` | 0 (0/0) | 6 | 960 | 0.0% | 0.0% | commit=0(H:0/B:0), vsB_win=None |
| `nanbeige` | `they_sing` | 1 (1/0) | 7 | 1,120 | 0.0% | 0.0% | pacts_end=0, wins=0, vsB_nodes=None |
| `dory` | `ai_diplomacy` | 1 (1/0) | 56 | 4,308 | 94.6% | 34.1% | msgs=55, vsB_avgSC=None |
| `dory` | `ai_court` | 0 (0/0) | 48 | 7,513 | 14.6% | 0.0% | commit=0(H:0/B:0), vsB_win=None |
| `dory` | `they_sing` | 0 (0/0) | 51 | 7,919 | 17.6% | 24.0% | pacts_end=0, wins=0, vsB_nodes=None |
