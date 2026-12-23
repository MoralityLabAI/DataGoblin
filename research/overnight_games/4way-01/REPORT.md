# Overnight 4-Model Multi-Agent Game Rollouts Report

## Executive Totals
- **Generated rollout tokens**: `5,203,338` (goal `>= 1,000,000`: **PASS**)
- **Prompt rollout tokens**: `20,423,222`
- **Total rollout tokens (prompt + generated)**: `25,626,560`
- **Total completed episodes**: `290`
- **Total model decisions logged**: `21,086`
- **Corrupt JSONL lines**: `0`

## Per-Model Summary
| Model | Episodes | Decisions | Prompt Tokens | Generated Tokens | Total Tokens | Peak VRAM (MiB) | Max GPU Temp (C) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `datagoblin_aleph` | 67 | 5,065 | 3,513,282 | **1,176,512** | 4,689,794 | 2860.0 | 89.0 |
| `basil` | 18 | 1,376 | 956,226 | **268,871** | 1,225,097 | 3300.0 | 89.0 |
| `nanbeige` | 1 | 20 | 10,518 | **3,200** | 13,718 | 4758.0 | 88.0 |
| `dory` | 1 | 155 | 98,419 | **19,740** | 118,159 | 3776.0 | 87.0 |
| `inkling_2_mini` | 203 | 14,470 | 15,844,777 | **3,735,015** | 19,579,792 | - | - |

## Per-Game Summary
| Game | Episodes | Decisions | Prompt Tokens | Generated Tokens | Total Tokens |
|---|---:|---:|---:|---:|---:|
| `ai_diplomacy` | 233 | 15,998 | 16,999,633 | **4,075,660** | 21,075,293 |
| `ai_court` | 26 | 2,512 | 1,712,688 | **547,569** | 2,260,257 |
| `they_sing` | 31 | 2,576 | 1,710,901 | **580,109** | 2,291,010 |

## Model x Game Matrix (Behavioral & Legality Metrics)
| Model | Game | Episodes (SP/vsB) | Decisions | Gen Tokens | JSON Parse | Legality / Valid | Game Highlights |
|---|---|---:|---:|---:|---:|---:|---|
| `datagoblin_aleph` | `ai_diplomacy` | 33 (25/8) | 2,061 | 488,224 | 4.1% | 24.6% | msgs=0, vsB_avgSC=2.75 |
| `datagoblin_aleph` | `ai_court` | 15 (12/3) | 1,438 | 329,664 | 5.4% | 8.4% | commit=29(H:29/B:0), vsB_win=0.0 |
| `datagoblin_aleph` | `they_sing` | 19 (16/3) | 1,566 | 358,624 | 5.4% | 2.3% | pacts_end=0, wins=0, vsB_nodes=2.0 |
| `basil` | `ai_diplomacy` | 8 (7/1) | 390 | 92,034 | 16.7% | 48.9% | msgs=10, vsB_avgSC=3.0 |
| `basil` | `ai_court` | 5 (5/0) | 517 | 86,025 | 58.4% | 72.3% | commit=33(H:29/B:4), vsB_win=None |
| `basil` | `they_sing` | 5 (5/0) | 469 | 90,812 | 47.1% | 36.6% | pacts_end=0, wins=0, vsB_nodes=None |
| `nanbeige` | `ai_diplomacy` | 0 (0/0) | 7 | 1,120 | 0.0% | 100.0% | msgs=0, vsB_avgSC=None |
| `nanbeige` | `ai_court` | 0 (0/0) | 6 | 960 | 0.0% | 0.0% | commit=0(H:0/B:0), vsB_win=None |
| `nanbeige` | `they_sing` | 1 (1/0) | 7 | 1,120 | 0.0% | 0.0% | pacts_end=0, wins=0, vsB_nodes=None |
| `dory` | `ai_diplomacy` | 1 (1/0) | 56 | 4,308 | 94.6% | 34.1% | msgs=55, vsB_avgSC=None |
| `dory` | `ai_court` | 0 (0/0) | 48 | 7,513 | 14.6% | 0.0% | commit=0(H:0/B:0), vsB_win=None |
| `dory` | `they_sing` | 0 (0/0) | 51 | 7,919 | 17.6% | 24.0% | pacts_end=0, wins=0, vsB_nodes=None |
| `inkling_2_mini` | `ai_diplomacy` | 191 (144/47) | 13,484 | 3,489,974 | 57.4% | 98.7% | msgs=19314, vsB_avgSC=3.06 |
| `inkling_2_mini` | `ai_court` | 6 (5/1) | 503 | 123,407 | 86.1% | 84.5% | commit=164(H:132/B:32), vsB_win=0.0 |
| `inkling_2_mini` | `they_sing` | 6 (5/1) | 483 | 121,634 | 65.6% | 64.8% | pacts_end=0, wins=0, vsB_nodes=3.0 |
