# Overnight 4-Model Multi-Agent Game Rollouts Report

## Executive Totals
- **Generated rollout tokens**: `1,318,563` (goal `>= 1,000,000`: **PASS**)
- **Prompt rollout tokens**: `4,115,906`
- **Total rollout tokens (prompt + generated)**: `5,434,469`
- **Total completed episodes**: `79`
- **Total model decisions logged**: `6,031`
- **Corrupt JSONL lines**: `0`

## Per-Model Summary
| Model | Episodes | Decisions | Prompt Tokens | Generated Tokens | Total Tokens | Peak VRAM (MiB) | Max GPU Temp (C) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `datagoblin_aleph` | 59 | 4,480 | 3,050,743 | **1,026,752** | 4,077,495 | 2860.0 | 89.0 |
| `basil` | 18 | 1,376 | 956,226 | **268,871** | 1,225,097 | 3300.0 | 89.0 |
| `nanbeige` | 1 | 20 | 10,518 | **3,200** | 13,718 | 4758.0 | 88.0 |
| `dory` | 1 | 155 | 98,419 | **19,740** | 118,159 | 3776.0 | 87.0 |

## Per-Game Summary
| Game | Episodes | Decisions | Prompt Tokens | Generated Tokens | Total Tokens |
|---|---:|---:|---:|---:|---:|
| `ai_diplomacy` | 34 | 1,929 | 1,511,507 | **435,926** | 1,947,433 |
| `ai_court` | 20 | 2,009 | 1,289,257 | **424,162** | 1,713,419 |
| `they_sing` | 25 | 2,093 | 1,315,142 | **458,475** | 1,773,617 |

## Model x Game Matrix (Behavioral & Legality Metrics)
| Model | Game | Episodes (SP/vsB) | Decisions | Gen Tokens | JSON Parse | Legality / Valid | Game Highlights |
|---|---|---:|---:|---:|---:|---:|---|
| `datagoblin_aleph` | `ai_diplomacy` | 25 (19/6) | 1,476 | 338,464 | 4.1% | 24.3% | msgs=0, vsB_avgSC=2.67 |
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
