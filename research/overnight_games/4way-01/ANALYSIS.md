# Curated Multi-Agent Games SFT & DPO Analysis

- **Total raw decisions scanned**: `21,086`
- **SFT verified examples (`sft/train.jsonl`)**: `9,011` (`42.73%` yield)
- **DPO preference pairs (`dpo/train.jsonl`)**: `9,011`

## Quality & Yield by Model × Game
| Model | Game | Total | SFT Kept | SFT Yield | JSON Parse | Avg Legality | Comms | Low Rep | Avg Score |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `basil` | `ai_court` | 517 | 300 | 58.0% | 58.4% | 77.0% | 67.5% | 99.4% | 0.708 |
| `basil` | `ai_diplomacy` | 390 | 18 | 4.6% | 16.7% | 49.3% | 2.0% | 81.3% | 0.320 |
| `basil` | `they_sing` | 469 | 177 | 37.7% | 47.1% | 35.4% | 13.9% | 91.7% | 0.434 |
| `datagoblin_aleph` | `ai_court` | 1,438 | 15 | 1.0% | 5.4% | 5.3% | 47.4% | 84.2% | 0.165 |
| `datagoblin_aleph` | `ai_diplomacy` | 2,061 | 20 | 1.0% | 4.1% | 25.1% | 0.0% | 70.0% | 0.163 |
| `datagoblin_aleph` | `they_sing` | 1,566 | 39 | 2.5% | 5.4% | 1.8% | 1.6% | 85.7% | 0.116 |
| `dory` | `ai_court` | 48 | 7 | 14.6% | 14.6% | 14.6% | 56.2% | 100.0% | 0.273 |
| `dory` | `ai_diplomacy` | 56 | 2 | 3.6% | 94.6% | 34.5% | 91.1% | 100.0% | 0.708 |
| `dory` | `they_sing` | 51 | 7 | 13.7% | 17.6% | 13.7% | 0.0% | 100.0% | 0.226 |
| `inkling_2_mini` | `ai_court` | 503 | 433 | 86.1% | 86.1% | 91.0% | 84.9% | 99.8% | 0.893 |
| `inkling_2_mini` | `ai_diplomacy` | 13,484 | 7,687 | 57.0% | 57.4% | 98.6% | 56.2% | 99.9% | 0.780 |
| `inkling_2_mini` | `they_sing` | 483 | 306 | 63.4% | 65.6% | 62.6% | 13.7% | 100.0% | 0.627 |
| `nanbeige` | `ai_court` | 6 | 0 | 0.0% | 0.0% | 0.0% | 83.3% | 100.0% | 0.183 |
| `nanbeige` | `ai_diplomacy` | 7 | 0 | 0.0% | 0.0% | 100.0% | 0.0% | 100.0% | 0.500 |
| `nanbeige` | `they_sing` | 7 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 0.100 |
