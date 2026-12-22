# Curated Multi-Agent Games SFT & DPO Analysis

- **Total raw decisions scanned**: `6,031`
- **SFT verified examples (`sft/train.jsonl`)**: `578` (`9.58%` yield)
- **DPO preference pairs (`dpo/train.jsonl`)**: `578`

## Quality & Yield by Model × Game
| Model | Game | Total | SFT Kept | SFT Yield | JSON Parse | Avg Legality | Comms | Low Rep | Avg Score |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `basil` | `ai_court` | 517 | 300 | 58.0% | 58.4% | 77.0% | 67.5% | 99.4% | 0.708 |
| `basil` | `ai_diplomacy` | 390 | 18 | 4.6% | 16.7% | 49.3% | 2.0% | 81.3% | 0.320 |
| `basil` | `they_sing` | 469 | 177 | 37.7% | 47.1% | 35.4% | 13.9% | 91.7% | 0.434 |
| `datagoblin_aleph` | `ai_court` | 1,438 | 15 | 1.0% | 5.4% | 5.3% | 47.4% | 84.2% | 0.165 |
| `datagoblin_aleph` | `ai_diplomacy` | 1,476 | 13 | 0.9% | 4.1% | 24.8% | 0.0% | 70.0% | 0.161 |
| `datagoblin_aleph` | `they_sing` | 1,566 | 39 | 2.5% | 5.4% | 1.8% | 1.6% | 85.7% | 0.116 |
| `dory` | `ai_court` | 48 | 7 | 14.6% | 14.6% | 14.6% | 56.2% | 100.0% | 0.273 |
| `dory` | `ai_diplomacy` | 56 | 2 | 3.6% | 94.6% | 34.5% | 91.1% | 100.0% | 0.708 |
| `dory` | `they_sing` | 51 | 7 | 13.7% | 17.6% | 13.7% | 0.0% | 100.0% | 0.226 |
| `nanbeige` | `ai_court` | 6 | 0 | 0.0% | 0.0% | 0.0% | 83.3% | 100.0% | 0.183 |
| `nanbeige` | `ai_diplomacy` | 7 | 0 | 0.0% | 0.0% | 100.0% | 0.0% | 100.0% | 0.500 |
| `nanbeige` | `they_sing` | 7 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 0.100 |
