# Curated Multi-Agent Games SFT & DPO Analysis

- **Total raw decisions scanned**: `4,713`
- **SFT verified examples (`sft/train.jsonl`)**: `331` (`7.02%` yield)
- **DPO preference pairs (`dpo/train.jsonl`)**: `331`

## Quality & Yield by Model × Game
| Model | Game | Total | SFT Kept | SFT Yield | JSON Parse | Avg Legality | Comms | Low Rep | Avg Score |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `basil` | `ai_court` | 278 | 152 | 54.7% | 55.0% | 71.9% | 65.1% | 99.3% | 0.672 |
| `basil` | `ai_diplomacy` | 233 | 7 | 3.0% | 15.0% | 45.3% | 0.9% | 82.4% | 0.299 |
| `basil` | `they_sing` | 273 | 101 | 37.0% | 42.5% | 35.0% | 11.4% | 94.9% | 0.416 |
| `datagoblin_aleph` | `ai_court` | 1,202 | 10 | 0.8% | 5.7% | 5.0% | 47.2% | 84.3% | 0.165 |
| `datagoblin_aleph` | `ai_diplomacy` | 1,231 | 12 | 1.0% | 4.3% | 24.9% | 0.0% | 70.3% | 0.162 |
| `datagoblin_aleph` | `they_sing` | 1,321 | 33 | 2.5% | 5.2% | 1.8% | 1.6% | 86.9% | 0.116 |
| `dory` | `ai_court` | 48 | 7 | 14.6% | 14.6% | 14.6% | 56.2% | 100.0% | 0.273 |
| `dory` | `ai_diplomacy` | 56 | 2 | 3.6% | 94.6% | 34.5% | 91.1% | 100.0% | 0.708 |
| `dory` | `they_sing` | 51 | 7 | 13.7% | 17.6% | 13.7% | 0.0% | 100.0% | 0.226 |
| `nanbeige` | `ai_court` | 6 | 0 | 0.0% | 0.0% | 0.0% | 83.3% | 100.0% | 0.183 |
| `nanbeige` | `ai_diplomacy` | 7 | 0 | 0.0% | 0.0% | 100.0% | 0.0% | 100.0% | 0.500 |
| `nanbeige` | `they_sing` | 7 | 0 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 0.100 |
