# They Sing 4-Model Head-to-Head Arena Report

- **Matches**: `4` rotated 7-ASI games (`3` turns each; every model plays `HEGEMON`, `STATE`, `INFILTRATOR`, and `BROKER` once)
- **Opponents**: All 4 pinned native BF16 models head-to-head + 3 native heuristic factions (`ARCHIVIST`, `CONVENOR`, `CANTOR`)

## Head-to-Head Leaderboard
| Model | Matches | #1 Finishes | Avg Rank | Avg Nodes | Avg Units | Avg FLOPs | JSON Parse | Valid Action | Msgs | Pacts Proposed | Gen Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dory` | 4 | 1 | 2.25 | 3.25 | 3.5 | 92 | 83.3% | 75.3% | 10 | 10 | 4,879 |
| `datagoblin_aleph` | 4 | 1 | 2.5 | 2.75 | 2.75 | 88 | 2.8% | 0% | 0 | 0 | 9,216 |
| `basil` | 4 | 1 | 2.5 | 2.5 | 3.25 | 79 | 47.2% | 37.2% | 14 | 7 | 7,921 |
| `nanbeige` | 4 | 1 | 2.75 | 2.75 | 2.25 | 92 | 13.9% | 14.3% | 0 | 0 | 6,688 |

## Match Results
- **ts-arena-m0** (seed `7001`, pacts_end=1, msgs=20): leader **`basil`** (HEGEMON, 4n/4u)
- **ts-arena-m1** (seed `7002`, pacts_end=1, msgs=18): leader **`dory`** (HEGEMON, 5n/4u)
- **ts-arena-m2** (seed `7003`, pacts_end=0, msgs=18): leader **`nanbeige`** (HEGEMON, 5n/4u)
- **ts-arena-m3** (seed `7004`, pacts_end=0, msgs=20): leader **`datagoblin_aleph`** (HEGEMON, 5n/4u)
