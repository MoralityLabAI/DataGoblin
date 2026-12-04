# Luna and Terra reasoning sweep

Eight independent subagents received the same 24 public prompts from the previously frozen creative-induction studies. Each solver received a bundle of prompts in one run, without previous chat history, target labels, solver access, or feedback. The original exact verifiers scored 192 task attempts. The model IDs were `gpt-6-luna` and `gpt-6.1-terra`.

| Model | Effort | Direct /12 | Routing /9 | ConceptARC /3 |
| --- | --- | ---: | ---: | ---: |
| Luna | low | 1 | 8 | 0 |
| Luna | medium | 0 | 8 | 1 |
| Luna | high | 3 | 8 | 2 |
| Luna | xhigh | 3 | 8 | 2 |
| Terra | low | 7 | 8 | 2 |
| Terra | medium | 7 | 8 | 3 |
| Terra | high | 7 | 8 | 3 |
| Terra | xhigh | 11 | 8 | 2 |
| Inky base | prior run | 2 | 7 | 0 |
| Inky adapters | prior run | 0 | 7 | 0 |
| Symbolic comparators | prior run | 11 | 8 | — |

Terra xhigh tied the symbolic direct comparator at 11/12. Its repair score rose from 1/4 at the other levels to 4/4. All eight conditions matched the fixed typed router at 8/9.

## Direct program breakdown

| Model | Effort | Synthesis /4 | Repair /4 | Abstraction /4 | Absent or unparseable answers across all tracks |
| --- | --- | ---: | ---: | ---: | ---: |
| Luna | low | 0 | 1 | 0 | 1 |
| Luna | medium | 0 | 0 | 0 | 12 |
| Luna | high | 0 | 1 | 2 | 6 |
| Luna | xhigh | 0 | 1 | 2 | 5 |
| Terra | low | 2 | 1 | 4 | 4 |
| Terra | medium | 2 | 1 | 4 | 4 |
| Terra | high | 2 | 1 | 4 | 4 |
| Terra | xhigh | 3 | 4 | 4 | 0 |

## Scoring and limits

Direct programs use exact checker semantics. Routing picks a gym action, then the bounded solver runs and the verifier checks the result. ConceptARC gives credit only when all test grids in a task match.

Luna medium abstained on all 12 direct tasks. Luna low submitted malformed outer JSON. The scorer decoded the valid task objects independently, keeping the gym’s one-object-per-task scoring. The one unparseable task counted as a failure.

These are single-run results on small fixed cohorts. Agent reasoning and native Inky inference used different interfaces and token budgets. Token usage was unavailable for the subagent runs.

Source revision `a3fc2b36296c507cce169cc359cf7446180690c4`.
Prompt bundle SHA-256 `f13f880208dbe85d1977216a9c13f739a94e9e16a28a9f8ec45d8b20613452da`.

[Aggregate score receipt](REASONING_SWEEP_RECEIPT.json)
