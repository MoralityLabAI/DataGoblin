# Gimme

Precursor qualification and architecture studies for **Gimme** (nested depth recurrence on mature checkpoints).

## Active Preparations

- [`qwen_gimme_01/`](qwen_gimme_01/) — **QWEN-GIMME-01**: Launch-ready Silico `1x H100 80GB` preparation qualifying nested depth recurrence (`Q2: P4 ((A8)^2 B8 M4)^2 C8`, 68 visits) against matched flat recurrence (`Q1: P4 A8^4 B8^2 M4^2 C8`, 68 visits) and stock execution (`Q0: P4 A8 B8 M4 C8`, 32 visits) on unmodified `Qwen/Qwen3.5-4B` (`c7429d5a8ed57f4a9cfdaf1af76a8943eba0ae97`), with a read-only visit-resolved BPD diagnostic and visit-indexed hybrid cache.
  - [REPORT.md](qwen_gimme_01/REPORT.md)
  - [SILICO_PROMPT.md](qwen_gimme_01/SILICO_PROMPT.md)
  - [LSA_DIAGRAM.md](qwen_gimme_01/LSA_DIAGRAM.md)
  - [DATA_WEIGHT_MANIFEST.json](qwen_gimme_01/DATA_WEIGHT_MANIFEST.json)
  - [RUN_PLAN.md](qwen_gimme_01/RUN_PLAN.md)

> **Scope Boundary:** Low-bit / ternary / 1-bit export is kept strictly separate as a subsequent, independently qualified experiment. No paid compute is launched by files in this directory without explicit human approval.
