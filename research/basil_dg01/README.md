# BASIL-DG-01

CPU development gym for using Basil to curate DataGoblin training data.

The package generates original procedural tasks, collects the real pinned
Basil checkpoint through its audited CPU adapter, independently verifies
complete answers and selects corpora using DataGoblin's frozen tokenizer.
A 43,939-parameter byte GRU supplies a bounded student experiment.

Read the [measured report](REPORT.md), then [PROTOCOL.md](PROTOCOL.md) for the registered experiment and
[reproduction.md](reproduction.md) for executable commands. The
[source audit](SOURCE_AUDIT.md) pins the external teacher and runtime. The
[student protocol](STUDENT_PROTOCOL.md) describes the distinct byte budget.

## Entry points

| Module | Function |
|---|---|
| `datagoblin.training_gym.basil_dg01.tasks` | Generate fresh tasks and private exact oracles |
| `datagoblin.training_gym.basil_dg01.teacher` | Collect paired CPU teacher outputs under hard resource limits |
| `datagoblin.training_gym.basil_dg01.pipeline` | Reverify output tokens and select whole training examples |
| `datagoblin.training_gym.basil_dg01.student` | Train a byte GRU with equal processed-position budgets |
| `datagoblin.training_gym.basil_dg01.bundle` | Package and verify public development receipts |

The GDK exposes the first four as `basil_dg01_suite`,
`basil_dg01_teacher`, `basil_dg01_select` and `basil_dg01_student` in
`research_loop`. This lane records research work without promoting a corpus.
External sources enter through configured roots; the GDK retains its normal
path custody rules for run inputs.

## What the gym checks

Root IDs derive from the underlying problem. All alternate computations
retain that identity. Teacher requests exclude oracle labels. Admission
requires the pinned teacher provenance, an EOS-terminated complete integer,
matching decoded output tokens, and an independent recomputation of the
answer. Dataset splits are checked again during curation and student fitting.

Every rejected teacher output remains in the receipt. The selector records
underfilled quotas and selected token IDs. Confidence describes the first
answer token. The shortest policy ranks full example length. Coda geometry
is recorded as descriptive metadata; a learned BPD selector remains future
work. The export keeps `training_ready=false` until production intake and
student validation establish its use.

The eventual DG Bet target is a model with 2B parameters. Its full training
budget, broad corpus mixture and scale-transfer results are separate fields
that this CPU experiment leaves unresolved.
