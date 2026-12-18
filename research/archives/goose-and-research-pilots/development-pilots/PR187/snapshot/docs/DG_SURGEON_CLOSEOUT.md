# DG-SURGEON-69/70: exact teacher optimization, indexed scheduling, and research closeout

CPU-only public synthetic development results. No kernel actions, external model
inference, or model weight changes.

## Faster exact allocation

The threshold theorem from SURGEON-63 restricts each candidate allocation to a
minimum-cost base vector at a chosen upper-bound threshold, followed by at most
one coordinate replacement. Compute the maximum lower and upper values excluding
each coordinate using the largest and second-largest values, retaining duplicate
maxima. For an edit of coordinate i to depth d, the two root bounds and total cost
are then obtained in constant arithmetic/comparison work. Two edits of the same
base vector differ at at most two coordinates, so lexicographic tie-breaking within
a threshold also costs constant work. Construct the full depth vector only for the
winning edit. Comparison across thresholds can inspect the full vector.

For N alternatives with at most H levels each, there are at most N*H thresholds.
Each requires O(NH) eligibility, base-vector selection and candidate evaluations.
The resulting O(N^2 H^2) arithmetic/comparison bound includes the final
vector comparisons; sorting the thresholds and menu validation are dominated
by this bound. The bound excludes menu construction, arbitrary-precision integer
bit costs and actual CPU time. This is the same separable cold-transaction model,
including nonmonotone level costs. No claim of polynomial exact warm-cache
scheduling.

Independent tests compare 160 random menus at five budgets (800 comparisons)
against exhaustive enumeration, including arbitrary positive transaction costs,
varying row lengths and tie breaks. All match.

A separate synthetic scale check constructs eight menus per width using
Random(72), a free interval [0, randint(500,999)] in each row, four further
levels with uniformly sampled monotone integer bounds and costs 4..99,
then tests budgets 20*N, 50*N and 100*N. The RNG continues across widths.
The two solvers match every complete Plan, including cost and tie breaks.

| Alternatives | Comparisons | Original exact ms | Optimized exact ms |
|---:|---:|---:|---:|
| 8 | 24 | 19.707 | 10.537 |
| 16 | 24 | 71.053 | 22.838 |
| 32 | 24 | 292.699 | 66.539 |
| 64 | 24 | 936.887 | 198.457 |

Single local run; timing excludes menu construction. These are synthetic
allocation menus, not 64-coordinate recovery model-counting benchmarks.

## Indexed optimistic scheduling

Keep optimistic priority (highest current upper bound, then shallowest depth,
then smallest coordinate index) in a heap. The legal root edge list is computed
once. A stale or dominated heap entry is skipped. Cold transactions independently
recompute the bounds and replay any positive lower witness, as before.
No model proposal gains certification authority. A second exploratory variant
screens base child witnesses and prioritizes any immediate positive lower bound
that improves the current root lower bound.

Charge one index-setup unit per query, one scheduling unit per heap pop,
and the same solve, check, replay, and aggregation units as the earlier
transaction engine. The witness variant additionally charges child screening.
These replace the previous per-transaction full-root scan charge. The coarse
ledger does not count each Python heap comparison, root-bound aggregation scan,
heap push, or memory allocation separately. It is not a hardware-equivalent
FLOP/time bound. The heap can retain stale entries in the witness variant.
Per-engine cache capacity is eight; total process memory is not capped by eight.

New public evaluation: 16 roots, four families, widths six/seven, seeds
90/91, horizon three, four work budgets, three modes. Every one of 192
root-budget-mode rows contains the exact full-depth optimum, meets its
charged budget, and independently replays the admitted recipes.

Mean normalized root gap and actual regret across 16 roots; summed online
wall times from one local run:

| Budget | Mode | Gap | Regret | Online ms |
|---:|---|---:|---:|---:|
| 128 | Previous gap | .32733192 | .26531833 | 5.691 |
| 128 | Heap | .32578997 | .26531833 | 5.890 |
| 128 | Witness | .32733192 | .26531833 | 5.280 |
| 256 | Previous gap | .23479836 | .17597488 | 11.398 |
| 256 | Heap | .23479836 | .17597488 | 9.385 |
| 256 | Witness | .23479836 | .17597488 | 9.792 |
| 512 | Previous gap | .18032447 | .12150098 | 19.164 |
| 512 | Heap | .15581404 | .09699056 | 19.159 |
| 512 | Witness | .15581404 | .09699056 | 18.481 |
| 1024 | Previous gap | .08823918 | .04879502 | 36.592 |
| 1024 | Heap | .08338620 | .04394204 | 35.277 |
| 1024 | Witness | .08823918 | .04879502 | 33.682 |

The heap improves the gap by 13.6% and actual regret by 20.2% at budget 512,
with comparable measured runtime. It preserves the optimistic refinement
order on the tested roots and admits more of that sequence within the
charged budget. The witness screen provides no consistent extra benefit.
The result supports further use of heap-indexed optimistic priority as a
candidate, not a general wall-clock superiority claim or a change to any
existing default entrypoint.

## Train-only distillation export

The deterministic exporter selects new roots from four public generators
with widths six/seven, seeds 100..103, and horizons two/three. Root identity
is a SHA-256 of width, predicates and integer prior weights. It rejects
overlap with a known public late-campaign fixture exclusion set (160 distinct
root hashes), and deduplicates root-horizon pairs. This is a scoped identity
exclusion check, not a complete audit of all prior DataGoblin corpora or a
sealed split. No evaluation rows are exported.

For each root/horizon/budget use the fast exact direct teacher, compare with
the previous exact optimizer, reconstruct each selected recipe and compare
the certificate with the full scalar optimum. Linearize the allocation in a
deterministic witness-first order. Execute each transaction against a shared
actual ledger, then emit the final stop label. The teacher knows the menu;
the student's input contains only current depths, root bounds, remaining
work and causal candidate features. The selected future receipt and charged
transaction work are labels, not input features. This is exact allocation
supervision plus a deterministic sequence order, not proof of an optimal
causal sequential teacher under history-dependent costs.

Manifest:
- 32 unique training roots; 64 root-horizon pairs
- 256 exact allocation plans
- 1,504 checked refinement rows and 256 stopping rows
- 1,760 total rows; 5,670,058 UTF-8 bytes
- SHA-256 of train.jsonl:
  9d174326c8e3ccd1d89a448b90a276579c76fa81d502ac4b0038938c6c85a24c

The exporter was rerun twice in the focused test, yielding byte-identical
JSONL and identical manifests. Tests check unique row/root identities,
train-only custody, causal feature schema, stopping counts and label
eligibility. The generated JSONL and manifest are not committed to Git.
The GDK nonpromotion research_loop lane allowlists surgeon_distill as
an offline export recipe. The new GDK config has been parsed structurally;
the complete GDK service run remains a CI gate.

Regenerate:
```sh
OPENBLAS_NUM_THREADS=1 python -m datagoblin.environments.surgeon_closeout --out /tmp/surgeon-distill
OPENBLAS_NUM_THREADS=1 python -m datagoblin.environments.surgeon_priority
python -m pytest tests/unit/test_surgeon_closeout.py tests/unit/test_surgeon_allocation.py
```

## Program conclusions

The original safety problem is represented here by finite symbolic recovery
predicates with independent exact authorization. The strongest results are
exact support-aware certificates; finite-horizon quotienting and transport;
weighted factor elimination on connected graphs; certified regret intervals
and anytime stopping; bounded record retention, incremental screening and
replayable recipes; and the exact cold-cost allocation teacher. Each has
specific assumptions and different resource measurements, detailed in the
earlier SURGEON reports. None establishes safety of arbitrary real kernel
patches or external system actions.

Small learned scheduling models, including trained recurrent slate models,
have not beaten the optimistic baseline across the diverse public evaluation
families once coarse inference and verifier costs are included. Retain
optimistic priority and the exact teacher for distillation. The fresh
heap-indexed ablation is the strongest cheap implementation candidate in
the final campaign. Do not promote a learned controller based solely on
training loss or local operation-count improvements.

This closes the current CPU-only exploratory campaign rather than opening
another list of unbounded follow-up experiments. Outstanding obligations:
real Baby Goblin checkpoint and BPD runs require accessible weights, a
verified operator resource wrapper and independent evaluation custody;
Lean compilation and refinement linking the code to the mathematical
semantics remain unverified; exact large warm-cache allocation and
full factor-domain recipe unification remain open research problems.
No claim that those tasks are finished. No trained model promotion.

## Execution and repository receipt

Local Python 3.13.5, NumPy 2.3.5, one BLAS thread. Seven focused tests
passed in 4.34 s (three new closeout tests and four allocation tests).
192 benchmark rows, 800 exhaustive random-menu comparisons, 96 scaling
comparisons, 256 exact allocation replay audits, and deterministic train
export checks. No GPU used.

Locally executed source hashes:
- surgeon_closeout.py 50890fa1850093f7cc5d673669964c2946fc320d
- surgeon_priority.py f53032297265fa2a2e9f6f0bcb0af7c69308e46a
- test_surgeon_closeout.py 3e180e40a0a8b0254363310e1fc6a024c9c2160a

The prior commit 16d543803438e11058e19ef4632a21a3964741d0 corrected the two
B023 findings in the allocation test; both repository CI workflows succeeded
(46391039247 and 46391039255). New full-repository CI remains a separate gate.
The local environment lacks a complete checkout and local Ruff/Lean
executables. The draft PR and base branch remain separate.
