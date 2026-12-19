# BASIL-DG-01 student result audit

All five curation policies selected the same 14 training roots. Their student
models emitted one constant answer across every development prompt. The run
checks the training pipeline and exposes a shortage of useful candidate data;
the choice of curation policy remains unresolved.

## Corpus identity

`random`, `confidence`, `loop_gain`, `shortest` and `diversity` each selected
707 nonpadding SmolLM2 positions, including 21 supervised target positions.
The requested corpus budget was 2,048 positions, leaving 1,341 unused. Every
selected file has SHA-256
`e8c02939533d2f2a21a2023104dc5de9665ac72fbb4bc506075b039523ee77d9`.
All 14 eligible roots fit in every policy's allocation, so ranking changed
neither the selected examples nor their serialized order. The
[selection manifest](receipts/selection_manifest.json) records complete
overlap across all policy pairs.

| Family | Selected training roots | Development roots |
|---|---:|---:|
| Arithmetic | 5 | 43 |
| Bitwise | 0 | 43 |
| Graph | 2 | 42 |
| Modular | 0 | 43 |
| Pointer | 5 | 43 |
| Recurrence | 2 | 42 |

## Executed training and predictions

The 43,939-parameter byte GRU ran 15 fits: five policy labels at each of three
seeds. Within each seed, all five fits have identical final weight hashes,
presentation schedule hashes and per-root evaluation records. The experiment
therefore contains **three distinct fit trajectories**. Repeating those
trajectories under five names establishes replay consistency while supplying
zero selection contrast. See the [full student receipt](receipts/student_summary.json).

Every fit consumed exactly 204,800 nonpadding byte positions over 100 optimizer
updates, with whole examples sampled repeatedly. The unique input corpus
contains 2,097 byte positions. These byte counts use the surrogate's own
serialization; the 707-position corpus count uses the pinned DG tokenizer.
The physical work across all 15 fits totals 3,072,000 processed byte positions.

| Seed | Answer emitted on all 256 roots | Exact accuracy | Supervised byte positions | Example presentations | Development target NLL |
|---:|---|---:|---:|---:|---:|
| 17 | `4` | 20/256, 7.8125% | 3,743 | 1,433 | 2.794281 |
| 29 | `4` | 20/256, 7.8125% | 3,671 | 1,425 | 2.715216 |
| 43 | `12` | 5/256, 1.953125% | 3,623 | 1,408 | 2.680492 |

All trained outputs contain valid bytes and terminate with EOS. The initial
models terminated with EOS on 0/256 roots and scored 0/256 for every seed.
Mean exact accuracy rose by 5.859375 percentage points to **5.859375%**.
Mean target NLL, including answer bytes and EOS, fell from 5.528349 to
2.729996 nats per supervised position.

The global training-label majority baseline emits `4` and scores 20/256,
or **7.8125%**. The separately fitted family-majority baseline reaches the
same aggregate score. The student mean lies **1.953125 percentage points
below** both controls. Its observed greedy accuracy is fully explained by
the frequencies of the constant answers it emits. The changed termination
behavior establishes output-format learning; computational transfer requires
a different observable result.

## Family outcomes

These counts apply identically to every policy. The same 256 development
roots recur across all seeds, so averaging their outcomes preserves the
three-seed training comparison without creating additional independent
evaluation roots.

| Family | Seeds 17 and 29, each | Seed 43 |
|---|---:|---:|
| Arithmetic | 0/43 | 0/43 |
| Bitwise | 4/43 | 2/43 |
| Graph | 1/42 | 0/42 |
| Modular | 4/43 | 1/43 |
| Pointer | 7/43 | 0/43 |
| Recurrence | 4/42 | 2/42 |

The receipt verifies zero train/development root overlap and zero normalized
prompt overlap. Evaluation uses public development data. The next curation
comparison needs enough verified candidates for the policies to select
different corpora at a common budget, with domain coverage fixed before
training. Production DG learning and transfer to the 2B-parameter target
remain unmeasured.

## Evidence integrity

| Evidence | SHA-256 |
|---|---|
| [Student summary](receipts/student_summary.json) | `091e236229004f485577657861355eb6a55478084f07da2a80d081f53af71f20` |
| [Selection manifest](receipts/selection_manifest.json) | `0bbe91bc581324fd61b55f745f282e698d28f02a79e92aaa80024aab4a699328` |
| Selected JSONL, identical across five policies | `e8c02939533d2f2a21a2023104dc5de9665ac72fbb4bc506075b039523ee77d9` |
| Token manifest, identical across five policies | `2726d26b0fa11da575c292efd34071ad0268165425fbb1eed9a0b12f870e104b` |

The [reproduction bundle](basil_dg01_cpu_receipts.tar.gz) retains the original
`student/summary.json`, selection files and source snapshots. This audit reads
those completed receipts and launches zero additional fits.
