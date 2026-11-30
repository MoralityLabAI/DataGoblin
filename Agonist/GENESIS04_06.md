# GOBLIN GENESIS 04 and 06

Two further bounded development studies using the free-model route and
operator gates from [GENESIS01.md](GENESIS01.md). Both use exact local
oracles. The studies save short-lived sampler checkpoints but never deploy
them, launch outside tools or automatically admit examples to Aleph.

## GEN-04: episodic consolidation and replay

Each named world has a uniformly shuffled six-node permutation, independent
of its opaque name. A single-hop question supplies the world name and a
starting node, but no transition table. Training gives the verified next
node for each starting node. A two-hop question asks for composition of
the learned map. This is a controlled associative-memory task rather than
a claim about human sleep or general autobiographical memory.

Use four old worlds, four new worlds, two unrelated filler worlds, and
two novel worlds. Novel worlds never enter training. Each training arm
starts with identical one-hop supervision on every old world.

| Phase 2 arm | New exposure | Old replay | Unrelated filler |
|---|---:|---:|---:|
| new_only | 24 rows | 0 | 0 |
| replay | 12 rows | 12 rows | 0 |
| filler | 12 rows | 0 | 12 rows |

All arms have 24 rows per phase at the default size, the same initial seed,
rank, learning rate and minibatch size. The replay and filler arms see the
same new-world examples in the same minibatch positions. Their remaining
rows differ in whether they revisit old experiences. The new-only arm
provides an alternative new-exposure budget. Rendered token counts are
recorded; matching rows and optimizer steps does not guarantee equal
token counts or deterministic hosted optimization.

Each training client continues its optimizer from phase 1 through phase 2
and saves a sampler after each phase. No optimizer snapshot is exported.
Evaluate six before/after snapshots, the frozen base with no transition
table, and the frozen base with the full explicit transition table.

Each world supplies a fixed one-hop query and a different-start two-hop
query. Report exact answer accuracy, termination and token counts by cohort,
hop count and arm. Single-hop retention probes repeat a supervised fact on
trained worlds intentionally. Two-hop prompts were absent from SFT, but
their component transitions were available on trained worlds; this is
within-world compositional transfer. Never describe these as independent
new-world generalization tests.

Key contrasts:

* replay after minus filler after, on old worlds, especially the nonreplayed
  old-world subset; compare their respective pre-phase-2 snapshots.
* replay after minus filler after, on shared new worlds, measures potential
  interference at the matched new-exposure budget.
* new_only after on all new worlds provides a higher-exposure comparison.
* explicit-map base and novel no-map base estimate context utility and the
  difficulty of retrieving information that was never supplied.

For confirmation, use new world sets, multiple initialization seeds, a
frozen query panel, sufficient exposures to first establish phase-1
retention, and root-level uncertainty intervals. A null result after the
tiny phase-1 fit may indicate failure to acquire the original mappings.
The initial experiment has no power claim and does not establish internal
recurrent mechanisms.

## GEN-06: failure-driven curriculum selection

The independent generator produces modular affine compositions and
pointer walks at short (4..7), medium (12..15), and long (32..35) lengths.
Train candidates use only short and medium bands; evaluation has a separate
root namespace and includes the unseen long band.

Collect one frozen-base, low-effort sample for every train candidate. Exact
answer verification partitions the pool into successes and failures.
Within each family and training band, select four of eight candidates via
a fixed hash permutation and one of three orderings:

* failure_first prioritizes independently verified mistakes;
* success_first prioritizes successes;
* uniform ignores the success indicator.

All arms train on the same number of rows with canonical oracle answers.
There is no model-generated answer in a supervised target. Match
initialization, rank, learning rate, row count, minibatch size and optimizer
steps. The selected roots differ and token counts can differ within a band.
If failure-first and success-first select the same root set, stop without
training. In particular, an all-success or all-failure pool provides no
selection contrast.

Evaluate each of the three adapters and the frozen base on the same
24 development roots (four per family/length cell), reporting paired
accuracy, parsing, and inference token costs separately for each band.
Record all pool outcomes and selected root IDs for provenance. This is one
round of adaptive data selection and has no autonomous problem generator,
population evolution, or repeated training/promotion loop. It tests a
limited first step toward GEN-06. A longer study would use independently
generated pools and untouched confirmation roots, multiple selection
seeds, matched token budgets and calibrated candidate difficulty.

## Run

```powershell
python -m pytest tests/test_genesis04_06.py
python -m Agonist.genesis04 fixture
python -m Agonist.genesis06 fixture
```

After live API qualification, operator review of terms, quotas, sampler
billing, and private configuration of TINKER_API_KEY:

```powershell
python -m Agonist.genesis04 sleep --live --accept-storage-charges --out runs/genesis04-sleep
python -m Agonist.genesis06 curriculum --live --accept-storage-charges --out runs/genesis06-curriculum
```

Defaults: GEN-04 has three staged rank-8 fits, six sampler snapshots,
18 optimizer steps total, and 192 sampling calls. GEN-06 has three
rank-8 fits (six optimizer steps total) and at most 128 sampling calls.
Both use 24-hour sampler TTLs and the existing single-worker journal.
Separate run directories are required. STOP blocks new calls and is
checked during staged fits; an unknown outcome requires reconciliation.
The provider's storage fees and rate limits remain relevant even under
free token pricing. These offline fixtures make no hosted requests.
