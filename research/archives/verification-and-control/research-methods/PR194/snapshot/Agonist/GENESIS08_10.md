# GOBLIN GENESIS 08 and 10

Two further bounded experiments extending the free-tier client and
operator gates in [GENESIS01.md](GENESIS01.md).

## GEN-08: representation transfer

The latent computation is a finite sequence of named permutation
actions on eight states. Each root supplies four independent shuffled
permutations, an initial state and an action sequence.

Present this computation in three ways:

* array: a named array for each action;
* graph: a shuffled list of labeled directed edges;
* register: a state-indexed conditional transition map.

All three presentations have identical exact answers. Their serialized
prompts, lengths and parsing burdens differ. The graph and register
representations are structurally related encodings, not independent
scientific domains.

Train three adapters on the same 32 short-program roots. The array and
graph arms each use one representation; the mixed arm alternates
representations across the same roots. Every arm uses a single presentation
per training root, an identical row count, initialization seed, rank,
learning rate and number of optimizer steps. The register representation
is excluded from every training arm. Token lengths need not match.

Evaluate each adapter and the frozen base on all three representations of
16 new roots (eight short sequences, eight long). Short sequences have
5..9 actions; long sequences have 18..24. Score exact answer accuracy
and termination, and record input/output token counts by root, arm,
representation and length band. The paired presentations are not
independent samples; uncertainty must cluster by latent root.

Primary contrasts:

* array-trained on graph vs frozen base on graph;
* graph-trained on array vs frozen base on array;
* mixed vs specialist on the withheld register representation;
* within every representation, long vs short transfer.

Report all arms, including negative transfer. An apparent transfer
effect could be due to general task familiarity or formatting; it does
not establish a transferable latent algorithm or changes in recurrent
computation. Before confirmation add budget-matched unrelated SFT,
multiple training seeds, held-out action alphabets/graph sizes and
token-matched controls.

Default budget: three rank-8 fits, four optimizer steps per fit,
three 24-hour sampler snapshots, and 192 sampling calls. All live
execution remains operator-controlled.

## GEN-10: review-only curriculum export

Produce a deterministic JSONL candidate bundle with exact local labels,
training-root identifiers, generator versions, semantic and prompt
fingerprints, and a manifest containing file SHA-256, source hashes,
deduplication accounting and counts by campaign. This is a discovery
lane following [Model Atlas admission policy](../training/model_atlas/README.md);
every candidate and manifest has training_ready=false.

Two sources are deliberately distinguished:

* Generator-only examples for GEN-01 reasoning, GEN-02 research decisions,
  GEN-03 memory compression, GEN-06 reasoning and GEN-08 representation
  transfer. These require no model and have no observed teacher evidence.
* Optional operator-supplied GEN-01 and GEN-06 clean live journals.
  Reconstruct known train-root tasks from the frozen generator, inspect
  only expected call IDs, validate the effort/completion contract, and
  independently regrade the structured answer or certificate. GEN-01
  accepts exact teacher certificates; GEN-06 accepts clean integer
  answers including verified mistakes. The resulting supervised target
  is always the exact oracle answer, never a verbatim generated answer.
  Record contract and result digests and outcome classification, but
  omit raw model response text, state paths and credentials.

The journal is read-only; unknown, advisory or pending journals are
rejected. The operator-supplied journal is not cryptographically
authenticated by the provider, and hashes do not prove that a hosted
run occurred. No arbitrary journal is recursively ingested. Export
does not include GEN-07 routing labels, GEN-04 memorized world mappings,
or development outcomes.

The exporter prefers observed eligibility evidence over duplicate
generator-only rows and rejects repeated roots, exact semantic hashes
or exact prompt hashes inside this bundle. This is not an exhaustive
isomorphism test or a cross-corpus exclusion audit. Admission still
requires rights and content review, cross-corpus deduplication, an
independent split audit and actual tokenizer accounting. The generated
candidate bundle must not be packed or submitted for pretraining until
those gates are explicitly cleared.

## Operator commands

```powershell
python -m pytest tests/test_genesis08_10.py
python -m Agonist.genesis08 fixture
python -m Agonist.genesis10 --out runs/genesis10-oracle --count 16
```

The last command requests up to 80 generator-only candidates. No
hosted credentials, model, network or GPU are required for these commands.

After GEN-01 live qualification and explicit checkpoint storage approval:

```powershell
python -m Agonist.genesis08 transfer --live --accept-storage-charges --out runs/genesis08-transfer
```

After completing clean GEN-01 and GEN-06 runs, the operator can prepare
a separate review-only observed bundle:

```powershell
python -m Agonist.genesis10 --out runs/genesis10-observed --count 0 --journal runs/genesis01-reason --journal runs/genesis06-curriculum
```

This fails closed if no eligible examples exist. Supply a fresh
destination each time. Do not expose raw journals or sampler paths
publicly. No provider calls or corpus mutation happen during export.
