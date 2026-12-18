# GB-BF-02: semantic research frontier

Successor to GB-BF-01 (PR #142, 7dbd02dd2eca37f95ee1fa3fc12f590ad9aa9d49).
The original evaluator, corpus and receipts are unchanged. No paid calls.

## Exact wire formats

The existing Skill Factory wire is reversible columnar JSON, preserving full
hashes, exact numbers, unknown fields, artifact order and public metadata.
The audit parses the emitted bytes, reconstructs the original packet, and
checks the calibration selection. This is a conservative lossless codec,
not a guarantee of smaller token counts on every observation.

The independent planner models a finite mixture over possible experiment
outcomes, with public prior, observed history, mandatory control, work prices,
fit and turn budgets. It conditions on observations, erases tried columns,
merges identical future vectors and divides masses by their gcd. The emitted
state determines legal actions, transitions and payoff for every continuation
of this finite model. A separate full-history Fraction solver checks Q labels.
The informative-experiment regression requires two fits: immediate utility
499/1000 versus stopping at 1/2, full continuation 897/1000.

## Corpus

Three independently generated families: resource allocation, artifact
selection with near ties, and partially observed experiment acquisition.
Public rows contain all information needed to solve the task. Resource
profiles have helpful, harmful, flat and peaked recurrence regimes; these
are synthetic utility tables, not empirical laws about real models.
Train/dev/OOD use separate generators/seeds; OOD has larger menus and
different budgets. Exact semantic keys are checked across splits.

Generate:

    PYTHONPATH=src python -m datagoblin.goblinbench_bf02 generate --out runs/gb-bf-02/pack --count 256 --eval-count 64

For a measured 1M action-curriculum token target, supply the frozen Aleph
tokenizer, whose SHA-256 is checked:

    PYTHONPATH=src python -m datagoblin.goblinbench_bf02 generate --out runs/gb-bf-02/scale --count 4096 --eval-count 128 --tokenizer /path/to/tokenizer.json --target-train-tokens 1000000

The manifest counts train input and response tokens separately, and
compression supervision separately. These are serialized token counts,
not packed loss-bearing tokens or a claim of unique token vocabulary.
Only train supervision is exported; held-out gold stays evaluator-only.
Admission remains pending. Do not treat the archived BF01 incomplete
inputs as ready-to-train records.

## Native Aleph checkpoint probes

Use immutable native safetensors; never train or mutate a checkpoint.
The backend verifies full hashes and 999,352,320 parameters, loads BF16 on
CPU, and allocates independent KV state per executed visit. The native
schedule is [0,(1..10)^K,11,12,13] for K=1..4. The tiny randomized native
fixture in CI verifies cached/full-prefix parity at every depth.

    PYTHONPATH=src python -m datagoblin.goblinbench_bf02.native --weights /path/to/native/model.safetensors --weights-sha256 FULL_SHA256 --tokenizer /path/to/tokenizer.json --checkpoint aleph-100m --positions 100000000 --pack runs/gb-bf-02/pack --out runs/gb-bf-02/100m --per-family 2 --permutations 2 --depths 1 2 3 4 --decode-per-family 1 --output-budgets 64 128 512

Repeat for 10M, 100M, 200M, 500M and 1B only as immutable exports become
available. Use the same pack, split, root count and option permutations
for comparisons. Start with semantic-only (default decode-per-family=0).
Each semantic probe checks a tokenizer-boundary-safe one-token option menu,
reports unmasked legal mass, conditional optimal-action mass, logit margin,
selected action and regret. JSON decoding is a separate matched-prompt
factorial: original/compact, free/trie, output budget 64/128/512, depth.
The finite trie includes all legal actions; it never selects gold or prunes
actions to fit. Invalid/truncated/budget-infeasible outcomes remain visible.
The JSON prompt includes option labels; these are semantic decision probes,
not claims of full native GoblinBench episode performance.

## Hosted qualification

The workflow runs BF01's existing tests, BF02 adversarial near-tie and
full-wire tests, nonmyopic oracle and continuation tests, corpus checks,
finite-trie wrong-action controls, and tiny native cache parity. It then
exports the independently verified panel (768 train, 192 dev, 192 OOD).
It does not fetch private checkpoints or the tokenizer, so actual Aleph
evaluation and exact tokenizer-based 1M export require authorized local
paths. CI artifacts do not imply training admission.

## Limits

The legacy Skill Factory codec guarantees complete public observation
roundtrip, not equivalence of unknown simulator internals. The Bayesian
planner has at most three fits and eight scenarios. The synthetic task
oracle is not the historical full-menu calibration score. Use broader
task families and real model rollouts before policy promotion.


### Interpreting decode and semantic metrics

Keep `correct_all` as the operational success rate at the configured budget.
For a free-versus-trie comparison, use `matched_feasible_correct` on the
common subset where the prompt plus budget fits the context and **every**
legal JSON path including EOS fits the budget. No action is pruned to make
a menu fit. Report `matched_feasible_count` alongside the rate (null if the
subset is empty), and distinguish legal JSON from explicit EOS termination.
Free decode can yield an exact legal action at the cap even without EOS.

For semantic scoring, `raw_optimal_token_mass` is raw legal-token mass
times conditional optimal mass on each row. The summary averages these
per-row products over scored cases, not the product of two group means.
For milestone comparisons, independently match the checkpoint label and
position count to the training/export receipt for the verified weight digest;
the command-line labels are not themselves proof of training provenance.
