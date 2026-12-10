# BASIL-DG-01: Basil data for DG Bet

This development gym tests the collection and selection of independently
verified Basil answers for DataGoblin. The intended later student has
2,000,000,000 parameters. Its full training-token budget is unset.

## Work authorized for this run

Use the cloud CPU. The user has occupied GPUs. Generate 2,048 fresh procedural
roots, collect 192 selected roots with the actual pinned Basil checkpoint,
verify complete answers and compare five ways to select a bounded corpus.
A tiny byte-language student will test learning and budget plumbing. All
results from that student remain specific to its architecture and tokenizer.
Production DG 100M, 450M and 2B checkpoints are outside this run.

The source repository is MoralityLabAI/DataGoblin. The research branch is
`research/basil-dg-01-cpu-curation`, based on
`f76c5ada1a2f85c92c60a29e611965652faa1c94`.

## Frozen task and teacher screen

There are six generator families: modular multiplication, arithmetic updates,
pointer following, bitwise updates, graph distance and modular recurrence.
Root hashes use problem content. Commutative operands and undirected edge
orderings are canonicalized. Repeated problem specifications cannot cross
splits. The population has 1,536 train roots, 256 development roots and 256
roots with larger ranges or longer computations. The last group tests size
extrapolation within the same generator families. No sealed confirmation
population is generated or accessed.

The teacher slice contains the first 24 training roots and eight development
roots per family, selected before inference. Each receives two paired calls,
at one and four recurrent core visits. Both use all seven coda blocks, a fixed
gold-free `The answer is ` prefill, four ancestral denoising steps,
temperature zero and one 32-token output block. Root-indexed seeds pair the
initial token noise across depths. Four core visits are the released setting;
one visit is an intervention. All attempts remain in the receipt.

The collector receives only public prompts and identifiers. The verifier
holds the specifications and recomputes answers using ordinary integer and
graph operations. Acceptance requires EOS termination and a complete integer
answer, with optional fixed prefill and trailing period. A correct numeric
substring earns no credit. Free-form explanations are excluded from accepted
targets because their intermediate reasoning has no verifier here.

The checkpoint, upstream model code and BC01 CPU adapter remain external.
Their exact hashes are checked before execution. A fixed-RNG native forward
parity test and sampler checks run before collection. The process has an
8-GiB address-space cap, 3,600 CPU-second cap and 1,200-second wall cap.
Four CPU threads are allowed. No model states are persisted.

## Token selection

The shared candidate pool contains verified, terminated, four-loop answers
from training roots only. Every policy rechecks the answer against the exact
oracle. Scores use measured values. Missing features fail closed.

| Policy | Ranking signal |
|---|---|
| Random | Seeded order within common strata |
| Confidence | Final first-answer-token softmax confidence |
| Loop gain | Verified four-loop correctness minus one-loop correctness |
| Shortest | Complete example length under the student tokenizer |
| Diversity | Rarity of the task-family and depth pair |

The confidence signal describes one answer token. It does not certify the
probability of the entire answer. Geometry summaries describe the final
denoising step; this run fits no BPD atlas and makes no mechanistic curation
claim. A later BPD policy must compete against random projections and the
simple rarity control using the same roots and token accounting.

The selection budget is 2,048 nonpadding SmolLM2 tokens per policy. Common
family and length strata receive the same quotas. Whole examples are packed;
unfilled quotas and the actual spend remain visible. Policies with unequal
spend cannot support a fixed-token efficacy claim. A separate byte-GRU
experiment matches processed byte positions and optimizer updates exactly.
It also reports supervised targets, repeated exposures and padding.

The SmolLM2 tokenizer SHA-256 is
`9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`.
Tokenizers 0.22.2 and the existing Aleph Unicode fixture bind the accounting.
The candidate export records the exact serializer and token IDs. Transfer
to the production 2,048-position packer requires its own label-mask audit.

## Evidence and unresolved decisions

Teacher exact accuracy is reported by family, split and depth. Paired
correctness changes use the problem root as the unit. Repeated depths and
diffusion steps add observations within a root. Student seeds constitute a
separate source of training variation. Every scored readout is development.

The primary engineering claims concern complete-answer verification,
custody, tokenizer identity, immutable manifests and reproducible selection.
Five selection policies are exploratory comparisons. This run has no
calibrated matched-sham distribution for a neural mechanism and no powered
claim about transfer to production DG. EvalMath reports those missing gates.

For the next DG comparison, freeze a meaningful absolute uplift and a
retention limit using development calibration. Compare the best simple
policy, random selection and the incumbent DG mixture at matched input and
target budgets, then evaluate on fresh source roots. Corpus proportions for
the full 2B Bet remain unselected until that evidence exists. Upstream model
licensing metadata needs review before distributing a training release.
