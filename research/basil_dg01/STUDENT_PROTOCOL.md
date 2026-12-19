# BASIL-DG-01 CPU student screen

The CPU student is a newly initialized causal language model with one GRU
layer. Its vocabulary has 256 UTF-8 bytes and separate BOS, EOS and padding
symbols. Default dimensions are a 32-coordinate embedding and a 64-coordinate
hidden state. The runner records its actual parameter count.

This experiment measures how selected scalar-answer examples affect a small
learner. Production DataGoblin checkpoints and their tokenizer are separate
inputs to later scale experiments. The runner records
`CPU_SURROGATE_MEASURED` and leaves corpus promotion false.

## Input custody

Training input is one JSONL file per selection policy. Required fields are
`root_id`, `split`, `family`, `prompt` and `answer_text`. Training splits must
be `train`. Development input accepts public `dev`, `transfer` or
`extrapolation` rows. Every answer is a canonical integer string.

The harness rejects repeated roots or normalized prompts within an arm or
development set, any root or normalized-prompt overlap across training and
development, and conflicting content for one root across policies. Generation
receives the prompt alone. Gold answers enter teacher-forced loss evaluation
and the final comparison after generation.

The verifier and upstream selector establish answer correctness before these
files reach the learner. Student checks concern custody and serialization.

## Objective and matched exposure

Each example is serialized as `Question: {prompt}\nAnswer: {answer}`, with
BOS at its start and EOS after the answer. Next-token loss covers answer bytes
and EOS. The attention history includes the complete prompt; padding carries
zero loss. An oversized example is rejected intact.

Every optimizer update consumes exactly `tokens_per_step` nonpadding
next-token positions. A dynamic-programming table identifies all remaining
budgets that can be filled with complete examples. The sampler chooses among
rows that leave a reachable remainder, using replacement. A budget that any
arm cannot fill fails before model training.

All arms share the step count, per-step nonpadding exposure, model dimensions,
AdamW settings and initial weights for each seed. Root presentations,
supervised target positions, padding, unique corpus positions, and schedule
hashes are recorded separately. Differences in answer lengths can change
supervised-position counts. This screen matches total nonpadding exposure,
which is the denominator stated in its budget record.

The production-token selector can use a pinned DG tokenizer. Student exposure
uses bytes, so its counts have a different unit. Whole examples stay intact
through both stages.

## Readout

The harness evaluates the initial model once per seed and every trained arm.
Greedy generation starts from the prompt and must emit the entire integer
followed by EOS within the fixed 16-byte answer cap. Each development root
retains generated token IDs, stop state, answer correctness and target loss.
Aggregate fields include exact accuracy, family-macro accuracy and mean target
NLL. Global and per-family majority-answer baselines are fitted from training
labels, exposing performance that answer priors alone can achieve.

Training seeds and evaluation roots are distinct sources of uncertainty.
The runner reports each seed, keeps every policy and claims no confirmation
test or generalization to a 2B-parameter student. Its code hash, input hashes,
weight hashes, sampler schedule hashes and runtime versions support replay.

## Example invocation

Run through the registered GDK research recipe, or reproduce its module command
inside the declared CPU memory and time wrapper:

```bash
python -m datagoblin.training_gym.basil_dg01.student \
  --arms random=selected/random.jsonl confidence=selected/confidence.jsonl \
  --dev development.jsonl --out runs/basil_dg01/student \
  --steps 100 --tokens-per-step 2048 --seeds 17 29 43 --threads 2
```

The output directory is immutable by default. It contains the input and
setting registration, followed by `summary.json`; failed runs retain a
`failure.json` receipt. Model weights remain in memory.
