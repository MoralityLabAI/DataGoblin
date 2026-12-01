# Unified DG-TASTE corpus export

All twelve versions, 27 distinct difficulty numbers, 324 context/level cells.
There are 36 stage/level configurations because versions 06, 07 and 09
revisit earlier levels with different worlds and objectives. The smoke profile
runs the lowest level of each stage (144 source rows at count 1). The all
profile runs every stage/level combination (432 source rows at count 1).
Stage 12 source rows are streams, not individual problems. Default length
12; set 24 for the full transport benchmark protocol.

The exporter calls existing train-only stage CLIs in separate processes,
serially, with stage-derived train roots. It removes all inherited
DG_TASTE*ROOT values before setting the stage-specific train root. Do not
reuse any evaluation root for this purpose. The operator must keep dev/test
roots and manifests separate. Existing verifiers check the reference rollouts;
the unified layer enforces source schema/custody and counts, rather than
claiming new independent verification of every mathematical receipt.

Two lanes: research_trace and decision_supervision. Gate training outcomes
remain under an explicit supervision key, separate from predecision input.
Stage 12 stream candidate labels are separate from the research receipts.
Never pass decision_supervision text wholesale to a policy at inference.
The full research transcript is suitable as candidate training text only.
It contains oracle certificates and must not be included in independent
evaluation inputs. Strip provenance wrappers from model input as appropriate.

Each output line has text (canonical JSON payload), its SHA256, exact
text-token count if enabled, source identity, stage, level, lane, split and
disposition. Exact duplicate text hashes are removed; this does not establish
semantic deduplication against previous pretraining data. Source identity
remains in public observations; semantically equivalent worlds can differ.
Every shard has a byte count and SHA256 in manifest.json. No generated runs
or private roots are committed. No overwrite; partial exports are discarded.
Generation uses one child at a time and a per-shard timeout; apply an external
hard RAM limit if required.

## Run

    python -m datagoblin.training_gym.taste_corpus plan --profile all --count 32

Provide a dedicated DG_TASTE_CORPUS_TRAIN_ROOT in the evaluator environment.
For exact Aleph counts, install tokenizers and supply the actual local
tokenizer JSON plus its pinned SHA256 (no model download):

    python -m datagoblin.training_gym.taste_corpus export --profile all --count 32 --length 24 --tokenizer-json /path/to/tokenizer.json --tokenizer-sha256 SHA256 --max-tokens 12000 --output runs/taste-train-v1

For a reproducible reference count, install tiktoken==0.12.0 and use
--encoding o200k_base instead of the JSON options. This may fetch the public
encoding on first use. It is not necessarily the Aleph tokenizer. Tokens
measure only the exact text field without special tokens, packing or padding.
Without a tokenizer, counts are null; a context cap requires one.
Documents exceeding the cap remain intact in oversized shards, never
truncated or mixed with candidates. They need curriculum-aware segmentation
and re-verification before use in bounded-context training. No automatic
admission or upload to Hugging Face is performed. Cross-corpus deduplication
and tokenizer-specific packing remain downstream gates.

The public CI fixture materializes all twelve first-level exports and
uploads the manifest and shards as a workflow artifact. Its public train
root is for reproducibility, not private evaluation. Use a separate train
root for new production samples. Do not infer production corpus sizes by
multiplying the smoke token count without measuring.

## Local model / BPD handoff

Use the earlier DG-TASTE-08 live stdio evaluator and DG-TASTE-09 checkpoint
export and activation join. Run the evaluator with private roots isolated
from the model process. The policy receives public observations and accepted
query results, not hidden targets or oracle receipts. Capture actual generated
tokens, wall time, loop depth and CPU/GPU resource usage. Compare fixed depth,
ordinary learned selection, activation-guided selection, shuffled activation
and matched-budget extra depth. The present exporter neither contacts an
LLM nor fits an activation probe. Keep live evaluation outside the training
corpus runner and enforce the model-specific context cap.
