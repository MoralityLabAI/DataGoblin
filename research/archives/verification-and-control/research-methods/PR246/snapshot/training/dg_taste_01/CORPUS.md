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

## Evaluator-assisted local model benchmark

The taste_live adapter evaluates stage-eight action selection via an HTTP
loopback OpenAI-compatible chat-completions server. No provider calls are made
until the operator explicitly runs it. It sends only the current public
observation, requests a small JSON decision, then freezes that decision before
computing the arithmetic receipt. The model chooses query row, query forecast,
registration program, adoption, and abstention. The evaluator computes final
forecasts from the selected model. This is an action-only ablation; it cannot
measure independent arithmetic or full-certificate construction. It does not
score query forecasts separately (stage-eight verifier limitation).

    python -m datagoblin.training_gym.taste_live --model YOUR_LOCAL_MODEL --url http://127.0.0.1:8080/v1/chat/completions --split dev --difficulty 16 --count 1 --output runs/private-taste-live.jsonl

Set a separate private DG_TASTE_LIVE_ROOT. Bind the server to loopback, enforce
its actual context and resource caps and isolate evaluator files from the
model. The client rejects non-loopback URLs, proxies and redirects. It records
server-reported prompt/completion counts and wall time, caps requested output,
requests per episode, response size and prompt bytes, rejects a reported
context/budget violation and stops on invalid JSON. Provider usage is required.
Context enforcement before actual generation still belongs to the server:
the client does not know the exact server chat template. Do not treat
client-side caps as an OS resource sandbox. Keep grades and transcripts
private and out of training. Use a fresh independent root for comparison.
Actual Inkling/Baby Goblin inference and activation capture require the local
operator's running model server. The tests use a mock endpoint callable.

## Context-bounded sequential supervision

The first all-stage smoke (commit 38309ca456a2e3ead78b73a994c01db04eee87d3,
Actions run 46558427039) measured 618716 o200k_base tokens using
tiktoken 0.12.0: 384992 fitting research tokens, 41224 fitting decision
supervision tokens, 192500 oversized research tokens. All twelve
oversized source documents were stage 07. The artifact is public
train-fixture data, not an admitted Aleph corpus.

taste_segments consumes a trusted train corpus package. It verifies source
shard bytes, SHA256, identity, tokenizer metadata and text counts. For
interactive stages 05-08 it replays public receipts using the original
Session checker and the recorded query result, with no hidden target
labels. Finish receipts are independently recomputed from public data;
the private outcome scorer is deliberately not run. It constructs
input/target pairs with the observation as it was before each decision.
Revealed labels enter only subsequent observations. The target is the
registered request, never the evaluator's sampled result. A fitting
request stays intact; otherwise create a separate action target, then
named certificate calculation subtasks conditional on that locked action.
Recursive dictionary fields and contiguous array slices preserve exact
values; the code checks exact reconstruction of the original request.
An indivisible oversized leaf remains quarantined.

    python -m datagoblin.training_gym.taste_segments --input runs/taste-train-v1 --output runs/taste-turns-v1 --max-tokens 10000

Default: replace oversized interactive research documents only. Add
--all-interactive to turn-segment fitting interactive documents too.
Noninteractive oversized documents are counted but not transformed.
Use --tokenizer-json when the source was counted using a local pinned
tokenizer JSON. The tokenizer version must also agree. Token counts
cover serialized input/target text, without actual model chat templates
or packing. Default 10k reserves nominal headroom below the 12k reference
context. Exact context safety still requires the real model tokenizer
and chat template. The input/target structure needs a proper training
collator and loss mask; it is not itself a packed tensor dataset.

Each segment carries parent text SHA256 and source identity. Segment
tokens include repeated public observations, and are not additive to
the parent corpus: use replacement segments instead of their source
documents. Split by source ID/stream, not by fragment. The output
manifest distinguishes complete coverage from sources with quarantined
fragments. No semantic cross-corpus deduplication is implied. No external
model, actual BPD probe, or production Aleph tokenizer was used.
