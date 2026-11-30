# GOBLIN GENESIS 01

Bounded operator-run pilot, November 30, 2026. Extends Agonist's existing
durable clean journal. This branch introduces a new experiment; it does not
change the existing Tinker runner or its pricing defaults.

## Run

From DataGoblin's repository root, with the usual Python environment:

```powershell
python -m pip install -e ".[dev]"
python -m pytest tests/test_genesis01.py
python -m Agonist.genesis01 fixture
```

The fixture and tests use no keys, network, hosted model or GPU.
For live work install the official Tinker SDK and Cookbook versions compatible
with Agonist (see TINKER_GYM.md). Set TINKER_API_KEY in the operator's
environment. Check provider account terms, positive balance, free-tier
availability, quotas and storage charges before enabling calls.

```powershell
python -m pip install tinker tinker-cookbook
python -m Agonist.genesis01 reason --live --accept-storage-charges --out runs/genesis01-reason --train 16 --dev 16
python -m Agonist.genesis01 memory --live --accept-storage-charges --out runs/genesis01-memory --train 16 --dev 16
```

Each command is finite. Only the explicit free model identifier is sent to the
base-model factories. The unsuffixed name is used for tokenizer/renderer
metadata only. Adapter sampling uses a sampler path returned by that run's
training client. Confirm the free rate applies to sampler paths and that the
checkpoint TTL works in the account before scaling. No automatic paid fallback
exists. The provider may throttle calls, charge checkpoint storage or require a
positive balance. The zero-reservation ledger is not a guarantee against
provider charges. Each run uses its own directory; keep parameters and SDK
stable on restart. The short-lived (24h) sampler checkpoints can expire, so use
a fresh run if needed. A STOP file blocks new calls; a partial or unknown
remote operation requires reconciliation, not blind retries. No optimizer state
is saved. Keep run directories private and use a single worker per journal.

## GEN-01: verified effort distillation

Two procedural families (modular affine compositions and indexed pointer
walks); exact answers and full step certificates computed locally.

* Teacher: frozen free Inky, effort 0.9, 2048-token cap, structured visible
  certificate. Admit a root only if every state and answer is exact.
* Teacher-direct: train on direct verified answers at effort 0.1 on admitted roots.
* Same-root certificate: same roots, same initialization seed, batch size and
  optimizer steps, supervised answer plus exact certificate.
* Random-oracle direct: family-matched equal-count subset of train roots chosen
  independently of teacher success, with exact oracle labels.
* Base: frozen model.

All four arms evaluated on identical development roots at effort 0.1 and 0.9
with 512 generated tokens allowed. Report exact answer accuracy, clean
termination rate, generated tokens, prompt tokens, family strata, paired root
differences, and the teacher selection coverage. The direct and certificate
arms have unequal supervised-token counts; the design matches optimizer
steps and roots, not label tokens. The effort parameter is not physical loop
depth. This tests behavioral transfer and teacher-root selection; verified
teacher answers are canonicalized and equal oracle answers. It cannot
identify internal reasoning migration or show that model-generated labels are
superior to exact oracle labels. If fewer than four roots or only one family
passes teacher verification, stop GEN-01 without a fit.

## GEN-03: decision-sufficient memory

A generated write log contains updates to six tracked keys plus a tail of 16
or 96 distractor updates. Last-write-wins exact state is the oracle. The
compressor sees the log and tracked key set; the future query is absent.
Its structured output is restricted to integer values for tracked keys.
Train a rank-8 adapter on exact states of train worlds, then compare:

* full history;
* last 12 updates (a deliberately difficult recency baseline);
* exact symbolic state;
* frozen Inky compressor;
* trained Inky compressor.

The same frozen reader, effort 0.1 and 256-token completion cap, handles all
sources. Report future-query accuracy, exact state recovery, reader input and
output tokens, compression cost, and short/long distractor strata. The exact
state is sufficient for any later single-key query from this specified set.
It is not a general sufficient statistic for arbitrary research histories.
The symbolic baseline intentionally represents a favorable task-specific
oracle; the suffix arm is a negative control, not a competitive retriever.

## Frozen pilot and expansion gates

Defaults: 16 train, 16 development roots per study, 8-row batches, one epoch,
rank 8, LR 5e-5, 16K local context cap, temperature 0.2. At defaults, GEN-01
has at most 16 teacher samples, three fits of at most two steps each, and
128 evaluation samples; GEN-03 has one two-step fit, 32 compressor and 80
reader samples. Sampling parameters are fixed; SDK seed support and provider
determinism have not been qualified. These are development smoke experiments,
not adequately powered confirmations. Keep all development outcomes out of
the training set.

Results are in result.json and journal.sqlite; paired rows retain the root
identity, condition and measured token counts. Before enlarging the campaign,
verify the real provider API, sampler billing, STOP and replay, check coverage
and token throughput, then preregister held-out confirmation roots and
confidence intervals. Add competitive retrieval and equal-token SFT controls
before claiming superiority. No checkpoint is promoted or deployed by this
module.

Later work: connect the existing RLT/AGN research games, Compactification
Theory exact support signatures, Storyworld certificate memory and local
LoopedTransformers instrumentation. Export only independently verified,
licensed training examples with root-level provenance and split receipts.
